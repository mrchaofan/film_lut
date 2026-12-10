"""有监督对比（SupCon）训练风格 embedding。
用法: python src/train_embed.py --name embed_main --seed 0 [--no-cnn]"""
import argparse, json, random, time
import torch, torch.nn.functional as F
from common import *

def knn_acc(eq, yq, eb, yb, k=5):
    sim = eq @ eb.T
    top = sim.topk(k, 1).indices
    votes = torch.zeros(len(eq), len(CLASSES), device=eq.device)
    votes.scatter_add_(1, yb[top], sim.gather(1, top).exp())
    return (votes.argmax(1) == yq).float().mean().item()

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="embed_main"); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-cnn", action="store_true"); ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--K", type=int, default=8); ap.add_argument("--size", type=int, default=192)
    ap.add_argument("--margin", type=float, default=0.5)
    ap.add_argument("--scene6", action="store_true")
    ap.add_argument("--manifest", default=""); ap.add_argument("--cache", default="")
    a = ap.parse_args(); seed_all(a.seed)
    lib = Library(manifest=a.manifest or None, cache=a.cache or None, scene6=a.scene6)
    cfg = dict(dim=64, use_cnn=not a.no_cnn)
    model = StyleEmbed(**cfg).to(DEV)
    print("参数量:", sum(p.numel() for p in model.parameters()))
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 1e-3, total_steps=a.steps, pct_start=0.05)
    by_cls = {c: lib.idx("train", c) for c in CLASSES}
    tr, va = lib.idx("train"), lib.idx("val")
    ytr = torch.tensor([lib.meta[i]["y"] for i in tr], device=DEV)
    yva = torch.tensor([lib.meta[i]["y"] for i in va], device=DEV)
    best, log, t0 = -1, [], time.time()
    for step in range(1, a.steps + 1):
        model.train()
        ids, ys = [], []
        for ci, c in enumerate(CLASSES):
            pick = random.sample(by_cls[c], a.K) if len(by_cls[c]) >= a.K else random.choices(by_cls[c], k=a.K)
            for i in pick:
                ids += [i, i]; ys += [ci, ci]
        x = torch.stack([lib.random_crop(i, a.size) for i in ids])
        y = torch.tensor(ys, device=DEV)
        e, z = model(x, proj=True)
        loss = supcon(z, y)
        # 数码中心远离每个胶片中心
        cen = F.normalize(torch.stack([e[y == c].mean(0) for c in range(len(CLASSES))]), dim=-1)
        dig = cen[-1]
        lm = F.relu(a.margin - (1 - cen[:-1] @ dig)).mean()
        tot = loss + 0.1 * lm
        opt.zero_grad(); tot.backward(); opt.step(); sched.step()
        if step % 250 == 0 or step == a.steps:
            etr, eva = embed_images(model, lib, tr), embed_images(model, lib, va)
            acc = knn_acc(eva, yva, etr, ytr)
            log.append(dict(step=step, loss=loss.item(), margin=lm.item(), val_knn=acc))
            print(f"step {step} supcon {loss.item():.3f} margin {lm.item():.3f} val_kNN {acc:.3f} ({time.time()-t0:.0f}s)", flush=True)
            if acc >= best:
                best = acc
                torch.save({"cfg": cfg, "state": model.state_dict(), "step": step, "val_knn": acc, "seed": a.seed},
                           ROOT / f"checkpoints/{a.name}.pt")
    json.dump(log, open(ROOT / f"checkpoints/{a.name}_log.json", "w"), indent=1)
    print("最佳 val kNN:", best)

if __name__ == "__main__":
    (ROOT / "checkpoints").mkdir(exist_ok=True)
    main()
