"""每种胶片训练一个残差 MLP → 33³ 3D LUT。带 setting 的清单按共享题材与光照比较整幅图。
用法: python src/train_film.py --film "Velvia 50"   （或 --film all）"""
import argparse, csv, json, time
import torch, torch.nn.functional as F
from common import *
from collections import defaultdict
from scene_sampling import shared_scene_cells, draw_scene_batch

S = 33

def rgb_lab_grid(A):
    """[3,S,S,S] sRGB → Lab（按点云计算，保持形状）。"""
    return rgb_to_lab(A.reshape(1, 3, 1, -1)).reshape(A.shape)

def lab01(x):                       # [N,3,H,W] → [P,3]，Lab/100
    return (rgb_to_lab(x) / 100).permute(0, 2, 3, 1).reshape(-1, 3)

def sample_rows(t, n):
    return t[torch.randint(0, len(t), (n,), device=t.device)]

def whole_frame(lib, index, size):
    x = lib.full(index).unsqueeze(0)
    return F.interpolate(x, size=(size, size), mode="bilinear",
                         antialias=True, align_corners=False)[0]

def manifest_rows(lib, path=None):
    path = MANIFEST if path is None else Path(path)
    with path.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    if [r["path"] for r in rows] != [m["path"] for m in lib.meta]:
        raise ValueError("Manifest image order changed after the image library was loaded.")
    return rows

def hue_sector(lab):
    """Lab 色相角（atan2(b,a)）落到 12 个 30° 扇区。"""
    h = torch.atan2(lab[..., 2], lab[..., 1]) * 180 / math.pi
    h = (h + 360) % 360
    return (h / 30).long().clamp(0, 11)

@torch.no_grad()
def hue_hist(lib, ids):
    """彩度加权的色相直方图（忽略近中性像素）。"""
    acc = torch.zeros(12, device=DEV)
    for i in ids:
        lab = rgb_to_lab(lib.full(i).unsqueeze(0))[0].permute(1, 2, 0).reshape(-1, 3)
        C = torch.hypot(lab[:, 1], lab[:, 2])
        m = C > 6
        if int(m.sum()) < 200:
            continue
        acc += torch.bincount(hue_sector(lab[m]), weights=C[m], minlength=12)
    return acc / acc.sum().clamp_min(1e-9)

@torch.no_grad()
def build_pools(lib, film, split, n_per_img=20000, min_class=4):
    pools = {}
    for ci, c in enumerate(CATS):
        ids = lib.idx(split, film, c)
        if len(ids) < min_class:                 # 样本太少的类不参与，避免拟合个别几张
            continue
        pools[ci] = torch.cat([sample_rows(lab01(lib.full(i).unsqueeze(0)), n_per_img) for i in ids])
    return pools

# 颜色锚点由输入 Lab 阈值近似。名称描述常见颜色，掩膜本身不识别物体。
ANCHORS = {
    "sky":     (lambda L, a, b: (b < -8) & (L > 25) & (L < 92) & (a.abs() < 25), 1.0),
    "neutral": (lambda L, a, b: (a.abs() < 6) & (b.abs() < 8) & (L > 20) & (L < 92), 0.6),
    "foliage": (lambda L, a, b: (a < -8) & (b > 5) & (L > 10) & (L < 85), 0.5),
    "skin":    (lambda L, a, b: (L > 30) & (L < 85) & (a > 8) & (a < 35) & (b > 8) & (b < 38), 0.3),
}

def masked_anchor(lab, mask, minimum):
    """Flatten qualifying pixels, requiring support on each individual frame."""
    selected = mask(lab[:, 0], lab[:, 1], lab[:, 2])
    enough = selected.sum(dim=(1, 2)) >= minimum
    return selected & enough[:, None, None]

@torch.no_grad()
def scene_reference_pools(lib, cells, size, positions=None):
    """Fixed, equal pixel mass per frame; anchor moments use the full resized frame."""
    pools, moments = {}, {}
    for key, cell in cells.items():
        pixels = []
        anchors = defaultdict(list)
        for index in cell.reference:
            lab = rgb_to_lab(whole_frame(lib, index, size).unsqueeze(0))
            flat = lab.permute(0, 2, 3, 1).reshape(-1, 3)
            if positions is not None:  # 验证两侧使用相同的固定取样位置
                pixels.append(flat[positions] / 100)
                continue
            pixels.append(sample_rows(flat, 20000) / 100)
            for name, (mask, _) in ANCHORS.items():
                selected = masked_anchor(lab, mask, max(2, round(size**2 * 0.005)))
                values = flat[selected.flatten()]
                if len(values):
                    anchors[name].append(values / 50)
        pools[key] = torch.cat(pixels)
        moments[key] = {}
        for name, frames in anchors.items():
            values = torch.cat(frames)
            moments[key][name] = (values.mean(0), values.std(0, unbiased=False))
    return pools, moments

@torch.no_grad()
def build_anchor_pools(lib, film, split):
    acc = {k: [] for k in ANCHORS}
    for i in lib.idx(split, film):
        lab = rgb_to_lab(lib.full(i).unsqueeze(0))[0]
        L, a, b = lab[0], lab[1], lab[2]
        for k, (f, _) in ANCHORS.items():
            m = f(L, a, b)
            if int(m.sum()) >= 300:
                acc[k].append(lab.permute(1, 2, 0)[m][:5000])
    return {k: torch.cat(v) for k, v in acc.items() if v}

@torch.no_grad()
def coverage_weights(lib, ids):
    cnt = torch.zeros(S ** 3, device=DEV)
    for i in ids:
        x = lib.full(i).reshape(3, -1)
        q = (x * (S - 1)).round().long()
        idx = q[2] * S * S + q[1] * S + q[0]                     # 轴顺序 b,g,r
        cnt += torch.bincount(idx, minlength=S ** 3).float()
    w = 1 / (1 + cnt); w = w / w.sum()
    return w.view(S, S, S)

def exposure(x, stops):
    lin = srgb_to_linear(x) * (2 ** stops).view(-1, 1, 1, 1)
    lin = lin.clamp(0, 1)
    return torch.where(lin <= 0.0031308, lin * 12.92, 1.055 * lin.clamp_min(1e-8) ** (1 / 2.4) - 0.055)

class Losses:
    def __init__(self, E, centers, F_idx, pools, cover_w, lam, apools=None, tau=0.1, tau_hue=0.10,
                 scene_centers=None, anchor_moments=None, hue_allow=None):
        self.E, self.c, self.F, self.pools, self.w, self.lam, self.tau = E, centers, F_idx, pools, cover_w, lam, tau
        self.hue_allow = hue_allow
        self.apools = apools or {}
        self.scene_centers = scene_centers
        self.anchor_moments = anchor_moments
        self.means = {key: value.mean(0) * 100 for key, value in pools.items()}
        lin = torch.linspace(0, 1, S, device=DEV)
        b, g, r = torch.meshgrid(lin, lin, lin, indexing="ij")
        self.ident = torch.stack([r, g, b])
        self.ident_lab = rgb_lab_grid(self.ident).detach()
        self.tau_hue = tau_hue

    def style(self, y, groups):
        e = self.E(y)
        if self.scene_centers is None:
            targets = [(e, self.c, self.F)]
        else:
            targets = []
            for key, indices in groups.items():
                labels, centers = self.scene_centers[key]
                targets.append((e[indices], centers, labels.index(self.F)))
        cos = batch = nce = 0.0
        for values, centers, positive in targets:
            weight = len(values) / len(e)
            sim = values @ centers.T
            cos = cos + weight * (1 - sim[:, positive]).mean()
            batch = batch + weight * (1 - F.normalize(values.mean(0), dim=0) @ centers[positive])
            labels = torch.full((len(values),), positive, device=values.device)
            nce = nce + weight * F.cross_entropy(sim / self.tau, labels)
        return 0.5 * (cos + batch + nce), dict(cos=cos.item(), nce=nce.item())

    def dist(self, y, groups):
        total = 0.0
        for key, indices in groups.items():
            frames = y[indices]
            output = sample_rows(lab01(frames), 4096)
            reference = sample_rows(self.pools[key], 4096)
            if self.hue_allow is not None and key in self.hue_allow:
                m = self.hue_allow[key]                 # 两侧都剔除单边色相方向
                o = output[m[hue_sector(output)]]; r = reference[m[hue_sector(reference)]]
                if len(o) > 512 and len(r) > 512:
                    n = min(len(o), len(r))
                    output = o[torch.randperm(len(o), device=o.device)[:n]]
                    reference = r[torch.randperm(len(r), device=r.device)[:n]]
            total = total + len(frames) / len(y) * swd(output, reference)
        return total

    def center(self, y, groups):
        """输出与真实胶片的 Lab 均值差（原始 Lab 单位），压住整体偏粉/偏绿。"""
        total = 0.0
        for key, indices in groups.items():
            frames = y[indices]
            mean = (lab01(frames) * 100).mean(0)
            total = total + len(frames) / len(y) * (mean - self.means[key]).pow(2).mean()
        return total

    def anchor(self, x, y, groups):
        """比较有足够像素支持的色区在输出与参考中的均值、标准差。"""
        lin, lout = rgb_to_lab(x), rgb_to_lab(y)
        tot = y.new_zeros(())
        if self.anchor_moments is not None:
            minimum = max(2, round(x.shape[-2] * x.shape[-1] * 0.005))
            for key, indices in groups.items():
                source, output = lin[indices], lout[indices]
                for name, (mu, sigma) in self.anchor_moments[key].items():
                    mask, weight = ANCHORS[name]
                    selected = masked_anchor(source, mask, minimum)
                    px = output.permute(0, 2, 3, 1)[selected] / 50
                    if len(px):
                        delta = (px.mean(0) - mu).square().mean()
                        delta = delta + 0.5 * (px.std(0, unbiased=False) - sigma).square().mean()
                        tot = tot + len(source) / len(x) * weight * delta
            return tot
        for k, (f, w) in ANCHORS.items():
            pool = self.apools.get(k)
            if pool is None or len(pool) < 500:
                continue
            m = f(lin[:, 0], lin[:, 1], lin[:, 2])
            if int(m.sum()) < 1000:
                continue
            px = lout.permute(0, 2, 3, 1)[m] / 50.0
            pm = pool / 50.0
            tot = tot + w * ((px.mean(0) - pm.mean(0)).pow(2).mean()
                             + 0.5 * (px.std(0) - pm.std(0)).pow(2).mean())
        return tot

    @staticmethod
    def struct(x, y):
        gx, gy = grad_lum(x), grad_lum(y)
        alpha = ((gx * gy).sum() / (gx * gx).sum().clamp_min(1e-8)).detach()
        return (gy - alpha * gx).abs().mean() / gx.abs().mean().clamp_min(1e-6)

    def reg(self, A):
        k = S - 1
        smooth = sum((d1(d1(A, d), d) * k * k).pow(2).mean() for d in (1, 2, 3))
        lum = 0.2126 * A[0] + 0.7152 * A[1] + 0.0722 * A[2]
        own = {0: 2, 1: 1, 2: 0}                              # 通道 R/G/B 在 A[ch] 中对应的轴（b,g,r）
        mono = sum(F.relu(-d1(A[ch], own[ch]) * k).mean() for ch in range(3)) \
             + sum(F.relu(-d1(lum, d) * k).mean() for d in range(3))
        ident = (self.w * (A - self.ident).pow(2).sum(0)).sum()
        rng = (F.relu(A - 1).pow(2) + F.relu(-A).pow(2)).mean()
        # 色相保持：只允许小幅胶片式偏色，禁止把一整片色相搬到别处（分布类损失看不出来的那类解）
        dab = (rgb_lab_grid(A.clamp(0, 1))[1:] - self.ident_lab[1:]) / 100
        hue = (F.relu(dab.abs() - self.tau_hue).pow(2)).mean()
        return smooth, mono, ident, rng, hue

@torch.no_grad()
def scene_embedding_centers(model, lib, rows, size):
    """正、负类中心均来自同一训练场景，验证和测试图不进入中心。"""
    groups = defaultdict(lambda: defaultdict(list))
    train_ids = [i for i, r in enumerate(rows) if r["split"] == "train" and r["setting"] != "exception"]
    for start in range(0, len(train_ids), 8):
        ids = train_ids[start:start + 8]
        embeddings = model(torch.stack([whole_frame(lib, i, size) for i in ids]))
        for i, e in zip(ids, embeddings):
            r = rows[i]
            groups[r["category"], r["setting"]][lib.meta[i]["y"]].append(e)
    result = {}
    for key, by_label in groups.items():
        labels = sorted(by_label)
        means = torch.stack([torch.stack(by_label[label]).mean(0) for label in labels])
        result[key] = labels, F.normalize(means, dim=1)
    return result

def fixed_swd(output, reference, dirs, n=8192):
    count = min(n, len(output), len(reference))
    def project(pixels):
        # Midpoints cover the entire pool, including the last photograph.
        indices = ((torch.arange(count, device=pixels.device) + 0.5) * (len(pixels) / count)).long()
        return (pixels[indices] @ dirs).sort(0).values
    return (project(output) - project(reference)).square().mean()

@torch.no_grad()
def validate_scenes(lut, lib, cells, pools, positions, dirs, size):
    score = 0.0
    for key, cell in cells.items():
        output = []
        for i in cell.digital:
            x = whole_frame(lib, i, size).unsqueeze(0)
            output.append(lab01(apply_lut(lut, x))[positions])
        score += cell.weight * fixed_swd(torch.cat(output), pools[key], dirs).item()
    return score

def img_chroma(lib, i):
    lab = rgb_to_lab(lib.full(i).unsqueeze(0))[0]
    return torch.hypot(lab[1], lab[2]).mean().item()


def film_chroma_cap(lib, film):
    """数码样本的彩度上限：胶片自身均值 + 半个 (p90-均值)，不允许数码比胶片更浓。"""
    ids = lib.idx("train", film) or lib.idx(None, film)
    cs = torch.tensor([img_chroma(lib, i) for i in ids])
    mean, p90 = cs.mean().item(), cs.quantile(0.9).item()
    return max(14.0, mean + 0.5 * (p90 - mean))


def train_one(film, a, lib, E, J, centers, jcenters, rows=None, scene_centers=None, kept=None):
    seed_all(a.seed)
    F_idx = kept.index(CLASSES.index(film)) if kept else CLASSES.index(film)
    rows = manifest_rows(lib) if rows is None else rows
    matched = "setting" in rows[0]
    apools = moments = None
    if matched:
        train_cells = shared_scene_cells(rows, film, CATS, "train")
        val_cells = shared_scene_cells(rows, film, CATS, "val")
        if scene_centers is None:
            scene_centers = scene_embedding_centers(E, lib, rows, a.size)
        pools, moments = scene_reference_pools(lib, train_cells, a.size)
        tr_dig = [i for cell in train_cells.values() for i in cell.digital]
        generator = torch.Generator().manual_seed(a.seed)
        positions = torch.randperm(a.size**2, generator=generator)[:4096].to(DEV)
        val_pools, _ = scene_reference_pools(lib, val_cells, a.size, positions)
        for split, cells in (("train", train_cells), ("val", val_cells)):
            counts = [f"{c}/{s} {len(cell.digital)}/{len(cell.reference)}"
                      for (c, s), cell in cells.items()]
            print(f"[{film}] {split} 共享场景 数码/胶片: {', '.join(counts)}", flush=True)
        negatives = {f"{c}/{s}": len(scene_centers[c, s][0]) - 1 for c, s in train_cells}
        print(f"[{film}] 同场景 InfoNCE 可用负类数 {negatives}", flush=True)
    else:
        pools = build_pools(lib, film, "train")
        apools = build_anchor_pools(lib, film, "train")
        tr_dig = lib.idx("train", "digital")
    cover = coverage_weights(lib, tr_dig)
    dig_allowed = lib.idx("train", "digital")
    if a.cats:
        cap = film_chroma_cap(lib, film)
        dig_allowed = [i for i in dig_allowed if img_chroma(lib, i) <= cap]
        print(f"[{film}] 数码彩度上限 {cap:.1f}：可用 {len(dig_allowed)}/{len(lib.idx('train','digital'))}", flush=True)
    hue_allow = None
    if a.hue_filter and not matched:
        # 一侧占比 ≥8%、另一侧 <1.5% 的色相方向视为"单边"，训练时两侧一起剔除
        hue_allow = {}
        for ci in list(pools):
            pf = hue_hist(lib, lib.idx("train", film, CATS[ci]))
            pd = hue_hist(lib, lib.idx("train", "digital", CATS[ci]))
            one = ((pf >= 0.08) & (pd < 0.015)) | ((pd >= 0.08) & (pf < 0.015))
            hue_allow[ci] = ~one
            if bool(one.any()):
                print(f"[{film}] {CATS[ci]} 剔除色相方向 "
                      + " ".join(f"{int(k)*30+15}°" for k in one.nonzero().flatten().tolist()), flush=True)
        for ci in list(pools):
            sec = hue_sector(pools[ci])
            pools[ci] = pools[ci][hue_allow[ci][sec]]
    lam = dict(s=1.0, d=None, c=a.lam_struct, sm=a.lam_smooth, mono=10.0, id=a.lam_id, rng=10.0,
               hue=a.lam_hue, cen=a.lam_center, anc=a.lam_anchor)
    L = Losses(E, centers, F_idx, pools, cover, lam, apools=apools, scene_centers=scene_centers,
               anchor_moments=moments, hue_allow=hue_allow)
    model = FilmLUT(S).to(DEV)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=a.steps, pct_start=0.05)
    va_dig = ([i for cell in val_cells.values() for i in cell.digital]
              if matched else lib.idx("val", "digital"))

    def batch():
        if matched:
            ids, groups = draw_scene_batch(train_cells, a.per_cat)
            return torch.stack([whole_frame(lib, i, a.size) for i in ids]), groups
        ids, groups = [], {}
        for ci, c in enumerate(CATS):
            allowed = [i for i in dig_allowed if lib.meta[i]["category"] == c]
            if ci not in pools or not allowed:
                continue                          # 该类有胶片无数码（或反之）时不参与训练
            groups[ci] = slice(len(ids), len(ids) + a.per_cat)
            ids.extend(random.sample(allowed, min(a.per_cat, len(allowed))))
        x = torch.stack([lib.random_crop(i, a.size, smin=0.2) for i in ids])
        x = exposure(x, torch.empty(len(ids), device=DEV).uniform_(-0.3, 0.3))
        return x, groups

    # 在恒等 LUT 上标定 λ_d，使颜色分布项与风格项初始贡献相当
    with torch.no_grad():
        ss, dd = [], []
        for _ in range(4):
            x, groups = batch(); ss.append(L.style(x, groups)[0].item()); dd.append(L.dist(x, groups).item())
        lam["d"] = (sum(ss) / max(sum(dd), 1e-12)) * a.dist_ratio
    print(f"[{film}] λ_d 标定为 {lam['d']:.1f}", flush=True)
    if not torch.isfinite(torch.tensor(lam["d"])):
        raise RuntimeError(f"[{film}] λ_d 标定得到 {lam['d']}，损失链有问题，停止训练")

    # 验证用固定投影方向，保证 SWD 可复现
    with torch.no_grad():
        vdirs = F.normalize(torch.randn(3, 128, device=DEV), dim=0)

    def legacy_vswd(output, reference, n=8192):
        output = output[::max(1, len(output) // n)][:n]
        reference = reference[::max(1, len(reference) // n)][:n]
        count = min(len(output), len(reference))
        return ((output[:count] @ vdirs).sort(0).values
                - (reference[:count] @ vdirs).sort(0).values).square().mean()

    @torch.no_grad()
    def validate():
        A = model.lut(); lp, ss_ = [], []
        by_cat = {c: [] for c in range(len(CATS))}
        for i in va_dig:
            x = lib.full(i).unsqueeze(0); y = apply_lut(A, x)
            e = F.normalize(J(F.interpolate(y, size=(192, 192), mode="bilinear", antialias=True)).mean(0), dim=0)
            lp.append(torch.log_softmax(e @ jcenters.T / 0.1, -1)[F_idx].item()); ss_.append(ssim_struct(x, y).item())
            if not matched and lib.meta[i]["c"] in L.pools:   # 训练时跳过的类不参与验证
                by_cat[lib.meta[i]["c"]].append(lab01(y))
        if matched:
            sw = validate_scenes(A, lib, val_cells, val_pools, positions, vdirs, a.size)
        else:
            scores = [legacy_vswd(torch.cat(p), L.pools[c]).item() for c, p in by_cat.items() if p]
            sw = sum(scores) / len(scores)
        return sum(lp) / len(lp), sum(ss_) / len(ss_), sw

    log, best, best_ok, t0 = [], float("inf"), float("inf"), time.time()
    out = ROOT / "checkpoints/films"; out.mkdir(parents=True, exist_ok=True)
    for stale in (out / f"{SLUG[film]}.pt", out / f"{SLUG[film]}_last.pt"):
        stale.unlink(missing_ok=True)          # 本轮没存 checkpoint 时不能悄悄用上一轮的
    for step in range(1, a.steps + 1):
        x, groups = batch()
        A = model.lut(); y = apply_lut(A, x)
        ls, info = L.style(y, groups); ld = L.dist(y, groups); lc = L.struct(x, y); lcen = L.center(y, groups)
        lanc = L.anchor(x, y, groups)
        sm, mono, idn, rng, hue = L.reg(A)
        loss = (lam["s"] * ls + lam["d"] * ld + lam["c"] * lc + lam["sm"] * sm + lam["mono"] * mono
                + lam["id"] * idn + lam["rng"] * rng + lam["hue"] * hue + lam["cen"] * lcen
                + lam["anc"] * lanc)
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        if step % 100 == 0 or step == a.steps:
            jlp, ssim, sw = validate()
            rec = dict(step=step, loss=loss.item(), style=ls.item(), dist=(lam["d"] * ld).item(), struct=lc.item(),
                       smooth=sm.item(), mono=mono.item(), ident=idn.item(), range=rng.item(), hue=hue.item(),
                       center=(lam["cen"] * lcen).item(), anchor=(lam["anc"] * lanc).item(),
                       val_judge_logp=jlp, val_ssim=ssim, val_swd=sw, **info)
            log.append(rec)
            print(f"[{film}] {step} style {ls.item():.3f} dist {rec['dist']:.3f} struct {lc.item():.3f} "
                  f"center {rec['center']:.2f} anch {rec['anchor']:.2f} smooth {sm.item():.4f} mono {mono.item():.4f} "
                  f"id {idn.item():.4f} hue {hue.item():.4f} | val swd {sw:.5f} ssim {ssim:.3f} judge {jlp:.3f} ({time.time()-t0:.0f}s)", flush=True)
            ckpt = {"state": model.state_dict(), "step": step, "film": film, "lam": lam,
                    "val_judge_logp": jlp, "val_ssim": ssim, "val_swd": sw,
                    "scene_matching": "category+setting" if matched else "category"}
            if sw < best:                                       # 兜底候选：颜色分布最接近真实胶片的一步
                best = sw
                torch.save(ckpt, out / f"{SLUG[film]}_last.pt")
            if ssim >= a.min_ssim and sw < best_ok:              # 达标候选：结构保持前提下的分布最优
                best_ok = sw
                torch.save(ckpt, out / f"{SLUG[film]}.pt")
    json.dump(log, open(out / f"{SLUG[film]}_log.json", "w"), indent=1)
    if best_ok == float("inf") and best == float("inf"):
        raise RuntimeError(f"[{film}] 全程没有有限损失，未保存任何 checkpoint，不导出 LUT")
    path = out / f"{SLUG[film]}.pt"
    if best_ok == float("inf"):
        path = out / f"{SLUG[film]}_last.pt"
        print(f"[{film}] 没有 val_ssim ≥ {a.min_ssim} 的候选，使用本次验证 SWD 最低的 step", flush=True)
    ck = torch.load(path, map_location=DEV); model.load_state_dict(ck["state"])
    if best_ok == float("inf"):
        torch.save(ck, out / f"{SLUG[film]}.pt")
    print(f"[{film}] 用时 {time.time()-t0:.0f}s（含验证），选中 step {ck['step']} ssim {ck['val_ssim']:.3f}", flush=True)
    (ROOT / "luts").mkdir(exist_ok=True)
    export_cube(model.lut(), ROOT / f"luts/{SLUG[film]}.cube", film)
    print(f"[{film}] 选中 step {ck['step']}，已导出 luts/{SLUG[film]}.cube", flush=True)

@torch.no_grad()
def class_centers(model, lib):
    """只对有训练样本的胶卷/数码类求中心。缺席的类（如整组被剔除）不能参与，
    否则 mean(空) 会得到 NaN，把整条损失链污染。"""
    tr = lib.idx("train"); e = embed_images(model, lib, tr)
    y = torch.tensor([lib.meta[i]["y"] for i in tr], device=DEV)
    centers, kept = [], []
    for k in range(len(CLASSES)):
        m = y == k
        if int(m.sum()) == 0:
            continue
        centers.append(e[m].mean(0)); kept.append(k)
    return F.normalize(torch.stack(centers), dim=-1), kept

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--film", default="all"); ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--lr", type=float, default=1e-3); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--size", type=int, default=192); ap.add_argument("--per-cat", type=int, default=4)
    ap.add_argument("--dist-ratio", type=float, default=1.0); ap.add_argument("--lam-struct", type=float, default=0.2)
    ap.add_argument("--lam-smooth", type=float, default=1e-3); ap.add_argument("--lam-id", type=float, default=1.0)
    ap.add_argument("--min-ssim", type=float, default=0.9)
    ap.add_argument("--lam-hue", type=float, default=0.0)   # 0 = 旧行为；本次两种胶片用 100
    ap.add_argument("--lam-center", type=float, default=0.3)  # 输出 Lab 均值对齐真实胶片的权重
    ap.add_argument("--lam-anchor", type=float, default=30.0)  # 近蓝、近灰、黄绿、肤色范围内的颜色矩
    ap.add_argument("--embed", default="embed_main"); ap.add_argument("--judge", default="embed_judge")
    ap.add_argument("--manifest", default=""); ap.add_argument("--cache", default="")
    ap.add_argument("--scene6", action="store_true", help="按 manifest 的 scene6 六分类训练")
    ap.add_argument("--hue-filter", action="store_true", help="剔除一侧缺失的色相方向")
    ap.add_argument("--cats", default="", help="只用这些场景训练，逗号分隔，如 人物,天空,海洋,土山")
    a = ap.parse_args()
    global CATS
    if a.scene6:
        CATS = ["人物", "天空", "海洋", "绿树", "绿山", "土山"]
        if a.cats:
            want = [c.strip() for c in a.cats.split(",") if c.strip()]
            CATS = [c for c in CATS if c in want]
            print("限定场景:", "、".join(CATS), flush=True)
        import common as _c
        _c.CATS = CATS          # Library 在 common 里取的是那一份全局，必须同步改
    films = resolve_films(a.film)
    lib = Library(manifest=a.manifest or None, cache=a.cache or None, scene6=a.scene6)
    E, _ = load_embed(a.embed); J, _ = load_embed(a.judge)
    rows = manifest_rows(lib, a.manifest or None)
    if a.scene6:
        rows = [{k: v for k, v in r.items() if k != "setting"} for r in rows]
    if "setting" in rows[0]:
        seed_all(a.seed)
        scene_centers = scene_embedding_centers(E, lib, rows, a.size)
        centers, kept = None, None
    else:
        scene_centers = None
        centers, kept = class_centers(E, lib)
    jcenters, _ = class_centers(J, lib)
    for f in films:
        train_one(f, a, lib, E, J, centers, jcenters, rows, scene_centers, kept)

if __name__ == "__main__":
    main()
