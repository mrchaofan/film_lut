"""对任意 LUT 目录跑同一套指标：judge 命中、sim 分位、SWD、SSIM。

和 eval_film.py 的区别：这里评的是**导出的 .cube 文件**，不是模型内嵌的 LUT。
用法: python src/eval_cubes.py --dirs luts luts_stat
"""
import argparse, json
import numpy as np, torch, torch.nn.functional as F
from common import *
from train_film import class_centers, lab01, sample_rows


def read_cube(path):
    rows = [l.split() for l in open(path) if l[:1].isdigit() or l[:1] == "-"]
    a = torch.tensor([[float(v) for v in r] for r in rows])
    n = round(len(a) ** (1 / 3))
    return a.view(n, n, n, 3).permute(3, 0, 1, 2).to(DEV)


@torch.no_grad()
def jembed(J, x):
    return F.normalize(J(F.interpolate(x, size=(192, 192), mode="bilinear", antialias=True)).mean(0), dim=0)


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dirs", nargs="+", default=["luts", "luts_stat"])
    ap.add_argument("--out", default="reports/film/metrics_cube_ab.json")
    ap.add_argument("--films", nargs="*", default=["all"])
    a = ap.parse_args()
    lib = Library(); J, _ = load_embed("embed_judge"); jc = class_centers(J, lib)
    vt = lib.idx(["val", "test"], "digital")
    films = []
    for f in a.films:
        films += resolve_films(f)
    res = {}
    for film in films:
        Fi = CLASSES.index(film)
        real = lib.idx(["val", "test"], film)
        real_sims = np.array([(jembed(J, lib.full(i).unsqueeze(0)) @ jc[Fi]).item() for i in real])
        real_px = torch.cat([sample_rows(lab01(lib.full(i).unsqueeze(0)), 20000) for i in real])
        r = {}
        for d in ["--"] + a.dirs:
            A = None if d == "--" else read_cube(ROOT / d / f"{SLUG[film]}.cube")
            hit, hf, sims, ss, px = [], [], [], [], []
            for i in vt:
                x = lib.full(i).unsqueeze(0)
                y = x if A is None else apply_lut(A, x)
                s = jembed(J, y) @ jc.T
                hit.append(int(s.argmax().item() == Fi))
                hf.append(int(s[:DIGITAL_INDEX].argmax().item() == Fi))
                sims.append(s[Fi].item()); ss.append(ssim_struct(x, y).item())
                px.append(sample_rows(lab01(y), 20000))
            px = torch.cat(px)
            sw = float(np.mean([swd(sample_rows(px, 20000), sample_rows(real_px, 20000), 256).item() for _ in range(2)]))
            r["original" if A is None else d] = dict(
                hit=float(np.mean(hit)), hit9=float(np.mean(hf)),
                sim_pct=float(np.mean([(real_sims <= s).mean() for s in sims])),
                swd=sw, ssim=float(np.mean(ss)))
        res[film] = r
        print(film, json.dumps(r, ensure_ascii=False), flush=True)
    json.dump(res, open(ROOT / a.out, "w"), indent=1, ensure_ascii=False)
    print("写入", a.out)


if __name__ == "__main__":
    main()
