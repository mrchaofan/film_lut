"""把一张图分到六类之一：人物 / 天空 / 海洋 / 绿树 / 绿山 / 土山。

判据全部基于 Lab 区域占比，阈值对所有来源一致（不按胶片区分），
所以它对差异是"压缩"而不是"制造"。

用法:
  python src/classify6.py --dir data/photo_supplement_198 --out reports/film/supp_class.csv
  python src/classify6.py --lib --out reports/film/lib_class.csv
"""
import argparse, csv
from pathlib import Path
import numpy as np, torch
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import *

ROOT = Path(__file__).resolve().parents[1]
SIZE = 384
CLASSES6 = ["人物", "天空", "海洋", "绿树", "绿山", "土山"]


def fracs(x):
    """x: [1,3,H,W] in 0..1 -> 各区域像素占比与 Lab 均值。"""
    x = torch.nn.functional.interpolate(x, size=(SIZE, SIZE), mode="bilinear", antialias=True)
    lab = rgb_to_lab(x)[0]
    L, a, b = lab[0], lab[1], lab[2]
    C = torch.hypot(a, b)
    yy = torch.arange(SIZE, device=L.device).float().view(SIZE, 1).expand(SIZE, SIZE) / SIZE
    m = {
        "sky":   (L > 30) & (L < 95) & (b < -6) & (a.abs() < 20) & (yy < 0.6),
        "water": (L > 12) & (L < 92) & (b < -4) & (a < 12) & (yy > 0.4),
        "skin":  (L > 25) & (L < 88) & (a > 6) & (a < 26) & (b > 4) & (b < 30) & (C > 6) & (C < 36),
        "green": (L > 8) & (L < 80) & (a < -4) & (b > 8) & (b < 45),
        "earth": (L > 10) & (L < 85) & (a > -6) & (a < 22) & (b > 8) & (b < 42) & (C > 6),
    }
    out = {k: float(v.float().mean()) for k, v in m.items()}
    out["L"] = float(L.mean()); out["C"] = float(C.mean())
    return out


def classify(f, declared="landscape"):
    """六类判定，顺序即优先级。

    declared: 清单里的人工标注（people/landscape）。皮肤像素在树干、土墙、
    棕发上都会误命中，所以"人物"必须由标注触发，不能只靠肤色阈值。
    """
    if declared == "people" and f["skin"] > 0.02:
        return "人物"
    if f["water"] > 0.15:
        return "海洋"
    if f["sky"] > 0.35 and f["green"] < 0.15 and f["earth"] < 0.15:
        return "天空"
    if f["green"] > 0.18 and f["earth"] > 0.18:
        # 两者都大片：谁的饱和度更高算谁（绿山 vs 土山）
        return "绿山" if f["green"] >= f["earth"] else "土山"
    if f["green"] > 0.22:
        return "绿树" if f["sky"] < 0.06 else "绿山"
    if f["earth"] > 0.22:
        return "土山"
    if f["sky"] > 0.20:
        return "天空"
    return "其它"


def load(p):
    from PIL import Image
    im = Image.open(p).convert("RGB")
    x = torch.from_numpy(np.array(im)).float().permute(2, 0, 1).unsqueeze(0) / 255
    return x


def from_dir(d):
    rows = []
    for p in sorted(Path(d).rglob("*.jpg")):
        dec = "people" if p.name.startswith("portrait_") else "landscape"
        try:
            f = fracs(load(p))
        except Exception:
            rows.append(dict(path=str(p), cls="读取失败"))
            continue
        rows.append(dict(path=str(p.resolve().relative_to(ROOT)), cls=classify(f, dec),
                         **{k: round(v, 3) for k, v in f.items()}))
        print(f"{p.name:32s} {rows[-1]['cls']}  人{f['skin']:.2f} 天{f['sky']:.2f} "
              f"水{f['water']:.2f} 绿{f['green']:.2f} 土{f['earth']:.2f}", flush=True)
    return rows


def from_lib():
    lib = Library()
    rows = []
    for i, m in enumerate(lib.meta):
        x = lib.full(i).unsqueeze(0)
        f = fracs(x)
        rows.append(dict(path=m["path"], stock=m.get("label", ""), cls=classify(f, m.get("category", "landscape")),
                         **{k: round(v, 3) for k, v in f.items()}))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir"); ap.add_argument("--lib", action="store_true")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    rows = from_lib() if a.lib else from_dir(a.dir)
    out = ROOT / a.out
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)
    print(f"\n{len(rows)} 行 -> {out}")


if __name__ == "__main__":
    main()
