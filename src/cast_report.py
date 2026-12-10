"""按场景比对 LUT 输出与胶片样本的平均 Lab，看各部的色偏落在哪。

只使用符合富士特征的数码样片（无大面积暖红、天空偏冷），
否则测出来的是场景本身的颜色，不是胶卷的偏移。

用法: python src/cast_report.py --films "Fujicolor C200" "Superia X-TRA 400" "Fujicolor Superia 200"
"""
import argparse
from pathlib import Path
import torch
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
import common
from common import Library, apply_lut, rgb_to_lab, SLUG
from eval_cubes import read_cube

ROOT = Path(__file__).resolve().parents[1]
SIX = ["人物", "天空", "海洋", "绿树", "绿山", "土山"]
MAXN = 10


def fuji_ok(lib, i):
    lab = rgb_to_lab(lib.full(i).unsqueeze(0))[0].permute(1, 2, 0).reshape(-1, 3)
    L, aa, bb = lab[:, 0], lab[:, 1], lab[:, 2]
    sky = (bb < -8) & (L > 25) & (L < 92)
    red = ((aa > 15) & (bb > 8)) | ((aa > 12) & (bb < -2))
    if red.float().mean().item() > 0.15:
        return False
    if int(sky.sum()) >= 200 and aa[sky].mean().item() > -1.0:
        return False
    return True


def mean_lab(x):
    lab = rgb_to_lab(x.unsqueeze(0))[0].permute(1, 2, 0).reshape(-1, 3)
    return lab.mean(0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--films", nargs="+", required=True)
    a = ap.parse_args()
    common.CATS = SIX
    lib = Library(manifest="data/film_pilot/manifest_v8.csv",
                  cache="cache/images_v8.pt", scene6=True)
    for film in a.films:
        A = read_cube(ROOT / "luts" / f"{SLUG[film]}.cube")
        print(f"\n=== {film} ===")
        print(f"{'场景':4s} {'数码':>3s} {'胶片':>3s} | {'输出 L':>6s} {'输出 a':>6s} {'输出 b':>6s} | "
              f"{'胶片 L':>6s} {'胶片 a':>6s} {'胶片 b':>6s} | {'Δa':>6s} {'Δb':>6s}")
        for cls in SIX:
            d = [i for sp in ("train", "val", "test") for i in lib.idx(sp, "digital", cls)]
            d = [i for i in d if fuji_ok(lib, i)]
            f = [i for sp in ("train", "val", "test") for i in lib.idx(sp, film, cls)]
            if not d or not f:
                continue
            d, f = d[:MAXN], f[:MAXN]
            out = torch.stack([mean_lab(apply_lut(A, lib.full(i).unsqueeze(0))[0]) for i in d]).mean(0)
            ref = torch.stack([mean_lab(lib.full(i)) for i in f]).mean(0)
            print(f"{cls:4s} {len(d):3d} {len(f):3d} | {out[0]:6.1f} {out[1]:+6.1f} {out[2]:+6.1f} | "
                  f"{ref[0]:6.1f} {ref[1]:+6.1f} {ref[2]:+6.1f} | {out[1]-ref[1]:+6.2f} {out[2]-ref[2]:+6.2f}")


if __name__ == "__main__":
    main()
