"""同一批样本，两个 LUT 并排比，附胶片参考。

用法: python src/compare_luts.py --film "Portra 400" \
        --luts luts/portra400.cube luts/portra400_strong.cube \
        --tags v4 strong --out reports/film/cmp6/portra400_ab.jpg
"""
import argparse
from pathlib import Path
import torch, torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFont
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
import common
from common import Library, apply_lut, resolve_films, SLUG
from eval_cubes import read_cube

ROOT = Path(__file__).resolve().parents[1]
SIX = ["人物", "天空", "海洋", "绿树", "绿山", "土山"]
FONT = "/System/Library/Fonts/Hiragino Sans GB.ttc"


def thumb(x, size):
    h, w = x.shape[1:]
    s = min(h, w)
    x = x[:, (h - s) // 2:(h + s) // 2, (w - s) // 2:(w + s) // 2]
    return F.interpolate(x.unsqueeze(0), size=(size, size), mode="bilinear", antialias=True)[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--film", required=True)
    ap.add_argument("--luts", nargs="+", required=True)
    ap.add_argument("--tags", nargs="+", required=True)
    ap.add_argument("--out", default="")
    ap.add_argument("--cell", type=int, default=340)
    a = ap.parse_args()
    film = resolve_films(a.film)[0]
    common.CATS = SIX
    lib = Library(manifest="data/film_pilot/manifest_v11.csv",
                  cache="cache/images_v11.pt", scene6=True)
    As = [read_cube(Path(p)) for p in a.luts]
    C, pad, lab = a.cell, 7, 27
    heads = ["原图"] + a.tags + ["胶片 A", "胶片 B"]
    ncol = len(heads)
    rows = []
    for cls in SIX:
        d = lib.idx("train", "digital", cls)
        f = lib.idx("train", film, cls)
        if not d:
            continue
        rows.append((cls, d[0], f[:2]))
    W = ncol * (C + pad) + pad
    H = lab + len(rows) * (C + pad) + pad
    sheet = Image.new("RGB", (W, H), (18, 18, 18))
    dr = ImageDraw.Draw(sheet)
    try:
        font = ImageFont.truetype(FONT, 19)
    except OSError:
        font = ImageFont.load_default()
    for c, t in enumerate(heads):
        dr.text((pad + c * (C + pad) + 3, 4), t, fill=(235, 235, 235), font=font)
    for r, (cls, di, fs) in enumerate(rows):
        x = lib.full(di).unsqueeze(0)
        imgs = [thumb(x[0], C)] + [thumb(apply_lut(A, x)[0], C) for A in As]
        imgs += [thumb(lib.full(i).unsqueeze(0)[0], C) if k < len(fs) else None
                 for k, i in enumerate(fs)]
        for c, im in enumerate(imgs):
            if im is None:
                continue
            arr = (im.clamp(0, 1).permute(1, 2, 0).cpu().numpy() * 255).astype("uint8")
            sheet.paste(Image.fromarray(arr), (pad + c * (C + pad), lab + r * (C + pad)))
        dr.text((pad + 3, lab + r * (C + pad) + 3), cls, fill=(255, 255, 255), font=font)
    out = Path(a.out).resolve() if a.out else ROOT / f"reports/film/cmp6/{SLUG[film]}_ab.jpg"
    out.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out, quality=90)
    print("已生成", out.relative_to(ROOT), sheet.size)


if __name__ == "__main__":
    main()
