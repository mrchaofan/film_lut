"""Portra 专项对比图：原图 / Portra 160 / Portra 400，按训练用的四个场景各取若干张。

用法: python src/portra_sheet.py [--cell 420] [--n 4]
输出: reports/film/portra/portra_sheet.jpg
"""
import argparse
from pathlib import Path
import torch, torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFont
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
import common
from common import Library, apply_lut, SLUG
from eval_cubes import read_cube

ROOT = Path(__file__).resolve().parents[1]
CATS = ["人物", "天空", "海洋", "土山"]
FILMS = ["Portra 160", "Portra 400"]
FONT = "/System/Library/Fonts/Hiragino Sans GB.ttc"


def thumb(x, size):
    h, w = x.shape[1:]
    s = min(h, w)
    x = x[:, (h - s) // 2:(h + s) // 2, (w - s) // 2:(w + s) // 2]
    return F.interpolate(x.unsqueeze(0), size=(size, size), mode="bilinear", antialias=True)[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cell", type=int, default=420)
    ap.add_argument("--n", type=int, default=4)
    ap.add_argument("--out", default="reports/film/portra/portra_sheet.jpg")
    a = ap.parse_args()
    common.CATS = CATS
    lib = Library(manifest="data/film_pilot/manifest_v11.csv",
                  cache="cache/images_v11.pt", scene6=True)
    C, pad, lab, head, gap = a.cell, 8, 120, 40, 24
    try:
        font = ImageFont.truetype(FONT, 26)
        small = ImageFont.truetype(FONT, 20)
    except OSError:
        font = small = ImageFont.load_default()

    As = [(f, read_cube(ROOT / "luts" / f"{SLUG[f]}.cube")) for f in FILMS]
    blocks = []
    for cls in CATS:
        pool = [i for sp in ("test", "val", "train") for i in lib.idx(sp, "digital", cls)]
        ids = pool[:a.n]
        if not ids:
            continue
        rows = [("原图", [thumb(lib.full(i).unsqueeze(0)[0], C) for i in ids])]
        for f, A in As:
            rows.append((f, [thumb(apply_lut(A, lib.full(i).unsqueeze(0))[0], C) for i in ids]))
        blocks.append((f"{cls}（{len(ids)} 张数码）", rows, len(ids)))

    W = lab + max(b[2] for b in blocks) * (C + pad) + pad
    H = sum(head + len(b[1]) * (C + pad) + gap for b in blocks) + pad
    sheet = Image.new("RGB", (W, H), (14, 14, 14))
    dr = ImageDraw.Draw(sheet)
    y = pad
    for title, rows, n in blocks:
        dr.text((pad + 4, y + 6), title, fill=(255, 226, 150), font=font)
        y += head
        for name, imgs in rows:
            dr.text((pad + 4, y + C // 2 - 12), name, fill=(225, 225, 225), font=small)
            for k, im in enumerate(imgs):
                arr = (im.clamp(0, 1).permute(1, 2, 0).cpu().numpy() * 255).astype("uint8")
                sheet.paste(Image.fromarray(arr), (lab + k * (C + pad), y))
            y += C + pad
        y += gap
    out = ROOT / a.out
    out.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out, quality=90)
    print("已生成", out.relative_to(ROOT), sheet.size)


if __name__ == "__main__":
    main()
