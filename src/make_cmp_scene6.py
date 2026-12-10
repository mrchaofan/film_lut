"""按六类生成单部胶卷的对比图：原图 / 新 LUT / 真实胶片同场景参考。

用法:
  python src/make_cmp_scene6.py --film "Portra 400" --lut luts/portra400.cube
输出: reports/film/cmp6/<slug>.jpg
"""
import argparse
from pathlib import Path
import torch, torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFont
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
import common
from common import Library, SLUG, resolve_films, apply_lut
from eval_cubes import read_cube

SIX = ["人物", "天空", "海洋", "绿树", "绿山", "土山"]
FONT = "/System/Library/Fonts/Hiragino Sans GB.ttc"


def thumb(x, size):
    h, w = x.shape[1:]
    s = min(h, w)
    x = x[:, (h - s) // 2:(h + s) // 2, (w - s) // 2:(w + s) // 2]
    return F.interpolate(x.unsqueeze(0), size=(size, size), mode="bilinear", antialias=True)[0]


def pick(lib, label, cls, n=1):
    """优先用新交付、有人工标注的样本（路径含 sup_），不足的用旧库补。"""
    ids = [i for sp in ("test", "val", "train") for i in lib.idx(sp, label, cls)]
    sup = [i for i in ids if "sup_" in lib.meta[i]["path"]]
    rest = [i for i in ids if "sup_" not in lib.meta[i]["path"]]
    return (sup + rest)[:n]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--film", required=True)
    ap.add_argument("--lut", required=True)
    ap.add_argument("--cell", type=int, default=420)
    a = ap.parse_args()
    film = resolve_films(a.film)[0]
    common.CATS = SIX
    lib = Library(manifest="data/film_pilot/manifest_v8.csv", cache="cache/images_v8.pt", scene6=True)
    A = read_cube(Path(a.lut))
    C, pad, lab = a.cell, 8, 28
    items = []
    for cls in SIX:
        d = pick(lib, "digital", cls, 1)
        if not d:
            continue
        items.append((cls, d[0], pick(lib, film, cls, 2)))
    W = 4 * (C + pad) + pad
    H = lab + len(items) * (C + pad) + pad
    sheet = Image.new("RGB", (W, H), (18, 18, 18))
    dr = ImageDraw.Draw(sheet)
    try:
        font = ImageFont.truetype(FONT, 20)
    except OSError:
        font = ImageFont.load_default()
    for c, name in enumerate(["原图", f"{film} 新 LUT", "胶片参考 A", "胶片参考 B"]):
        dr.text((pad + c * (C + pad) + 4, 5), name, fill=(235, 235, 235), font=font)
    for r, (cls, di, ris) in enumerate(items):
        x = lib.full(di).unsqueeze(0)
        y = apply_lut(A, x)
        imgs = [thumb(x[0], C), thumb(y[0], C)]
        for k in range(2):
            imgs.append(thumb(lib.full(ris[k]).unsqueeze(0)[0], C) if k < len(ris) else None)
        for c, im in enumerate(imgs):
            if im is None:
                continue
            arr = (im.clamp(0, 1).permute(1, 2, 0).cpu().numpy() * 255).astype("uint8")
            sheet.paste(Image.fromarray(arr), (pad + c * (C + pad), lab + r * (C + pad)))
        dr.text((pad + 4, lab + r * (C + pad) + 4), cls, fill=(255, 255, 255), font=font)
    out = Path("reports/film/cmp6"); out.mkdir(parents=True, exist_ok=True)
    p = out / f"{SLUG[film]}.jpg"
    sheet.save(p, quality=90)
    print("已生成", p, sheet.size)


if __name__ == "__main__":
    main()
