"""九部胶卷 × 六类场景的总览图：每行一类，每列一部胶卷的 LUT。

用法: python src/film_matrix.py [--cell 260] [--out reports/film/cmp6/all_films.jpg]
"""
import argparse
from pathlib import Path
import torch, torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFont
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
import common
from common import Library, apply_lut, SLUG, FILMS, rgb_to_lab
from eval_cubes import read_cube

ROOT = Path(__file__).resolve().parents[1]
SIX = ["人物", "天空", "海洋", "绿树", "绿山", "土山"]
FONT = "/System/Library/Fonts/Hiragino Sans GB.ttc"


def thumb(x, size):
    h, w = x.shape[1:]
    s = min(h, w)
    x = x[:, (h - s) // 2:(h + s) // 2, (w - s) // 2:(w + s) // 2]
    return F.interpolate(x.unsqueeze(0), size=(size, size), mode="bilinear", antialias=True)[0]


def fuji_ok(lib, i):
    """数码样片是否适合拿来对比富士：不能大面积暖红，天空要是偏冷的蓝。"""
    lab = rgb_to_lab(lib.full(i).unsqueeze(0))[0].permute(1, 2, 0).reshape(-1, 3)
    L, aa, bb = lab[:, 0], lab[:, 1], lab[:, 2]
    sky = (bb < -8) & (L > 25) & (L < 92)
    red = ((aa > 15) & (bb > 8)) | ((aa > 12) & (bb < -2))
    if red.float().mean().item() > 0.15:
        return False
    if int(sky.sum()) >= 200 and aa[sky].mean().item() > -1.0:
        return False
    return True


def blue_sky_area(lib, i):
    """只数真蓝天（色相 200–305°、彩度足够），傍晚红霞不算。"""
    lab = rgb_to_lab(lib.full(i).unsqueeze(0))[0].permute(1, 2, 0).reshape(-1, 3)
    L, aa, bb = lab[:, 0], lab[:, 1], lab[:, 2]
    h = (torch.atan2(bb, aa) * 180 / 3.14159265) % 360
    C = torch.hypot(aa, bb)
    return int(((bb < -8) & (L > 28) & (L < 92) & (C > 8) & (h > 200) & (h < 305)).sum())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cell", type=int, default=260)
    ap.add_argument("--out", default="reports/film/cmp6/all_films.jpg")
    a = ap.parse_args()
    common.CATS = SIX
    lib = Library(manifest="data/film_pilot/manifest_v8.csv",
                  cache="cache/images_v8.pt", scene6=True)
    films = [f for f in FILMS if (ROOT / "luts" / f"{SLUG[f]}.cube").exists()]
    As = {f: read_cube(ROOT / "luts" / f"{SLUG[f]}.cube") for f in films}
    C, pad, lab = a.cell, 6, 26
    ncol = 1 + len(films)
    rows = []
    for cls in SIX:
        d = lib.idx("train", "digital", cls)
        if cls == "天空":
            d = [i for i in lib.idx("train", "digital") if blue_sky_area(lib, i) > 4000]
        if not d:
            continue
        ok = [i for i in d if fuji_ok(lib, i)]
        if cls == "天空":
            rows.append((cls, max(ok or d, key=lambda i: blue_sky_area(lib, i))))
            continue
        sup = [i for i in (ok or d) if "sup_" in lib.meta[i]["path"]]
        rows.append((cls, (sup or ok or d)[0]))
    W = ncol * (C + pad) + pad
    H = lab + len(rows) * (C + pad) + pad
    sheet = Image.new("RGB", (W, H), (18, 18, 18))
    dr = ImageDraw.Draw(sheet)
    try:
        font = ImageFont.truetype(FONT, 17)
    except OSError:
        font = ImageFont.load_default()
    heads = ["原图"] + [f.replace("Fujicolor ", "Fj ").replace("Fujifilm ", "Fj ")
                        for f in films]
    for c, t in enumerate(heads):
        dr.text((pad + c * (C + pad) + 3, 4), t, fill=(235, 235, 235), font=font)
    for r, (cls, i) in enumerate(rows):
        x = lib.full(i).unsqueeze(0)
        imgs = [thumb(x[0], C)] + [thumb(apply_lut(As[f], x)[0], C) for f in films]
        for c, im in enumerate(imgs):
            arr = (im.clamp(0, 1).permute(1, 2, 0).cpu().numpy() * 255).astype("uint8")
            sheet.paste(Image.fromarray(arr), (pad + c * (C + pad), lab + r * (C + pad)))
        dr.text((pad + 3, lab + r * (C + pad) + 3), cls, fill=(255, 255, 255), font=font)
    out = ROOT / a.out
    out.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out, quality=88)
    print("已生成", out.relative_to(ROOT), sheet.size, f"{len(films)} 部")


if __name__ == "__main__":
    main()
