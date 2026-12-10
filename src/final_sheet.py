"""最终大图：按各厂代表题材拼一张超大的对比图。

  柯达 · 晴天土黄  → 土山（Portra 400 / Portra 160 / Gold 200）
  富士 · 人像      → 人物（C200 / Superia X-TRA 400 / Superia 200）
  富士 · 绿植      → 绿树（同上三部）
  富士 · 反转片海边 → 海洋（Velvia 50）

每段一行原图 + 若干行 LUT 结果。富士段只用符合富士特征的数码照片。

用法: python src/final_sheet.py [--cell 480] [--n 6]
输出: reports/film/final/final_sheet.jpg
"""
import argparse
from pathlib import Path
import torch, torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFont
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
import common
from common import Library, apply_lut, rgb_to_lab, SLUG
from eval_cubes import read_cube

ROOT = Path(__file__).resolve().parents[1]
SIX = ["人物", "天空", "海洋", "绿树", "绿山", "土山"]
FONT = "/System/Library/Fonts/Hiragino Sans GB.ttc"

SECTIONS = [
    ("柯达 · 晴天土黄", "土山", ["Portra 400", "Portra 160", "Gold 200"], False),
    ("富士 · 人像", "人物", ["Fujicolor C200", "Superia X-TRA 400", "Fujicolor Superia 200"], True),
    ("富士 · 绿植", "绿树", ["Fujicolor C200", "Superia X-TRA 400", "Fujicolor Superia 200"], True),
    ("富士 · 反转片海边", "海洋", ["Velvia 50"], False),
]


def thumb(x, size):
    h, w = x.shape[1:]
    s = min(h, w)
    x = x[:, (h - s) // 2:(h + s) // 2, (w - s) // 2:(w + s) // 2]
    return F.interpolate(x.unsqueeze(0), size=(size, size), mode="bilinear", antialias=True)[0]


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


def picks(lib, cls, n, only_ok):
    held = [i for sp in ("test", "val") for i in lib.idx(sp, "digital", cls)]
    rest = list(lib.idx("train", "digital", cls))
    pool = held + rest
    if only_ok:
        ok = [i for i in pool if fuji_ok(lib, i)]
        if ok:
            pool = ok
    # 晴天优先，再求来源分散
    pool.sort(key=lambda i: 0 if lib.meta[i].get("setting") == "outdoor_day" else 1)
    out, srcs = [], set()
    for i in pool:
        if len(out) >= n:
            break
        s = lib.meta[i]["path"].split("/")[0] + Path(lib.meta[i]["path"]).name.split("_")[0]
        if s in srcs and len(pool) > n * 2:
            continue
        srcs.add(s)
        out.append(i)
    for i in pool:
        if len(out) >= n:
            break
        if i not in out:
            out.append(i)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cell", type=int, default=480)
    ap.add_argument("--n", type=int, default=6)
    ap.add_argument("--out", default="reports/film/final/final_sheet.jpg")
    a = ap.parse_args()
    common.CATS = SIX
    lib = Library(manifest="data/film_pilot/manifest_v8.csv",
                  cache="cache/images_v8.pt", scene6=True)
    C, pad, lab = a.cell, 8, 200
    head, gap = 44, 26
    try:
        font = ImageFont.truetype(FONT, 26)
        small = ImageFont.truetype(FONT, 20)
    except OSError:
        font = small = ImageFont.load_default()

    # 先把每段的照片和成品算好，量尺寸
    blocks = []
    for title, cls, films, strict in SECTIONS:
        ids = picks(lib, cls, a.n, strict)
        As = [(f, read_cube(ROOT / "luts" / f"{SLUG[f]}.cube")) for f in films]
        rows = [("原图", [thumb(lib.full(i).unsqueeze(0)[0], C) for i in ids])]
        for f, A in As:
            rows.append((f.replace("Fujicolor ", "Fj "), [thumb(apply_lut(A, lib.full(i).unsqueeze(0))[0], C)
                                                         for i in ids]))
        blocks.append((title, rows, len(ids)))

    W = lab + max(b[2] for b in blocks) * (C + pad) + pad
    H = sum(head + len(b[1]) * (C + pad) + gap for b in blocks) + pad
    sheet = Image.new("RGB", (W, H), (14, 14, 14))
    dr = ImageDraw.Draw(sheet)
    y = pad
    for title, rows, n in blocks:
        dr.text((pad + 4, y + 8), title, fill=(255, 226, 150), font=font)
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
