"""用多张数码照片验证一部胶卷的 LUT，每张放大显示（原图 / LUT 上下排）。

优先取 val/test 划分（没参与训练）的数码照片，不够才回落到 train。

用法:
  python src/val_sheet.py --film "Portra 400" --per 4 --cell 500
输出: reports/film/val/<slug>/<类>.jpg
"""
import argparse
from pathlib import Path
import torch, torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFont
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
import common
from common import Library, apply_lut, resolve_films, SLUG, rgb_to_lab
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
    """数码样片是否符合作富士对比的条件：不能是大面积暖红，天空得是偏冷的蓝。"""
    lab = rgb_to_lab(lib.full(i).unsqueeze(0))[0].permute(1, 2, 0).reshape(-1, 3)
    L, aa, bb = lab[:, 0], lab[:, 1], lab[:, 2]
    sky = (bb < -8) & (L > 25) & (L < 92)
    red = ((aa > 15) & (bb > 8)) | ((aa > 12) & (bb < -2))
    if red.float().mean().item() > 0.15:
        return False
    if int(sky.sum()) >= 200 and aa[sky].mean().item() > -1.0:
        return False
    return True


def picks(lib, cls, n, only_ok=False):
    """优先 val/test，样本均摊，尽量不重复同一来源目录。"""
    held = [i for sp in ("test", "val") for i in lib.idx(sp, "digital", cls)]
    rest = list(lib.idx("train", "digital", cls))
    sup = [i for i in held + rest if "sup_" in lib.meta[i]["path"]]
    pool = sup + [i for i in held + rest if i not in set(sup)]
    if only_ok:
        ok = [i for i in pool if fuji_ok(lib, i)]
        print(f"  {cls}: 符合富士特征的数码样片 {len(ok)}/{len(pool)} 张")
        if not ok:
            print(f"  {cls}: 没有合适的数码样片，跳过")
            return []
        pool = ok
    out = []
    for i in pool:
        if len(out) >= n:
            break
        if any(Path(lib.meta[j]["path"]).name == Path(lib.meta[i]["path"]).name for j in out):
            continue
        out.append(i)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--film", required=True)
    ap.add_argument("--lut", default="")
    ap.add_argument("--per", type=int, default=4)
    ap.add_argument("--cell", type=int, default=500)
    ap.add_argument("--only", default="")
    a = ap.parse_args()
    film = resolve_films(a.film)[0]
    common.CATS = SIX
    lib = Library(manifest="data/film_pilot/manifest_v8.csv",
                  cache="cache/images_v8.pt", scene6=True)
    A = read_cube(Path(a.lut) if a.lut else ROOT / "luts" / f"{SLUG[film]}.cube")
    C, pad, head = a.cell, 8, 34
    try:
        font = ImageFont.truetype(FONT, 21)
    except OSError:
        font = ImageFont.load_default()
    outdir = ROOT / "reports/film/val" / SLUG[film]
    outdir.mkdir(parents=True, exist_ok=True)
    classes = [a.only] if a.only else SIX
    fuji = "fuji" in film.casefold() or "superia" in film.casefold()
    for cls in classes:
        ids = picks(lib, cls, a.per, only_ok=fuji)
        if not ids:
            print(f"{cls}: 没有数码样本，跳过")
            continue
        W = len(ids) * (C + pad) + pad
        H = head + 2 * (C + 24) + pad
        sheet = Image.new("RGB", (W, H), (16, 16, 16))
        dr = ImageDraw.Draw(sheet)
        dr.text((pad + 2, 6), f"{film} · {cls}   (上：原图，下：{film} LUT)", fill=(240, 240, 240), font=font)
        for k, i in enumerate(ids):
            x = lib.full(i).unsqueeze(0)
            y = apply_lut(A, x)
            for row, im in enumerate((thumb(x[0], C), thumb(y[0], C))):
                arr = (im.clamp(0, 1).permute(1, 2, 0).cpu().numpy() * 255).astype("uint8")
                sheet.paste(Image.fromarray(arr), (pad + k * (C + pad), head + row * (C + 24)))
        p = outdir / f"{cls}.jpg"
        sheet.save(p, quality=90)
        print("已生成", p.relative_to(ROOT), sheet.size)


if __name__ == "__main__":
    main()
