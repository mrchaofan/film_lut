"""把已有 .cube 的强度按倍数放大/缩小，看效果量级。

偏移 = LUT - 恒等网格；强度 λ 的输出 = 恒等 + λ·偏移。
λ=1 是原样，>1 加强，<1 减弱。导出 luts/<name>_s<λ>.cube，
并出一张同一批样本在不同 λ 下的对照表/对照图。

用法:
  python src/strength_sweep.py --lut luts/portra400.cube --film "Portra 400" \
      --levels 1.0 1.5 2.0 2.5
"""
import argparse
from pathlib import Path
import torch
import torch.nn.functional as F
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
import common
from common import Library, rgb_to_lab, apply_lut, export_cube, resolve_films
from eval_cubes import read_cube
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
SIX = ["人物", "天空", "海洋", "绿树", "绿山", "土山"]
FONT = "/System/Library/Fonts/Hiragino Sans GB.ttc"


def ident_grid(n, dev):
    lin = torch.linspace(0, 1, n, device=dev)
    b, g, r = torch.meshgrid(lin, lin, lin, indexing="ij")
    return torch.stack([r, g, b])


def scale_lut(A, lam):
    I = ident_grid(A.shape[1], A.device)
    return (I + lam * (A - I)).clamp(0, 1)


def mean_lab(lib, ids, A=None):
    acc = torch.zeros(3, device=common.DEV)
    for i in ids:
        x = lib.full(i).unsqueeze(0)
        if A is not None:
            x = apply_lut(A, x)
        acc += rgb_to_lab(x)[0].permute(1, 2, 0).reshape(-1, 3).mean(0)
    return acc / max(len(ids), 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lut", required=True)
    ap.add_argument("--film", required=True)
    ap.add_argument("--levels", nargs="+", type=float, default=[1.0, 1.5, 2.0, 2.5])
    ap.add_argument("--cell", type=int, default=300)
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    film = resolve_films(a.film)[0]
    common.CATS = SIX
    lib = Library(manifest="data/film_pilot/manifest_v8.csv",
                  cache="cache/images_v8.pt", scene6=True)
    A = read_cube(Path(a.lut))
    I = ident_grid(A.shape[1], A.device)
    d = (A - I).abs()
    print(f"LUT 偏离恒等: 均值 {d.mean():.4f}  最大 {d.max():.4f}  "
          f"(通道区间 {d.mean(0).amin():.4f}~{d.mean(0).amax():.4f})")

    # 数值：各类数码加不同强度后，离胶片均值的距离
    print(f"\n{'类':4s} {'数码n':>5s} {'胶片n':>5s} " +
          " ".join(f"{'λ='+str(l):>7s}" for l in a.levels))
    rows = []
    for c in SIX:
        dd = lib.idx("train", "digital", c)
        ff = lib.idx("train", film, c)
        if not dd:
            continue
        base = mean_lab(lib, dd)
        ref = mean_lab(lib, ff) if ff else None
        vals = []
        for l in a.levels:
            m = mean_lab(lib, dd, scale_lut(A, l))
            vals.append((m - ref).norm().item() if ref is not None else float("nan"))
        base_d = (base - ref).norm().item() if ref is not None else float("nan")
        print(f"{c:4s} {len(dd):5d} {len(ff):5d} 原图{base_d:4.1f} " +
              " ".join(f"{v:6.1f}" for v in vals))
        rows.append((c, dd, ff))

    # 画面：每类一张数码样本，按 λ 排开
    C, pad, lab = a.cell, 6, 26
    W = (len(a.levels) + 1) * (C + pad) + pad
    H = lab + len(rows) * (C + pad) + pad
    sheet = Image.new("RGB", (W, H), (18, 18, 18))
    dr = ImageDraw.Draw(sheet)
    try:
        font = ImageFont.truetype(FONT, 18)
    except OSError:
        font = ImageFont.load_default()
    titles = ["原图"] + [f"λ={l:g}" for l in a.levels]
    for c, t in enumerate(titles):
        dr.text((pad + c * (C + pad) + 3, 4), t, fill=(235, 235, 235), font=font)
    for r, (cls, dd, ff) in enumerate(rows):
        i = dd[0]
        x = lib.full(i).unsqueeze(0)
        imgs = [x[0]] + [apply_lut(scale_lut(A, l), x)[0] for l in a.levels]
        for c, im in enumerate(imgs):
            h, w = im.shape[1:]
            s = min(h, w)
            im = im[:, (h - s) // 2:(h + s) // 2, (w - s) // 2:(w + s) // 2]
            im = F.interpolate(im.unsqueeze(0), size=(C, C), mode="bilinear",
                                           antialias=True)[0]
            arr = (im.clamp(0, 1).permute(1, 2, 0).cpu().numpy() * 255).astype("uint8")
            sheet.paste(Image.fromarray(arr), (pad + c * (C + pad), lab + r * (C + pad)))
        dr.text((pad + 3, lab + r * (C + pad) + 3), cls, fill=(255, 255, 255), font=font)

    out = Path(a.out) if a.out else ROOT / f"reports/film/cmp6/{common.SLUG[film]}_strength.jpg"
    out.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out, quality=90)
    print("\n已生成", out.relative_to(ROOT), sheet.size)

    for l in a.levels:
        p = ROOT / "luts" / f"{common.SLUG[film]}_s{l:g}.cube"
        export_cube(scale_lut(A, l), p, f"{film} strength {l:g}")
        print("已导出", p.relative_to(ROOT))


if __name__ == "__main__":
    main()
