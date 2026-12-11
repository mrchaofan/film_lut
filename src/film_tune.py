"""全部胶卷训练后微调：按各卷特性调饱和度与对比度，色相只对 Portra 微暖。

排序依据（常规冲洗扫描后的典型观感，不是 ISO 决定的；乳剂配方 + 显影 + 扫描决定）
  饱和度（低 → 高）：Portra 160 < Portra 400 < Gold 200 < C200 < Superia 200
                     < Superia X-TRA 400 < Velvia 50
  对比度：Velvia 最高；民用负片（Gold 200、C200、Superia 200、X-TRA 400）"圆润"，
          略低于数码硬对比；Portra 最柔和。

和数码的关系（数码基准 C≈12.5、对比度≈22.6）
  Portra 160 低于数码；Portra 400 接近数码；消费级负片高于数码；Velvia 远高于数码。

色相
  只有柯达 Portra 做"微微偏暖"（两卷同一目标），其余卷不动色相——
  彩度按原色相角等比缩放，只改饱和度不改色相。两卷的色相签名与暖调完全一致，
  只靠全局彩度增益区分：160 低于数码、400 略高于数码，逐像素都满足 160 < 400。

用法:
  python src/film_tune.py --dry-run
  python src/film_tune.py
"""
import argparse, math, shutil
from pathlib import Path
import torch
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
import common
from common import Library, apply_lut, rgb_to_lab, export_cube, SLUG
from eval_cubes import read_cube

ROOT = Path(__file__).resolve().parents[1]
CATS = ["人物", "天空", "海洋", "土山"]

# 相对数码原图的彩度目标（C 均值）与对比度目标（L 标准差）
C_OFF = {
    "Portra 160": -0.20,
    "Portra 400": +0.75,
    "Gold 200":   +1.05,
    "Fujicolor C200": +1.35,
    "Fujicolor Superia 200": +1.65,
    "Superia X-TRA 400": +2.35,
    "Velvia 50":  +4.60,
}
K_OFF = {
    "Portra 160": -2.60,
    "Portra 400": -2.00,
    "Gold 200":   -0.85,
    "Fujicolor C200": -0.70,
    "Fujicolor Superia 200": -0.50,
    "Superia X-TRA 400": -0.30,
    "Velvia 50":  +1.90,
}
# 高对比卷的暗部抬升（L 单位），避免阴影被压死
LIFT = {"Velvia 50": 2.0, "Superia X-TRA 400": 1.0, "Fujicolor Superia 200": 0.8}

# 只有 Portra 微暖：相对数码原图的绝对目标（Δa、Δb），不是叠加量。
# 两卷给同一个目标：暖调是在 Lab 里加常数，对低彩度冷色（雪、雾、天空）会直接
# 压掉彩度；400 原先的 Δb 更大（4.2 对 3.2），于是青绿/青蓝区反而比 160 淡，
# 在天空为主的画面上 400 的整体彩度低于 160。统一暖调后，两卷的差异只剩全局
# 彩度增益，160 < 400 对每个像素都成立（见 SIG_GAIN 说明）。
WARM = {"Portra 160": (0.45, 3.20), "Portra 400": (0.45, 3.20)}

# Portra 的色相分区彩度比（同色相区间里胶片/数码的实测比）：压蓝、青、黄绿，保留暖色与肤色。
# 只按色相角等比缩放彩度，不改色相角。两卷共用同一个签名与强度，只靠 g 区分饱和度，
# 否则强度不同会在某些色相区把排序翻过来。
HUE = [15, 50, 90, 135, 180, 225, 270, 310, 345]
PORTRA_SIG = [1.13, 0.98, 0.93, 0.88, 0.93, 0.97, 0.87, 0.88, 1.21]
SIG_GAIN = {"Portra 160": 1.8, "Portra 400": 1.8}


def interp_ratio(h_deg, table):
    import math
    n = len(HUE)
    h = h_deg % 360
    out = torch.zeros_like(h)
    for i in range(n):
        lo, hi = HUE[i], HUE[(i + 1) % n]
        rlo, rhi = table[i], table[(i + 1) % n]
        if i == n - 1:
            m = (h >= lo) | (h < HUE[0])
            t = torch.remainder(h - lo, 360) / ((360 - lo) + HUE[0])
        else:
            m = (h >= lo) & (h < hi)
            t = (h - lo) / (hi - lo)
        out = torch.where(m, rlo + t * (rhi - rlo), out)
    return out


# 肩部/趾部：物理模型，不按样本拟合。
# 这批样本是做过自动色阶的扫描件，曝光归一化后同一卷在不同场景的趾部/肩部估计相差
# ±20 L，远大于组内中位（−5…+5 L），学出来的是场景与扫描噪声，所以改用模型：
# 负片宽容度大，高光从 knee 起按二次曲线压缩，knee 处斜率连续、纯白落到 ~95（不截断）；
# 暗部轻微抬升模拟片基；反转片宽容度窄，肩部更轻、暗部不抬。
SHAPE = {"Velvia 50": (86.0, 0.06, 0.0)}          # film: (knee, 肩部强度 w, 趾部抬升)
SHAPE_DEFAULT = (78.0, 0.22, 1.0)


def tone(L, a, lift=0.0, shape=None):
    """端点固定的 S 曲线 + 肩部/趾部。
    S 曲线 x + a·x(1−x)(2x−1)，0 与 100 不动，只把中段拉开或压平；
    肩部在 knee 以上减去 w·(L−knee)²/(100−knee)，斜率 1−2w(L−knee)/(100−knee) 在
    w<0.5 时恒正，纯白压到 100−w(100−knee)，不会截断。"""
    x = (L / 100).clamp(0, 1)
    y = x + a * x * (1 - x) * (2 * x - 1)
    L2 = 100 * y
    knee, w, toe = shape or SHAPE_DEFAULT
    over = (L2 - knee).clamp_min(0)
    L2 = L2 - w * over ** 2 / (100 - knee)
    if toe:
        L2 = L2 + toe * (1 - (L2 / 25.0).clamp(0, 1)) ** 2
    if lift:
        L2 = L2 + lift * (1 - (L2 / 100).clamp(0, 1)) ** 2
    return L2


def transform(lab, g, s, da=0.0, db=0.0, sig=None, lift=0.0, sig_name=None):
    L, a, b = lab[..., 0], lab[..., 1], lab[..., 2]
    L2 = tone(L, s, lift, SHAPE.get(sig_name))
    fade = (L2 / 12.0).clamp(0, 1)          # 近黑处彩度收敛到 0，避免溢出到负 RGB
    if sig is None:
        return torch.stack([L2, a * g * fade + da, b * g * fade + db], -1)
    C = torch.hypot(a, b)
    h = torch.atan2(b, a) * 180 / math.pi
    r = interp_ratio(h, sig)
    w = (C / 4.0).clamp(0, 1)
    C2 = C * g * (1 + (r - 1) * w * SIG_GAIN.get(sig_name, 1.0))
    scale = torch.where(C > 1e-6, C2 / C.clamp_min(1e-6), torch.ones_like(C))
    return torch.stack([L2, a * scale * fade + da, b * scale * fade + db], -1)


def lab_to_rgb(lab):
    L, a, b = lab[..., 0], lab[..., 1], lab[..., 2]
    fy = (L + 16) / 116
    fx, fz = fy + a / 500, fy - b / 200
    d = 6 / 29

    def inv(t):
        return torch.where(t > d, t ** 3, 3 * d * d * (t - 4 / 29))

    xyz = torch.stack([common._WHITE[0] * inv(fx), common._WHITE[1] * inv(fy),
                       common._WHITE[2] * inv(fz)], -1)
    M = common._M.to(lab)
    lin = torch.linalg.solve(M, xyz.reshape(-1, 3).T).T.clamp(0, 1)
    srgb = torch.where(lin <= 0.0031308, lin * 12.92,
                       1.055 * lin.clamp_min(1e-8) ** (1 / 2.4) - 0.055)
    return srgb.clamp(0, 1)


def adjust_lut(A, g, s, da=0.0, db=0.0, sig=None, lift=0.0, sig_name=None):
    n = A.shape[1]
    I = A.reshape(3, -1)
    lab = rgb_to_lab(I.unsqueeze(0).reshape(1, 3, n, n * n))[0].reshape(3, -1).T
    return lab_to_rgb(transform(lab, g, s, da, db, sig, lift, sig_name)).T.reshape_as(A)


def metrics(lib, A, ids):
    rows = []
    for i in ids:
        x = lib.full(i).unsqueeze(0)
        y = apply_lut(A, x)
        lab = rgb_to_lab(y)[0].permute(1, 2, 0)
        rows.append(dict(a=lab[..., 1].mean().item(), b=lab[..., 2].mean().item(),
                         C=torch.hypot(lab[..., 1], lab[..., 2]).mean().item(),
                         contrast=lab[..., 0].std().item(),
                         delta=(y - x).abs().mean().item()))
    return {k: sum(r[k] for r in rows) / len(rows) for k in rows[0]}


def base_metrics(lib, ids):
    rows = []
    for i in ids:
        lab = rgb_to_lab(lib.full(i).unsqueeze(0))[0].permute(1, 2, 0)
        rows.append(dict(a=lab[..., 1].mean().item(), b=lab[..., 2].mean().item(),
                         C=torch.hypot(lab[..., 1], lab[..., 2]).mean().item(),
                         contrast=lab[..., 0].std().item()))
    return {k: sum(r[k] for r in rows) / len(rows) for k in rows[0]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default="data/film_pilot/manifest_v11.csv")
    ap.add_argument("--cache", default="cache/images_v11.pt")
    ap.add_argument("--base", default="luts", help="待微调的 LUT 目录；应为训练导出的原始版")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    common.CATS = CATS
    lib = Library(manifest=a.manifest, cache=a.cache, scene6=True)
    ids = [i for c in CATS for i in lib.idx("train", "digital", c)]
    print(f"数码样张 {len(ids)} 张（{'/'.join(CATS)}）")
    base = base_metrics(lib, ids)
    print(f"数码原图：C {base['C']:.2f}  对比度 {base['contrast']:.2f}\n")

    base_dir = ROOT / a.base
    films = [f for f in C_OFF if (base_dir / f"{SLUG[f]}.cube").exists()]
    if any("tune" in (base_dir / f"{SLUG[f]}.cube").read_text(errors="ignore")[:200] for f in films):
        print("注意：--base 里的 LUT 已带 tune 标记，重复微调会叠加。请指向训练刚导出的版本。")
    out = {}
    for f in films:
        A0 = read_cube(base_dir / f"{SLUG[f]}.cube")
        tC, tK = base["C"] + C_OFF[f], base["contrast"] + K_OFF[f]
        sig = PORTRA_SIG if f in WARM else None
        lift = LIFT.get(f, 0.0)
        lo, hi = -0.45, 0.95                      # 对比度由 S 曲线强度 a 决定；a≥1 时末端斜率反转
        for _ in range(14):
            s = (lo + hi) / 2
            if metrics(lib, adjust_lut(A0, 1.0, s, 0, 0, sig, lift, f), ids)["contrast"] < tK:
                lo = s
            else:
                hi = s
        s = round((lo + hi) / 2, 3)

        # 暖调：da/db 与饱和增益互相影响，迭代到稳定
        da, db = 0.0, 0.0
        for _ in range(3):
            lo, hi = 0.60, 1.60                   # 饱和度由 g 决定
            for _ in range(14):
                g = (lo + hi) / 2
                if metrics(lib, adjust_lut(A0, g, s, da, db, sig, lift, f), ids)["C"] < tC:
                    lo = g
                else:
                    hi = g
            g = round((lo + hi) / 2, 3)
            if f in WARM:
                m = metrics(lib, adjust_lut(A0, g, s, da, db, sig, lift, f), ids)
                da += base["a"] + WARM[f][0] - m["a"]
                db += base["b"] + WARM[f][1] - m["b"]
        da, db = round(da, 2), round(db, 2)

        B = adjust_lut(A0, g, s, da, db, sig, lift, f)
        out[f] = (g, s, B)
        m = metrics(lib, B, ids)
        yy = tone(torch.linspace(0, 100, 501), s, lift, SHAPE.get(f))
        mono = bool((yy[1:] - yy[:-1]).min() > 0)
        print(f"{f:22s} g={g:.2f} s={s:.2f}  C {m['C']:5.2f}（目标 {tC:5.2f}）  "
              f"对比度 {m['contrast']:5.2f}（目标 {tK:5.2f}）  a {m['a']:+.2f} b {m['b']:+.2f}"
              f"  |ΔRGB| {m['delta']*255:4.1f}  曲线{'单调' if mono else '非单调!'} 顶点 {yy[-1]:.1f}")

    print("\n排序核对：")
    vC = {f: metrics(lib, out[f][2], ids)["C"] for f in films}
    vK = {f: metrics(lib, out[f][2], ids)["contrast"] for f in films}
    want_C = ["Portra 160", "Portra 400", "Gold 200", "Fujicolor C200",
              "Fujicolor Superia 200", "Superia X-TRA 400", "Velvia 50"]
    want_C = [f for f in want_C if f in vC]
    print("  饱和度 " + " < ".join(f"{f.split()[-1]}{vC[f]:.1f}" for f in want_C))
    print("  满足" if all(vC[want_C[i]] < vC[want_C[i + 1]] for i in range(len(want_C) - 1))
          else "  不满足")
    print("  对比度 Velvia 最高：" + ("满足" if vK["Velvia 50"] == max(vK.values()) else "不满足")
          + f"（{vK['Velvia 50']:.2f} vs 数码 {base['contrast']:.2f}）")

    if a.dry_run:
        return
    for f in films:
        g, s, B = out[f]
        dst = ROOT / "luts" / f"{SLUG[f]}.cube"
        export_cube(B, dst, f"{f} tune g={g:.2f} s={s:.2f}")
        print("已写回", dst.relative_to(ROOT))


if __name__ == "__main__":
    main()
