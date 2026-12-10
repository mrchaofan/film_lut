"""训练后校正：保持胶片之间已知的大小关系（a < b < c）。

思路
  1. 每部胶卷用自己样本算出参考指标：彩度 C、暖度 b、绿倾向 a、反差（L 标准差）。
     这些值就是"这部胶卷应该长什么样"的排序依据。
  2. 把每部胶卷的 LUT 作用在同一批数码照片上，算同样的指标。
  3. 两边排序不一致的地方就是违反项：比如样本要求 Superia 400 比 C200 更饱和，
     输出却是反的。
  4. 用逐卷的强度 λ 修正：out = x + λ·(LUT(x) − x)，λ<1 往原图收、λ>1 往 LUT 推。
     坐标下降找出既满足不等式、又最接近 λ=1 的一组。

用法:
  python src/order_check.py                      # 只报告
  python src/order_check.py --fix                # 修正并写回 luts/
  python src/order_check.py --fix --dry-run      # 只打印建议的 λ
"""
import argparse, json, shutil
from pathlib import Path
import torch
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
import common
from common import Library, apply_lut, rgb_to_lab, SLUG, FILMS
from eval_cubes import read_cube

ROOT = Path(__file__).resolve().parents[1]
SIX = ["人物", "天空", "海洋", "绿树", "绿山", "土山"]
METRICS = ["C", "b", "a", "contrast"]
GAP = {"C": 0.6, "b": 0.8, "a": 0.6, "contrast": 0.8}   # 参考侧差异小于此值就不当约束
LAMBDAS = [0.70, 0.75, 0.80, 0.85, 0.90, 0.95, 1.00, 1.05, 1.10, 1.20, 1.30]

# 以胶卷特性为准的排序（低 → 高）。样本是扫描件，反差与饱和会被扫描曲线改变，
# 尤其是 Velvia 的样本反差反而最低（22.70），与实际特性相反，所以这两项不用样本参考。
SPEC_C = ["Portra 160", "Portra 400", "Gold 200", "Fujicolor C200",
          "Fujicolor Superia 200", "Superia X-TRA 400", "Velvia 50"]
SPEC_K = ["Portra 160", "Portra 400", "Gold 200", "Fujicolor C200",
          "Fujicolor Superia 200", "Superia X-TRA 400", "Velvia 50"]

# 样本黄轴（b）不可信的配对，不当作约束。
# Portra 160/400 的 b 逐图分布是双峰的（160：中位 +3.45，p10 −2.85、p90 +11.06），
# 一部分扫描或黄昏光照把样本推暖了；数码侧人像的 b（+4.39）甚至比 Portra 160 人像
# （+2.82）更黄。柯达官方也没有给出任何色相数值，只说 Portra 160 是 neutral skin tones。
# 所以「样本说 Portra 比某卷更黄」不能当硬指标。
EXEMPT = {
    ("b", "Portra 160", "Superia X-TRA 400"),
    ("b", "Portra 400", "Superia X-TRA 400"),
    ("b", "Portra 160", "Fujicolor C200"),
    ("b", "Portra 400", "Fujicolor C200"),
    ("b", "Gold 200", "Portra 160"),
    ("b", "Gold 200", "Portra 400"),
}


def metrics_from_lab(lab):
    """lab: [N,H,W,3]，返回整图指标。"""
    L, a, b = lab[..., 0], lab[..., 1], lab[..., 2]
    return dict(C=torch.hypot(a, b).mean().item(), a=a.mean().item(),
                b=b.mean().item(), contrast=L.std().item())


def film_reference(lib, film):
    """返回每部胶卷各指标的样本均值与标准误；标准误用来判断差距是否可信。"""
    ids = lib.idx("train", film) or lib.idx(None, film)
    per = []
    for i in ids:
        x = lib.full(i).unsqueeze(0)
        per.append(metrics_from_lab(rgb_to_lab(x)[0].permute(1, 2, 0)))
    mean = {k: sum(p[k] for p in per) / len(per) for k in METRICS}
    var = {k: sum((p[k] - mean[k]) ** 2 for p in per) / max(len(per) - 1, 1) for k in METRICS}
    sem = {k: (var[k] / len(per)) ** 0.5 for k in METRICS}
    return mean, sem


def digital_set(lib, n=60):
    ids = [i for c in SIX for i in lib.idx("train", "digital", c)[:max(1, n // len(SIX))]]
    return ids


def output_metrics(lib, A, ids, lam):
    per = []
    for i in ids:
        x = lib.full(i).unsqueeze(0)
        y = x + lam * (apply_lut(A, x) - x)
        per.append(metrics_from_lab(rgb_to_lab(y)[0].permute(1, 2, 0)))
    return {k: sum(p[k] for p in per) / len(per) for k in METRICS}


def violations(ref, out, films, prop, sem=None):
    bad = []
    for i in range(len(films)):
        for j in range(len(films)):
            if i >= j:
                continue
            fs, ft = films[i], films[j]
            if (prop, fs, ft) in EXEMPT or (prop, ft, fs) in EXEMPT:
                continue
            d = ref[fs][prop] - ref[ft][prop]
            gap = GAP[prop]
            if sem is not None:                      # 差距必须显著大于两侧的标准误
                gap = max(gap, 2 * (sem[fs][prop] ** 2 + sem[ft][prop] ** 2) ** 0.5)
            if abs(d) < gap:
                continue
            o = out[fs][prop] - out[ft][prop]
            if d * o <= 0:
                bad.append((fs, ft, prop, d, o))
    return bad


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fix", action="store_true")
    ap.add_argument("--adjust", default="", help="只允许调整这些胶卷，逗号分隔；默认全部")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--manifest", default="data/film_pilot/manifest_v9.csv")
    ap.add_argument("--cache", default="cache/images_v9.pt")
    a = ap.parse_args()
    common.CATS = SIX
    lib = Library(manifest=a.manifest, cache=a.cache, scene6=True)
    films = [f for f in FILMS if (ROOT / "luts" / f"{SLUG[f]}.cube").exists()]
    ids = digital_set(lib)
    print(f"数码样张 {len(ids)} 张，胶卷 {len(films)} 部")

    ref, sem = {}, {}
    for f in films:
        ref[f], sem[f] = film_reference(lib, f)
    As = {f: read_cube(ROOT / "luts" / f"{SLUG[f]}.cube") for f in films}
    out = {f: output_metrics(lib, As[f], ids, 1.0) for f in films}

    for prop in METRICS:
        print(f"\n[{prop}]  参考 → 输出")
        order = sorted(films, key=lambda f: ref[f][prop])
        for f in order:
            print(f"  {f:22s} {ref[f][prop]:7.2f} → {out[f][prop]:7.2f}")
        bad = violations(ref, out, films, prop, sem)
        print(f"  违反 {len(bad)} 对")

    # 饱和与反差按特性表核对输出顺序
    spec_bad = []
    for prop, spec in (("C", SPEC_C), ("contrast", SPEC_K)):
        seq = [f for f in spec if f in out]
        for u, w in zip(seq, seq[1:]):
            if out[u][prop] > out[w][prop] + 1e-6:
                spec_bad.append((prop, u, w, out[u][prop], out[w][prop]))
        print(f"\n[{prop}] 特性表 " + " < ".join(f"{f.split()[-1]}{out[f][prop]:.2f}" for f in seq)
              + ("  ✓" if not any(b[0] == prop for b in spec_bad) else "  ✗"))

    allbad = [(p, b) for p in ("a", "b") for b in violations(ref, out, films, p, sem)]
    allbad += [(p, (u, w, p, 0, v1 - v2)) for p, u, w, v1, v2 in spec_bad]
    print(f"\n合计违反 {len(allbad)} 对")
    for p, (f1, f2, _, d, o) in allbad:
        print(f"  {p}: 样本 {f1} {'>' if d > 0 else '<'} {f2}，输出反了（参考差 {d:+.2f}，输出差 {o:+.2f}）")

    if not a.fix:
        return

    # 坐标下降：逐卷选 λ，使违反数最少、偏离 1 最小
    adjustable = [f.strip() for f in a.adjust.split(",") if f.strip()] or films
    adjustable = [f for f in films if f in adjustable]
    lam = {f: 1.0 for f in films}
    cache_out = {}

    def score(lam):
        o = {f: output_metrics(lib, As[f], ids, lam[f]) for f in films}
        v = sum(len(violations(ref, o, films, p, sem)) for p in METRICS)
        return v * 10 + sum(abs(lam[f] - 1) for f in films), o

    best, best_o = score(lam)
    for _ in range(4):
        improved = False
        for f in adjustable:
            for v in LAMBDAS:
                trial = dict(lam); trial[f] = v
                s, o = score(trial)
                if s < best - 1e-9:
                    best, best_o, lam = s, o, trial
                    improved = True
        if not improved:
            break

    print("\n建议强度：")
    for f in films:
        print(f"  {f:22s} λ={lam[f]:.2f}")
    left = sum(len(violations(ref, best_o, films, p, sem)) for p in METRICS)
    print(f"修正后违反 {left} 对")
    if a.dry_run or left >= sum(len(violations(ref, out, films, p)) for p in METRICS):
        if left:
            print("没有更优解，不写回")
        return

    bak = ROOT / "luts/backup_before_order"
    bak.mkdir(parents=True, exist_ok=True)
    for f in films:
        if abs(lam[f] - 1.0) < 1e-6:
            continue
        src = ROOT / "luts" / f"{SLUG[f]}.cube"
        shutil.copy2(src, bak / src.name)
        A = As[f]
        ident = identity_like(A)
        B = ident + lam[f] * (A - ident)
        from common import export_cube
        export_cube(B.clamp(0, 1), src, f"{f} order-fixed λ={lam[f]:.2f}")
        print("已写回", src.relative_to(ROOT), f"λ={lam[f]:.2f}")
    json.dump({f: lam[f] for f in films}, open(ROOT / "luts/order_lambda.json", "w"), indent=1)


def identity_like(A):
    n = A.shape[1]
    lin = torch.linspace(0, 1, n, device=A.device)
    b, g, r = torch.meshgrid(lin, lin, lin, indexing="ij")
    return torch.stack([r, g, b])


if __name__ == "__main__":
    main()
