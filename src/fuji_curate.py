"""按各富士卷公认的色彩倾向筛样本，剔除不符合陈词滥调的。

已知倾向（民用富士，除 Velvia 外）：
  - C200（与 Fujifilm 200 同卷，合并）：偏冷、发青绿，蓝天干净、绿色浓，
    彩度中等，反差中等。Velvia 那种高饱和不属于它。
  - Superia X-TRA 400：冷调、偏绿，饱和度高、反差强，暗部带绿/品红。
  - Fujicolor Superia 200：偏冷偏绿，彩度中上，颗粒中等。
共同点：蓝天的 a 应当偏负（青绿），不能偏红。

判据：有天空像素的看天空区 a，没有的看全图 a；另按各卷彩度区间卡住
「不是这一卷」的高饱和/寡淡样本。

用法:
  python src/fuji_curate.py --out data/film_pilot/manifest_v6.csv [--show]
"""
import argparse, csv, collections
from pathlib import Path
import torch
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
import common
from common import Library, rgb_to_lab

ROOT = Path(__file__).resolve().parents[1]
SIX = ["人物", "天空", "海洋", "绿树", "绿山", "土山"]
MERGE = {"Fujicolor C200": "Fujicolor C200", "Fujifilm 200": "Fujicolor C200"}
DROP = {"FUJICOLOR 100"}
DROP_SCENE = {("Superia X-TRA 400", "天空"), ("Fujicolor Superia 200", "天空")}
# 只剔 Superia 的天空：它的天空样本都是下午/傍晚的暖色。C200 与 Fujifilm 200 的天空是好的，保留。
# 天空 a 上限、无天空时的全图 a 上限、彩度下限、彩度上限
# Fujifilm 200 与 C200 同卷，必须走同一套规则，否则会漏成独立一类
RULES = {
    "Fujicolor C200":        dict(sky_a=-2.0, flat_a=-0.5, c_lo=7.0, c_hi=26.0),
    "Fujifilm 200":          dict(sky_a=-2.0, flat_a=-0.5, c_lo=7.0, c_hi=26.0),
    "Superia X-TRA 400":     dict(sky_a=-2.0, flat_a=0.0,  c_lo=9.0, c_hi=32.0),
    "Fujicolor Superia 200": dict(sky_a=-2.0, flat_a=-0.5, c_lo=7.0, c_hi=28.0),
    # 柯达 Portra 系列：低饱和低反差的卷，天空中性即可
    "Portra 400":            dict(sky_a=6.0, flat_a=4.0, c_lo=5.0, c_hi=26.0),
    "Portra 160":            dict(sky_a=6.0, flat_a=4.0, c_lo=5.0, c_hi=24.0),
}


# 人工点名、确认不属于该卷陈词滥调的样本（按文件名前缀匹配，胶片与数码两侧都生效）
BLACKLIST = (
    "sup_earth_mtn_01", "sup_earth_mtn_02", "sup_earth_mtn_06", "sup_earth_mtn_07",
    "sup_portrait_02", "sup_portrait_04",
    "flickr_32226749801", "flickr_27426660306", "flickr_55310628867",
    "flickr_14877131906", "flickr_52945858462", "flickr_45540570414",
    "flickr_52073475236", "flickr_53029204746", "flickr_10175993954",
    "flickr_52320204443",
    "500px-cn_33201427", "500px-cn_37575203", "500px-cn_66188665",
    "500px-cn_115319460", "500px-cn_105335663", "500px-cn_47970736",
    "500px-cn_57187076", "500px-cn_107239352", "500px-cn_31092177",
    "emulsive_87651", "reddit_kh372l", "reddit_17zi5et", "reddit_jswjfu",
    "reddit_kkidld",
)

RED_MAX = 0.22          # 红/品红像素占比上限：超过就是场景本身红，不是胶片色偏
DIGITAL_C_MAX = 20.0    # 数码侧平均彩度上限：不能比胶片本身更浓，否则模型只会学着往下压


def load(path):
    """直接从原图读，不依赖已删掉的缓存；返回 [3,H,W] float 0–1。"""
    from prep import load_srgb
    arr = load_srgb(ROOT / "data/film_pilot" / path)
    return torch.from_numpy(arr).permute(2, 0, 1).float() / 255


def feat(path):
    lab = rgb_to_lab(load(path).unsqueeze(0))[0].permute(1, 2, 0).reshape(-1, 3)
    L, a, b = lab[:, 0], lab[:, 1], lab[:, 2]
    sky = (b < -8) & (L > 25) & (L < 92)
    red = ((a > 15) & (b > 8)) | ((a > 12) & (b < -2))
    return dict(sky_a=a[sky].mean().item() if int(sky.sum()) >= 200 else None,
                a=a.mean().item(), C=torch.hypot(a, b).mean().item(),
                red=red.float().mean().item())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/film_pilot/manifest_v8.csv")
    ap.add_argument("--show", action="store_true")
    a = ap.parse_args()
    common.CATS = SIX
    rows = list(csv.DictReader((ROOT / "data/film_pilot/manifest_v4.csv").open(encoding="utf-8-sig")))
    keep, dropped = [], []
    stat = collections.defaultdict(lambda: [0, 0])
    for i, r in enumerate(rows):
        style = r["style"]
        name = Path(r["path"]).name
        if style in DROP:
            dropped.append((r, "整组剔除")); continue
        if any(t in name for t in BLACKLIST):
            dropped.append((r, "人工剔除")); continue
        if r["scene6"] in DROP_SCENE:
            dropped.append((r, "天空样本偏暖，不训")); continue
        if style in RULES:
            ru = RULES[style]
            f = feat(r["path"])
            ok = True
            if f["sky_a"] is not None:
                ok = f["sky_a"] <= ru["sky_a"]
            else:
                ok = f["a"] <= ru["flat_a"]
            if not (ru["c_lo"] <= f["C"] <= ru["c_hi"]):
                ok = False
            key = MERGE.get(style, style)
            stat[key][1] += 1
            if f["red"] > RED_MAX:
                ok = False
            if not ok:
                dropped.append((r, f"sky_a={'-' if f['sky_a'] is None else round(f['sky_a'],1)} "
                                   f"a={f['a']:+.1f} C={f['C']:.1f}"))
                continue
            stat[key][0] += 1
            keep.append(dict(r, style=key)); continue
        if r["domain"] == "digital":
            f = feat(r["path"])
            if f["red"] > RED_MAX:
                dropped.append((r, "数码侧红色内容过多")); continue
            if f["C"] > DIGITAL_C_MAX:
                dropped.append((r, f"数码彩度 {f['C']:.1f} 高于胶片，不用于训练")); continue
        keep.append(r)
    print("保留", len(keep), "剔除", len(dropped))
    for k, (ok, tot) in stat.items():
        print(f"  {k}: 保留 {ok}/{tot}")
        cnt = collections.Counter(r["scene6"] for r in keep if r["style"] == k)
        print("    " + "  ".join(f"{c}{cnt[c]}" for c in SIX if cnt.get(c)))
    if a.show:
        for r, why in dropped:
            print("  剔除", r["style"], Path(r["path"]).name, why)
    with (ROOT / a.out).open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(keep)
    print("已写入", a.out)


if __name__ == "__main__":
    main()
