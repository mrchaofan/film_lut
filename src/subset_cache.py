"""从已有的大缓存里按清单抽子集，避免每次改清单都重新解码全部图片。

用法:
  python src/subset_cache.py --base cache/images_v4.pt --manifest data/film_pilot/manifest_v8.csv \
      --out cache/images_v8.pt --scene6
"""
import argparse
from pathlib import Path
import torch
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import manifest_metadata

ROOT = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="cache/images_v4.pt")
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--scene6", action="store_true")
    a = ap.parse_args()
    base = torch.load(ROOT / a.base, map_location="cpu")
    by_path = {m["path"]: im for m, im in zip(base["meta"], base["imgs"])}
    meta = manifest_metadata(ROOT / a.manifest, scene6=a.scene6)
    missing = [m["path"] for m in meta if m["path"] not in by_path]
    if missing:
        raise SystemExit(f"基础缓存里缺少 {len(missing)} 张：{missing[:5]}")
    imgs = [by_path[m["path"]] for m in meta]
    dst = ROOT / a.out
    torch.save({"imgs": imgs, "meta": meta}, dst)
    print("缓存", len(imgs), "张 ->", dst.name)


if __name__ == "__main__":
    main()
