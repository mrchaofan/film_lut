"""把 manifest 中的图片统一转为 sRGB、长边 768，缓存为 cache/images.pt。"""
import io, sys
from pathlib import Path
import numpy as np, torch
from PIL import Image, ImageCms, ImageOps

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/film_pilot"
LONG = 768

def load_srgb(path):
    im = Image.open(path)
    im = ImageOps.exif_transpose(im)
    icc = im.info.get("icc_profile")
    if im.mode not in ("RGB", "RGBA"):
        im = im.convert("RGBA" if "A" in im.getbands() else "RGB")
    if im.mode == "RGBA":
        bg = Image.new("RGB", im.size, (255, 255, 255)); bg.paste(im, mask=im.split()[3]); im = bg
    if icc:
        try:
            src = ImageCms.ImageCmsProfile(io.BytesIO(icc))
            im = ImageCms.profileToProfile(im, src, ImageCms.createProfile("sRGB"), outputMode="RGB")
        except Exception as e:
            print("ICC 转换失败，按 sRGB 处理:", path, e, file=sys.stderr)
    s = LONG / max(im.size)
    if s < 1:
        im = im.resize((round(im.width * s), round(im.height * s)), Image.LANCZOS)
    return np.asarray(im.convert("RGB"), dtype=np.uint8)

def main():
    import argparse
    from common import manifest_metadata
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default=str(DATA / "manifest.csv"))
    ap.add_argument("--out", default=str(ROOT / "cache/images.pt"))
    ap.add_argument("--scene6", action="store_true", help="按 manifest 的 scene6 列作为类别")
    a = ap.parse_args()
    man = Path(a.manifest)
    meta = manifest_metadata(man, scene6=a.scene6)
    imgs = []
    for r in meta:
        a_ = load_srgb(DATA / r["path"])
        imgs.append(torch.from_numpy(a_).permute(2, 0, 1).contiguous())
    out = Path(a.out); out.parent.mkdir(exist_ok=True)
    torch.save({"imgs": imgs, "meta": meta}, out)
    print("缓存", len(imgs), "张 ->", out.name)

if __name__ == "__main__":
    main()
