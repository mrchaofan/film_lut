"""公共模块：数据、可微颜色转换、颜色统计特征、embedding 网络、MLP-LUT、损失。"""
import csv, math, random
from pathlib import Path
import torch, torch.nn as nn, torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
DEV = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
CATS = ["people", "landscape", "architecture", "detail"]
MANIFEST = ROOT / "data/film_pilot/manifest_v8.csv"
LEGACY_FILMS = {"Portra 400": "portra400", "Portra 160": "portra160", "Gold 200": "gold200",
                "Fujicolor C200": "c200", "Superia X-TRA 400": "superia400", "Velvia 50": "velvia50"}

def manifest_metadata(path, scene6=False):
    with path.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    return [
        dict(path=r["path"], label="digital" if r["domain"] == "digital" else r["style"],
             category=((r.get("scene6") or r["category"]) if scene6 else r["category"]),
             split=r["split"], group=r["group"],
             source=Path(r["path"]).name.split("_")[0])
        for r in rows
    ]

def stock_catalog(meta):
    labels = {row["label"] for row in meta} - {"digital"}
    films = [film for film in LEGACY_FILMS if film in labels] + sorted(labels - LEGACY_FILMS.keys())
    slugs = {}
    for film in films:
        key = "".join(c for c in film.casefold() if c.isalnum())
        slugs[film] = LEGACY_FILMS.get(film, "fujicolor100" if key == "fujifilmfujicolor100" else key)
    if any(not s for s in slugs.values()) or len(set(slugs.values()) | {"digital"}) != len(films) + 1:
        raise ValueError("Each film style in the manifest must have a distinct LUT filename.")
    return films, {**slugs, "digital": "digital"}

FILMS, SLUG = stock_catalog(manifest_metadata(MANIFEST))
CLASSES = FILMS + ["digital"]
DIGITAL_INDEX = len(FILMS)

def resolve_films(name):
    if name.casefold() == "all":
        return FILMS
    for film in FILMS:
        if name.casefold() in (film.casefold(), SLUG[film]):
            return [film]
    raise ValueError(f"Unknown film {name!r}. Available films: {', '.join(FILMS)}")

def seed_all(s):
    random.seed(s); torch.manual_seed(s)

# ---------------------------------------------------------------- 数据
class Library:
    """所有图片常驻设备内存（uint8），按需裁剪。"""
    def __init__(self, dev=DEV, manifest=None, cache=None, scene6=False):
        cache_path = Path(cache) if cache else ROOT / "cache/images_v8.pt"
        man = Path(manifest) if manifest else MANIFEST
        d = torch.load(cache_path, map_location="cpu")
        expected = manifest_metadata(man, scene6=scene6)
        if len(d["imgs"]) != len(expected) or d["meta"] != expected:
            raise ValueError(f"cache {cache_path.name} does not match {man.name}. Run python src/prep.py.")
        self.image_cache_mtime = cache_path.stat().st_mtime_ns
        self.imgs = [x.to(dev) for x in d["imgs"]]
        self.meta = d["meta"]
        for m in self.meta:
            m["y"] = CLASSES.index(m["label"])
            m["c"] = CATS.index(m["category"]) if m["category"] in CATS else -1  # 六分类之外的记为 -1

    def idx(self, split=None, label=None, category=None):
        return [i for i, m in enumerate(self.meta)
                if (split is None or m["split"] in (split if isinstance(split, (list, tuple)) else [split]))
                and (label is None or m["label"] == label)
                and (category is None or m["category"] == category)]

    def full(self, i):
        return self.imgs[i].float() / 255

    def random_crop(self, i, size, smin=0.3, smax=1.0, flip=True):
        x = self.imgs[i]; _, H, W = x.shape
        area = random.uniform(smin, smax) * H * W
        ar = math.exp(random.uniform(math.log(3 / 4), math.log(4 / 3)))
        h = int(min(H, round(math.sqrt(area / ar)))); w = int(min(W, round(math.sqrt(area * ar))))
        t = random.randint(0, H - h); l = random.randint(0, W - w)
        c = x[:, t:t + h, l:l + w].float().unsqueeze(0) / 255
        c = F.interpolate(c, size=(size, size), mode="bilinear", antialias=True, align_corners=False)
        if flip and random.random() < 0.5:
            c = c.flip(-1)
        return c[0]

    def eval_crops(self, i, size):
        """确定性视图：整图 + 4 个角上 0.6 尺度裁剪。"""
        x = self.imgs[i].float().unsqueeze(0) / 255; _, _, H, W = x.shape
        h, w = int(H * 0.6), int(W * 0.6)
        views = [x] + [x[..., t:t + h, l:l + w] for t in (0, H - h) for l in (0, W - w)]
        return torch.cat([F.interpolate(v, size=(size, size), mode="bilinear", antialias=True, align_corners=False)
                          for v in views])

# ---------------------------------------------------------------- 颜色转换（可微）
_M = torch.tensor([[0.4124564, 0.3575761, 0.1804375],
                   [0.2126729, 0.7151522, 0.0721750],
                   [0.0193339, 0.1191920, 0.9503041]])
_WHITE = torch.tensor([0.95047, 1.0, 1.08883])

def srgb_to_linear(x):
    x = x.clamp(0, 1)
    return torch.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055).clamp_min(1e-8) ** 2.4)

def rgb_to_lab(x):
    """x: [...,3,H,W] 或 [N,3]（dim=-3 或 -1 为通道）。返回同形状 Lab（L∈[0,100]）。"""
    chan_last = x.shape[-1] == 3 and x.dim() == 2
    if not chan_last:
        x = x.movedim(-3, -1)
    lin = srgb_to_linear(x)
    xyz = lin @ _M.to(x).T / _WHITE.to(x)
    d = 6 / 29
    f = torch.where(xyz > d ** 3, xyz.clamp_min(1e-8) ** (1 / 3), xyz / (3 * d * d) + 4 / 29)
    L = 116 * f[..., 1] - 16; a = 500 * (f[..., 0] - f[..., 1]); b = 200 * (f[..., 1] - f[..., 2])
    lab = torch.stack([L, a, b], -1)
    return lab if chan_last else lab.movedim(-1, -3)

def luma(x):
    return 0.2126 * x[:, 0] + 0.7152 * x[:, 1] + 0.0722 * x[:, 2]

# ---------------------------------------------------------------- 颜色统计特征（可微软直方图）
class ColorStats(nn.Module):
    """每张图采样 P 个像素 → Lab →
       8 个亮度段 × ab 16×16 条件软直方图（sqrt）+ 32-bin 亮度直方图 + 每段 ab 均值/协方差。"""
    def __init__(self, nL=8, nab=16, ab_range=60.0, nLhist=32, n_pix=4096):
        super().__init__()
        self.nL, self.nab, self.n_pix = nL, nab, n_pix
        self.register_buffer("cL", torch.linspace(0, 100, nL))
        self.register_buffer("cab", torch.linspace(-ab_range, ab_range, nab))
        self.register_buffer("cLh", torch.linspace(0, 100, nLhist))
        self.sL, self.sab, self.sLh = 100 / (nL - 1), 2 * ab_range / (nab - 1), 100 / (nLhist - 1)
        self.dim = nL * nab * nab + nLhist + nL * 5

    @staticmethod
    def _soft(v, centers, sigma):
        w = torch.exp(-0.5 * ((v.unsqueeze(-1) - centers) / sigma) ** 2)
        return w / (w.sum(-1, keepdim=True) + 1e-8)

    def forward(self, x):                       # x: [N,3,H,W] sRGB
        N = x.shape[0]
        lab = rgb_to_lab(x).flatten(2)          # [N,3,HW]
        HW = lab.shape[-1]
        if HW > self.n_pix:
            sel = torch.randint(0, HW, (self.n_pix,), device=x.device)
            lab = lab[..., sel]
        L, a, b = lab[:, 0], lab[:, 1], lab[:, 2]
        wL = self._soft(L, self.cL, self.sL)                 # [N,P,nL]
        wa = self._soft(a, self.cab, self.sab)               # [N,P,nab]
        wb = self._soft(b, self.cab, self.sab)
        hist = torch.einsum("npl,npa,npb->nlab", wL, wa, wb)
        mass = wL.sum(1)                                     # [N,nL]
        cond = hist / (mass[..., None, None] + 1e-3)         # 每个亮度段内的 ab 分布
        cond = torch.sqrt(cond + 1e-6).flatten(1)
        Lh = torch.sqrt(self._soft(L, self.cLh, self.sLh).mean(1) + 1e-6)
        # 每段 ab 均值与协方差
        wn = wL / (mass.unsqueeze(1) + 1e-3)                 # [N,P,nL]
        ma = torch.einsum("npl,np->nl", wn, a); mb = torch.einsum("npl,np->nl", wn, b)
        da = a.unsqueeze(-1) - ma.unsqueeze(1); db = b.unsqueeze(-1) - mb.unsqueeze(1)
        caa = (wn * da * da).sum(1); cbb = (wn * db * db).sum(1); cab = (wn * da * db).sum(1)
        mom = torch.cat([ma / 30, mb / 30, torch.sqrt(caa + 1) / 30, torch.sqrt(cbb + 1) / 30, cab / 900], 1)
        return torch.cat([cond, Lh, mom], 1)

# ---------------------------------------------------------------- embedding 网络
class StyleEmbed(nn.Module):
    """颜色统计分支 + 低分辨率 CNN 分支（32×32，去掉颗粒/锐度，仅保留颜色的空间关系）。"""
    def __init__(self, dim=64, use_cnn=True, hidden=256, nL=8, nab=16, dropout=0.2, feat=128):
        super().__init__()
        self.stats = ColorStats(nL=nL, nab=nab)
        self.use_cnn = use_cnn
        self.stat_mlp = nn.Sequential(nn.LayerNorm(self.stats.dim), nn.Dropout(dropout),
                                      nn.Linear(self.stats.dim, hidden), nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden, feat))
        fdim = feat
        if use_cnn:
            def blk(i, o): return nn.Sequential(nn.Conv2d(i, o, 3, 1, 1), nn.GroupNorm(8, o), nn.GELU())
            self.cnn = nn.Sequential(blk(3, 32), nn.AvgPool2d(2), blk(32, 64), nn.AvgPool2d(2),
                                     blk(64, 96), nn.AvgPool2d(2), blk(96, 128), nn.AdaptiveAvgPool2d(1), nn.Flatten())
            fdim += 128
        self.head = nn.Sequential(nn.GELU(), nn.Linear(fdim, dim))
        self.proj = nn.Sequential(nn.Linear(dim, dim), nn.GELU(), nn.Linear(dim, dim))

    def forward(self, x, proj=False):
        return self.embed_feats(self.stats(x), x, proj)

    def embed_feats(self, s, x=None, proj=False):
        f = self.stat_mlp(s)
        if self.use_cnn:
            lo = F.interpolate(x, size=(32, 32), mode="bilinear", antialias=True, align_corners=False)
            lab = rgb_to_lab(lo) / torch.tensor([50., 50., 50.], device=x.device).view(1, 3, 1, 1)
            f = torch.cat([f, self.cnn(lab - torch.tensor([1., 0, 0], device=x.device).view(1, 3, 1, 1))], 1)
        e = F.normalize(self.head(f), dim=-1)
        return (e, F.normalize(self.proj(e), dim=-1)) if proj else e

def supcon(z, y, tau=0.1):
    sim = z @ z.T / tau
    n = len(y)
    eye = torch.eye(n, device=z.device, dtype=torch.bool)
    sim = sim.masked_fill(eye, -1e9)
    pos = (y[:, None] == y[None]) & ~eye
    logp = sim - torch.logsumexp(sim, 1, keepdim=True)
    return -(logp * pos).sum(1).div(pos.sum(1).clamp_min(1)).mean()

@torch.no_grad()
def embed_images(model, lib, ids, size=192):
    model.eval(); out = []
    for i in ids:
        e = model(lib.eval_crops(i, size)).mean(0)
        out.append(F.normalize(e, dim=0))
    return torch.stack(out)

def _legacy_style_embed(ck):
    """旧结构（stat_mlp 末尾少一层 Dropout，head 多一个 256 维隐层）兼容重建。"""
    st, cfg = ck["state"], dict(ck["cfg"])
    m = StyleEmbed(**cfg)
    hidden, feat = st["stat_mlp.2.weight"].shape[0], st["stat_mlp.4.weight"].shape[0]
    m.stat_mlp = nn.Sequential(nn.LayerNorm(m.stats.dim), nn.Dropout(cfg.get("dropout", 0.2)),
                               nn.Linear(m.stats.dim, hidden), nn.GELU(), nn.Linear(hidden, feat))
    h_out, fdim = st["head.0.weight"].shape
    m.head = nn.Sequential(nn.Linear(fdim, h_out), nn.GELU(), nn.Linear(h_out, st["head.2.weight"].shape[0]))
    return m

def load_embed(name):
    ck = torch.load(ROOT / f"checkpoints/{name}.pt", map_location=DEV)
    m = StyleEmbed(**ck["cfg"]).to(DEV)
    try:
        m.load_state_dict(ck["state"])
    except RuntimeError:
        m = _legacy_style_embed(ck).to(DEV); m.load_state_dict(ck["state"])
        print(f"[load_embed] {name} 按旧结构加载", flush=True)
    m.eval()
    for p in m.parameters(): p.requires_grad_(False)
    return m, ck

# ---------------------------------------------------------------- MLP → 3D LUT
class FilmLUT(nn.Module):
    def __init__(self, size=33, width=64):
        super().__init__()
        self.size = size
        self.g = nn.Sequential(nn.Linear(3, width), nn.SiLU(), nn.Linear(width, width), nn.SiLU(),
                               nn.Linear(width, width), nn.SiLU(), nn.Linear(width, 3))
        nn.init.zeros_(self.g[-1].weight); nn.init.zeros_(self.g[-1].bias)
        lin = torch.linspace(0, 1, size)
        b, g, r = torch.meshgrid(lin, lin, lin, indexing="ij")
        self.register_buffer("pts", torch.stack([r, g, b], -1))       # [b,g,r,3]，值 (r,g,b)

    def lut(self):
        return (self.pts + self.g(self.pts)).permute(3, 0, 1, 2)      # [3,b,g,r]

def apply_lut(lut, img):
    """lut: [3,S,S,S]（轴 b,g,r）；img: [N,3,H,W] ∈[0,1]。三线性插值。"""
    N = img.shape[0]
    grid = (img.clamp(0, 1).permute(0, 2, 3, 1) * 2 - 1).unsqueeze(1)
    out = F.grid_sample(lut.unsqueeze(0).expand(N, -1, -1, -1, -1), grid,
                        mode="bilinear", padding_mode="border", align_corners=True)
    return out.squeeze(2)

def export_cube(lut, path, title):
    lut = lut.detach().clamp(0, 1).cpu()
    rows = lut.permute(1, 2, 3, 0).reshape(-1, 3)                      # b 外层，r 最内层
    with open(path, "w") as f:
        f.write(f'TITLE "{title}"\nLUT_3D_SIZE {lut.shape[1]}\nDOMAIN_MIN 0 0 0\nDOMAIN_MAX 1 1 1\n')
        for r, g, b in rows.tolist():
            f.write(f"{r:.6f} {g:.6f} {b:.6f}\n")

def swd(a, b, n_dir=64):
    th = F.normalize(torch.randn(a.shape[1], n_dir, device=a.device), dim=0)
    pa, _ = (a @ th).sort(0); pb, _ = (b @ th).sort(0)
    return (pa - pb).pow(2).mean()

def d1(t, d):
    return t.narrow(d, 1, t.size(d) - 1) - t.narrow(d, 0, t.size(d) - 1)

def grad_lum(x):
    y = luma(x)
    return torch.cat([d1(y, 2).flatten(1), d1(y, 1).flatten(1)], 1)

def ssim_struct(x, y):
    a, b = luma(x).unsqueeze(1), luma(y).unsqueeze(1)
    k = 11; p = k // 2
    mu = lambda t: F.avg_pool2d(t, k, 1, p, count_include_pad=False)
    ma, mb = mu(a), mu(b)
    va, vb, cv = mu(a * a) - ma ** 2, mu(b * b) - mb ** 2, mu(a * b) - ma * mb
    C2 = 0.03 ** 2
    # 只保留对比度×结构项（不含亮度项）：衡量细节是否保留，不惩罚色调/明暗的整体改变
    return ((2 * cv + C2) / (va + vb + C2)).mean()
