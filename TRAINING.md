# 最终训练方法

一部胶卷训练一个模型，烘焙成一个 33³ 3D LUT。只做色彩，不做颗粒，不做空间处理——LUT 是逐像素查表，原图的结构、锐度、噪点原样保留。

## 1. 数据

`data/film_pilot/` 是唯一的数据目录，图片在 `photos/`，未进清单的备份图在 `reserve/`。

- 训练清单：`manifest_v11.csv`，599 行 = 7 部胶卷 + 数码。
- 富士三部用的是 `manifest_v9.csv`（625 行），与 v11 只差在 Portra 样本的筛除。重跑时按各自清单来，不要混用。
- 上一级池子：`manifest_v4.csv`（1027 行），是策展的输入。换规则时用它重跑，不要拿某版清单当唯一来源。
- 来源与逐图证据：`sources.csv`、`source_evidence.jsonl`。

### 1.1 胶卷集合

最终保留 7 部：Portra 400、Portra 160、Velvia 50、Gold 200、Fujicolor C200、Superia X-TRA 400、Fujicolor Superia 200。

- `FUJICOLOR 100` 整组不要。
- `Fujifilm 200` 与 `Fujicolor C200` 是同一卷，合并成 `Fujicolor C200` 一类。注意合并必须发生在规则判断**之前**，否则这 67 张会漏成独立一类、C200 只剩 84 张。

### 1.2 策展规则 `src/fuji_curate.py`

对三部富士和两部 Portra 生效（Velvia 已定稿，不重筛）：

1. 有天空像素看天空区平均 a，没有就看全图平均 a，上限 −2.0 / −0.5（c200 与 200 系）；X-TRA 400 全图上限 0.0；Portra 两卷放宽到 sky_a 6.0 / flat_a 4.0——它们本来就不冷。
2. 彩度上限：C200 7–26，X-TRA 400 9–32，Superia 200 7–28，Portra 400 5–26，Portra 160 5–24。
3. 红/品红像素占比 > 22% 剔除——那是场景本身红，不是胶卷色偏。
4. 人工黑名单（按文件名前缀匹配）：偏暖的天空、高饱和花朵、曝光错误、标注错误、数码冒充胶片的样本。
5. 天空类样本：只剔 Superia 的（它的天空都是下午/傍晚的暖色）；C200 与 Fujifilm 200 的天空保留。

数码侧只按红内容占比 > 22% 剔除，固定上限 `DIGITAL_C_MAX = 20`；Portra 走 `--cats` 时另有按卷自适应的上限，见 5.1。

### 1.3 场景六分类

`人物 / 天空 / 海洋 / 绿树 / 绿山 / 土山`，存在清单的 `scene6` 列。

采样按 `(场景, 光照档 setting)` 组合配对：只有数码与胶片两侧都有样本的组合才参与训练，每个场景等权。所以 C200 剩 117 张、Superia 200 只剩 28 张也不会被大类压死。

## 2. 缓存

```bash
.venv/bin/python src/prep.py --manifest data/film_pilot/manifest_v11.csv --out cache/images_v11.pt --scene6
```

统一转 sRGB、长边 768，按清单顺序存成 `cache/images_v11.pt`。缓存与清单必须逐条一致，`Library` 会校验，不一致直接报错。只想改清单不想重解码时用 `src/subset_cache.py` 从已有缓存抽子集。

## 3. 模型

`FilmLUT`：一个把 RGB 映射到 RGB 的小 MLP（约 9k 参数），在 33³ 的规则网格上求值得到 LUT 张量 `[3,33,33,33]`（dim1=b、dim2=g、dim3=r），导出 `.cube`。推理时用 `grid_sample` 查表，导出后不依赖 PyTorch。

## 4. 损失

| 项 | 作用 | 权重 |
| --- | --- | --- |
| style | 输出在颜色 embedding 空间里靠近本胶卷类中心（cosine + 批均值 + InfoNCE） | 1.0 |
| dist | 输出与胶片参考池的切片 Wasserstein 分布距离，按场景分池 | λ_d，开跑前标定 |
| center | 输出 Lab 均值对齐胶片参考（压整体偏粉/偏绿） | 0.3 |
| anchor | 近蓝、近灰、黄绿、肤色等色区的均值与标准差矩 | 300 |
| struct | 亮度梯度线性回归残差，禁止改结构 | 0.2 |
| smooth | LUT 二阶差分 | 1e-3 |
| mono | 各通道与亮度沿对应轴单调 | 10 |
| ident | 偏离恒等网格的惩罚 | 1.0 |
| range | 输出越界 [0,1] 惩罚 | 10 |
| hue | Lab 色相偏移超过阈值的惩罚 | 0（本次关闭） |

λ_d 不写死：在恒等 LUT 上跑 4 个批次，取 `平均 style / 平均 dist`，让两项初始贡献相当。标定出非有限值直接终止训练，不导出。

## 5. 训练

```bash
.venv/bin/python src/train_film.py --film "Fujicolor C200" --scene6 \
  --manifest data/film_pilot/manifest_v11.csv --cache cache/images_v11.pt \
  --steps 800 --lam-anchor 300
```

- 输入 192×192 整幅、每场景每批 4 张，AdamW + OneCycle，lr 1e-3，800 步。
- 每 100 步在验证集上算 SWD、结构 SSIM 和判别器对数似然，选综合最好的一步导出。
- 每轮开跑先删旧的 checkpoint，训练中没存成也会报错，不会悄悄用上一轮的结果。
- 权重与 LUT 存 `checkpoints/films/`、`luts/`。

### 5.1 Portra 场景限定训练

Portra 只用人像、天空、海洋、土山（沙子与土山是它的代表题材，绿植不训）：

```bash
.venv/bin/python src/train_film.py --film "Portra 160" --scene6 --cats "人物,天空,海洋,土山" \
  --manifest data/film_pilot/manifest_v11.csv --cache cache/images_v11.pt --steps 200
```

`--cats` 同时改两处：只在这几类里采样，并把数码侧的可用池按**该胶卷自己的彩度**卡上限——
取该卷训练样本彩度均值 + 0.5×(p90 − 均值)，下限 14。Portra 160 得 16.7（81 张里留 61），
Portra 400 得 17.3（留 67）。数码侧不许比胶卷本身更浓，否则模型只会学着往下压色（1.2 节的
`DIGITAL_C_MAX` 是同一思路，这里按卷自适应）。

### 5.2 全卷微调 `src/film_tune.py`

训练是逐部独立做的，各卷之间的饱和与反差关系不一定成立，训练后再统一校一遍。依据是胶卷特性，
不是 ISO：ISO 只表示感光速度（200 颗粒更细、400 弱光更好用），反差与饱和由乳剂配方、显影、
扫描共同决定。

| 胶卷 | 官方措辞 |
| --- | --- |
| Portra 400 | E-4050："exceptional color saturation" |
| Gold 200 | E7022："outstanding combination of color saturation, fine grain, and high sharpness" |
| Portra 160 | E-4051 没有饱和度表述，只说 "beautiful, neutral skin tones"，颗粒更细 |

官方没有给三卷的对比度数值，也**没有**把 Gold 200 与 Portra 400 分出高低，所以顺序按特性表执行：

- 饱和（低 → 高）：Portra 160 < Portra 400 < Gold 200 < C200 < Superia 200 < X-TRA 400 < Velvia 50
- 反差：Portra 160 < Portra 400 < 民用负片（Gold 200 / C200 / Superia 200 / X-TRA 400）< Velvia 50

和数码的关系：Portra 160 低于数码；Portra 400 接近数码；消费级负片高于数码；反转片远高于数码。

实现
  1. 彩度按原色相角等比缩放 `C' = g·C`，只改饱和度不改色相；Portra 额外按色相分区压冷色
     （蓝、青、黄绿），比例来自同色相区间里胶片样本与数码样本的实测比，色相角不变。
     两卷用同一张签名表和同一强度，只靠 g 区分饱和度——强度不同会让排序在蓝绿区翻转。
  2. 反差用端点固定的 S 曲线 `x + a·x(1−x)(2x−1)`，0 与 100 不动，不会把高光或暗部压死；
     近黑处彩度淡出，避免溢出色域。
  2b. 肩部与趾部用物理模型，不按样本拟合。负片宽容度大：L 超过 78 后减去
     `w·(L−78)²/(100−78)`（w=0.22），斜率在 78 处连续、纯白落在 L≈95，高光不截断；
     暗部加 1 L 的片基抬升。Velvia 是反转片，宽容度窄，肩部更轻（w=0.06）、暗部不抬。
     不做样本学习的理由：样本是做过自动色阶的扫描件，曝光归一化后同一卷在不同场景的
     趾部/肩部估计相差 ±20 L，远大于组内中位（−5…+5 L），学到的将是场景与扫描噪声。
  3. 只有 Portra 做暖调，两卷统一对齐到 a = 数码 +0.45、b = 数码 +3.20。暖调是在 Lab 里
     加常数，对低彩度冷色（雪、雾、天空）会直接压掉彩度；400 原先的 Δb 更大（+4.20），
     于是以青蓝为主的画面上 400 的整体彩度反而低于 160。统一暖调后，除了反差两卷只差一个
     全局增益，160 < 400 逐像素成立。
  4. g 与 a 都用二分反解，目标写在脚本顶部的 `C_OFF` / `K_OFF` / `LIFT` / `WARM`。

```bash
.venv/bin/python src/film_tune.py --dry-run
.venv/bin/python src/film_tune.py
```

脚本以 `--base` 指定的目录为输入（默认 `luts/`），它应当是训练刚导出的原始版；对已经微调过的 LUT 再跑会叠加，脚本会检测 TITLE 里的 tune 标记并提示。

## 6. 验证

```bash
.venv/bin/python src/val_sheet.py --film "Superia X-TRA 400" --per 4 --cell 500
.venv/bin/python src/film_matrix.py
.venv/bin/python src/cast_report.py --films "Fujicolor C200" "Superia X-TRA 400" "Fujicolor Superia 200"
```

- `val_sheet`：每类 4 张数码照片，原图在上、LUT 在下，存 `reports/film/val/<slug>/`。
- `film_matrix`：七部胶卷 × 六类总览，存 `reports/film/cmp6/all_films.jpg`。
- `cast_report`：按场景比 LUT 输出与胶片样本的平均 Lab，看色偏方向与幅度。
- `final_sheet`：按各厂代表题材拼成一张大图（柯达晴天土黄、富士人像与绿植、Velvia 海边），存 `reports/film/final/final_sheet.jpg`。
- `portra_sheet`：Portra 160 / 400 两卷 × 人物/天空/海洋/土山，原图在上，存 `reports/film/portra/portra_sheet.jpg`。

富士的对比只用符合富士特征的数码照片：红色内容占比 ≤15%，有天空时天空必须偏冷（a ≤ −1）。不合适的直接跳过，不拿来凑数。

## 7. 序关系校正（训练后）

`src/order_check.py` 把每部 LUT 作用在同一批数码照片上，核对输出是否满足关系。

- **饱和 C、反差**：以特性表为准（见 5.2），不参考样本。样本是扫描件，反差与饱和会被扫描曲线
  改掉——Velvia 的样本反差实测反而是七卷里最低的（22.70），与实际特性相反，不能当基准。
- **暖度 b、绿倾向 a**：仍用样本参考，但去掉样本不可信的配对（`EXEMPT`）：Portra 的 b 是双峰分布
  （160 中位 +3.45，p10 −2.85、p90 +11.06），扫描或黄昏光照把一部分样本推暖了；数码侧人像的 b
  （+4.39）甚至比 Portra 160 人像（+2.82）更黄，所以「样本说 Portra 更黄」不成立。
- 违反时用逐卷强度 λ 修正：`out = x + λ·(LUT(x) − x)`，坐标下降找最接近 λ=1 的解。

```bash
.venv/bin/python src/order_check.py                              # 只报告
.venv/bin/python src/order_check.py --fix --adjust "Superia X-TRA 400"
```

当前 0 违反。

## 8. 结果

富士用 v9 清单（数码侧彩度 ≤20），Portra 用 v11 清单并按 `--cats` 限定四个场景：

| 胶卷 | 清单 | 选中步 | SSIM | 强度 λ | LUT |
| --- | --- | ---: | ---: | ---: | --- |
| Portra 400 | v11 | 200 | 0.998 | 1.00 | `luts/portra400.cube` |
| Portra 160 | v11 | 100 | 1.000 | 1.00 | `luts/portra160.cube` |
| Velvia 50 | — | — | — | 1.00 | `luts/velvia50.cube` |
| Gold 200 | — | — | — | 1.00 | `luts/gold200.cube` |
| Fujicolor C200 | v9 | 100 | 1.000 | 1.00 | `luts/c200.cube` |
| Superia X-TRA 400 | v9 | 200 | 0.995 | 0.75 | `luts/superia400.cube` |
| Fujicolor Superia 200 | v9 | 100 | 0.995 | 1.00 | `luts/fujicolorsuperia200.cube` |

七卷训练后统一按 5.2 微调（实测值，31 张数码样片，数码原图 C 13.14 / 反差 22.81）：

| 胶卷 | g | a | 反差 | 相对数码 C | 相对数码反差 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Portra 160 | 1.09 | −0.28 | 20.21 | −0.19 | −2.60 |
| Portra 400 | 1.22 | −0.15 | 20.81 | +0.75 | −2.00 |
| Gold 200 | 1.11 | −0.01 | 21.96 | +1.06 | −0.85 |
| Fujicolor C200 | 1.07 | +0.14 | 22.11 | +1.36 | −0.70 |
| Fujicolor Superia 200 | 1.08 | +0.59 | 22.31 | +1.65 | −0.50 |
| Superia X-TRA 400 | 1.01 | +0.62 | 22.51 | +2.35 | −0.30 |
| Velvia 50 | 1.20 | +0.95 | 24.29 | +4.60 | +1.48 |

序关系检查 0 违反：饱和 160 < 400 < Gold 200 < C200 < Superia 200 < X-TRA 400 < Velvia 50；
反差同序，Velvia 最高。

对比图：`reports/film/portra/portra_sheet.jpg`（两卷 × 四场景），`reports/film/final/final_sheet.jpg`（各厂代表题材总图）。

## 9. 明确不做的事

- **不做天空专用校正。** 试过按蓝天色域分位对齐的方案，但它会把蓝色水面、倒影一起带偏，而且库里的天空样本本身偏暖，标定的目标不可信。天空的表现交给全局 LUT。
- **不做强度放大。** 倍率 λ≥1.5 起画面发青，天空和海变青，只在绿树、土山有收益，不值。
- **不拆分部胶卷。** 一个胶卷一个 LUT，不做分场景或分色相的附加 LUT。
