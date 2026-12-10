# 胶片与数码参考照片

最终数据集。训练清单 `manifest_v8.csv`：664 张，7 部胶卷 + 数码。

- `photos/`：进入过清单的图片，按胶卷分目录。
- `reserve/`：未能并入清单的独有图片（补拍剩余、候选池），只作存档，不参与训练。
- `manifest_v4.csv`：策展输入池（1027 张）。改策展规则时从它重跑 `src/fuji_curate.py`。
- `sources.csv`、`source_evidence.jsonl`：出处与逐图证据。

## 胶卷

Portra 400、Portra 160、Velvia 50、Gold 200、Fujicolor C200、Superia X-TRA 400、Fujicolor Superia 200。

`FUJICOLOR 100` 不支持。`Fujifilm 200` 与 `Fujicolor C200` 同卷，已合并。

## 字段

`path` 相对本目录；`domain` 数码或胶片；`style` 胶卷；`split` train/val/test 按作者组划分；`category` 四大题材；`scene6` 六分类场景（人物/天空/海洋/绿树/绿山/土山）；`setting` 光照档；`group` 作者组。

训练方法与验证流程见仓库根目录 [TRAINING.md](../../TRAINING.md)。
