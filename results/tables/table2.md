## Table 2 — 数据集与划分统计（在线流长度 = origins 数；T = origins − horizon）

| dataset | C | season | N | A: pretrain/val/online | A′ p05/p15/p25 pretrain | B: pretrain/val/online |
|---|---|---|---|---|---|---|
| ETTh2 | 7 | 24 | 17420 | 4355/871/12194 | 871/2613/4355 | 8640/2880/5900 |
| ETTm1 | 7 | 96 | 69680 | 17420/3484/48776 | 3484/10452/17420 | 28800/11520/29360 |
| weather | 21 | 144 | 52696 | 13174/2634/36888 | 2634/7904/13174 | 36887/5269/10540 |
| electricity | 321 | 24 | 26304 | 6576/1315/18413 | 1315/3945/6576 | 18412/2631/5261 |

注：A 与 A′ 的 online 段逐字节相同（= N − val_end）；A″ 的 online/val 同 A，仅 pretrain 位置变（front/mid/end 各 15%）。
ETTh2/ETTm1 的 B 划分用 TSLib 按月边界；weather/electricity 用 70/10/20。
