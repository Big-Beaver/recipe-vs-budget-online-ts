"""fixed-step 臂记忆化计数（回应第十轮外审 M-5）。

对每个 (dataset, backbone, tier) 组，取 baseline B0 在 early_stop 与
fixed_steps 两臂下的 val_curve（results/G2/arrays/*.npz），按两条准则
判定 fixed_steps 是否进入记忆化：

  A) argmin 准则：多数种子的验证损失最小值出现在训练进度 < 80% 处；
  B) 末端上翘准则：多数种子的末端验证损失 > 最小值 * 1.05。

输出每档（5/15/25%）的 (命中, 总数) 计数，即 §5.2 与 Fig 2b caption 引用的
区间（argmin 准则 8/8·7/8·4/8，末端准则 5/8·4/8·2/8，故正文区间
5--8 / 4--7 / 2--4 of 8 cells）的来源。

用法:
    python scripts/memorization_counts.py
"""
from __future__ import annotations

import glob
import os
import sys
from collections import defaultdict

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TIERS = ["Aprime_p05", "Aprime_p15", "Aprime_p25"]


def load_curves():
    curves = defaultdict(dict)  # (ds, bb, tier) -> {arm: [seed curves]}
    for p in sorted(glob.glob(os.path.join(ROOT, "results", "G2", "arrays", "*.npz"))):
        parts = os.path.basename(p)[:-4].split("__")
        if len(parts) != 6:
            continue
        ds, tier, bb, rec, _seed, arm = parts
        if rec != "B0" or arm not in ("early_stop", "fixed_steps"):
            continue
        with np.load(p) as z:
            if "val_curve" not in z:
                continue
            c = np.asarray(z["val_curve"], dtype=float)
        if len(c) < 3:
            continue
        curves[(ds, bb, tier)].setdefault(arm, []).append(c)
    return curves


def crit_argmin(fs, frac=0.8):
    k = sum(1 for c in fs if np.argmin(c) / max(len(c) - 1, 1) < frac)
    return k * 2 > len(fs)


def crit_upturn(fs, mult=1.05):
    k = sum(1 for c in fs if c[-1] > mult * c.min())
    return k * 2 > len(fs)


def main() -> int:
    curves = load_curves()
    cells = sorted(k for k in curves if "fixed_steps" in curves[k])
    print(f"含 fixed_steps 曲线的 (dataset, backbone, tier) 组: {len(cells)}")
    for name, fn in [("argmin<80% (majority)", crit_argmin),
                     ("end>1.05*min (majority)", crit_upturn)]:
        line = []
        for tier in TIERS:
            hit = sum(1 for k in cells if k[2] == tier and fn(curves[k]["fixed_steps"]))
            tot = sum(1 for k in cells if k[2] == tier)
            line.append(f"{tier}: {hit}/{tot}")
        print(f"  {name:26s} " + "  ".join(line))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
