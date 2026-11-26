"""G2c（ETTh1 预算梯度）聚合分析 —— 与 analyze_L2 的 _cell_ratios 完全同口径。

口径（与 ETTh2 主结论一致）：
  budget_ratio    = mean(std_mse @ p05, 全 6 配方×3 种子) / mean(std_mse @ p25, 同)
  recipe_ratio_p25 = max(配方种子均值 @ p25) / min(配方种子均值 @ p25)
  CI              = seed-level bootstrap（对每 (tier, recipe) 的 3 个种子重抽样，
                    B=2000，固定 seed，取 2.5/97.5 百分位）——与 analyze_L2 相同。

产物: results/analysis/L2_ETTh1.json
用法: python scripts/analyze_ETTh1_budget.py
"""
from __future__ import annotations

import glob
import json
import os
import sys
from collections import defaultdict

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
G2C = os.path.join(ROOT, "results", "G2c")
ANALYSIS = os.path.join(ROOT, "results", "analysis")
N_BOOT = 2000
BOOT_SEED = 20261102


def cell_ratios(values: dict) -> tuple[float, float]:
    def mean_of(b):
        vs = [v for (bb, _), lst in values.items() if bb == b for v in lst]
        return float(np.mean(vs)) if vs else float("nan")
    p05, p25 = mean_of("Aprime_p05"), mean_of("Aprime_p25")
    br = p05 / p25 if np.isfinite(p05) and np.isfinite(p25) and p25 > 0 else float("nan")
    rec = defaultdict(list)
    for (bb, rr), lst in values.items():
        if bb == "Aprime_p25":
            rec[rr].extend(lst)
    rm = {k: float(np.mean(v)) for k, v in rec.items() if v}
    rr_ = (max(rm.values()) / min(rm.values())
           if rm and min(rm.values()) > 0 else float("nan"))
    return br, rr_


def bootstrap_ci(values: dict) -> tuple[list, list]:
    rng = np.random.default_rng(BOOT_SEED)
    keys = [k for k in values if values[k]]
    brs, rrs = [], []
    for _ in range(N_BOOT):
        boot = {k: list(rng.choice(values[k], size=len(values[k]), replace=True))
                for k in keys}
        b, r = cell_ratios(boot)
        if np.isfinite(b):
            brs.append(b)
        if np.isfinite(r):
            rrs.append(r)
    ci = lambda a: [float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))] if a else [None, None]
    return ci(brs), ci(rrs)


def main() -> int:
    values = defaultdict(lambda: defaultdict(list))  # bb -> (tier, recipe) -> [std_mse]
    n = 0
    for p in sorted(glob.glob(os.path.join(G2C, "*.json"))):
        with open(p, encoding="utf-8") as f:
            d = json.load(f)
        if d.get("budget_arm") != "early_stop" or d.get("std_mse_frozen") is None:
            continue
        values[d["backbone"]][(d["split_tag"], d["recipe_tag"])].append(
            float(d["std_mse_frozen"]))
        n += 1
    print(f"载入 {n} 个 early_stop run")
    out = {"dataset": "ETTh1", "arm": "early_stop", "n_runs": n,
           "caliber": "identical to analyze_L2._cell_ratios (seed-level bootstrap, B=2000)",
           "cells": {}}
    for bb in sorted(values):
        v = dict(values[bb])
        br, rr = cell_ratios(v)
        b_ci, r_ci = bootstrap_ci(v)
        n_tiers = len({k[0] for k in v})
        n_recipes = len({k[1] for k in v})
        n_seeds = sorted({len(lst) for lst in v.values()})
        out["cells"][bb] = {
            "budget_ratio": br, "budget_ci": b_ci,
            "recipe_ratio_p25": rr, "recipe_ci": r_ci,
            "n_tiers": n_tiers, "n_recipes": n_recipes, "n_seeds": n_seeds,
            "budget_sig_2x": bool(b_ci[0] is not None and b_ci[0] > 2.0),
            "recipe_sig_2x": bool(r_ci[0] is not None and r_ci[0] > 2.0),
        }
        print(f"  {bb:9s} budget={br:.2f} CI[{b_ci[0]:.2f},{b_ci[1]:.2f}] "
              f"recipe_p25={rr:.2f} CI[{r_ci[0]:.2f},{r_ci[1]:.2f}] "
              f"tiers={n_tiers} recipes={n_recipes} seeds={n_seeds}")
    path = os.path.join(ANALYSIS, "L2_ETTh1.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print("落盘", path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
