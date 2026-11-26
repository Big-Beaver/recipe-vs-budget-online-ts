"""L3-② 去重版 driver（回应第十轮外审 M-9）。

与 analyze_robustness.py 的唯一区别：在送入评估前剔除两类不应进入指标池的 run——
  1. 与 F6_tslib 逐位相同的 ANCHOR_tslib run（确定性自检的重复记录，双计会虚增 n）；
  2. ANCHOR_audit_repl run（异实现模型 AuditPatchTST，Table 3 主矩阵已明确剔除）。
其余口径（log target、cell/global 池、全局漂移分档、双判据显著性）与官方脚本逐位一致。

用法:
    python scripts/analyze_robustness_dedup.py            # global + cell 两池
产物:
    results/analysis/robustness_G1_dedup.json
"""
from __future__ import annotations

import json
import os
import sys
from collections import Counter, defaultdict

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from scripts.analyze_robustness import (load_metas, build_matrix, drift_strata,
                                        global_band_map)
from bpp.eval.robustness import evaluate_predictive_power, INDICATOR_NAMES

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ANALYSIS = os.path.join(ROOT, "results", "analysis")

EXCLUDE_RECIPES = {"ANCHOR_tslib", "ANCHOR_audit_repl"}


def main() -> int:
    metas = load_metas(["G1"])
    n0 = len(metas)
    metas = [m for m in metas if m["recipe_tag"] not in EXCLUDE_RECIPES]
    print(f"载入 {n0} run，剔除 {n0 - len(metas)} 个重复/异实现 run，有效 n={len(metas)}")

    def cell_key(m):
        return (m["dataset"], m["split_tag"], m["backbone"])

    band_map = global_band_map(metas, cell_key)
    band_map.pop("_degenerate", 0)

    out = {"n_runs": len(metas), "excluded_recipes": sorted(EXCLUDE_RECIPES),
           "pool": "global+cell (deduplicated)", "log_target": True,
           "pools": {}, "tally": {}}

    # ---- global 池 ----
    X, y, names = build_matrix(metas, True)
    res = evaluate_predictive_power(X, y, tuple(names), baseline="val_mse")
    gp = {}
    for v in res["overall"]:
        gp[v.name] = v.__dict__
    out["pools"]["ALL"] = gp

    # ---- cell 池 ----
    pools = defaultdict(list)
    for m in metas:
        pools[cell_key(m)].append(m)
    tally = defaultdict(lambda: {"hit": 0, "tot": 0, "deltas": []})
    cellres = {}
    for cell, ms in sorted(pools.items()):
        if len(ms) < 6:
            continue
        Xc, yc, nm = build_matrix(ms, True)
        strat = drift_strata(ms, cell_key, band_map)
        r = evaluate_predictive_power(Xc, yc, tuple(nm), baseline="val_mse",
                                      strat=strat,
                                      strata_labels=("弱漂移", "中漂移", "强漂移"))
        key = "/".join(cell)
        cellres[key] = {v.name: v.__dict__ for v in r["overall"]}
        for v in r["overall"]:
            vd = v.__dict__
            if vd["name"] == "val_mse":
                continue
            t = tally[vd["name"]]
            t["tot"] += 1
            t["deltas"].append(vd.get("delta_r2"))
            if "有价值" in vd["verdict"]:
                t["hit"] += 1
    out["pools"].update(cellres)
    for name, t in tally.items():
        d = [x for x in t["deltas"] if x is not None]
        out["tally"][name] = {"hit": t["hit"], "tot": t["tot"],
                              "delta_r2_median": float(np.median(d)) if d else None}

    path = os.path.join(ANALYSIS, "robustness_G1_dedup.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print(f"\n落盘 {path}")
    print(f"{'indicator':16s} {'pooled dR2':>10s} {'within med':>10s} {'sig':>6s}")
    for name in INDICATOR_NAMES:
        if name == "val_mse":
            continue
        g = gp.get(name, {})
        t = out["tally"].get(name, {})
        print(f"{name:16s} {g.get('delta_r2', float('nan')):10.3f} "
              f"{(t.get('delta_r2_median') or float('nan')):10.3f} "
              f"{t.get('hit', 0)}/{t.get('tot', 0)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
