# -*- coding: utf-8 -*-
"""绝对精度附表数据（回应第十轮建议 2）。

目的：Table 3 报告的是 std_mse = mse_frozen / mse_snaive，读者无法判断模型绝对
表现好坏。本表给 raw MSE 与两个参照比，覆盖 Table 3 的全部 cell。

口径：
  - split A（主矩阵），G1 为 ETTh2/ETTm1（3 seeds）、G4 为 weather（1 seed）、
    G5 为 electricity（2 seeds）
  - 每 cell 报 B0（baseline）与 rank-1 推荐配方的 raw MSE 均值 ± sd
  - 参照比：mse_frozen/mse_snaive（= std_mse，与 Table 3 同）
            mse_frozen/mse_persistence（对朴素持续性预测）
  - 落盘 results/analysis/absolute_accuracy.json
"""
import glob
import json
import os
import statistics as st
from collections import defaultdict

ANALYSIS = os.path.join("results", "analysis")
DATASETS = ["ETTh2", "ETTm1", "weather", "electricity"]
BBS = ["DLinear", "PatchTST", "TSMixer", "TimeBase"]

# Table 4 的 rank-1 推荐配方（逐 cell）
RECOMMEND = {
    ("ETTh2", "DLinear"): "F1_revin",
    ("ETTh2", "PatchTST"): "F4_trend_seasonal",
    ("ETTh2", "TSMixer"): "F4_trend_seasonal",
    ("ETTh2", "TimeBase"): "F1_revin",
    ("ETTm1", "DLinear"): "F2_L192",
    ("ETTm1", "PatchTST"): "F2_L336",
    ("ETTm1", "TSMixer"): "F4_trend_seasonal",
    ("ETTm1", "TimeBase"): "F2_L192",
}

runs = defaultdict(lambda: defaultdict(list))
for g in ["G1", "G4", "G5"]:
    for f in glob.glob(f"results/{g}/*.json"):
        d = json.load(open(f, encoding="utf-8"))
        if d.get("split_tag") != "A":
            continue
        if d["recipe_tag"] in ("ANCHOR_tslib", "ANCHOR_audit_repl"):
            continue
        key = (d["dataset"], d["backbone"], d["recipe_tag"])
        runs[key]["mse_frozen"].append(d.get("mse_frozen"))
        runs[key]["mse_snaive"].append(d.get("mse_snaive"))
        runs[key]["mse_persistence"].append(d.get("mse_persistence"))
        runs[key]["std_mse_frozen"].append(d.get("std_mse_frozen"))


def msd(vals):
    v = [x for x in vals if isinstance(x, (int, float))]
    if not v:
        return None, None
    return st.mean(v), (st.stdev(v) if len(v) > 1 else 0.0)


out = {"note": "Absolute (unstandardized) MSE under split A; Table 3 reports the "
               "standardized ratio only. B0 = baseline recipe; recommended = "
               "rank-1 recipe of Table 4 (sampled grids have no recommendation).",
       "cells": []}

for ds in DATASETS:
    bbs = BBS if ds in ("ETTh2", "ETTm1") else (BBS if ds == "weather" else ["DLinear", "PatchTST"])
    for bb in bbs:
        rec = RECOMMEND.get((ds, bb))
        for role, rt in [("B0", "B0"), ("recommended", rec)] if rec else [("B0", "B0")]:
            key = (ds, bb, rt)
            if key not in runs:
                continue
            r = runs[key]
            mf, sf = msd(r["mse_frozen"])
            ms, _ = msd(r["mse_snaive"])
            mp, _ = msd(r["mse_persistence"])
            sm, _ = msd(r["std_mse_frozen"])
            n = len([x for x in r["mse_frozen"] if isinstance(x, (int, float))])
            out["cells"].append({
                "dataset": ds, "backbone": bb, "recipe": rt, "role": role,
                "n_seed": n,
                "mse_frozen_mean": round(mf, 4), "mse_frozen_sd": round(sf, 4),
                "mse_snaive": round(ms, 4), "mse_persistence": round(mp, 4),
                "ratio_vs_snaive": round(mf / ms, 3) if ms else None,
                "ratio_vs_persistence": round(mf / mp, 3) if mp else None,
                "std_mse_frozen": round(sm, 3),
            })

os.makedirs(ANALYSIS, exist_ok=True)
with open(os.path.join(ANALYSIS, "absolute_accuracy.json"), "w", encoding="utf-8") as f:
    json.dump(out, f, ensure_ascii=False, indent=1)

print(f"cells: {len(out['cells'])}")
print(f"{'dataset':12s} {'backbone':9s} {'role':12s} {'recipe':20s} {'n':>2s} {'MSE':>9s} {'±sd':>7s} "
      f"{'s-naive':>8s} {'persist':>8s} {'MSE/snaive':>10s} {'MSE/persist':>11s}")
for c in out["cells"]:
    print(f"{c['dataset']:12s} {c['backbone']:9s} {c['role']:12s} {c['recipe']:20s} "
          f"{c['n_seed']:2d} {c['mse_frozen_mean']:9.4f} {c['mse_frozen_sd']:7.4f} "
          f"{c['mse_snaive']:8.4f} {c['mse_persistence']:8.4f} "
          f"{c['ratio_vs_snaive']:10.3f} {c['ratio_vs_persistence']:11.3f}")

# 汇总：各数据集有多少 cell 优于 s-naive / 优于 persistence
print("\n=== 汇总（B0 行）===")
for ds in DATASETS:
    b0 = [c for c in out["cells"] if c["dataset"] == ds and c["role"] == "B0"]
    if not b0:
        continue
    nb = sum(1 for c in b0 if c["ratio_vs_snaive"] < 1.0)
    np_ = sum(1 for c in b0 if c["ratio_vs_persistence"] < 1.0)
    print(f"  {ds:12s} cells={len(b0)}  优于s-naive={nb}  优于persistence={np_}  "
          f"MSE中位={st.median([c['mse_frozen_mean'] for c in b0]):.4f}")
