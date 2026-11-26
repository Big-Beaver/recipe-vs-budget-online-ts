"""L3-② driver：把网格结果喂进 robustness.evaluate_predictive_power，产出 Table 5 / Fig 5 数据。

研究问题（论文 L3-②）：部署前只有 pretrain + val，能否用**验证集可估指标**
预测该配方在在线流上的 frozen 误差？

⚠️ 方法论核心（第四轮评审修正二，必须遵守）：
  - Baseline-0 = 验证集 MSE 本身。所有指标的 Δρ 与联合回归 ΔR² 都相对它计算。
  - 按漂移强度分层报告：指标价值在强漂移档才成立。

数据来源：results/{grid}/*.json 里每个 run 的 meta["indicators"]（run_grid 落盘时已算好）
目标变量：meta["std_mse_frozen"]（在线 frozen 标准化 MSE）

样本单元：一个 (dataset, split, backbone, recipe, seed) = 一个样本点。
  预测力评估在「同一 (dataset, split, backbone) 下跨 recipe×seed」的池上进行，
  因为 L3-② 要回答的是"给定数据集与模型，选哪个配方"。

用法:
    python scripts/analyze_robustness.py --grid G1
    python scripts/analyze_robustness.py --grid G2 --arm early_stop
    python scripts/analyze_robustness.py --all
    python scripts/analyze_robustness.py --grid G1 --log-target   # 对 target 取 log
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from collections import defaultdict, Counter

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from bpp.eval.robustness import (evaluate_predictive_power, format_verdict_table,
                                 INDICATOR_NAMES)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS = os.path.join(ROOT, "results")
ANALYSIS = os.path.join(RESULTS, "analysis")


def load_metas(grids: list[str] | None) -> list[dict]:
    """载入含 indicators 的 run 记录。grids=None 时载入全部合法网格目录。

    ⚠️ 2026-11-03 加固：原用 results/*/*.json 宽匹配，会把 results/analysis/ 下的
       分析产物当成 run 读入；顶层为 list 的文件触发 AttributeError，却被下方
       `except Exception: pass` **静默吞掉** —— 样本被无声丢弃而不报错，比崩溃更危险。
       现改为目录白名单 + 显式结构校验，并把跳过数打出来。
    """
    import glob
    from scripts.analyze_grid import GRID_DIRS
    dirs = grids if grids else list(GRID_DIRS)
    pats = [os.path.join(RESULTS, g, "*.json") for g in dirs]
    out, skipped, dup = [], 0, 0
    seen = set()
    for pat in pats:
        for p in sorted(glob.glob(pat)):
            if os.path.basename(p) == "summary.jsonl":
                continue
            try:
                with open(p, encoding="utf-8") as f:
                    m = json.load(f)
            except Exception:
                skipped += 1
                continue
            if not isinstance(m, dict) or not m.get("run_id"):
                skipped += 1
                continue
            if not (m.get("indicators") and "val_mse" in m["indicators"]):
                continue
            # ⚠️ 跨网格去重（同 analyze_grid.load_metas）：G1 与 G6_inter 有 64 组
            #    同配置记录（数值逐位相同），直接合并会虚增 n → ΔR²/CI 失真。
            k = (m.get("dataset"), m.get("split_tag"), m.get("backbone"),
                 m.get("recipe_tag"), str(m.get("seed")), m.get("budget_arm"))
            if k in seen:
                dup += 1
                continue
            seen.add(k)
            out.append(m)
    if skipped:
        print(f"  ⚠️ 跳过 {skipped} 个非 run 记录文件（分析产物/临时文件）")
    if dup:
        print(f"  ⚠️ 去重 {dup} 个跨网格重复配置（数值逐位相同，保留首次出现）")
    return out


def drift_strata(metas: list[dict], cell_key, band_map: dict | None = None) -> np.ndarray:
    """把样本映射到漂移档位。

    ⚠️ 必须用**全局**的 cell 档位表（band_map，按全体 cell 的分位数切档），
    而不是用当前池自身的 median —— 后者在 cell 池内是常数，分层永远只有一个档。
    漂移代理 = 该 cell 的 std_mse_snaive 中位数（>1 表示序列相对季节朴素更难）。
    """
    if band_map is None:
        band_map = global_band_map(metas, cell_key)
    return np.array([band_map.get(cell_key(m), 1) for m in metas], dtype=float)


def global_band_map(metas: list[dict], cell_key) -> dict:
    """按全体 cell 的 snaive 标准化 MSE 中位数的三分位数切 弱/中/强 三档。"""
    by_cell = defaultdict(list)
    for m in metas:
        by_cell[cell_key(m)].append(m.get("std_mse_snaive", np.nan))
    med = {}
    for c, vals in by_cell.items():
        v = np.nanmedian(vals) if vals else np.nan
        med[c] = float(v) if np.isfinite(v) else np.nan
    meds = np.array([v for v in med.values() if np.isfinite(v)])
    if len(meds) == 0:
        return {c: 1 for c in med}
    q33, q66 = np.quantile(meds, [1 / 3, 2 / 3])
    # ⚠️ 退化保护：当全体 cell 的代理值几乎相同（如单数据集阶段 snaive 恒为 1.0）
    #    时，三分位切档会把所有 cell 挤到同一档且语义失真；此时统一置为中档，
    #    并在输出中提示"分层暂不具区分度"。
    degenerate = (q66 - q33) < 1e-9 or (meds.max() - meds.min()) < 1e-9
    band = {}
    for c, v in med.items():
        if degenerate or not np.isfinite(v):
            band[c] = 1
        elif v < q33:
            band[c] = 0
        elif v < q66:
            band[c] = 1
        else:
            band[c] = 2
    band["_degenerate"] = 1 if degenerate else 0     # 元信息键，供调用方提示
    return band


def build_matrix(metas: list[dict], log_target: bool) -> tuple[np.ndarray, np.ndarray, list]:
    names = [n for n in INDICATOR_NAMES]
    X = np.array([[m["indicators"].get(n, np.nan) for n in names]
                  for m in metas], dtype=np.float64)
    y = np.array([m["std_mse_frozen"] for m in metas], dtype=np.float64)
    if log_target:
        y = np.log(np.clip(y, 1e-9, None))
    # 剔除整列无有限值的指标。典型：pert_amp_slope —— 它需要模型前向，
    # 而 run_grid 不落盘权重（2000+ run 存权重代价过高），故设计上排除，
    # 在输出中显式声明而非静默丢弃。
    keep = []
    dropped = []
    for j, n in enumerate(names):
        if np.isfinite(X[:, j]).sum() >= max(5, 0.5 * len(metas)):
            keep.append(j)
        else:
            dropped.append(n)
    if dropped:
        print(f"  ⚠️ 剔除整列缺失的指标: {dropped}"
              f"（pert_amp_slope 需模型权重，设计上不落盘，故排除）")
    names = [names[j] for j in keep]
    X = X[:, keep]
    return X, y, names


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--grid", nargs="*", default=None)
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--arm", default=None)
    ap.add_argument("--log-target", action="store_true",
                    help="对在线 MSE 取 log（缓解重尾，常使相关更稳）")
    ap.add_argument("--pool", default="cell", choices=["cell", "backbone", "global"],
                    help="预测力评估的池化粒度")
    args = ap.parse_args()

    grids = None if args.all else (args.grid or ["G1"])
    metas = load_metas(grids)
    if args.arm:
        metas = [m for m in metas if m.get("budget_arm") == args.arm]
    if len(metas) < 10:
        print(f"带 indicators 的 run 仅 {len(metas)} 个（需 ≥10 才有统计意义）。")
        print(f"请先运行: python scripts/run_grid.py --grid {grids}")
        print("（G1 正在后台运行时，等它积累足够 run 后再执行本脚本）")
        return 1

    print(f"\n载入 {len(metas)} 个带 indicators 的 run（grids={grids or 'ALL'}, arm={args.arm or '全部'}）")

    def cell_key(m):
        if args.pool == "global":
            return ("ALL",)
        if args.pool == "backbone":
            return (m["dataset"], m["split_tag"], m["backbone"])
        return (m["dataset"], m["split_tag"], m["backbone"])

    # 分池评估
    pools = defaultdict(list)
    for m in metas:
        pools[cell_key(m)].append(m)
    # ⚠️ 漂移档位必须用全局表，保证跨池可比、且 cell 池内分层不为常数
    band_map = global_band_map(metas, cell_key)
    degenerate = bool(band_map.pop("_degenerate", 0))
    n_bands = Counter(int(band_map[c]) for c in band_map)
    print(f"全局漂移分档（按 cell 的 s-naive std 中位数三分位）: "
          f"弱={n_bands.get(0,0)} 中={n_bands.get(1,0)} 强={n_bands.get(2,0)} cell")
    if degenerate:
        print("  ⚠️ 分层退化：全体 cell 的漂移代理几乎相同（如仅单数据集/单划分），"
              "分层暂不具区分度；待 G1~G5 覆盖多数据集后再解释分层结果")

    all_res = {}
    print("\n" + "=" * 88)
    print(f"L3-② 验证集指标的在线鲁棒性预测力（池化粒度={args.pool}, "
          f"log_target={args.log_target}）")
    print("=" * 88)

    for cell, ms in sorted(pools.items()):
        if len(ms) < 6:
            print(f"\n[{'/'.join(map(str, cell))}] 样本 {len(ms)} < 6，跳过"
                  f"（预测力评估需足够配方数）")
            continue
        X, y, names = build_matrix(ms, args.log_target)
        strat = drift_strata(ms, cell_key, band_map) if args.pool != "global" else None
        res = evaluate_predictive_power(X, y, tuple(names), baseline="val_mse",
                                        strat=strat,
                                        strata_labels=("弱漂移", "中漂移", "强漂移"))
        all_res["/".join(map(str, cell))] = {
            "n": len(ms),
            "verdicts": [v.__dict__ for v in res.get("overall", [])],
            "baseline": res.get("baseline"),
            "by_stratum_n": {k: v["n"] for k, v in res.get("by_stratum", {}).items()},
        }
        print(f"\n### 池 [{'/'.join(map(str, cell))}]  n={len(ms)}")
        print(format_verdict_table(res))

    # ---- 全局汇总：哪些指标跨池稳定有价值 ----
    print("\n" + "=" * 88)
    print("跨池汇总：各指标被判「有价值（增量显著）」的次数")
    print("=" * 88)
    tally = defaultdict(lambda: [0, 0, []])   # name -> [有价值次数, 总池数, ΔR²列表]
    for cell, r in all_res.items():
        for v in r["verdicts"]:
            if v["name"] == "val_mse":
                continue
            tally[v["name"]][1] += 1
            if "有价值" in v["verdict"]:
                tally[v["name"]][0] += 1
            if np.isfinite(v["delta_r2"]):
                tally[v["name"]][2].append(v["delta_r2"])
    print(f"{'指标':<18}{'有价值/总池':>12}{'命中率':>9}{'ΔR²中位':>10}")
    print("-" * 88)
    ranked = sorted(tally.items(), key=lambda kv: -(kv[1][0] / max(kv[1][1], 1)))
    for nm, (hit, tot, dr2s) in ranked:
        rate = hit / tot if tot else 0
        med = float(np.median(dr2s)) if dr2s else float("nan")
        print(f"{nm:<18}{f'{hit}/{tot}':>12}{rate:>9.0%}{med:>10.3f}")

    # 保存
    os.makedirs(ANALYSIS, exist_ok=True)
    tag = "all" if args.all else "_".join(grids or ["G1"])
    if args.arm:
        tag += f"_{args.arm}"
    op = os.path.join(ANALYSIS, f"robustness_{tag}.json")
    with open(op, "w", encoding="utf-8") as f:
        json.dump({"n_runs": len(metas), "pool": args.pool,
                   "log_target": args.log_target, "pools": all_res,
                   "tally": {k: {"hit": v[0], "tot": v[1],
                                 "delta_r2_median": (float(np.median(v[2]))
                                                     if v[2] else None)}
                             for k, v in tally.items()}},
                  f, ensure_ascii=False, indent=1)
    print(f"\n已保存: {op}")

    # 兜底判定（方案 L3-② 的负结论分支）
    any_valuable = any(v[0] > 0 for v in tally.values())
    print("\n" + "=" * 88)
    if any_valuable:
        top = ranked[0]
        print(f"✅ 存在有增量预测力的指标，最强: {top[0]}"
              f"（{top[1][0]}/{top[1][1]} 池命中）→ L3-② 正结论成立")
    else:
        print("⚠️ 无任何指标相对 Baseline-0 有显著增量 → 转 L3-② 负结论："
              "「配方选择无法仅从验证集预测」，需加厚 L3-① 推荐表")
    print("=" * 88)
    return 0


if __name__ == "__main__":
    sys.exit(main())
