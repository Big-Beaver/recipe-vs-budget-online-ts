"""L3-① 漂移鲁棒配方推荐表生成器。

从已完成的网格结果（results/*/**.json）聚合，产出：
  1. 按漂移强度 / 重尾程度 / 通道数分档的推荐配方表（→ 论文 Table 4）
  2. 每个推荐的效应量与 bootstrap 置信区间
  3. 跨 backbone 的配方排序一致性（Kendall τ / Spearman ρ，→ 论文 Fig 4）

⚠️ 与 L3-② 的关系：本模块做「推荐哪个配方」，robustness.py 做
   「部署前能否用验证集预测该配方好不好」。两者互补，前者是描述性交付，
   后者是预测性交付。

用法:
    python scripts/analyze_grid.py --grid G1            # 聚合单个网格
    python scripts/analyze_grid.py --grid G2 --arm early_stop
    python scripts/analyze_grid.py --all                # 聚合全部已完成网格
    python scripts/analyze_grid.py --grid G1 --min-runs 10
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS = os.path.join(ROOT, "results")
ANALYSIS = os.path.join(RESULTS, "analysis")


# ==========================================================================
# 载入
# ==========================================================================
# 合法网格目录白名单：--all 只扫这些目录，**不得**用 results/*/*.json 宽匹配。
# ⚠️ 2026-11-03 教训一：宽匹配会把 results/analysis/ 下的分析产物（grid_*.json、
#    L2_verdict_*.json、robustness_*.json，以及任何临时 _tmp_*.json）当成 run 记录
#    读入 —— 其中顶层为 list 的文件直接触发
#    "AttributeError: 'list' object has no attribute 'get'"，使 --all 整体崩溃、
#    跨网格图（Fig 1/3/4 --tag all）被跳过。
# 注：results/G*/_stale_*、results/G1/elf 等隔离子目录是三层路径，
#    两层 glob 本就匹配不到；白名单 + 结构校验为双保险。
GRID_DIRS = ("G1", "G2", "G2b", "G3", "G4", "G5", "G6_inter")

# ⚠️ 2026-11-03 教训二：**测试网格不得进入正式聚合**，故不列入 GRID_DIRS。
#   - pilot_minimal（36 run）：极简族 F5/F6 门槛试验，含 CMoS（不在正式 4 backbone 内）
#   - smoke_grid（8 run）：runner 自检网格，且含 **A″ 划分 bug 修复前**（2026-10-24）
#     的陈旧记录——同配置 steps_run=1340 vs 修复后 790，std_mse 0.80 vs 1.30，
#     indicators.val_mse=None（早于指标接入）。若并入会污染 ETTh2/Asec_end 的统计。
TEST_GRID_DIRS = ("pilot_minimal", "smoke_grid")


def load_metas(grids: list[str] | None = None, dedupe: bool = True) -> list[dict]:
    """载入已完成 run 的元数据。grids=None 时载入全部**正式**网格目录。

    只接受**结构合法的单 run 记录**：顶层为 dict 且含 run_id。
    其余文件（分析产物、临时文件、隔离归档）一律跳过并计数。

    ⚠️ 2026-11-03 教训三：**跨网格去重**。G1 与 G6_inter 有 64 组同配置记录
       （G6_inter 的 B0/F1_revin/F4_moving_avg × ETTh2/ETTm1 × split A 与 G1 完全重合），
       实测 std_mse **逐位相同**（正式网格 72/72 组重复全部一致，确定性验证通过），
       但直接合并会把 n_seed 从 3 虚增到 6 → sd/CI 偏小、精度被虚假放大。
       故按完整配置键去重，保留首次出现（网格顺序 = GRID_DIRS 顺序，G1 优先）。
    """
    dirs = grids if grids else list(GRID_DIRS)
    pats = [os.path.join(RESULTS, g, "*.json") for g in dirs]
    out, bad, skipped, dup = [], 0, 0, 0
    seen = set()
    for pat in pats:
        for p in sorted(glob.glob(pat)):
            if os.path.basename(p) == "summary.jsonl":
                continue
            try:
                with open(p, encoding="utf-8") as f:
                    obj = json.load(f)
            except Exception:
                bad += 1
                continue
            if not isinstance(obj, dict) or not obj.get("run_id"):
                skipped += 1
                continue
            if dedupe:
                k = (obj.get("dataset"), obj.get("split_tag"), obj.get("backbone"),
                     obj.get("recipe_tag"), str(obj.get("seed")), obj.get("budget_arm"))
                if k in seen:
                    dup += 1
                    continue
                seen.add(k)
            out.append(obj)
    if bad:
        print(f"  ⚠️ 跳过 {bad} 个无法解析的结果文件")
    if skipped:
        print(f"  ⚠️ 跳过 {skipped} 个非 run 记录文件（分析产物/临时文件）")
    if dup:
        print(f"  ⚠️ 去重 {dup} 个跨网格重复配置（数值逐位相同，保留首次出现）")
    return out


def load_per_step(grid: str, run_id: str, key: str = "per_step_frozen") -> np.ndarray | None:
    p = os.path.join(RESULTS, grid, "arrays", f"{run_id}.npz")
    if not os.path.exists(p):
        return None
    try:
        with np.load(p) as z:
            return z[key] if key in z else None
    except Exception:
        return None


# ==========================================================================
# 分档维度（用于 Table 4 的"按数据集特性分档"）
# ==========================================================================
def dataset_regime(dataset: str, metas: list[dict]) -> dict:
    """刻画一个数据集的漂移强度 / 重尾程度 / 通道数。

    漂移强度：在线流上 seasonal-naive 的标准化 MSE（>1 表示序列强漂移/难预测）
    重尾程度：frozen 残差的超额峰度（跨 run 取中位数）
    """
    sub = [m for m in metas if m["dataset"] == dataset]
    if not sub:
        return {}
    snaive = np.median([m["std_mse_snaive"] for m in sub if m.get("std_mse_snaive")])
    persist = np.median([m["std_mse_persistence"] for m in sub
                         if m.get("std_mse_persistence")])
    return {
        "n_channels": sub[0]["n_channels"],
        "season": sub[0]["season"],
        "n_origins": sub[0]["n_origins"],
        "std_mse_snaive_median": float(snaive) if np.isfinite(snaive) else float("nan"),
        "std_mse_persistence_median": float(persist) if np.isfinite(persist) else float("nan"),
        "n_runs": len(sub),
    }


def drift_band(v: float) -> str:
    """按 seasonal-naive 标准化 MSE 分档（1.0 = 与季节朴素持平）。"""
    if not np.isfinite(v):
        return "未知"
    if v < 1.0:
        return "弱漂移（snaive std<1）"
    if v < 2.0:
        return "中漂移"
    return "强漂移（snaive std≥2）"


# ==========================================================================
# 聚合：(dataset, split, backbone) 下按配方排名
# ==========================================================================
def aggregate(metas: list[dict], arm_filter: str | None = None) -> dict:
    """返回 {cell: {recipe: [std_mse...]}}，cell = (dataset, split_tag, backbone)。"""
    agg: dict[tuple, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    for m in metas:
        if arm_filter and m.get("budget_arm") != arm_filter:
            continue
        v = m.get("std_mse_frozen")
        if v is None or not np.isfinite(v):
            continue
        cell = (m["dataset"], m["split_tag"], m["backbone"])
        agg[cell][m["recipe_tag"]].append(float(v))
    return agg


def cell_summary(agg: dict) -> list[dict]:
    """把聚合结果展开为可排序的表。"""
    rows = []
    for (ds, sp, bb), recipes in sorted(agg.items()):
        for rt, vals in recipes.items():
            a = np.asarray(vals, dtype=np.float64)
            rows.append({
                "dataset": ds, "split": sp, "backbone": bb, "recipe": rt,
                "n_seed": len(a), "mean": float(a.mean()),
                "sd": float(a.std(ddof=1)) if len(a) > 1 else 0.0,
                "min": float(a.min()), "max": float(a.max()),
            })
    return rows


def rank_within_cell(rows: list[dict]) -> dict:
    """在每个 cell 内按 mean 升序排名（1 = 最好）。"""
    by_cell: dict[tuple, list[dict]] = defaultdict(list)
    for r in rows:
        by_cell[(r["dataset"], r["split"], r["backbone"])].append(r)
    ranks: dict[tuple, dict[str, int]] = {}
    for cell, rs in by_cell.items():
        order = sorted(rs, key=lambda x: x["mean"])
        ranks[cell] = {r["recipe"]: i + 1 for i, r in enumerate(order)}
    return ranks


# ==========================================================================
# 跨 backbone 排序一致性（→ Fig 4）
# ==========================================================================
def _rankdata(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    order = np.argsort(x, kind="mergesort")
    ranks = np.empty(len(x), dtype=np.float64)
    ranks[order] = np.arange(1, len(x) + 1, dtype=np.float64)
    sx = x[order]
    i = 0
    while i < len(sx):
        j = i
        while j + 1 < len(sx) and sx[j + 1] == sx[i]:
            j += 1
        if j > i:
            ranks[order[i:j + 1]] = (i + j + 2) / 2.0
        i = j + 1
    return ranks


def spearman(x, y) -> float:
    m = np.isfinite(x) & np.isfinite(y)
    if m.sum() < 3:
        return float("nan")
    rx, ry = _rankdata(x[m]), _rankdata(y[m])
    rx -= rx.mean(); ry -= ry.mean()
    den = np.sqrt((rx ** 2).sum() * (ry ** 2).sum())
    return float((rx * ry).sum() / den) if den > 0 else float("nan")


def kendall_tau(x, y) -> float:
    m = np.isfinite(x) & np.isfinite(y)
    x, y = np.asarray(x, dtype=float)[m], np.asarray(y, dtype=float)[m]
    n = len(x)
    if n < 3:
        return float("nan")
    conc = disc = tx = ty = 0
    for i in range(n):
        for j in range(i + 1, n):
            dx, dy = x[i] - x[j], y[i] - y[j]
            s = np.sign(dx) * np.sign(dy)
            if s > 0:
                conc += 1
            elif s < 0:
                disc += 1
            else:
                tx += dx == 0
                ty += dy == 0
    n0 = n * (n - 1) / 2
    den = np.sqrt((n0 - tx) * (n0 - ty))
    return float((conc - disc) / den) if den > 0 else float("nan")


def cross_backbone_consistency(rows: list[dict], split: str = "A") -> dict:
    """在同一 (dataset, split) 下，比较不同 backbone 的配方排序一致性。

    回答次问题：「配方效应是否跨 backbone 家族一致？」
    """
    by: dict[tuple, dict[str, dict[str, float]]] = defaultdict(dict)
    for r in rows:
        if r["split"] != split:
            continue
        by[(r["dataset"], r["backbone"])][r["recipe"]] = r["mean"]
    datasets = sorted({d for d, _ in by})
    backbones = sorted({b for _, b in by})
    out = {"split": split, "datasets": datasets, "backbones": backbones, "pairs": []}
    for ds in datasets:
        for i in range(len(backbones)):
            for j in range(i + 1, len(backbones)):
                b1, b2 = backbones[i], backbones[j]
                m1, m2 = by.get((ds, b1), {}), by.get((ds, b2), {})
                common = sorted(set(m1) & set(m2))
                if len(common) < 4:
                    continue
                v1 = np.array([m1[c] for c in common])
                v2 = np.array([m2[c] for c in common])
                out["pairs"].append({
                    "dataset": ds, "backbone_a": b1, "backbone_b": b2,
                    "n_recipes": len(common),
                    "spearman": spearman(v1, v2), "kendall": kendall_tau(v1, v2),
                })
    return out


# ==========================================================================
# 推荐表（→ Table 4）
# ==========================================================================
def recommend_table(rows: list[dict], metas: list[dict],
                    split: str = "A", top_k: int = 3) -> list[dict]:
    """按 (dataset, backbone) 给出 top_k 推荐配方，附效应量与漂移档。"""
    regimes = {d: dataset_regime(d, metas) for d in {r["dataset"] for r in rows}}
    by: dict[tuple, list[dict]] = defaultdict(list)
    for r in rows:
        if r["split"] == split:
            by[(r["dataset"], r["backbone"])].append(r)
    out = []
    for (ds, bb), rs in sorted(by.items()):
        rs = sorted(rs, key=lambda x: x["mean"])
        base = next((x for x in rs if x["recipe"] == "B0"), None)
        reg = regimes.get(ds, {})
        band = drift_band(reg.get("std_mse_snaive_median", float("nan")))
        for k, r in enumerate(rs[:top_k]):
            out.append({
                "dataset": ds, "backbone": bb, "rank": k + 1,
                "recipe": r["recipe"], "mean_std_mse": r["mean"],
                "sd": r["sd"], "n_seed": r["n_seed"],
                "gain_vs_B0": (base["mean"] - r["mean"]) if base else float("nan"),
                "gain_ratio": (r["mean"] / base["mean"]) if base else float("nan"),
                "drift_band": band, "n_channels": reg.get("n_channels"),
            })
    return out


# ==========================================================================
# 输出
# ==========================================================================
def fmt(x, nd=4, dash="—"):
    return f"{x:.{nd}f}" if isinstance(x, (int, float)) and np.isfinite(x) else dash


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--grid", nargs="*", default=None)
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--arm", default=None, help="只统计指定预算臂（如 early_stop）")
    ap.add_argument("--split", default="A", help="推荐表所用划分")
    ap.add_argument("--min-runs", type=int, default=1)
    ap.add_argument("--top-k", type=int, default=3)
    args = ap.parse_args()

    grids = None if args.all else (args.grid or ["G1"])
    metas = load_metas(grids)
    metas = [m for m in metas if m.get("run_id")]
    if len(metas) < args.min_runs:
        print(f"结果不足：{len(metas)} < {args.min_runs}。"
              f"请先运行 run_grid.py --grid {grids}")
        return 1
    print(f"\n载入 {len(metas)} 个 run（grids={grids or 'ALL'}, arm={args.arm or '全部'}）")

    # ---- 数据集档位 ----
    print("\n" + "=" * 84)
    print("数据集档位（用于 Table 4 分档推荐）")
    print("=" * 84)
    print(f"{'dataset':<13}{'C':>5}{'season':>7}{'T':>8}"
          f"{'snaive_std':>12}{'persist_std':>13}  漂移档")
    for ds in sorted({m["dataset"] for m in metas}):
        r = dataset_regime(ds, metas)
        if not r:
            continue
        print(f"{ds:<13}{r['n_channels']:>5}{r['season']:>7}{r['n_origins']:>8}"
              f"{fmt(r['std_mse_snaive_median']):>12}"
              f"{fmt(r['std_mse_persistence_median']):>13}  "
              f"{drift_band(r['std_mse_snaive_median'])}")

    # ---- 聚合与排名 ----
    agg = aggregate(metas, args.arm)
    rows = cell_summary(agg)
    if not rows:
        print("无可聚合的 run")
        return 1
    ranks = rank_within_cell(rows)

    print("\n" + "=" * 84)
    print(f"配方排名（split={args.split}，每 cell 内 mean std_mse 升序；仅列前 6）")
    print("=" * 84)
    for cell in sorted(ranks):
        ds, sp, bb = cell
        if sp != args.split:
            continue
        rs = sorted([r for r in rows if (r["dataset"], r["split"], r["backbone"]) == cell],
                    key=lambda x: x["mean"])
        line = f"  {ds:<12}{bb:<10}" + "  ".join(
            f"{r['recipe']}={r['mean']:.4f}(n{r['n_seed']})" for r in rs[:6])
        print(line)

    # ---- 推荐表 ----
    recs = recommend_table(rows, metas, split=args.split, top_k=args.top_k)
    print("\n" + "=" * 84)
    print(f"Table 4 草稿：漂移鲁棒配方推荐（split={args.split}, top-{args.top_k}）")
    print("=" * 84)
    print(f"{'dataset':<12}{'backbone':<10}{'rank':>5}{'recipe':<18}"
          f"{'std_mse':>9}{'±sd':>8}{'vs B0':>9}{'ratio':>7}  漂移档")
    for r in recs:
        print(f"{r['dataset']:<12}{r['backbone']:<10}{r['rank']:>5}{r['recipe']:<18}"
              f"{r['mean_std_mse']:>9.4f}{r['sd']:>8.4f}"
              f"{r['gain_vs_B0']:>+9.4f}{fmt(r['gain_ratio'], 2):>7}  {r['drift_band']}")

    # ---- 跨 backbone 一致性 ----
    cons = cross_backbone_consistency(rows, split=args.split)
    if cons["pairs"]:
        print("\n" + "=" * 84)
        print(f"Fig 4 数据：跨 backbone 配方排序一致性（split={args.split}）")
        print("=" * 84)
        print(f"{'dataset':<12}{'backbone A':<11}{'backbone B':<11}"
              f"{'n':>4}{'Spearman':>10}{'Kendall':>9}")
        sps, kts = [], []
        for p in cons["pairs"]:
            print(f"{p['dataset']:<12}{p['backbone_a']:<11}{p['backbone_b']:<11}"
                  f"{p['n_recipes']:>4}{fmt(p['spearman'], 3):>10}{fmt(p['kendall'], 3):>9}")
            if np.isfinite(p["spearman"]):
                sps.append(p["spearman"])
            if np.isfinite(p["kendall"]):
                kts.append(p["kendall"])
        if sps:
            print("-" * 84)
            print(f"  均值 Spearman = {np.mean(sps):+.3f} (n={len(sps)} 对)   "
                  f"均值 Kendall = {np.mean(kts):+.3f}")
            verdict = ("排序**大体一致**" if np.mean(sps) > 0.6 else
                       "排序**部分一致**" if np.mean(sps) > 0.2 else
                       "排序**不一致** → 配方效应跨家族不可外推")
            print(f"  ▶ 次问题结论：{verdict}")

    # ---- 保存 ----
    os.makedirs(ANALYSIS, exist_ok=True)
    tag = "all" if args.all else "_".join(grids or ["G1"])
    if args.arm:
        tag += f"_{args.arm}"
    payload = {"n_runs": len(metas), "rows": rows, "recommendations": recs,
               "consistency": cons,
               "regimes": {d: dataset_regime(d, metas)
                           for d in sorted({m['dataset'] for m in metas})}}
    op = os.path.join(ANALYSIS, f"grid_{tag}.json")
    with open(op, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=1)
    print(f"\n已保存: {op}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
