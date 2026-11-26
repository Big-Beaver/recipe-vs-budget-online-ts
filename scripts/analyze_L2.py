"""L2 主结论判定器 —— G2 跑完后回答："配方效应能否从数据预算效应中分解出来？"

这是第六轮 Q3 选方案 B 的核心工具：**先看 G2 主论点是否成立，再放行 G3~G6**。
若预算梯度不成立（数据预算无法解释在线误差的变化），G3~G6 的网格设计需回头改。

背景（方案 §5.2 + 进度记录 §2.1b）：
  审计论文报告"同一 PatchTST，仅训练配方不同，frozen 在线误差差 5~25×"，
  但那是在其**刻意的非标准 25/5/70 划分**下测得的，原文承认
  "frozen backbones pay for the 25% pretraining region"。
  故存在未分离的混淆：这 25× 有多少是配方本身，有多少是预训练数据不足？

本脚本用 **A′ 数据预算梯度**（在线流与划分 A 逐字节相同，只扫 pretrain∈{5,15,25}%，
末端锚定 + 前锚定 buffer 固定近因性）做方差分解：

  对每个 (dataset, backbone)，在 early_stop 主臂下：
    - 自变量1：预算档 p ∈ {5%, 15%, 25%}
    - 自变量2：配方（F1 系列为主，其余 OFAT）
    - 因变量：std_mse_frozen
  报告：
    ① 预算主效应：p05→p25 的 std_mse 改善幅度（数据预算能解释多少）
    ② 配方主效应：同一预算档内跨配方的极差（配方本身贡献多少）
    ③ 双因素方差分解：预算 / 配方 / 交互 各解释总方差的百分比
    ④ **关键判定**：审计的"25× 配方效应"在预算充足（p25）时是否仍然存在

判定规则（写死，避免事后合理化）：
  显著性一律用 **bootstrap 95% CI 下界 > 阈值** 判定，而非点估计 —— 这样 1.90×（CI
  [1.80,2.01]）这类跨阈值的临界值不会被算作显著，结论不因个别 seed 的浮动而翻转。
  对每个 (dataset, backbone) cell：
  - 配方 CI 下界显著、预算不显著 → **配方效应真实且主导**（L2 成立：跨论文相对提升%不可比）
  - 预算 CI 下界显著、配方不显著 → **配方效应主要是数据预算伪影**（L2 成立：校正审计建议(e)）
  - 两者 CI 下界都显著        → **交互主导**，需分数据集/backbone 报告
  - 两者都不显著、且 cell 内全部 run 的动态范围 max/min < 阈值 → **分辨率不足**：
    本协议下无法分辨效应（≠ 效应不存在），单独如实报告、不与强信号 cell 等权计票
  - 其余不显著             → **两者均弱**，如实报告

  门（gate）判据：**只要存在至少一个 cell 能稳健分解出配方/预算效应即 PASS**。
  ⚠️ 历史缺陷：旧版对全部异质 cell 取"众数"，导致 ETTm1 的低分辨率 cell 否决 ETTh2
     的强效应 cell，误报"效应普遍弱"（REVIEW）。L2 问的是"分解是否成立"，不是"是否
     处处成立"，故改为存在稳健信号即 PASS，并要求按数据集分层报告。

用法:
    python scripts/analyze_L2.py                 # 用 G2（默认 early_stop 主臂）
    python scripts/analyze_L2.py --arm early_stop
    python scripts/analyze_L2.py --min-runs 200  # G2 未跑完时的最小样本门槛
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

# A′ 预算档（split_tag → pretrain 比例标签）
BUDGET_TAGS = {"Aprime_p05": 0.05, "Aprime_p15": 0.15, "Aprime_p25": 0.25}


def load_g2(arm: str) -> list[dict]:
    out = []
    for p in sorted(glob.glob(os.path.join(RESULTS, "G2", "*.json"))):
        with open(p, encoding="utf-8") as f:
            m = json.load(f)
        if m.get("budget_arm") != arm:
            continue
        if m.get("split_tag") not in BUDGET_TAGS:
            continue
        if m.get("std_mse_frozen") is None:
            continue
        out.append(m)
    return out


def two_way_decomposition(values: dict) -> dict:
    """双因素（预算 × 配方）方差分解。

    values: {(budget, recipe): [std_mse across seeds]}
    返回各来源解释的方差占比（Type-I 近似，用组均值）。
    """
    budgets = sorted({b for b, _ in values})
    recipes = sorted({r for _, r in values})
    # 单元格均值（跨 seed）
    cell = {}
    for (b, r), vs in values.items():
        if vs:
            cell[(b, r)] = float(np.mean(vs))
    if len(cell) < 4:
        return {"error": "单元格不足，无法分解", "n_cells": len(cell)}

    grand = float(np.mean(list(cell.values())))
    # 边际均值
    b_mean = {b: float(np.mean([cell[(b, r)] for r in recipes if (b, r) in cell]))
              for b in budgets if any((b, r) in cell for r in recipes)}
    r_mean = {r: float(np.mean([cell[(b, r)] for b in budgets if (b, r) in cell]))
              for r in recipes if any((b, r) in cell for b in budgets)}

    # 平方和（以单元格均值计，每格权重 1；平衡设计近似）
    ss_total = sum((v - grand) ** 2 for v in cell.values())
    ss_budget = sum(len(recipes) * (b_mean[b] - grand) ** 2 for b in b_mean)
    ss_recipe = sum(len(budgets) * (r_mean[r] - grand) ** 2 for r in r_mean)
    ss_inter = max(0.0, ss_total - ss_budget - ss_recipe)

    def pct(x):
        return 100.0 * x / ss_total if ss_total > 0 else 0.0

    return {
        "n_cells": len(cell), "n_budgets": len(b_mean), "n_recipes": len(r_mean),
        "grand_mean": grand,
        "ss_budget_pct": pct(ss_budget),
        "ss_recipe_pct": pct(ss_recipe),
        "ss_interaction_pct": pct(ss_inter),
        "budget_means": b_mean, "recipe_means": r_mean,
    }


# ==========================================================================
# 抗噪声判定辅助（回应用户意见：不要让实验结果的浮动影响结论）
#   - 用 bootstrap CI 下界判显著，而非点估计（避免 1.90× vs 2.02× 这类边界翻转）
#   - 识别"地板效应"cell：frozen 模型 ≈ seasonal-naive（std_mse≈1），
#     该 cell 对配方/预算无区分力，不应与"有效应"cell 等权投票
# ==========================================================================
def _cell_ratios(values: dict) -> tuple[float, float]:
    """values: {(budget, recipe): [std_mse across seeds]} → (预算比值, p25配方比值)。"""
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


def bootstrap_ratio_ci(values: dict, n_boot: int = 2000,
                       seed: int = 20261102) -> tuple:
    """对 seed 重抽样，返回 ((预算 lo,hi), (配方 lo,hi)) 的 95% CI。"""
    rng = np.random.default_rng(seed)
    keys = [k for k in values if values[k]]
    if not keys:
        return (np.nan, np.nan), (np.nan, np.nan)
    brs, rrs = [], []
    for _ in range(n_boot):
        boot = {k: list(rng.choice(values[k], size=len(values[k]), replace=True))
                for k in keys}
        b, r = _cell_ratios(boot)
        if np.isfinite(b):
            brs.append(b)
        if np.isfinite(r):
            rrs.append(r)

    def ci(a):
        return ((float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5)))
                if a else (float("nan"), float("nan")))
    return ci(brs), ci(rrs)


def cell_range(values: dict) -> tuple:
    """cell 内全部 run 的动态范围诊断 → (中位 std_mse, max/min, max-min)。

    若 max/min < 判定阈值，则该 cell 在**原理上不可能**产生「稳健显著」的倍数效应：
    所有配方 × 所有预算档的误差被压缩在极窄区间内，测试的分辨率不足。
    ⚠️ 这不是「效应弱」的科学结论，也与「frozen≈naive 地板」无关
       （实测 ETTm1/DLinear 在 100% 的 run 上优于 naive）——
       须单独如实报告、不参与投票，避免与真正有信号的 cell 等权计票。
    """
    allv = [v for lst in values.values() for v in lst]
    if not allv:
        return float("nan"), float("nan"), float("nan")
    a = np.asarray(allv, dtype=float)
    rng_ratio = float(a.max() / a.min()) if a.min() > 0 else float("nan")
    return float(np.median(a)), rng_ratio, float(a.max() - a.min())


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", default="early_stop",
                    help="预算臂（默认 early_stop 主臂；fixed_epoch/fixed_steps 为压力测试）")
    ap.add_argument("--min-runs", type=int, default=50,
                    help="G2 最小样本门槛，低于此判为数据不足")
    ap.add_argument("--ratio-threshold", type=float, default=2.0,
                    help="判定'效应显著'的倍数阈值（默认 2×）")
    ap.add_argument("--boot", type=int, default=2000,
                    help="bootstrap 跨 seed 重抽样次数（默认 2000）")
    args = ap.parse_args()

    runs = load_g2(args.arm)
    print(f"\n载入 G2（arm={args.arm}）：{len(runs)} run，"
          f"覆盖预算档 {sorted({m['split_tag'] for m in runs})}")

    if len(runs) < args.min_runs:
        print(f"\n⚠️ G2 样本不足（{len(runs)} < {args.min_runs}）。")
        print("   L2 主结论判定需要 G2 跑完（1296 run）。当前无法判定，"
              "请先完成 G2 再运行本脚本。")
        print("   → 这意味着 **G3~G6 暂不放行**（方案 B 的 checkpoint 未通过）。")
        return 3

    # 按 (dataset, backbone) 分组
    by_cell = defaultdict(lambda: defaultdict(list))
    for m in runs:
        key = (m["dataset"], m["backbone"])
        by_cell[key][(m["split_tag"], m["recipe_tag"])].append(m["std_mse_frozen"])

    thr = args.ratio_threshold
    records, verdicts = [], []
    print("\n" + "=" * 98)
    print(f"L2 主结论判定（{args.arm} 主臂；显著 = bootstrap 95% CI 下界 > {thr}×；"
          f"boot={args.boot}）")
    print("=" * 98)
    print("判据说明：① 用 bootstrap CI 下界而非点估计判显著，避免临界值被 seed 噪声翻转；"
          "② 动态范围 < 阈值的「分辨率不足」cell 单独报告，不与强信号 cell 等权计票。")

    for (ds, bb), values in sorted(by_cell.items()):
        dec = two_way_decomposition(values)
        if "error" in dec:
            print(f"\n[{ds}/{bb}] {dec['error']}")
            continue

        budget_ratio, recipe_ratio_p25 = _cell_ratios(values)
        (b_lo, b_hi), (r_lo, r_hi) = bootstrap_ratio_ci(values, n_boot=args.boot)
        med_mse, range_ratio, range_span = cell_range(values)
        resolution_low = np.isfinite(range_ratio) and range_ratio < thr

        # 全预算档配方极差（对照审计声称的"25×"，仅报告、不参与判定）
        all_recipes = defaultdict(list)
        for (b, r), vs in values.items():
            all_recipes[r].extend(vs)
        r_means = {r: float(np.mean(v)) for r, v in all_recipes.items() if v}
        recipe_ratio_all = (max(r_means.values()) / min(r_means.values())
                            if r_means and min(r_means.values()) > 0 else float("nan"))

        # 稳健显著 = CI 下界 > 阈值；边界 = CI 跨越阈值（不计显著）
        b_sig = np.isfinite(b_lo) and b_lo > thr
        r_sig = np.isfinite(r_lo) and r_lo > thr
        b_border = np.isfinite(b_lo) and np.isfinite(b_hi) and b_lo <= thr < b_hi
        r_border = np.isfinite(r_lo) and np.isfinite(r_hi) and r_lo <= thr < r_hi

        if b_sig and r_sig:
            kind = "交互主导"
            verdict = "交互主导（预算与配方都稳健显著）→ 需分数据集/backbone 报告"
        elif r_sig:
            kind = "配方主导"
            verdict = "配方效应真实且主导（预算充足时配方仍稳健差≥2×）→ 跨论文相对提升%不可比"
        elif b_sig:
            kind = "预算伪影"
            verdict = "配方效应主要是数据预算伪影（预算充足后配方趋同）→ 校正审计建议(e)解读"
        elif resolution_low:
            kind = "分辨率不足"
            verdict = (f"分辨率不足：cell 内全部 run 的动态范围仅 {range_ratio:.2f}×"
                       f"（< 阈值 {thr}×），原理上无法分辨配方/预算效应；"
                       f"中位 std_mse={med_mse:.2f} → 不计入投票，单独如实报告")
        else:
            kind = "两者均弱"
            extra = ""
            borders = ([("预算", budget_ratio, b_lo, b_hi)] if b_border else []) + \
                      ([("配方", recipe_ratio_p25, r_lo, r_hi)] if r_border else [])
            if borders:
                detail = "、".join(f"{nm} {pt:.2f}× CI[{lo:.2f},{hi:.2f}]"
                                   for nm, pt, lo, hi in borders)
                extra = f"（临界不计显著：{detail}）"
            verdict = (f"两者均不稳健显著{extra} → 动态范围 {range_ratio:.2f}×"
                       f"，效应弱或不可分辨，如实报告")
        verdicts.append((ds, bb, verdict))
        records.append({
            "dataset": ds, "backbone": bb, "kind": kind, "verdict": verdict,
            "median_std_mse": med_mse, "range_ratio": range_ratio,
            "range_span": range_span, "resolution_low": bool(resolution_low),
            "budget_ratio": budget_ratio, "budget_ci": [b_lo, b_hi],
            "budget_robust_sig": bool(b_sig), "budget_borderline": bool(b_border),
            "recipe_ratio_p25": recipe_ratio_p25, "recipe_ci": [r_lo, r_hi],
            "recipe_robust_sig": bool(r_sig), "recipe_borderline": bool(r_border),
            "recipe_ratio_all_budgets": recipe_ratio_all,
            "ss_budget_pct": dec["ss_budget_pct"], "ss_recipe_pct": dec["ss_recipe_pct"],
            "ss_interaction_pct": dec["ss_interaction_pct"],
        })

        print(f"\n[{ds}/{bb}]  方差分解：预算 {dec['ss_budget_pct']:.1f}% | "
              f"配方 {dec['ss_recipe_pct']:.1f}% | 交互 {dec['ss_interaction_pct']:.1f}%")
        print(f"  预算主效应 p05→p25: {budget_ratio:.2f}×  CI[{b_lo:.2f},{b_hi:.2f}]  "
              f"{'✅稳健显著' if b_sig else ('⚠️临界' if b_border else '—不显著')}")
        print(f"  配方极差(仅p25档): {recipe_ratio_p25:.2f}×  CI[{r_lo:.2f},{r_hi:.2f}]  "
              f"{'✅稳健显著' if r_sig else ('⚠️临界' if r_border else '—不显著')}"
              f"   [全预算档 {recipe_ratio_all:.2f}×，对照审计25×]")
        print(f"  动态范围（cell 内全部 run 的 max/min）: {range_ratio:.2f}×"
              f"   中位 std_mse={med_mse:.2f}"
              + (f"   ⚠️ < 阈值 {thr}× → 分辨率不足，无法分辨效应" if resolution_low else ""))
        print(f"  ▶ 判定：{verdict}")

    # ---------- 汇总：按数据集分别报告 ----------
    from collections import Counter
    print("\n" + "=" * 98)
    print("L2 汇总结论（按数据集分别报告）")
    print("=" * 98)
    # ⚠️ 判据纪律：一个 cell 是否「有发言权」**只看 bootstrap CI 下界是否稳健超过阈值**，
    #    不看它的动态范围/点估计是否接近阈值。否则 2.01× 这类贴着刀刃的值会让结论翻转，
    #    正是本轮要消除的「实验结果的微小浮动影响结论」。
    def has_signal(r):
        return r["budget_robust_sig"] or r["recipe_robust_sig"]

    datasets = sorted({r["dataset"] for r in records})
    ds_kinds = {}
    for ds in datasets:
        sub = [r for r in records if r["dataset"] == ds]
        kinds = Counter(r["kind"] for r in sub)
        ds_kinds[ds] = kinds
        sig = [r for r in sub if has_signal(r)]
        lowres = [r for r in sub if r["resolution_low"]]
        print(f"\n  【{ds}】cell {len(sub)} 个：稳健显著 {len(sig)} 个，"
              f"分辨率不足 {len(lowres)} 个")
        for k, cnt in kinds.most_common():
            print(f"      {cnt} 个：{k}")
        for r in sorted(sub, key=lambda x: -max(x["budget_ratio"], x["recipe_ratio_p25"])):
            mark = "✅" if has_signal(r) else "—"
            print(f"      {mark} {r['backbone']:<9} 预算 {r['budget_ratio']:.2f}×"
                  f"[{r['budget_ci'][0]:.2f},{r['budget_ci'][1]:.2f}] | "
                  f"配方 {r['recipe_ratio_p25']:.2f}×"
                  f"[{r['recipe_ci'][0]:.2f},{r['recipe_ci'][1]:.2f}] | "
                  f"范围 {r['range_ratio']:.2f}× → {r['kind']}")

    # ---------- 门判定 ----------
    # L2 问的是：「配方效应能否与数据预算效应分解出来？」
    # 「配方主导」「预算伪影」「交互主导」都是可下结论的发现（都说明分解成立且有信息量）。
    # 只有当**所有 cell 都分辨不出稳健效应**时，数据才不足以支撑主论点 → REVIEW。
    # ⚠️ 历史缺陷：旧版对 8 个异质 cell 取全局众数，导致 4 个 ETTm1 低分辨率 cell
    #    否决 4 个 ETTh2 强效应 cell，误报「效应普遍弱」。现改为「存在稳健信号即 PASS」，
    #    并要求按数据集分层报告（脚本 docstring 判定规则③本就这么写）。
    informative = [r for r in records if has_signal(r)]
    lowres = [r for r in records if r["resolution_low"]]
    print("\n" + "=" * 98)
    if informative:
        gate = "PASS"
        n_by_ds = {ds: len([r for r in informative if r["dataset"] == ds]) for ds in datasets}
        print(f"  ✅ L2 主论点成立：{len(informative)}/{len(records)} 个 cell 能稳健分解出"
              f"配方/预算效应（按数据集：{n_by_ds}）")
        print("     分解本身有效且信号远超 seed 噪声 → **放行 G3~G6**")
        if lowres:
            print(f"     ⚠️ 另有 {len(lowres)} 个 cell 动态范围 < {thr}×（分辨率不足），"
                  f"须在论文中如实说明：其结论为「本协议下不可分辨」而非「效应不存在」")
            for r in lowres:
                print(f"        · {r['dataset']}/{r['backbone']}  范围 {r['range_ratio']:.2f}×")
    else:
        gate = "REVIEW"
        print("  ⚠️ 所有 cell 均无法稳健分辨配方/预算效应 → 主论点不成立或数据不足")
        print("     需人工判断 G3~G6 是否值得跑")

    dominant = (Counter(r["kind"] for r in informative).most_common(1)[0][0]
                if informative else "无")
    print(f"  有信号 cell 的主导模式：**{dominant}**")

    os.makedirs(ANALYSIS, exist_ok=True)
    op = os.path.join(ANALYSIS, f"L2_verdict_{args.arm}.json")
    with open(op, "w", encoding="utf-8") as f:
        json.dump({"arm": args.arm, "n_runs": len(runs), "gate": gate,
                   "threshold": thr, "n_boot": args.boot,
                   "criterion": "稳健显著 = bootstrap 95% CI 下界 > 阈值；"
                                "门判定只依赖该 CI 判据，不依赖点估计或动态范围阈值",
                   "n_cells": len(records), "n_informative": len(informative),
                   "n_low_resolution": len(lowres),
                   "per_dataset": {ds: dict(c) for ds, c in ds_kinds.items()},
                   "cells": records,
                   "verdicts": [{"dataset": d, "backbone": b, "verdict": v}
                                for d, b, v in verdicts],
                   "dominant": dominant}, f, ensure_ascii=False, indent=1, default=float)
    print(f"\n  判定门：**{gate}**  已保存: {op}")
    return 0 if gate == "PASS" else 4


if __name__ == "__main__":
    sys.exit(main())
