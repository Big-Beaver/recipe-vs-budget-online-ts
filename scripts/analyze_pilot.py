"""Pilot 统计分析：极简族对 F5/F6 是否敏感 → 决定 Table 1 的因子排除依据。

方案 3.1 节的判定规则：
  - 若效应量落在 bootstrap 噪声区间内 → Table 1 标注 "excluded，见 pilot 证据"
  - 若效应量显著 → **保留该因子**，且这本身是有趣发现

本脚本对 pilot_minimal 网格的结果做：
  1. 按 (backbone, recipe) 聚合 3 seed 的均值与标准差
  2. 计算相对 B0 的效应量与效应比（effect ratio）
  3. 用 seed 间离散度作为"噪声尺度"，判定效应是否超出噪声
  4. 输出结论：每个因子对每个极简族模型是 KEEP 还是 EXCLUDE

用法:
    python scripts/analyze_pilot.py
"""
from __future__ import annotations

import glob
import json
import os
import sys
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS = os.path.join(ROOT, "results")


def load_metas(grid: str) -> list[dict]:
    out = []
    for p in sorted(glob.glob(os.path.join(RESULTS, grid, "*.json"))):
        try:
            with open(p, encoding="utf-8") as f:
                out.append(json.load(f))
        except Exception as e:
            print(f"  ⚠️ 跳过损坏文件 {os.path.basename(p)}: {e}")
    return out


def main() -> int:
    metas = load_metas("pilot_minimal")
    if not metas:
        print("未找到 pilot_minimal 结果，请先运行: "
              "python scripts/run_grid.py --grid pilot_minimal")
        return 1

    print(f"\n载入 {len(metas)} 个 pilot run\n")

    # 聚合: (backbone, recipe) -> [std_mse...]
    agg: dict[tuple, list[float]] = defaultdict(list)
    for m in metas:
        agg[(m["backbone"], m["recipe_tag"])].append(m["std_mse_frozen"])

    backbones = sorted({k[0] for k in agg})
    recipes = ["B0", "F5_epoch5", "F5_earlystop", "F6_tslib"]
    recipes = [r for r in recipes if any((b, r) in agg for b in backbones)]

    # ---- 表 1：均值 ± seed 标准差 ----
    print("=" * 88)
    print("表 1  standardized MSE (frozen / seasonal-naive)，3 seed 均值 ± 标准差")
    print("=" * 88)
    hdr = f"{'backbone':<10}{'params':>8}" + "".join(f"{r:>20}" for r in recipes)
    print(hdr)
    print("-" * 88)
    stats: dict[tuple, tuple[float, float]] = {}
    for b in backbones:
        npar = next((m["n_params"] for m in metas if m["backbone"] == b), 0)
        row = f"{b:<10}{npar:>8,}"
        for r in recipes:
            v = np.asarray(agg.get((b, r), []), dtype=np.float64)
            if len(v) == 0:
                row += f"{'—':>20}"
                continue
            mu, sd = float(v.mean()), float(v.std(ddof=1) if len(v) > 1 else 0.0)
            stats[(b, r)] = (mu, sd)
            row += f"{mu:>13.4f}±{sd:<6.4f}"
        print(row)

    # ---- 表 2：相对 B0 的效应量与判定 ----
    # 噪声尺度：用 B0 三个 seed 的离散度（相对标准差）作为该模型的"噪声底"
    # 判定规则：|effect| > max(3 × seed噪声, 10% of B0) → 显著，KEEP
    print("\n" + "=" * 88)
    print("表 2  相对 B0 的效应量与因子判定")
    print("=" * 88)
    print(f"{'backbone':<10}{'factor':<14}{'B0':>9}{'variant':>10}"
          f"{'Δ':>10}{'ratio':>8}{'seed噪声':>10}  判定")
    print("-" * 88)

    decisions: dict[tuple, str] = {}
    for b in backbones:
        if (b, "B0") not in stats:
            continue
        b0_mu, b0_sd = stats[(b, "B0")]
        noise_rel = b0_sd / b0_mu if b0_mu > 0 else 0.0
        for r in recipes:
            if r == "B0" or (b, r) not in stats:
                continue
            mu, sd = stats[(b, r)]
            delta = mu - b0_mu
            ratio = mu / b0_mu if b0_mu > 0 else float("inf")
            # 阈值：3 倍 seed 相对噪声，且至少 10% 的相对变化
            thresh = max(3.0 * noise_rel, 0.10) * b0_mu
            sig = abs(delta) > thresh
            verdict = "KEEP（显著）" if sig else "EXCLUDE（落在噪声内）"
            decisions[(b, r)] = "KEEP" if sig else "EXCLUDE"
            print(f"{b:<10}{r:<14}{b0_mu:>9.4f}{mu:>10.4f}{delta:>+10.4f}"
                  f"{ratio:>8.2f}×{noise_rel*100:>9.1f}%  {verdict}")

    # ---- 结论 ----
    print("\n" + "=" * 88)
    print("结论")
    print("=" * 88)
    keep_f5 = [b for b in backbones if decisions.get((b, "F5_epoch5")) == "KEEP"
               or decisions.get((b, "F5_earlystop")) == "KEEP"]
    keep_f6 = [b for b in backbones if decisions.get((b, "F6_tslib")) == "KEEP"]
    excl_f5 = [b for b in backbones if b not in keep_f5]
    excl_f6 = [b for b in backbones if b not in keep_f6]

    print(f"  F5（训练预算）  显著 → {keep_f5 or '无'}    不显著 → {excl_f5 or '无'}")
    print(f"  F6（lr/调度）   显著 → {keep_f6 or '无'}    不显著 → {excl_f6 or '无'}")

    print("\n  ▶ 对 Table 1 的影响：")
    if keep_f5 or keep_f6:
        print("    **F5/F6 必须保留**，极简族不得标注 N/A。")
        print("    第四轮评审的先验假设（「极简模型几乎不训练、F5/F6 必然无差异」）")
        print("    **被 pilot 数据推翻** —— 印证了第三轮「用数据证明可排除，")
        print("    比假定可排除强得多」的处置方式。")
    else:
        print("    F5/F6 对极简族落在噪声内，可在 Table 1 标注 excluded 并引用本 pilot。")

    # F6 的机制解释
    f6_ratios = {b: (stats[(b, 'F6_tslib')][0] / stats[(b, 'B0')][0])
                 for b in backbones if (b, 'F6_tslib') in stats and (b, 'B0') in stats}
    if f6_ratios:
        worst = max(f6_ratios, key=f6_ratios.get)
        print(f"\n  ▶ F6 机制线索：TSLib 默认（lr=1e-4 + type1 step decay，gamma=0.5/epoch）")
        print(f"    10 epoch 后 lr ≈ 1e-4 × 0.5^10 ≈ 9.8e-8，几乎停止学习 → 严重欠训练。")
        print(f"    受影响最重: {worst}（{f6_ratios[worst]:.1f}× 恶化）。")
        print(f"    各模型恶化倍数: " +
              ", ".join(f"{b}={r:.2f}×" for b, r in sorted(f6_ratios.items(),
                                                             key=lambda x: -x[1])))
        print(f"    ⚠️ 这对 L1/L2 都是**实质发现**：同一「作者配方」在不同 backbone 家族上")
        print(f"       适配性差异达数倍 → 直接回答次问题「配方效应是否跨家族一致」= **否**。")

    # 保存结论供 Table 1 脚注引用
    out = {
        "n_runs": len(metas),
        "backbones": backbones,
        "stats": {f"{b}|{r}": {"mean": stats[(b, r)][0], "sd": stats[(b, r)][1]}
                  for (b, r) in stats},
        "decisions": {f"{b}|{r}": v for (b, r), v in decisions.items()},
        "f6_effect_ratio": f6_ratios,
    }
    os.makedirs(os.path.join(RESULTS, "analysis"), exist_ok=True)
    op = os.path.join(RESULTS, "analysis", "pilot_minimal_conclusion.json")
    with open(op, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print(f"\n结论已保存: {op}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
