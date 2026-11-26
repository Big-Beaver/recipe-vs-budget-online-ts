"""analyze_L2 双因素方差分解的数学正确性验证（合成数据，已知答案）。

L2 门控决定 G3~G6 是否放行，其方差分解必须数学正确，否则"配方 vs 数据预算"
的归因会误导整篇论文的主结论。本测试用可解析预测的合成数据验证 5 个性质：

  1. 平衡设计恒等式：ss_budget% + ss_recipe% + ss_inter% = 100%
  2. 纯预算效应（配方间无差异）→ recipe% ≈ 0，budget% ≈ 100
  3. 纯配方效应（预算间无差异）→ budget% ≈ 0，recipe% ≈ 100
  4. 纯交互（两主效应边际均相等）→ inter% ≈ 100
  5. 单元格不足 → 返回 error（不崩、不误判）

用法:
    python scripts/test_analyze_L2.py
"""
from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from scripts.analyze_L2 import two_way_decomposition

FAIL = []


def ck(name: str, cond: bool, detail: str = ""):
    print(f"  [{'OK' if cond else 'FAIL'}] {name}" + (f"  {detail}" if detail else ""))
    if not cond:
        FAIL.append(name)


def synth(budget_eff, recipe_eff, inter=None, n_seed=3, noise=0.0):
    """构造平衡合成数据：cell_mean = 1 + budget_eff[b] + recipe_eff[r] + inter[b,r]。"""
    rng = np.random.default_rng(0)
    vals = {}
    for b in budget_eff:
        for r in recipe_eff:
            mu = 1.0 + budget_eff[b] + recipe_eff[r]
            if inter:
                mu += inter.get((b, r), 0.0)
            vals[(b, r)] = [mu + (rng.normal(scale=noise) if noise else 0.0)
                            for _ in range(n_seed)]
    return vals


print("\n=== 性质1: 平衡设计恒等式 ss_b + ss_r + ss_i = ss_total ===")
d = synth({'p05': 0.5, 'p15': 0.2, 'p25': 0.0}, {'A': 0.3, 'B': 0.0, 'C': -0.3},
          inter={('p05', 'A'): 0.1, ('p25', 'C'): -0.1})
dec = two_way_decomposition(d)
s = dec['ss_budget_pct'] + dec['ss_recipe_pct'] + dec['ss_interaction_pct']
ck("三项方差占比合计=100%", abs(s - 100.0) < 0.5, f"合计={s:.2f}%")

print("\n=== 性质2: 纯预算效应 → recipe%≈0 ===")
d = synth({'p05': 1.0, 'p15': 0.5, 'p25': 0.0}, {'A': 0.0, 'B': 0.0})
dec = two_way_decomposition(d)
ck("预算主导(budget>99%, recipe<0.5%)",
   dec['ss_budget_pct'] > 99 and dec['ss_recipe_pct'] < 0.5,
   f"budget={dec['ss_budget_pct']:.1f}% recipe={dec['ss_recipe_pct']:.3f}%")

print("\n=== 性质3: 纯配方效应 → budget%≈0 ===")
d = synth({'p05': 0.0, 'p15': 0.0, 'p25': 0.0}, {'A': 1.0, 'B': 0.0, 'C': -1.0})
dec = two_way_decomposition(d)
ck("配方主导(recipe>99%, budget<0.5%)",
   dec['ss_recipe_pct'] > 99 and dec['ss_budget_pct'] < 0.5,
   f"recipe={dec['ss_recipe_pct']:.1f}% budget={dec['ss_budget_pct']:.3f}%")

print("\n=== 性质4: 纯交互（边际相等）→ inter% 主导 ===")
d = synth({'p05': 0.0, 'p25': 0.0}, {'A': 0.0, 'B': 0.0},
          inter={('p05', 'A'): 0.5, ('p05', 'B'): -0.5,
                 ('p25', 'A'): -0.5, ('p25', 'B'): 0.5})
dec = two_way_decomposition(d)
ck("交互主导(inter>99%)", dec['ss_interaction_pct'] > 99,
   f"inter={dec['ss_interaction_pct']:.1f}%")

print("\n=== 性质5: 单元格不足 → 返回 error 而非崩溃 ===")
dec = two_way_decomposition({('p05', 'A'): [1.0], ('p05', 'B'): [2.0]})
ck("单元格不足返回 error", "error" in dec, str(dec.get("error", "无error")))

print("\n=== 附加: 含 seed 噪声时主效应仍应主导 ===")
d = synth({'p05': 2.0, 'p25': 0.0}, {'A': 0.0, 'B': 0.0}, n_seed=5, noise=0.05)
dec = two_way_decomposition(d)
ck("强预算效应+噪声下 budget 仍主导", dec['ss_budget_pct'] > 95,
   f"budget={dec['ss_budget_pct']:.1f}%")

print("\n" + "=" * 60)
if FAIL:
    print(f"❌ 失败 {len(FAIL)} 项: {FAIL}")
    sys.exit(1)
print("✅ analyze_L2 方差分解全部数学性质通过 —— L2 门控可信")
print("=" * 60)
