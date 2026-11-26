"""F1_nonstat 修复验证（集成级）—— 决定能否 force 重跑死数据的前置闸门。

背景（进度记录 §2.1b）：v1 的 trainer 把 norm 三水平静默折叠为两水平，
F1_nonstat 与 B0/global_std 逐位相同（死水平），Fig 3 该行全 +0.00。
修复：trainer._loss_fn 对 norm=="nonstationary" 改用 instance_invariant_loss
（per-instance 尺度不变 MSE）；数据侧与评测侧仍在 global_std 空间（保证与 B0 可比）。

判据（全部通过才算修复生效）：
  1. B0 / F1_nonstat / F1_revin / F1_none 四者的 std_mse_frozen 两两不同
     （v1 时 F1_nonstat == B0，必然 FAIL）
  2. F1_nonstat 的评测仍在 global_std 空间：mse_frozen 与 B0 同数量级
     （若误改到 instance 空间，量级会差 σ²，一眼可见）
  3. 同 seed 复跑 F1_nonstat 两次 std_mse 逐位一致（确定性未被破坏）

用法: python scripts/test_f1_nonstat_fix.py
"""
from __future__ import annotations

import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from scripts.run_grid import execute_run, DEVICE

RECIPES = ["B0", "F1_nonstat", "F1_revin", "F1_none"]


def run_one(recipe_tag: str, seed: int = 0) -> dict:
    spec = {
        "dataset": "ETTh2",
        "split_tag": "A",
        "backbone": "DLinear",
        "recipe_tag": recipe_tag,
        "seed": seed,
        "grid": "_test",
    }
    return execute_run(spec, with_rls=False)


def main() -> int:
    print(f"device={DEVICE}  验证 F1_nonstat 修复（ETTh2 / DLinear / split A / seed 0）\n")
    results = {}
    for rt in RECIPES:
        r = run_one(rt)["meta"]
        results[rt] = r
        print(f"  {rt:<14} std_mse_frozen={r['std_mse_frozen']:.6f} "
              f"mse_frozen={r['mse_frozen']:.4f} ep={r['epochs_run']} steps={r['steps_run']}")

    fails = []
    vals = {rt: results[rt]["std_mse_frozen"] for rt in RECIPES}

    print("\n[判据1] 四配方 std_mse_frozen 两两不同")
    for i in range(len(RECIPES)):
        for j in range(i + 1, len(RECIPES)):
            a, b = RECIPES[i], RECIPES[j]
            d = abs(vals[a] - vals[b])
            if d <= 1e-6:
                fails.append(f"  [FAIL] {a} == {b} (both {vals[a]:.6f}) — 仍是死水平！")
            else:
                print(f"  [OK]   {a:<13} vs {b:<13} Δ={d:.6f}")

    print("\n[判据2] F1_nonstat 的 mse_frozen 与 B0 同数量级（评测空间未被误改）")
    b0m, nsm = results["B0"]["mse_frozen"], results["F1_nonstat"]["mse_frozen"]
    ratio = max(b0m, nsm) / max(min(b0m, nsm), 1e-12)
    if ratio >= 100:
        fails.append(f"  [FAIL] mse_frozen 比值 {ratio:.1f}×（>=100），评测空间可能被改到 instance 空间")
    else:
        print(f"  [OK]   B0={b0m:.4f}  F1_nonstat={nsm:.4f}  比值={ratio:.2f}×（<100，同空间）")

    print("\n[判据3] 同 seed 复跑 F1_nonstat 两次 std_mse 逐位一致")
    r1 = run_one("F1_nonstat", seed=0)["meta"]["std_mse_frozen"]
    r2 = run_one("F1_nonstat", seed=0)["meta"]["std_mse_frozen"]
    if abs(r1 - r2) > 1e-9:
        fails.append(f"  [FAIL] 复跑不一致 {r1} vs {r2}")
    else:
        print(f"  [OK]   两次一致 = {r1:.6f}")

    print("\n" + "=" * 62)
    if fails:
        print("❌ F1_nonstat 修复未通过：")
        for f in fails:
            print(f)
        return 1
    print("✅ F1_nonstat 修复验证通过 —— 可以 force 重跑所有 F1_nonstat run")
    print(f"   B0={vals['B0']:.4f} | F1_nonstat={vals['F1_nonstat']:.4f} | "
          f"F1_revin={vals['F1_revin']:.4f} | F1_none={vals['F1_none']:.4f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
