"""算力预估：实测每个 backbone 的单 run 耗时与显存，推算 G1~G5 总时长。

方案的算力核算（3.6 节）是纸面估算，本脚本用真实测量替换它，
并据此判断是否需要调整网格密度或裁剪。

用法:
    python scripts/bench_budget.py [--quick]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import torch

from bpp.configs.recipes import RECIPE_BY_TAG, ALL_RECIPES, APRIME_RECIPE_TAGS, ELEC_RECIPE_TAGS
from bpp.configs.splits import HORIZON, APRIME_FRACS
from bpp.data.series import load_dataset
from scripts.run_grid import execute_run, GRID_BACKBONES, DEVICE

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def bench_one(dataset: str, split_tag: str, backbone: str, recipe_tag: str,
              seed: int = 0, budget_arm: str | None = None,
              with_rls: bool = False) -> dict:
    spec = dict(dataset=dataset, split_tag=split_tag, backbone=backbone,
                recipe_tag=recipe_tag, seed=seed, budget_arm=budget_arm,
                steps_override=None)
    t0 = time.time()
    try:
        payload = execute_run(spec, with_rls=with_rls)
        m = payload["meta"]
        return {"ok": True, "wall": time.time() - t0, "train_s": m["train_seconds"],
                "eval_s": m["eval_seconds"], "mem_mb": m["peak_mem_mb"],
                "params": m["n_params"], "epochs": m["epochs_run"],
                "steps": m["steps_run"], "std_mse": m["std_mse_frozen"]}
    except Exception as e:
        return {"ok": False, "wall": time.time() - t0, "err": f"{type(e).__name__}: {e}"}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true",
                    help="只测 ETTh2（快），跳过 ETTm1 与 electricity 抽样")
    args = ap.parse_args()

    print(f"device={DEVICE} torch={torch.__version__}")
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"显存: {torch.cuda.get_device_properties(0).total_memory/1024**3:.1f} GB\n")

    timings: dict[str, float] = {}
    print("=" * 92)
    print("1. 单 run 耗时实测（ETTh2 / 划分 A / B0 配方 / seed 0 / 不含 RLS）")
    print("=" * 92)
    print(f"{'backbone':<11}{'params':>9}{'train_s':>9}{'eval_s':>8}{'total_s':>9}"
          f"{'mem_MB':>8}{'ep':>4}{'steps':>7}{'std_mse':>9}")
    print("-" * 92)
    for bb in GRID_BACKBONES:
        r = bench_one("ETTh2", "A", bb, "B0")
        if not r["ok"]:
            print(f"{bb:<11} FAILED: {r['err']}")
            continue
        timings[bb] = r["wall"]
        print(f"{bb:<11}{r['params']:>9,}{r['train_s']:>9.1f}{r['eval_s']:>8.1f}"
              f"{r['wall']:>9.1f}{r['mem_mb']:>8.0f}{r['epochs']:>4}{r['steps']:>7}"
              f"{r['std_mse']:>9.4f}")

    # ETTm1 数据量大 4 倍（69680 vs 17420），耗时需单独测
    print("\n" + "=" * 92)
    print("2. ETTm1 单 run 耗时（在线流 48752，约为 ETTh2 的 4 倍）")
    print("=" * 92)
    timings_m1 = {}
    for bb in GRID_BACKBONES:
        r = bench_one("ETTm1", "A", bb, "B0")
        if r["ok"]:
            timings_m1[bb] = r["wall"]
            print(f"{bb:<11}{r['train_s']:>9.1f}s train{r['eval_s']:>8.1f}s eval"
                  f"{r['wall']:>9.1f}s total{r['mem_mb']:>8.0f}MB")
        else:
            print(f"{bb:<11} FAILED: {r['err']}")
        if args.quick and bb == "DLinear":
            print("  (--quick: 仅测 DLinear)")
            break

    # electricity 宽流抽样
    if not args.quick:
        print("\n" + "=" * 92)
        print("3. electricity（C=321）单 run 耗时 —— G5 最大开销项")
        print("=" * 92)
        timings_elec = {}
        for bb in ("DLinear", "PatchTST"):
            r = bench_one("electricity", "A", bb, "B0", with_rls=False)
            if r["ok"]:
                timings_elec[bb] = r["wall"]
                print(f"{bb:<11}{r['train_s']:>9.1f}s train{r['eval_s']:>8.1f}s eval"
                      f"{r['wall']:>9.1f}s total{r['mem_mb']:>8.0f}MB  "
                      f"std_mse={r['std_mse']:.4f}")
            else:
                print(f"{bb:<11} FAILED: {r['err']}")
    else:
        timings_elec = {}

    # ---- 推算各网格 ----
    print("\n" + "=" * 92)
    print("4. 网格总时长推算（基于实测单 run 耗时）")
    print("=" * 92)
    n_recipe = len(ALL_RECIPES)              # 17
    n_aprime_recipe = len(APRIME_RECIPE_TAGS)  # 6
    n_elec_recipe = len(ELEC_RECIPE_TAGS)    # 6

    def est(per_ds: dict, backbones, n_r, n_ds_keys, n_seed, n_arm=1, label=""):
        tot = 0.0
        for bb in backbones:
            for dsk in n_ds_keys:
                t = per_ds.get(dsk, {}).get(bb)
                if t is None:
                    continue
                tot += t * n_r * n_seed * n_arm
        print(f"  {label:<46s} {tot/3600:>7.1f} GPU·h")
        return tot

    per_etth2 = {bb: t for bb, t in timings.items()}
    per_ettm1 = {bb: t for bb, t in timings_m1.items()}
    both = {"ETTh2": per_etth2, "ETTm1": per_ettm1}

    total = 0.0
    total += est(both, GRID_BACKBONES, n_recipe, ("ETTh2", "ETTm1"), 3, 1,
                 f"G1 划分A 全因子 ({n_recipe}配方×4bb×2ds×3seed = {n_recipe*4*2*3})")
    total += est(both, GRID_BACKBONES, n_aprime_recipe, ("ETTh2", "ETTm1"), 3, 3,
                 f"G2 A'预算梯度 (6配方×3档×4bb×2ds×3seed×3臂 = {6*3*4*2*3*3})")
    # G2b：B0 × 3 位置 × 4 backbone × 2 数据集 × 3 seed（单配方，故 n_r=1，臂数=3位置）
    total += est(both, GRID_BACKBONES, 1, ("ETTh2", "ETTm1"), 3, 3,
                 f"G2b A''近因性 (1配方×3位置×4bb×2ds×3seed = {3*4*2*3})")
    total += est({"ETTh2": per_etth2}, GRID_BACKBONES, n_recipe, ("ETTh2",), 3, 1,
                 f"G3-a 划分B ETTh2 ({n_recipe}配方×4bb×3seed = {n_recipe*4*3})")
    total += est({"ETTm1": per_ettm1}, GRID_BACKBONES, n_recipe, ("ETTm1",), 1, 1,
                 f"G3-b 划分B ETTm1 ({n_recipe}配方×4bb×1seed = {n_recipe*4})")
    # weather(21 通道, 52696 行) 规模介于 ETTh2 与 ETTm1 之间，按 ETTm1 保守估
    total += est({"ETTm1": per_ettm1}, GRID_BACKBONES, n_recipe, ("ETTm1",), 1, 1,
                 f"G4 weather ({n_recipe}配方×4bb×1seed，按ETTm1规模保守估)")
    if timings_elec:
        tot_elec = sum(timings_elec.get(bb, 0) for bb in ("DLinear", "PatchTST")) \
            * n_elec_recipe * 2
        print(f"  {'G5 electricity 抽样 (6配方×2bb×2seed = 24)':<46s} "
              f"{tot_elec/3600:>7.1f} GPU·h")
        total += tot_elec
    else:
        print(f"  {'G5 electricity 抽样':<46s} {'未测':>7s}")

    print("-" * 92)
    print(f"  {'名义总计':<46s} {total/3600:>7.1f} GPU·h")
    print(f"  {'留 1.5× 余量（调试/重跑/失败重启）':<44s} {total*1.5/3600:>7.1f} GPU·h")
    print(f"  {'折算连续运行天数':<46s} {total*1.5/3600/24:>7.1f} 天")

    print("\n" + "=" * 92)
    print("5. 与方案 3.6 节的纸面估算对照")
    print("=" * 92)
    print(f"  方案纸面估算: 1,464 次运行 / 名义 ~107 GPU·h / 留余量 ~150 GPU·h / 4~7 天")
    print(f"  本次实测推算: 名义 {total/3600:.1f} GPU·h / 留余量 {total*1.5/3600:.1f} GPU·h")
    ratio = (total / 3600) / 107.0
    print(f"  实测 / 纸面 = {ratio:.2f}×")
    if ratio > 2.0:
        print("  ⚠️ 实测显著超出纸面估算 → 需按裁剪优先级压缩（先砍 L3-③、weather、")
        print("     electricity 抽样降为 F1 单因子），或降低 G2 的臂数（fixed_steps 最贵）")
    elif ratio < 0.5:
        print("  ✅ 实测显著低于纸面估算 → 时间有余量，可考虑补 F1×F4 交互实验或加 seed")
    else:
        print("  ✅ 实测与纸面估算同量级 → 方案排期成立")

    # 保存
    out = {"timings_ETTh2": timings, "timings_ETTm1": timings_m1,
           "timings_electricity": timings_elec,
           "total_nominal_gpuh": round(total / 3600, 2),
           "total_with_margin_gpuh": round(total * 1.5 / 3600, 2),
           "ratio_vs_paper": round(ratio, 3),
           "device": DEVICE, "torch": torch.__version__,
           "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"}
    os.makedirs(os.path.join(ROOT, "results", "analysis"), exist_ok=True)
    op = os.path.join(ROOT, "results", "analysis", "bench_budget.json")
    with open(op, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print(f"\n已保存: {op}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
