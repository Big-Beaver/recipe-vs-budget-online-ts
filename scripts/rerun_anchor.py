"""定点重跑审计锚点（PatchTST only）+ 新增逐行复现锚点。不碰其余 379 个结果。

背景（见 verify_anchor_audit.py / verify_zero_regression.py 的验证结论）：
  · ANCHOR_audit 现有 21 个落盘文件全部失配 —— 它们是 10-24 跑的，而 ANCHOR_audit
    的超参覆盖字段是 10-25 才补进 recipes.py 的，故跑出来的其实是 B0（逐位相同）。
  · 用户决策：双配方并存 + 仅 PatchTST 重跑。
      - ANCHOR_audit      = 审计超参 + 我方架构   → 网格内架构口径一致（超参对照）
      - ANCHOR_audit_repl = 审计超参 + 审计架构   → 逐行复现证据（已验证 -3.0%）
  · DLinear/TSMixer/TimeBase 的 15 个 ANCHOR_audit 文件不重跑（审计方无这些 backbone
    的权威对照值），本脚本只备份不覆盖，留待用户决定归档。

本脚本动作：
  1. 备份将被覆盖的 6 个 ANCHOR_audit/PatchTST 陈旧文件（.json + arrays/.npz）到
     results/G1/_stale_pre_fix/（复制，非移动）。
  2. 重跑 ANCHOR_audit × PatchTST × {ETTh2,ETTm1} × seed{0,1,2}   = 6 run（--force 覆盖）
  3. 新跑 ANCHOR_audit_repl × PatchTST × {ETTh2,ETTm1} × seed{0,1,2} = 6 run（新增）
  4. 每个 run 打印 frozen 并对照审计方权威值；内置口径自检断言。

审计方权威 frozen（run_manifest.csv, method=frozen, delay=24）：
  ETTh2/patchtst  seed0=7.0619 seed1=6.7959 seed2=6.5301  mean=6.7960
  ETTm1/patchtst  seed0=1.1524 seed1=1.1058 seed2=1.1552  mean=1.1378
审计方权威 naive/snaive（用于口径自检，逐位）：
  ETTh2  naive=1.1196 snaive=1.4837   ETTm1  naive=1.8007 snaive=0.9633
"""
from __future__ import annotations
import os, sys, json, shutil, time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import scripts.run_grid as RG

GRID = "G1"
BB = "PatchTST"
DATASETS = ("ETTh2", "ETTm1")
SEEDS = (0, 1, 2)
RECIPES = ("ANCHOR_audit", "ANCHOR_audit_repl")

# 审计方权威值
AUDIT_FROZEN = {
    ("ETTh2", 0): 7.0619, ("ETTh2", 1): 6.7959, ("ETTh2", 2): 6.5301,
    ("ETTm1", 0): 1.1524, ("ETTm1", 1): 1.1058, ("ETTm1", 2): 1.1552,
}
AUDIT_MEAN = {"ETTh2": 6.7960, "ETTm1": 1.1378}
# 口径自检基准（从既有 B0 落盘值取，逐位）
NAIVE = {"ETTh2": 1.1195802688598633, "ETTm1": 1.8006887435913086}
SNAIVE = {"ETTh2": 1.4836550951004028, "ETTm1": 0.9632763266563416}


def stale_dir():
    d = os.path.join(RG.RESULTS_DIR, GRID, "_stale_pre_fix")
    os.makedirs(os.path.join(d, "arrays"), exist_ok=True)
    return d


def backup(ds, recipe, seed):
    """备份将被覆盖的陈旧文件（复制）。返回是否确实备份了。"""
    rid = RG.run_id_of(dict(dataset=ds, split_tag="A", backbone=BB,
                            recipe_tag=recipe, seed=seed))
    mp, ap = RG.result_paths(GRID, rid)
    sd = stale_dir()
    did = False
    for src, dst in ((mp, os.path.join(sd, os.path.basename(mp))),
                     (ap, os.path.join(sd, "arrays", os.path.basename(ap)))):
        if os.path.exists(src):
            shutil.copy2(src, dst); did = True
    return did, rid


def main():
    print("=" * 84)
    print(f"定点重跑  |  grid={GRID}  backbone={BB}  recipes={RECIPES}")
    print(f"           datasets={DATASETS}  seeds={SEEDS}  → 共 {len(DATASETS)*len(SEEDS)*len(RECIPES)} run")
    print("=" * 84)

    # 1. 备份 ANCHOR_audit/PatchTST 的 6 个陈旧文件
    print("\n[1] 备份将被覆盖的陈旧 ANCHOR_audit/PatchTST 文件 →")
    print(f"    {stale_dir()}")
    nb = 0
    for ds in DATASETS:
        for seed in SEEDS:
            did, rid = backup(ds, "ANCHOR_audit", seed)
            if did:
                nb += 1; print(f"    ✓ {rid}")
    print(f"    共备份 {nb} 个 run 的 .json/.npz")

    # 2+3. 重跑 / 新跑
    print("\n[2] 执行 12 个 run（with_rls=True，与 G1 口径一致）")
    results = {}
    for recipe in RECIPES:
        for ds in DATASETS:
            vals = []
            for seed in SEEDS:
                spec = dict(dataset=ds, split_tag="A", backbone=BB,
                            recipe_tag=recipe, seed=seed,
                            budget_arm=None, steps_override=None)
                t0 = time.time()
                payload = RG.execute_run(spec, with_rls=True, rls_cap=None)
                m = payload["meta"]
                RG.save_run(GRID, RG.run_id_of(spec), payload)
                # 口径自检：naive/snaive 必须逐位一致（证明数据/划分/口径未漂移）
                assert abs(m["mse_persistence"] - NAIVE[ds]) < 1e-9, f"naive 漂移 {ds}"
                assert abs(m["mse_snaive"] - SNAIVE[ds]) < 1e-9, f"snaive 漂移 {ds}"
                vals.append(m["mse_frozen"])
                audit = AUDIT_FROZEN[(ds, seed)]
                print(f"    [{recipe}] {ds} seed{seed}: frozen={m['mse_frozen']:.4f} "
                      f"audit={audit:.4f} dev={(m['mse_frozen']/audit-1)*100:+.1f}% | "
                      f"ep={m['epochs_run']} arm={m['budget_arm']} steps={m['steps_run']} "
                      f"npar={m['n_params']} val={m['best_val_loss']:.4f} ({time.time()-t0:.0f}s)")
            results[(recipe, ds)] = vals

    # 4. 汇总对照
    print("\n" + "=" * 84)
    print("汇总：3-seed 均值 vs 审计方权威值")
    print("=" * 84)
    print(f"{'recipe':<22}{'dataset':<10}{'seed0':>9}{'seed1':>9}{'seed2':>9}{'mean':>10}{'audit':>9}{'dev':>9}")
    for recipe in RECIPES:
        for ds in DATASETS:
            v = results[(recipe, ds)]
            mean = sum(v) / len(v)
            aud = AUDIT_MEAN[ds]
            print(f"{recipe:<22}{ds:<10}" + "".join(f"{x:>9.4f}" for x in v) +
                  f"{mean:>10.4f}{aud:>9.4f}{(mean/aud-1)*100:>+8.1f}%")

    print("\n结论判读：")
    print("  · ANCHOR_audit（我方架构）应 ≈ 5.53/1.11 一线，dev 约 -18%/-3% —— 网格内超参对照")
    print("  · ANCHOR_audit_repl（审计架构）应落进 audit±5%，是逐行复现证据")
    print("  · 两者 epochs_run 均应为 20（early_stop arm），证明新超参已生效（非陈旧 B0）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
