"""验证脚本（临时，不写 results/）：ANCHOR_audit 在 ETTh2/PatchTST 上能否复现审计方 frozen。

审计方权威数字（run_manifest.csv, method=frozen, delay=24, ETTh2/patchtst）：
    seed0=7.0619  seed1=6.7959  seed2=6.5301   mean=6.7960

对照锚点（同 manifest，ETTh2）：
    naive   = 1.1196      <- 我方 mse_persistence = 1.1195802688598633  ✓逐位一致
    snaive  = 1.4837      <- 我方 mse_snaive      = 1.4836550951004028  ✓逐位一致
  => 数据加载 / 标准化 / 划分 / origin 集合 / MSE 口径 已与审计方完全对齐，
     唯一剩余变量是「模型本身」。

本脚本测两组，每组 3 seed：
  cfg1 = 我方 PatchTST 架构  + ANCHOR_audit 超参（现 recipes.py 定义，n_heads=8 等）
  cfg2 = 审计方 notebook 内联 PatchTST 原样（n_patches=11 / pos=zeros / dropout=0.1
         / 无 embedding dropout / relu 默认）+ ANCHOR_audit 超参

结论判据：若 cfg2 的 3-seed 均值落进 [6.5, 7.1] 且逐 seed 接近，
则 ANCHOR_audit 应改走 cfg2 架构，方可称 faithful reimplementation。
"""
from __future__ import annotations
import os, sys, json, time
import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import scripts.run_grid as RG
from bpp.models import backbones as BK
from bpp.configs.recipes import RECIPE_BY_TAG

DS, BB, SPLIT = "ETTh2", "PatchTST", "A"
SEEDS = (0, 1, 2)
AUDIT_FROZEN = {0: 7.0619, 1: 6.7959, 2: 6.5301}
AUDIT_MEAN = 6.7960


# --------------------------------------------------------------------------
# 审计方 notebook 第 239~254 行的内联 PatchTST，原样照抄（仅加注释）
# --------------------------------------------------------------------------
class AuditPatchTST(nn.Module):
    """rls_delay_tta_full_run.ipynb, cell 'class PatchTST' (lines 239-254), verbatim."""

    def __init__(self, lookback: int, horizon: int, n_channels: int,
                 patch_len: int = 16, stride: int = 8, d_model: int = 128,
                 n_heads: int = 8, e_layers: int = 3, dropout: float = 0.1,
                 decomp: str = "none", norm: str = "global_std"):
        super().__init__()
        # 审计方构造签名: __init__(self, L, H, C, patch, stride, d, heads, layers)
        L, H, patch, d, heads, layers = lookback, horizon, patch_len, d_model, n_heads, e_layers
        self.patch, self.stride = patch, stride
        n_p = (L - patch) // stride + 1          # <-- 11（无 padding），我方为 12
        self.embed = nn.Linear(patch, d)
        self.pos = nn.Parameter(torch.zeros(1, n_p, d))   # <-- zeros，我方 randn*0.02
        enc = nn.TransformerEncoderLayer(d, heads, 4 * d, dropout=dropout,
                                        batch_first=True, norm_first=True)
        # ^ dropout=0.1（我方 0.2），未传 activation → PyTorch 默认 relu（我方写死 gelu）
        self.enc = nn.TransformerEncoder(enc, layers)
        self.head = nn.Linear(n_p * d, H)

    def forward(self, x):                        # [B, L, C] -> [B, H, C] channel-independent
        B, L, C = x.shape
        xc = x.permute(0, 2, 1).reshape(B * C, L)
        p = xc.unfold(-1, self.patch, self.stride)
        h = self.enc(self.embed(p) + self.pos).flatten(1)   # <-- 无 embedding dropout
        return self.head(h).reshape(B, C, -1).permute(0, 2, 1)


BK.BACKBONES["AuditPatchTST"] = AuditPatchTST


def run_one(backbone_name: str, seed: int, recipe) -> dict:
    spec = dict(dataset=DS, split_tag=SPLIT, backbone=backbone_name,
                recipe_tag=recipe.tag, seed=seed,
                budget_arm=None, steps_override=None)
    payload = RG.execute_run(spec, with_rls=False, rls_cap=None)
    m = payload["meta"]
    return m


def main() -> int:
    recipe = RECIPE_BY_TAG["ANCHOR_audit"]
    print("=" * 78)
    print("ANCHOR_audit 复现验证  |  ETTh2 / split A / PatchTST / delay=24")
    print("=" * 78)
    print(f"配方生效字段: epochs={recipe.epochs} budget_arm={recipe.budget_arm} "
          f"epoch_cap={recipe.epoch_cap} patience={recipe.patience} lr={recipe.lr} "
          f"sched={recipe.sched} bs={recipe.batch_size} grad_clip={recipe.grad_clip}")
    print(f"架构覆盖:     d_model={recipe.d_model} n_layers={recipe.n_layers} "
          f"n_heads={recipe.n_heads} patch_len={recipe.patch_len} stride={recipe.stride}")
    print(f"\n审计方权威 frozen: " +
          "  ".join(f"s{k}={v}" for k, v in sorted(AUDIT_FROZEN.items())) +
          f"   mean={AUDIT_MEAN}")

    results = {}
    for cfg, bb_name in (("cfg1_ours_arch", "PatchTST"),
                         ("cfg2_audit_arch", "AuditPatchTST")):
        print(f"\n{'-'*78}\n[{cfg}]  backbone={bb_name}\n{'-'*78}")
        per_seed = {}
        for sd in SEEDS:
            t0 = time.time()
            try:
                m = run_one(bb_name, sd, recipe)
            except Exception as e:
                print(f"  seed{sd} FAILED: {type(e).__name__}: {e}")
                per_seed[sd] = None
                continue
            per_seed[sd] = m["mse_frozen"]
            dev = (m["mse_frozen"] / AUDIT_FROZEN[sd] - 1) * 100
            print(f"  seed{sd}: mse_frozen={m['mse_frozen']:.4f}  "
                  f"audit={AUDIT_FROZEN[sd]:.4f}  dev={dev:+.1f}%   "
                  f"| epochs_run={m['epochs_run']} arm={m['budget_arm']} "
                  f"steps={m['steps_run']} n_params={m['n_params']} "
                  f"val={m['best_val_loss']:.4f} train_loss={m['final_train_loss']:.4f} "
                  f"({time.time()-t0:.0f}s)")
            # 口径自检：naive/snaive 必须与审计方逐位一致
            assert abs(m["mse_persistence"] - 1.1195802688598633) < 1e-9, "naive 口径漂移"
            assert abs(m["mse_snaive"] - 1.4836550951004028) < 1e-9, "snaive 口径漂移"
        vals = [v for v in per_seed.values() if v is not None]
        mean = sum(vals) / len(vals) if vals else float("nan")
        results[cfg] = {"per_seed": per_seed, "mean": mean}
        print(f"  >>> {cfg} 3-seed mean = {mean:.4f}   "
              f"(audit {AUDIT_MEAN} , dev {(mean/AUDIT_MEAN-1)*100:+.1f}%)")

    print(f"\n{'='*78}\n汇总\n{'='*78}")
    print(f"{'配置':<20}{'seed0':>10}{'seed1':>10}{'seed2':>10}{'mean':>10}{'vs审计':>12}")
    print(f"{'审计方权威':<20}" +
          "".join(f"{AUDIT_FROZEN[s]:>10.4f}" for s in SEEDS) + f"{AUDIT_MEAN:>10.4f}{'—':>12}")
    for cfg, r in results.items():
        row = "".join(f"{r['per_seed'].get(s) if r['per_seed'].get(s) is not None else float('nan'):>10.4f}"
                      for s in SEEDS)
        print(f"{cfg:<20}{row}{r['mean']:>10.4f}{(r['mean']/AUDIT_MEAN-1)*100:>+11.1f}%")
    print("\n(未写盘：本脚本不调用 save_run，results/G1 保持原状)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
