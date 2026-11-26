"""零回归 + 复现锚点等价性验证（临时，不写 results/）。

改动了 PatchTST.__init__（新增 4 个架构开关）。必须证明两件事：

  [T1] 默认路径（开关全默认）逐位不变
       —— 与「改动前的旧构造函数」在同 seed 下参数完全 bit-identical。
          若不成立，则 results/G1 里 379 个既有结果全部作废，必须整网格重跑。

  [T2] 审计方复现路径（ANCHOR_audit_repl 的开关组合）
       —— 与 verify_anchor_audit.py 里逐行照抄的 AuditPatchTST 参数完全 bit-identical。
          若成立，则「通过配方机制跑出的 -3.0%」与「验证脚本手工注入类的 -3.0%」
          是同一个模型，验证结论可安全继承。

判据：所有参数张量 torch.equal()（bit 级）。同时校验 n_params。
"""
from __future__ import annotations
import os, sys
import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from bpp.models.backbones import PatchTST
from bpp.configs.recipes import RECIPE_BY_TAG


# --------------------------------------------------------------------------
# 改动前的旧构造函数（从 git 历史/原始文件逐字重建），作为 T1 的黄金参照
# --------------------------------------------------------------------------
class PatchTST_OLD(nn.Module):
    def __init__(self, lookback, horizon, n_channels,
                 patch_len=16, stride=8, d_model=128,
                 n_heads=16, e_layers=3, dropout=0.2,
                 decomp="none", norm="global_std"):
        super().__init__()
        self.lookback, self.horizon = lookback, horizon
        self.patch_len, self.stride = patch_len, stride
        self.norm = norm
        self.revin = None
        self.decomp = None
        self.n_patches = (lookback - patch_len) // stride + 2
        self.padding = nn.ReplicationPad1d((0, stride))
        self.embed = nn.Linear(patch_len, d_model)
        self.pos = nn.Parameter(torch.randn(1, self.n_patches, d_model) * 0.02)
        self.dropout = nn.Dropout(dropout)
        enc = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=n_heads, dim_feedforward=d_model * 4,
            dropout=dropout, activation="gelu", batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(enc, num_layers=e_layers)
        self.head = nn.Flatten(start_dim=1)
        self.proj = nn.Linear(self.n_patches * d_model, horizon)


# --------------------------------------------------------------------------
# 逐行照抄审计方 notebook 第 239~254 行的内联 PatchTST（与 verify_anchor_audit 同源）
# --------------------------------------------------------------------------
class AuditPatchTST(nn.Module):
    def __init__(self, lookback, horizon, n_channels,
                 patch_len=16, stride=8, d_model=128,
                 n_heads=8, e_layers=3, dropout=0.1):
        super().__init__()
        L, H, patch, d, heads, layers = lookback, horizon, patch_len, d_model, n_heads, e_layers
        self.patch, self.stride = patch, stride
        n_p = (L - patch) // stride + 1
        self.embed = nn.Linear(patch, d)
        self.pos = nn.Parameter(torch.zeros(1, n_p, d))
        enc = nn.TransformerEncoderLayer(d, heads, 4 * d, dropout=dropout,
                                         batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(enc, layers)
        self.head = nn.Linear(n_p * d, H)


def named_params(model):
    return {k: v.detach().clone() for k, v in model.named_parameters()}


def compare(tag, a, b):
    """逐参数 bit 比较。返回 (相同?, 差异清单)。"""
    diffs = []
    keys = set(a) | set(b)
    for k in sorted(keys):
        if k not in a:
            diffs.append(f"{k}: 仅存在于参照"); continue
        if k not in b:
            diffs.append(f"{k}: 仅存在于被测"); continue
        if a[k].shape != b[k].shape:
            diffs.append(f"{k}: shape {tuple(b[k].shape)} != 参照 {tuple(a[k].shape)}")
        elif not torch.equal(a[k], b[k]):
            maxabs = (a[k].float() - b[k].float()).abs().max().item()
            diffs.append(f"{k}: 值不同 maxabs={maxabs:.3e}")
    same = len(diffs) == 0
    print(f"\n[{tag}]  {'✓ BIT-IDENTICAL' if same else '✗ 存在差异'}  "
          f"({len(a)} vs {len(b)} 参数张量)")
    for d in diffs[:60]:
        print(f"    - {d}")
    return same


def build_from_recipe(recipe, seed=123):
    """模拟 build_model 的架构覆盖逻辑，用 recipe 字段构造 PatchTST。"""
    torch.manual_seed(seed)
    kw = dict(lookback=96, horizon=24, n_channels=7,
              patch_len=recipe.patch_len or 16, stride=recipe.stride or 8,
              d_model=recipe.d_model or 128, n_heads=recipe.n_heads or 16,
              e_layers=recipe.n_layers or 3, dropout=recipe.dropout if recipe.dropout is not None else 0.2,
              patch_padding=recipe.patch_padding, pos_init=recipe.pos_init,
              emb_dropout=recipe.emb_dropout, activation=recipe.activation)
    return PatchTST(**kw)


def main():
    ok = True
    print("=" * 78)
    print("T1: 默认路径零回归（开关全默认 vs 改动前旧构造函数）")
    print("=" * 78)
    # ⚠️ 必须在每次构造前重新播种：否则第二个模型吃的是被第一个消耗过的 RNG 流，
    #    比较结果无意义（此前 T1「失败」即源于此，非代码回归）。
    torch.manual_seed(123)
    old = PatchTST_OLD(96, 24, 7)                     # 默认超参
    torch.manual_seed(123)
    new_default = PatchTST(96, 24, 7)                 # 开关全默认
    print(f"  旧构造 n_params={sum(p.numel() for p in old.parameters())}, "
          f"n_patches={old.n_patches}")
    print(f"  新默认 n_params={sum(p.numel() for p in new_default.parameters())}, "
          f"n_patches={new_default.n_patches}")
    ok &= compare("T1 默认路径", named_params(old), named_params(new_default))

    print("\n" + "=" * 78)
    print("T2: 审计复现路径 == 逐行照抄类（经配方机制构造）")
    print("=" * 78)
    rec = RECIPE_BY_TAG["ANCHOR_audit_repl"]
    print(f"  ANCHOR_audit_repl 开关: patch_padding={rec.patch_padding} pos_init={rec.pos_init} "
          f"emb_dropout={rec.emb_dropout} activation={rec.activation} dropout={rec.dropout} "
          f"n_heads={rec.n_heads}")
    via_recipe = build_from_recipe(rec, seed=123)
    torch.manual_seed(123)
    verbatim = AuditPatchTST(96, 24, 7)
    print(f"  经配方构造 n_params={sum(p.numel() for p in via_recipe.parameters())}, "
          f"n_patches={via_recipe.n_patches}")
    print(f"  逐行照抄类 n_params={sum(p.numel() for p in verbatim.parameters())}")
    # 两类参数命名不同（via_recipe 用 encoder/proj，verbatim 用 enc/head），按序对齐比较
    a = list(named_params(via_recipe).values())
    b = list(named_params(verbatim).values())
    print(f"  参数张量数: 配方={len(a)} 照抄={len(b)}")
    if len(a) == len(b):
        shape_ok = all(x.shape == y.shape for x, y in zip(a, b))
        val_ok = all(torch.equal(x, y) for x, y in zip(a, b))
        print(f"  shape 全等: {shape_ok}   值全等(bit): {val_ok}")
        # 打印对应关系供人工核对
        ka = list(named_params(via_recipe).keys()); kb = list(named_params(verbatim).keys())
        for i, (x, y) in enumerate(zip(a, b)):
            flag = "✓" if torch.equal(x, y) else "✗"
            print(f"    {flag} [{i:>2}] {ka[i]:<34} == {kb[i]:<28} {tuple(x.shape)}")
        ok &= shape_ok and val_ok
    else:
        print("  ✗ 参数张量数不等，无法逐位比较")
        ok = False

    print("\n" + "=" * 78)
    if ok:
        print("全部通过：379 个既有结果安全（T1），复现锚点经配方机制 == 逐行照抄类（T2）")
    else:
        print("存在失败项 —— 见上方差异清单，必须先修复再重跑")
    print("=" * 78)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
