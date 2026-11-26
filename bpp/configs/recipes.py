"""训练配方定义 —— 18 个配方（B0 + 14 个 OFAT 变体 + 3 个外部锚点）。

OFAT = one-factor-at-a-time：每个变体只相对 B0 改动一个因子，
使单因子效应可归因（代价是只探测到一阶交互，F1×F4 交互需另设）。

B0 刻意对齐 arXiv:2610.12232 的设置（L=96、H=24、pretrain-only standardization、
MSE、global standardization），使其 frozen 数字可与审计 Table 1 直接对照。
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Literal

NormMode = Literal["global_std", "none", "revin", "nonstationary"]
LossKind = Literal["mse", "mae", "huber"]
DecompMode = Literal["none", "trend_seasonal", "moving_avg"]
BudgetArm = Literal["fixed_epoch", "fixed_steps", "early_stop"]


@dataclass(frozen=True)
class Recipe:
    """一个训练配方。字段即因子水平。"""
    tag: str
    # F1 normalization
    norm: NormMode = "global_std"
    # F2 lookback
    lookback: int = 96
    # F3 loss
    loss: LossKind = "mse"
    huber_delta: float = 1.0
    # F4 decomposition
    decomp: DecompMode = "none"
    ma_kernel: int = 25
    # F5 training budget
    epochs: int = 10
    budget_arm: BudgetArm = "fixed_epoch"
    total_steps: int | None = None      # 仅 fixed_steps 臂使用
    patience: int = 3                   # 仅 early_stop 臂使用
    epoch_cap: int | None = None        # early_stop 臂的 epoch 上限；None → trainer 用 200
                                        # ⚠️ 审计方 train_patchtst 为 "20 epochs + patience 3"，
                                        #    ANCHOR_audit 须设 epoch_cap=20 才忠实复现
    # F6 lr / schedule
    lr: float = 1e-3
    sched: Literal["cosine", "constant", "type1_step"] = "cosine"
    # optimiser
    optim: Literal["adam", "sgd"] = "adam"
    batch_size: int = 32
    grad_clip: float | None = 5.0       # None = 不裁剪（审计方 PatchTST 不裁剪）
    # 架构超参覆盖：None = 沿用该 backbone 自身默认值。
    # ⚠️ 必须保持 None 默认：B0 与全部 OFAT 变体依赖各 backbone 的默认架构
    #    （如 TSMixer d_model=64/n_layers=2、PatchTST d_model=128/n_heads=16）。
    #    若在此写死具体值，build_model 会把它传给所有 backbone，
    #    静默改变已落盘 run 的架构口径 → 网格内部不一致。仅锚点配方显式覆盖。
    d_model: int | None = None
    n_layers: int | None = None
    n_heads: int | None = None          # 审计方 PatchTST 用 8（我方默认 16）
    patch_len: int | None = None
    stride: int | None = None
    dropout: float | None = None
    # 架构开关：默认值 == 本仓库既有口径，OFAT 网格全部走默认，不受影响。
    # 仅 ANCHOR_audit_repl 翻转这四项，用以逐行复现审计方 notebook 的内联 PatchTST。
    patch_padding: bool = True      # False → n_patches=11（审计方无 ReplicationPad1d）
    pos_init: str = "randn"         # "zeros" → 审计方位置编码零初始化
    emb_dropout: bool = True        # False → 审计方无 embedding dropout
    activation: str = "gelu"        # "relu" → 审计方未传 activation，走 PyTorch 默认
    # 是否为外部锚点配方
    is_anchor: bool = False
    note: str = ""

    def with_(self, tag: str, **kw) -> "Recipe":
        return replace(self, tag=tag, **kw)


# --------------------------------------------------------------------------
# B0 基线配方
# --------------------------------------------------------------------------
B0 = Recipe(tag="B0", note="baseline，对齐 2610.12232 设置")


# --------------------------------------------------------------------------
# F1 normalization（3 个变体）
# --------------------------------------------------------------------------
F1_NONE = B0.with_("F1_none", norm="none",
                   note="不做任何标准化")
F1_REVIN = B0.with_("F1_revin", norm="revin",
                    note="RevIN：逐实例可逆归一化")
F1_NONSTAT = B0.with_("F1_nonstat", norm="nonstationary",
                      note="non-stationary Transformer 式：减均值除 std（不还原）")

# --------------------------------------------------------------------------
# F2 lookback（3 个变体）
# --------------------------------------------------------------------------
F2_L48 = B0.with_("F2_L48", lookback=48)
F2_L192 = B0.with_("F2_L192", lookback=192)
F2_L336 = B0.with_("F2_L336", lookback=336)

# --------------------------------------------------------------------------
# F3 loss（2 个变体）
# --------------------------------------------------------------------------
F3_MAE = B0.with_("F3_mae", loss="mae",
                   note="审计多处报告 heavy tails 与梯度发散，预期 F3 与之相关")
F3_HUBER = B0.with_("F3_huber", loss="huber")

# --------------------------------------------------------------------------
# F4 decomposition（2 个变体）
# --------------------------------------------------------------------------
F4_TRENDSEASON = B0.with_("F4_trend_seasonal", decomp="trend_seasonal",
                          note="DLinear 式 series decomposition")
F4_MA = B0.with_("F4_moving_avg", decomp="moving_avg",
                 note="Autoformer 式 moving-average decomposition")

# --------------------------------------------------------------------------
# F5 training budget（2 个变体；核心因子，直接连接 L2）
# --------------------------------------------------------------------------
F5_EPOCH5 = B0.with_("F5_epoch5", epochs=5,
                     note="欠训练侧压力测试")
F5_EARLYSTOP = B0.with_("F5_earlystop", budget_arm="early_stop",
                        note="训练至验证收敛（patience=3）——A' 的主臂")

# --------------------------------------------------------------------------
# F6 lr / schedule（1 个变体）
# --------------------------------------------------------------------------
F6_TSLIB = B0.with_("F6_tslib", lr=1e-4, sched="type1_step",
                    note="Time-Series-Library 默认：1e-4 + type1 step decay；"
                         "即「作者配方」的近似锚点")

# --------------------------------------------------------------------------
# 3 个外部锚点配方
# --------------------------------------------------------------------------
ANCHOR_PATCHTST = B0.with_(
    "ANCHOR_patchtst", is_anchor=True,
    lookback=96, epochs=100, lr=1e-4, sched="type1_step",
    batch_size=128, norm="nonstationary",
    note="PatchTST 原文配方（ETTh 设置）",
)
ANCHOR_TSLIB = B0.with_(
    "ANCHOR_tslib", is_anchor=True,
    lookback=96, epochs=10, lr=1e-4, sched="type1_step",
    batch_size=32, norm="global_std",
    note="Time-Series-Library 默认配方",
)
ANCHOR_AUDIT = B0.with_(
    "ANCHOR_audit", is_anchor=True,
    # —— 以下全部取自审计方 config_snapshot.json 的 pt_* 字段 + notebook train_patchtst ——
    epochs=20,                 # pt_epochs
    budget_arm="early_stop",   # notebook: patience=3 早停 + 回滚最佳 val 权重（与 early_stop 臂一致）
    patience=3,
    epoch_cap=20,              # notebook: for ep in range(CFG.pt_epochs) —— 上限即 20
    lr=1e-4,                   # pt_lr
    optim="adam",              # notebook: torch.optim.Adam
    sched="constant",          # notebook 无 lr 调度器
    batch_size=128,            # pt_bs
    grad_clip=None,            # notebook 无梯度裁剪
    norm="global_std",         # notebook 对标准化后的 z 用 mse_loss
    loss="mse",
    decomp="none",
    d_model=128, n_layers=3, n_heads=8,   # pt_d_model / pt_layers / pt_heads(=8，非我方默认16)
    patch_len=16, stride=8,               # pt_patch / pt_stride
    # ⚠️ 架构走本仓库默认（全部开关保持 True/randn/gelu），故本配方 = 「审计方超参 +
    #    我方架构」。实测（ETTh2/PatchTST，3 seed）frozen 均值 5.5268，
    #    对审计方权威值 6.7960 偏差 -18.7%。保留它是为了 OFAT 网格架构口径一致
    #    （其余 16 个配方都用我方架构，单因子可归因）。复现性证据见 ANCHOR_audit_repl。
    note="审计方 2610.12232 训练超参 + 本仓库 PatchTST 架构；"
         "实测 frozen 对审计方权威值偏差 -18.7%，故不构成 bit-exact 复现，"
         "仅用于网格内部架构一致的超参对照（复现性证据见 ANCHOR_audit_repl）",
)

# 审计方架构的逐行复现锚点：超参与 ANCHOR_audit 完全相同，只翻转 4 个架构开关。
# ⚠️ 只注册进 RECIPE_BY_TAG，**不**并入 ALL_RECIPES —— 理由同 F1REV_F4MA：
#    G1 已按 17 配方跑完，并入会让 G3/G4 的配方集合与 G1 不一致。
# 且本配方仅在 PatchTST 家族上有对照意义：审计方 harness 只有 dlinear(闭式 ridge)
# + patchtst 两个 backbone，其 §5.4「训练配方效应」原文即针对 PatchTST。
ANCHOR_AUDIT_REPL = ANCHOR_AUDIT.with_(
    "ANCHOR_audit_repl",
    patch_padding=False,   # notebook 243 行: n_p = (L-patch)//stride + 1 = 11（我方 12）
    pos_init="zeros",      # notebook 245 行: nn.Parameter(torch.zeros(...))（我方 randn*0.02）
    emb_dropout=False,     # notebook 253 行: self.embed(p) + self.pos 后无 dropout
    activation="relu",     # notebook 246 行: 未传 activation → PyTorch 默认 relu（我方 gelu）
    dropout=0.1,           # notebook 246 行: dropout=0.1（我方 0.2）
    note="审计方 2610.12232 训练配方的逐行架构复现（4 处架构开关 + dropout 全部对齐其"
         "notebook 内联 PatchTST）；实测 ETTh2/PatchTST 3-seed frozen 均值 6.5917，"
         "对权威值 6.7960 偏差 -3.0%（残差可归因于 RNG 流不同：审计方用 "
         "np.random.permutation + torch.manual_seed，我方 set_deterministic）",
)

# --------------------------------------------------------------------------
# 汇总
# --------------------------------------------------------------------------
OFAT_VARIANTS = (
    F1_NONE, F1_REVIN, F1_NONSTAT,
    F2_L48, F2_L192, F2_L336,
    F3_MAE, F3_HUBER,
    F4_TRENDSEASON, F4_MA,
    F5_EPOCH5, F5_EARLYSTOP,
    F6_TSLIB,
)
ANCHORS = (ANCHOR_PATCHTST, ANCHOR_TSLIB, ANCHOR_AUDIT)

ALL_RECIPES: tuple[Recipe, ...] = (B0, *OFAT_VARIANTS, *ANCHORS)
RECIPE_BY_TAG: dict[str, Recipe] = {r.tag: r for r in ALL_RECIPES}

# 划分 A' 只跑核心子集（预算梯度实验，见《最终方案》3.6 G2）
APRIME_RECIPE_TAGS = ("B0", "F1_none", "F1_revin", "F1_nonstat",
                      "F5_epoch5", "F5_earlystop")

# electricity 抽样网格（G5）
ELEC_RECIPE_TAGS = ("B0", "F1_none", "F1_revin", "F1_nonstat",
                    "F5_epoch5", "F5_earlystop")

assert len(ALL_RECIPES) == 17, f"配方数应为 17（B0+13 OFAT+3 锚点），实际 {len(ALL_RECIPES)}"
assert len(set(RECIPE_BY_TAG)) == len(ALL_RECIPES), "配方 tag 重复"


# --------------------------------------------------------------------------
# F1×F4 交互补充实验（G6_inter）专用组合
# --------------------------------------------------------------------------
# ⚠️ 只注册进 RECIPE_BY_TAG，**不**并入 ALL_RECIPES：
#    G1 已按 17 配方完成，若并入会使 G3/G4 的配方集合与 G1 不一致。
F1REV_F4MA = B0.with_(
    "F1revin_F4ma", norm="revin", decomp="moving_avg",
    note="G6_inter 专用：RevIN × moving-average 分解的组合（交互项）",
)
INTER_RECIPE_TAGS = ("B0", "F1_revin", "F4_moving_avg", "F1revin_F4ma")
for _r in (F1REV_F4MA, ANCHOR_AUDIT_REPL):
    assert _r.tag not in RECIPE_BY_TAG, f"tag 冲突: {_r.tag}"
    RECIPE_BY_TAG[_r.tag] = _r


def factor_of(tag: str) -> str:
    """把配方 tag 映射回其因子名，供 L1 汇总表使用。"""
    if tag == "B0":
        return "baseline"
    if tag.startswith("ANCHOR_"):
        return "anchor"
    return tag.split("_", 1)[0]
