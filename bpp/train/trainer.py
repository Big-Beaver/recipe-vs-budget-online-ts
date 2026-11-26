"""训练器 —— 支持 F5 的三个预算臂：fixed_epoch / fixed_steps / early_stop。

三个臂的设计意图（《最终方案》3.3 控制二 + 第五轮评审建议 2）：
  fixed_epoch : pretrain 缩小 → 梯度步数同比缩小 → 欠训练侧
  fixed_steps : 保持总梯度步数不变（多轮重复小数据）→ 过拟合侧
  early_stop  : 训练至验证收敛（patience）→ **A' 的主臂**，两侧压力测试的中间基准

⚠️ 低预算档下 fixed_steps 臂会进入记忆化区间（pretrain=5% 时 ETTh2 仅约 871 步
   数据 / 约 751 窗口，要匹配 25% 档的步数需约 50 epoch）。故 fixed_epoch 与
   fixed_steps 之差是「优化预算效应 + 过拟合效应」的**上界**，不是干净隔离；
   每个预算档必须附验证集收敛曲线以直接展示是否进入记忆化区间。
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field

import numpy as np
import torch
import torch.nn as nn

from bpp.configs.recipes import Recipe
from bpp.models.backbones import build_model, count_params

# 单次前向的**序列数**预算。channel-independent 模型会把 (b, L, C) 展开为 b×C 条
# 序列，故批大小必须按 C 缩放，否则宽流数据集（electricity C=321 / traffic C=862）
# 必然 OOM。8192 × 96 × 4B ≈ 3 MB 激活/层，对 12 GB 显存留足余量。
MAX_BATCH_SEQUENCES = 8192


@dataclass
class TrainResult:
    recipe_tag: str
    backbone: str
    split_tag: str
    dataset: str
    seed: int
    budget_arm: str
    epochs_run: int
    steps_run: int
    best_val_loss: float
    final_train_loss: float
    wall_seconds: float
    peak_mem_mb: float
    n_params: int
    val_curve: list[float] = field(default_factory=list)
    train_curve: list[float] = field(default_factory=list)
    converged: bool = False


def set_deterministic(seed: int) -> None:
    """固定所有随机源。

    ⚠️ sm_120 + CUDA 13.0 组合下 cuDNN 非确定性更明显，必须显式关闭 benchmark
    并开启 deterministic，否则无法达到审计方 1e-4 量级的复现精度。
    """
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    # TransformerEncoder 的 attention 走 flash/mem-efficient kernel 时不可确定
    torch.use_deterministic_algorithms(False)   # 保持可用，但已关掉 cudnn.benchmark
    import os
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")


def _loss_fn(recipe: Recipe, floor: torch.Tensor | None = None):
    """返回 criterion(pred, truth, x=None) -> scalar tensor。

    普通损失忽略 x；**F1_nonstationary** 使用 per-instance 尺度不变损失
    （instance_invariant_loss，需 x = lookback 窗口以计算 σ_i）。

    ⚠️ 修复 v1 死水平缺陷（进度记录 §2.1b）：此前 criterion 完全忽略 recipe.norm，
    使 F1_nonstat 与 B0/global_std 逐位相同。现按 norm 切换损失。
    ⚠️ floor：每通道 σ 下界（本轮修复），防止近常数窗口使 loss 爆炸到 ~1e8。
    注：nonstationary 的损失为实例尺度不变的 MSE；当前网格中无
    nonstationary×(mae/huber) 组合，故不与 F3 冲突。
    """
    from bpp.models.norm_variants import instance_invariant_loss
    if recipe.loss == "mse":
        base = nn.MSELoss()
    elif recipe.loss == "mae":
        base = nn.L1Loss()
    elif recipe.loss == "huber":
        base = nn.HuberLoss(delta=recipe.huber_delta)
    else:
        raise ValueError(recipe.loss)

    if recipe.norm == "nonstationary":
        def criterion(pred, truth, x=None):
            if x is None:
                raise ValueError("nonstationary 损失需要 lookback 窗口 x 以计算 σ_i")
            return instance_invariant_loss(pred, truth, x, floor=floor)
        return criterion
    return lambda pred, truth, x=None: base(pred, truth)


def _scheduler(opt, recipe: Recipe, total_steps: int, steps_per_epoch: int):
    if recipe.sched == "constant":
        return None
    if recipe.sched == "cosine":
        return torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(total_steps, 1))
    if recipe.sched == "type1_step":
        # Time-Series-Library 的 type1：lr *= 0.5，每 1 epoch
        return torch.optim.lr_scheduler.StepLR(opt, step_size=1, gamma=0.5)
    raise ValueError(recipe.sched)


def train_model(X_tr: np.ndarray, Y_tr: np.ndarray,
                X_va: np.ndarray, Y_va: np.ndarray,
                recipe: Recipe, backbone: str, n_channels: int,
                seed: int = 0, device: str = "cuda",
                budget_override: str | None = None,
                steps_override: int | None = None,
                season: int = 24) -> tuple[nn.Module, TrainResult]:
    """按配方训练一个 backbone。

    budget_override : 覆盖 recipe.budget_arm（用于 A' 的三臂并列）
    steps_override  : fixed_steps 臂的目标总步数（通常 = 25% 档的 steps_run）
    season          : 数据集周期，供 F4_trend_seasonal 的季节分量取相位

    返回 (训练好的模型, TrainResult)。模型置于 eval() 模式。
    """
    arm = budget_override or recipe.budget_arm
    set_deterministic(seed)

    model = build_model(backbone, recipe, n_channels, season=season).to(device)
    n_params = count_params(model)
    # nonstationary 需每通道 σ 下界（floor）：取训练窗口在 (n,L) 维上的每通道 std。
    # 数据已在 global_std 空间，故正常通道 floor≈1；近常数窗口被 floor 封顶，
    # 避免 1/σ² 爆炸。放在 device 上供损失计算使用。
    floor = None
    if recipe.norm == "nonstationary":
        # X_tr: (n, L, C) → 每通道在所有训练样本与时间步上的 std
        floor = torch.from_numpy(
            X_tr.reshape(-1, X_tr.shape[-1]).std(axis=0).astype("float32")
        ).to(device).clamp_min(1e-5)
    criterion = _loss_fn(recipe, floor=floor)
    opt_cls = torch.optim.SGD if recipe.optim == "sgd" else torch.optim.Adam
    opt = opt_cls(model.parameters(), lr=recipe.lr)

    # ⚠️ 数据常驻 CPU、按批上卡。若一次性搬上 GPU，electricity 的训练窗口
    #    (~18000 × 96 × 321 float32 ≈ 2.2 GB) 加上梯度与激活会挤爆 12 GB。
    Xt = torch.from_numpy(np.ascontiguousarray(X_tr))
    Yt = torch.from_numpy(np.ascontiguousarray(Y_tr))
    Xv = torch.from_numpy(np.ascontiguousarray(X_va)) if len(X_va) else None
    Yv = torch.from_numpy(np.ascontiguousarray(Y_va)) if len(Y_va) else None

    n_tr = len(Xt)
    bs = min(recipe.batch_size, max(n_tr, 1))
    # ⚠️ 宽流 batch 上限（对齐审计方 train_patchtst）：channel-independent 模型把
    #    (b,L,C) 展开为 b×C 条序列，PyTorch 融合注意力在训练态拒绝 B*C > 65535。
    #    electricity(321) / traffic(862) 会触发，故按通道数封顶。
    bs = min(bs, max(8, 65535 // max(n_channels, 1)))
    steps_per_epoch = max(1, (n_tr + bs - 1) // bs)

    # 验证/推理的批大小按**序列数**控制（channel-independent 模型会把
    # (b, L, C) 展开为 b×C 条序列）：electricity 的 val 集若单次前向，
    # 即 1315 × 321 ≈ 42 万条序列 → 必然 OOM。
    v_bs = max(1, int(MAX_BATCH_SEQUENCES // max(n_channels, 1)))

    def _forward_batched(X: torch.Tensor, n_batch: int) -> torch.Tensor:
        outs = []
        for j in range(0, len(X), n_batch):
            xb = X[j:j + n_batch].to(device, non_blocking=True)
            outs.append(model(xb).float().cpu())
        return torch.cat(outs, dim=0) if outs else torch.empty(0)

    if arm == "fixed_steps":
        target_steps = steps_override or (recipe.epochs * steps_per_epoch)
        # 用足够多的 epoch 承载 target_steps
        max_epochs = max(1, math.ceil(target_steps / steps_per_epoch))
    elif arm == "early_stop":
        # 审计方 train_patchtst 为 "20 epochs + patience 3"，故 epoch 上限须可由配方指定；
        # 未指定时用 200，让 F5_earlystop（OFAT 变体）自然收敛。
        max_epochs = recipe.epoch_cap or 200
        target_steps = None
    else:  # fixed_epoch
        max_epochs = recipe.epochs
        target_steps = None

    sched = _scheduler(opt, recipe, target_steps or max_epochs * steps_per_epoch,
                       steps_per_epoch)

    g = torch.Generator(device="cpu").manual_seed(seed)
    best_val, best_state, best_epoch = float("inf"), None, -1
    bad_epochs, steps_run = 0, 0
    val_curve, train_curve = [], []

    t0 = time.time()
    peak_mem = 0.0
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()

    for ep in range(max_epochs):
        model.train()
        perm = torch.randperm(n_tr, generator=g)          # 留在 CPU（数据 CPU 常驻）
        ep_loss, ep_n = 0.0, 0
        for i in range(0, n_tr, bs):
            idx = perm[i:i + bs]
            xb = Xt[idx].to(device, non_blocking=True)     # 按批上卡
            yb = Yt[idx].to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            pred = model(xb)
            loss = criterion(pred, yb, xb)
            loss.backward()
            if recipe.grad_clip is not None:
                torch.nn.utils.clip_grad_norm_(model.parameters(), recipe.grad_clip)
            opt.step()
            if sched is not None and arm == "fixed_steps":
                sched.step()
            ep_loss += float(loss.item()) * len(idx)
            ep_n += len(idx)
            steps_run += 1
            del xb, yb, pred, loss
            if target_steps is not None and steps_run >= target_steps:
                break
        train_loss = ep_loss / max(ep_n, 1)
        train_curve.append(train_loss)
        if sched is not None and arm != "fixed_steps":
            sched.step()

        # 验证（分批前向，避免宽流 val 集单次前向 OOM）
        if Xv is not None and len(Xv):
            model.eval()
            with torch.no_grad():
                pv = _forward_batched(Xv, v_bs)
                vl = float(criterion(pv, Yv, Xv).item())
            del pv
        else:
            vl = train_loss
        val_curve.append(vl)

        if vl < best_val - 1e-6:
            best_val, bad_epochs = vl, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            best_epoch = ep
        else:
            bad_epochs += 1

        if device == "cuda":
            peak_mem = max(peak_mem, torch.cuda.max_memory_allocated() / 1024**2)

        if target_steps is not None and steps_run >= target_steps:
            break
        if arm == "early_stop" and bad_epochs >= recipe.patience:
            break

    # early_stop 臂回滚到最佳权重；其余臂用最终权重
    if arm == "early_stop" and best_state is not None:
        model.load_state_dict(best_state)
    model.eval()

    res = TrainResult(
        recipe_tag=recipe.tag, backbone=backbone, split_tag="", dataset="",
        seed=seed, budget_arm=arm, epochs_run=ep + 1, steps_run=steps_run,
        best_val_loss=best_val, final_train_loss=train_curve[-1] if train_curve else float("nan"),
        wall_seconds=time.time() - t0, peak_mem_mb=peak_mem, n_params=n_params,
        val_curve=val_curve, train_curve=train_curve,
        converged=(arm == "early_stop" and bad_epochs >= recipe.patience),
    )
    return model, res
