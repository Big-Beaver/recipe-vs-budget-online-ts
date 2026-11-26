"""F1 归一化三水平的正确语义实现（供链结束后接入 build_model）。

⚠️ 背景（见进度记录 §2.1b）：build_model 的 v1 实现把 norm 的三水平静默折叠为两水平
   —— nonstationary 与 global_std 在数据侧同效、模型侧也同效，导致 F1_nonstat 是死水平。
   本模块给出三水平**两两可区分、均有明确定义**的实现。

三水平的语义对照（x = lookback 窗口, y = 目标窗口, ŷ = 模型输出，均在 global 标准化空间）：

  global_std   : loss = MSE(ŷ, y)
                 全局固定尺度。数据侧已用 pretrain 统计量标准化。
  revin        : 模型内部对 x 做可逆实例归一化，**ŷ 还原回 global 空间**后再与 y 算 MSE。
                 即 RevIN (Kim et al. 2022) 的标准做法：归一化帮助建模，评估仍在原空间。
  nonstationary: **loss 在 per-instance 尺度下计算**（1/σ_i² 加权），σ_i = x 窗口自身的 std。
                 已验证性质（scripts 内联验证，2026-10-24）：
                   ① 等价于把 ŷ 与 y 同时映射到 instance 空间后算 MSE
                   ② 尺度不变：整窗放大 k 倍，loss 不变
                   ③ 与 global_std、revin 两两不同
                 对应 "non-stationary" 的动机：全局标准化会抹掉实例级的尺度信息，
                 而漂移场景下方差本身随时间变化，用实例尺度作 loss 权重更稳健。

⚠️ **不得**把 nonstationary 实现成"减均值除 std 但不还原输出" —— 那在数学上不自洽：
   ŷ 处于 instance 空间而 y 处于 global 空间，MSE(ŷ, y) 无意义。
"""
from __future__ import annotations

import torch


def instance_scale_weights(x: torch.Tensor, floor: torch.Tensor | None = None,
                           eps: float = 1e-5) -> torch.Tensor:
    """每个 (batch, channel) 的 1/σ_i²，σ_i 为 lookback 窗口的 std。

    x: (B, L, C) → 返回 (B, 1, C)
    floor: (C,) 每通道 σ 下界（通常取 pretrain 段的全局 std）。见
           instance_invariant_loss 的说明——缺它会因近常数窗口爆炸。
    """
    sd = x.std(dim=1, keepdim=True, unbiased=False)
    if floor is not None:
        sd = torch.maximum(sd, floor.to(sd.device).view(1, 1, -1))
    sd = sd.clamp_min(eps)
    return 1.0 / (sd ** 2)


def instance_invariant_loss(pred: torch.Tensor, truth: torch.Tensor,
                            x: torch.Tensor, floor: torch.Tensor | None = None,
                            eps: float = 1e-5) -> torch.Tensor:
    """nonstationary 水平的损失：per-instance 尺度不变的加权 MSE。

    pred, truth: (B, H, C)；x: (B, L, C)（提供 σ_i）
    等价于 MSE((pred−μ_i)/σ_i, (truth−μ_i)/σ_i)。

    ⚠️ **σ 下界（本轮修复）**：早前用固定 `clamp_min(1e-5)`。ETTh2 部分通道的
       lookback 窗口近乎常数（σ≈0），1e-5² 的分母使 loss 爆炸到 ~1e8
       （实测 best_val_loss=292014816），污染 val 曲线与 L3-② 的 val_mse 指标。
       现改为 `floor`（每通道 pretrain 全局 std）作下界 —— 这是 non-stationary
       Transformer (Liu et al., NeurIPS 2022) 的标准做法：实例 σ 不得低于全局 σ。
       对良态窗口（σ_i ≫ 全局 σ）语义不变；仅对近常数窗口封顶。
    """
    mu = x.mean(dim=1, keepdim=True)
    sd = x.std(dim=1, keepdim=True, unbiased=False)
    if floor is not None:
        sd = torch.maximum(sd, floor.to(sd.device).view(1, 1, -1))
    sd = sd.clamp_min(eps)
    pi = (pred - mu) / sd
    ti = (truth - mu) / sd
    return ((pi - ti) ** 2).mean()


def build_loss_fn(norm_mode: str, x: torch.Tensor | None = None,
                  floor: torch.Tensor | None = None):
    """按 F1 水平返回损失闭包。

    norm_mode:
      "global_std" / "none" : 普通 MSE（none 的数据侧为恒等变换）
      "revin"               : 普通 MSE（模型内部已还原，损失仍在 global 空间）
      "nonstationary"       : instance_invariant_loss（需传入 x；floor 强烈建议提供）
    返回 callable(pred, truth) -> scalar tensor
    """
    if norm_mode in ("global_std", "none", "revin"):
        return torch.nn.MSELoss()
    if norm_mode == "nonstationary":
        if x is None:
            raise ValueError("nonstationary 损失需要 lookback 窗口 x 以计算 σ_i")

        def _loss(pred, truth, _x=x, _floor=floor):
            return instance_invariant_loss(pred, truth, _x, floor=_floor)
        return _loss
    raise ValueError(f"未知 norm_mode: {norm_mode}")
