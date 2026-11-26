"""ELF-style corrector（Lee et al., ICML 2025, arXiv:2502.12920）的本仓库复现。

依 arXiv:2610.12232 §2/§5 的描述实现两个变体：
  elf_linear : per-(channel, horizon) 线性预测器，特征为**该通道自身** lookback 窗口
               （L=96，含截距，F=97），用 growing-window OLS 在线拟合。
               ⚠️ 关键性质：**不使用 backbone 的预测** —— 审计原文：
               "it does not use the backbone forecast, so it is identical across backbones"。
  elf_mix    : 将 elf_linear 与 frozen backbone 预测用 **online inverse-error weighter**
               组合，误差记忆为 EW-MSE（β=0.99）。审计原文：其 inverse-error weighting
               会在 elf 自身退化时把控制权交还 frozen 模型（反之亦然）。

延迟语义与 RLS-Bank 一致：origin s 的标签仅在 step s+d 释放。

⚠️ 实现形式（v2 修正，见 §elf_linear 文档）：信息形式累积 S=Σxxᵀ、b=Σxy + ridge 求解，
   等价于 growing-window OLS，免疫协方差形式在 97 维强自相关特征下的 wind-up 爆炸。

复杂度 O(C·H·L²)/step（审计实测 ~7 ms/step on ETT-class），故**仅用于 C≤21 的流**
（ETTh1/h2/m1/m2、weather）；electricity(321)/traffic(862) 不适用。

⚠️ 许可说明：本实现为按公开论文描述的独立复现，未复制任何受许可保护的代码。
"""
from __future__ import annotations

import numpy as np


def _build_features(values: np.ndarray, origins: np.ndarray,
                    lookback: int, horizon: int) -> tuple[np.ndarray, np.ndarray]:
    """构造 (T, C, F) 特征与 (T, H, C) 真值。F = lookback + 1（含截距）。"""
    N = values.shape[0]
    idx = origins[:, None] - lookback + np.arange(lookback)[None, :]
    idx = np.clip(idx, 0, N - 1)
    X = np.empty((len(origins), values.shape[1], lookback + 1), dtype=np.float64)
    X[:, :, :lookback] = np.transpose(values[idx], (0, 2, 1))   # (T,L,C) -> (T,C,L)
    X[:, :, lookback] = 1.0
    tidx = origins[:, None] + np.arange(horizon)[None, :]
    tidx = np.clip(tidx, 0, N - 1)
    Y = values[tidx].astype(np.float64)
    return X, Y


def elf_linear(values: np.ndarray, origins: np.ndarray, lookback: int,
               horizon: int, delay: int, ridge: float = 1e-6,
               resolve_every: int = 1) -> np.ndarray:
    """per-(channel, horizon) 的 growing-window 线性预测器（信息形式 + ridge）。

    ⚠️ **实现形式（v2 修正）**：初版用协方差形式 RLS（P 递推），在 ETTh2 上实测
       MSE≈176（爆炸）。根因是 97 维原始窗口特征**强自相关**：未被激励的方向上
       P 不收缩，微小残差即把 w 吹大 —— 正是审计 §4 警告的 covariance wind-up
       （审计的 RLS-Bank 仅 4 个特征且做了中心化 + trace clip；ELF 有 97 特征）。
       现改为**信息形式**：累积 S = Σ x xᵀ、b = Σ x y，每 resolve_every 个新标签
       批量求解 w = (S + εI)⁻¹ b，ε = ridge × mean(diag(S))。
       数学上与 growing-window OLS 等价（test_elf.py 的 OLS 收敛锚点已验证）。

    返回
    ----
    preds : (T, H, C) float32。**与任何 backbone 无关。**
    """
    C = values.shape[1]
    T = len(origins)
    F = lookback + 1
    X, Y = _build_features(values, origins, lookback, horizon)

    # ⚠️ S 与 h 无关（x 只依赖 (s, c)），故只存 (C, F, F)，在求解时广播到 (C,H,F,F)。
    #    这把每步累积的写量从 C·H·F² 降到 C·F²（ETTm1 上约 24× 提速）。
    S = np.zeros((C, F, F), dtype=np.float64)
    b = np.zeros((C, horizon, F), dtype=np.float64)
    w = np.zeros((C, horizon, F), dtype=np.float64)
    preds = np.zeros((T, horizon, C), dtype=np.float64)
    eye = np.eye(F)

    CH = C * horizon
    next_rel = 0
    pending = 0
    for t in range(T):
        limit = t - delay
        while next_rel <= limit and next_rel < T:
            s = next_rel
            if origins[s] + horizon <= values.shape[0]:
                xs = X[s]                                   # (C, F)
                ys = Y[s].transpose(1, 0)                   # (C, H)
                S += np.einsum('cf,cg->cfg', xs, xs)
                b += np.einsum('cf,ch->chf', xs, ys)
                pending += 1
            next_rel += 1
        if pending >= resolve_every:
            tr = np.einsum('cff->c', S) / F                 # mean diag，(C,)
            eps = ridge * np.maximum(tr, 1e-12)
            Sexp = np.broadcast_to(S[:, None], (C, horizon, F, F)) \
                + eps[:, None, None, None] * eye[None, None]
            w = np.linalg.solve(Sexp.reshape(CH, F, F),
                                b.reshape(CH, F, 1)).squeeze(-1) \
                .reshape(C, horizon, F)
            pending = 0
        preds[t] = np.einsum('chf,cf->hc', w, X[t])
    return preds.astype(np.float32)


def elf_mix(frozen: np.ndarray, values: np.ndarray, origins: np.ndarray,
            lookback: int, horizon: int, delay: int, beta: float = 0.99,
            eps: float = 1e-8, elf_pred: np.ndarray | None = None) -> np.ndarray:
    """elf_linear 与 frozen 的 inverse-error 加权组合（EW-MSE 记忆 β）。

    参数
    ----
    elf_pred : 可选的**预计算** elf_linear 输出 (T, H, C)。
               ⚠️ 不提供时本函数会内部重算 elf_linear —— 其成本为 O(T·C·H·L²)，
               在 ETTm1 上约 10 min/次。事后重放场景必须先算好并缓存 elf_linear，
               再通过本参数传入，使每次调用成本降到加权组合本身（O(T·H·C)）。

    权重 ∝ 1/(EW-MSE + eps)，仅用已释放标签更新误差记忆。
    初始权重 0.5/0.5（无标签信息时的无信息先验）。

    返回 (T, H, C) float32
    """
    elf = elf_pred if elf_pred is not None else \
        elf_linear(values, origins, lookback, horizon, delay)
    if elf_pred is not None and len(elf) != len(frozen):
        raise ValueError(f"elf_pred 长度 {len(elf)} 与 frozen {len(frozen)} 不一致")
    T = frozen.shape[0]
    ew = np.full(2, np.nan)
    wt = np.array([0.5, 0.5])
    out = np.empty((T,) + frozen.shape[1:], dtype=np.float64)
    comps = np.stack([frozen.astype(np.float64), elf.astype(np.float64)],
                     axis=0)                                # (2, T, H, C)

    tidx = origins[:, None] + np.arange(horizon)[None, :]
    tidx = np.clip(tidx, 0, values.shape[0] - 1)
    Y = values[tidx].astype(np.float64)

    next_rel = 0
    for t in range(T):
        limit = t - delay
        while next_rel <= limit and next_rel < T:
            s = next_rel
            if origins[s] + horizon <= values.shape[0]:
                e2 = ((comps[:, s] - Y[s]) ** 2).mean(axis=(1, 2))   # (2,)
                if np.isnan(ew).all():
                    ew = e2.copy()
                else:
                    ew = beta * ew + (1 - beta) * e2
                inv = 1.0 / (ew + eps)
                wt = inv / inv.sum()
            next_rel += 1
        out[t] = wt[0] * frozen[t] + wt[1] * elf[t]
    return out.astype(np.float32)
