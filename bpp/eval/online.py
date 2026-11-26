"""在线评测 harness —— 完全继承 arXiv:2610.12232 的协议，不自行发明。

实现内容：
  1. frozen 模型在在线流上的逐步预测（origin 逐个前推，stride=1）
  2. 延迟语义 d ∈ {1(泄漏参考), H, 2H, 4H}：origin s 的标签窗口仅在 step s+d 释放
  3. RLS-Bank 闭式校正器（向量化 O(T)，无部署超参，per-coordinate median 聚合）
  4. circular moving-block bootstrap 显著性检验（block = 2×季节周期，B=500）
  5. 必配基线：persistence / seasonal-naive / frozen / RLS-Bank

指标：standardized MSE over the full online stream。
注：本模块只做 frozen 评测与闭式校正，**不做任何梯度式 TTA**（B++ 全程冻结）。

⚠️ 性能说明（v2 修复）：
  初版 rls_bank_correct 用 `for s in range(t)` 重扫全部历史，复杂度 O(T²·C·H·K)，
  在 T=12170 时约 1.5e11 次操作，实际不可运行。现改为：
    - **待释放队列 + 单调指针**：每个 origin 只被更新一次 → O(T)
    - **向量化 over (C, H)**：权重形状 (K, C, H, F)，与审计方所述
      "4,032 closed-form weights (168 coordinates × 4 features × 6 experts)" 一致
  另有 `_rls_bank_naive` 朴素参考实现，仅用于小规模交叉验证向量化版本的正确性。
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch


# --------------------------------------------------------------------------
# 1. frozen 逐步预测
# --------------------------------------------------------------------------
@torch.no_grad()
def frozen_forecast_stream(model: torch.nn.Module, values: np.ndarray,
                           origins: np.ndarray, lookback: int, horizon: int,
                           device: str = "cuda", batch: int | None = None,
                           max_batch_sequences: int = 8192) -> np.ndarray:
    """对在线流的每个 origin 产出 frozen 预测。

    ⚠️ 分批按**序列数**而非窗口数控制：channel-independent 模型（PatchTST/DLinear/
    TimeBase/CMoS）会把 (b, L, C) 展开为 (b*C, L) 条独立序列。若固定 batch=512，
    在 electricity(C=321) 上单次前向即 512×321 ≈ 16.4 万条序列，12GB 显存必然 OOM
    或极慢。故实际批大小取 min(batch, max_batch_sequences // C)，至少为 1。

    参数
    ----
    values  : (N, C) 标准化**后**的完整序列（审计方："forecaster always sees fresh inputs"）
    origins : (T,) 在线流上的 forecast origin 索引（须满足 origins+H <= N）
    batch   : 窗口批大小上限；None 时按 max_batch_sequences 自动推导
    max_batch_sequences : 单次前向的序列数预算（= b×C），默认 8192

    返回
    ----
    preds : (T, H, C) float32
    """
    model.eval()
    N, C = values.shape
    eff = max(1, int(max_batch_sequences // max(C, 1)))
    if batch is not None:
        eff = min(eff, batch)
    out = np.empty((len(origins), horizon, C), dtype=np.float32)
    for i in range(0, len(origins), eff):
        o = origins[i:i + eff]
        idx = o[:, None] - lookback + np.arange(lookback)[None, :]
        idx = np.clip(idx, 0, N - 1)                      # 越界用最近值填充
        x = torch.from_numpy(np.ascontiguousarray(values[idx])).to(device)
        y = model(x).float().cpu().numpy()                 # (b, H, C)
        out[i:i + len(o)] = y
        del x, y
    return out


# --------------------------------------------------------------------------
# 2. 朴素基线
# --------------------------------------------------------------------------
def persistence_forecast(values: np.ndarray, origins: np.ndarray,
                         horizon: int) -> np.ndarray:
    """y_hat[t+h] = y[t-1]（最后观测值持续）。"""
    last = values[np.clip(origins - 1, 0, None)]           # (T, C)
    return np.repeat(last[:, None, :], horizon, axis=1).astype(np.float32)


def seasonal_naive_forecast(values: np.ndarray, origins: np.ndarray,
                            horizon: int, season: int) -> np.ndarray:
    """y_hat[t+h] = y[t+h-season]（季节朴素）。"""
    p = season if season > 1 else 24
    idx = origins[:, None] + np.arange(horizon)[None, :] - p
    idx = np.clip(idx, 0, values.shape[0] - 1)
    return values[idx].astype(np.float32)


# --------------------------------------------------------------------------
# 3a. RLS-Bank 特征构造（共用）
# --------------------------------------------------------------------------
def _rls_features(frozen: np.ndarray, values: np.ndarray, origins: np.ndarray,
                  horizon: int, season: int) -> np.ndarray:
    """构造全部 origin 的 RLS 特征。

    审计方 §4：x = [y_hat, 1, y_last - mean_day, y_sn - mean_day]
      中心化很关键：level-tracking 的原始特征强相关，在指数遗忘下会让协方差
      矩阵在未激励方向上无界增长（covariance wind-up），导致增益爆炸。

    返回
    ----
    feat : (T, H, C, F=4) float64
    """
    T, H, C = frozen.shape
    p = season if season > 1 else 24
    F = 4

    # y_last：每个 origin 的最后观测 (T, C)
    y_last = values[np.clip(origins - 1, 0, None)]

    # mean_day：因果的"最近一天均值"，只用 origin 之前的数据 (T, C)
    # 用累积和实现，避免在大 T（如 ETTm1 的 48752）上做 Python 循环
    cs = np.zeros((values.shape[0] + 1, C), dtype=np.float64)
    np.cumsum(values.astype(np.float64), axis=0, out=cs[1:])
    lo = np.maximum(origins - p, 0)
    hi = origins.astype(np.int64)
    cnt = (hi - lo).astype(np.float64)
    seg = cs[hi] - cs[lo]                                  # (T, C)
    mean_day = np.where(cnt[:, None] > 0, seg / np.maximum(cnt[:, None], 1.0),
                        y_last.astype(np.float64))

    # 季节朴素 (T, H, C)
    sn_idx = np.clip(origins[:, None] + np.arange(H)[None, :] - p,
                     0, values.shape[0] - 1)
    sn = values[sn_idx].astype(np.float64)

    feat = np.empty((T, H, C, F), dtype=np.float64)
    feat[..., 0] = frozen.astype(np.float64).transpose(0, 1, 2)
    feat[..., 1] = 1.0
    feat[..., 2] = (y_last - mean_day)[:, None, :]
    feat[..., 3] = sn - mean_day[:, None, :]
    return feat


def _rls_truth(values: np.ndarray, origins: np.ndarray, horizon: int) -> np.ndarray:
    """每个 origin 的真值窗口 (T, H, C)。"""
    idx = origins[:, None] + np.arange(horizon)[None, :]
    idx = np.clip(idx, 0, values.shape[0] - 1)
    return values[idx].astype(np.float64)


# --------------------------------------------------------------------------
# 3b. RLS-Bank（向量化 O(T) 实现）
# --------------------------------------------------------------------------
def rls_bank_correct(frozen: np.ndarray, values: np.ndarray, origins: np.ndarray,
                     horizon: int, season: int, delay: int,
                     lambdas: tuple[float, ...] = (1.0, 0.9999, 0.9995,
                                                   0.999, 0.995, 0.99),
                     rho: float = 10.0) -> np.ndarray:
    """RLS-Bank：K 个不同遗忘因子的 RLS 专家 + passthrough，per-coordinate median 聚合。

    延迟语义：origin s 的标签窗口仅在 step s+d 释放（以 origin 序号计，stride=1）。
    d=horizon 为最小因果延迟。

    含 anti-windup：对称化 P + trace clip tr(P)/F <= rho（审计方称这在
    321/862 通道的宽流上是"能否工作"的分界）。

    参数
    ----
    frozen   : (T, H, C) frozen 预测（标准化空间）
    values   : (N, C) 标准化后的完整序列（真值来源）
    origins  : (T,) origin 索引
    delay    : d，标签释放延迟（以 origin 序号计）

    返回
    ----
    corrected : (T, H, C) float32 校正后的预测
    """
    T, H, C = frozen.shape
    K = len(lambdas)
    F = 4

    feat_all = _rls_features(frozen, values, origins, horizon, season)  # (T,H,C,F)
    truth_all = _rls_truth(values, origins, horizon)                   # (T,H,C)

    # 状态：w (K,C,H,F)，P (K,C,H,F,F)
    w = np.zeros((K, C, H, F), dtype=np.float64)
    w[..., 0] = 1.0                     # passthrough 初始化：y~ = 1*y_hat + 0 + 0 + 0
    P = np.zeros((K, C, H, F, F), dtype=np.float64)
    P[..., np.arange(F), np.arange(F)] = 1.0    # 单位阵

    lam_arr = np.asarray(lambdas, dtype=np.float64)[:, None, None]      # (K,1,1)
    corrected = np.empty((T, H, C), dtype=np.float32)

    next_rel = 0                        # 下一个待释放的 origin 序号（单调指针）

    for t in range(T):
        # ---- (1) 释放所有已成熟的 origin，执行 RLS 更新 ----
        # 条件：s + delay <= t  →  s <= t - delay
        limit = t - delay
        while next_rel <= limit and next_rel < T:
            s = next_rel
            f_s = feat_all[s]                        # (H, C, F) -> 需转为 (C,H,F)
            f_s = f_s.transpose(1, 0, 2)             # (C, H, F)
            y_s = truth_all[s].T                     # (H, C) -> (C, H)

            # Pf = P @ f_s : (K,C,H,F,F) x (C,H,F) -> (K,C,H,F)
            Pf = np.einsum('kchfe,chf->kche', P, f_s)
            denom = lam_arr + np.einsum('kchf,kchf->kch', f_s[None], Pf)
            denom = np.where(np.abs(denom) < 1e-12, 1e-12, denom)
            g = Pf / denom[..., None]                                # (K,C,H,F)
            err = y_s[None] - np.einsum('kchf,chf->kch', w, f_s)     # (K,C,H)
            w = w + g * err[..., None]
            # P <- (P - g ⊗ Pf) / lam     [P: (K,C,H,F,F), lam: (K,1,1,1,1)]
            P = (P - np.einsum('kchf,kche->kchfe', g, Pf)) / lam_arr[..., None, None]
            # 对称化
            P = 0.5 * (P + np.swapaxes(P, -1, -2))
            # anti-windup trace clip: tr(P)/F <= rho
            tr = np.trace(P, axis1=-2, axis2=-1)                     # (K,C,H)
            scale = np.where(tr / F > rho, (rho * F) / np.maximum(tr, 1e-12), 1.0)
            P = P * scale[..., None, None]
            next_rel += 1

        # ---- (2) 用当前权重预测 origin t ----
        f_t = feat_all[t].transpose(1, 0, 2)         # (C, H, F)
        preds_k = np.einsum('kchf,chf->kch', w, f_t)  # (K, C, H)
        # per-coordinate median over K experts + 1 passthrough(= frozen)
        stack = np.concatenate([preds_k, frozen[t].T[None]], axis=0)  # (K+1, C, H)
        corrected[t] = np.median(stack, axis=0).T.astype(np.float32)  # (H, C)

    return corrected


# --------------------------------------------------------------------------
# 3c. 朴素参考实现（仅用于交叉验证，勿在大 T 上使用）
# --------------------------------------------------------------------------
def _rls_bank_naive(frozen: np.ndarray, values: np.ndarray, origins: np.ndarray,
                    horizon: int, season: int, delay: int,
                    lambdas: tuple[float, ...] = (1.0, 0.9999, 0.9995,
                                                  0.999, 0.995, 0.99),
                    rho: float = 10.0) -> np.ndarray:
    """逐坐标、逐 origin 的朴素 RLS-Bank。O(T²)，仅供小规模正确性交叉验证。"""
    T, H, C = frozen.shape
    K = len(lambdas)
    F = 4
    feat_all = _rls_features(frozen, values, origins, horizon, season)
    truth_all = _rls_truth(values, origins, horizon)
    corrected = np.empty((T, H, C), dtype=np.float32)

    for c in range(C):
        for h in range(H):
            w = np.zeros((K, F)); w[:, 0] = 1.0
            P = np.tile(np.eye(F), (K, 1, 1))
            next_rel = 0                     # 单调指针：每个 origin 只释放一次
            for t in range(T):
                # (1) 先消费已成熟标签更新（与向量化版同序，符合审计语义）
                limit = t - delay
                while next_rel <= limit and next_rel < T:
                    s = next_rel
                    f_s = feat_all[s, h, c, :]
                    y_s = truth_all[s, h, c]
                    for k, lam in enumerate(lambdas):
                        Pf = P[k] @ f_s
                        den = lam + f_s @ Pf
                        if abs(den) < 1e-12:
                            continue
                        g = Pf / den
                        w[k] = w[k] + g * (y_s - w[k] @ f_s)
                        P[k] = (P[k] - np.outer(g, Pf)) / lam
                        P[k] = 0.5 * (P[k] + P[k].T)
                        tr = np.trace(P[k])
                        if tr / F > rho:
                            P[k] *= (rho * F) / tr
                    next_rel += 1
                # (2) 再用当前权重预测 origin t
                f_t = feat_all[t, h, c, :]
                pk = w @ f_t
                corrected[t, h, c] = np.median(np.append(pk, frozen[t, h, c]))
    return corrected


# --------------------------------------------------------------------------
# 4. 显著性检验：circular moving-block bootstrap
# --------------------------------------------------------------------------
def block_bootstrap_diff(a: np.ndarray, b: np.ndarray, season: int,
                         B: int = 500, alpha: float = 0.05,
                         seed: int = 0) -> dict:
    """对 paired per-step loss differentials 做 circular moving-block bootstrap。

    参数
    ----
    a, b : (T,) 每步损失（如 MSE per origin）
    season : 季节周期；block length = 2 * season
    返回 {mean_diff, ci_lo, ci_hi, significant, n}
    """
    d = (np.asarray(a, dtype=np.float64).ravel()
         - np.asarray(b, dtype=np.float64).ravel())
    T = len(d)
    if T == 0:
        return {"mean_diff": float("nan"), "ci_lo": float("nan"),
                "ci_hi": float("nan"), "significant": False, "n": 0}
    L = max(2 * (season if season > 1 else 24), 2)
    rng = np.random.default_rng(seed)
    n_blocks = int(np.ceil(T / L))
    stats = np.empty(B, dtype=np.float64)
    dc = np.concatenate([d, d])                        # circular
    for i in range(B):
        starts = rng.integers(0, T, size=n_blocks)
        idx = (starts[:, None] + np.arange(L)[None, :]).ravel()[:T]
        stats[i] = dc[idx].mean()
    lo, hi = np.quantile(stats, [alpha / 2, 1 - alpha / 2])
    return {"mean_diff": float(d.mean()), "ci_lo": float(lo), "ci_hi": float(hi),
            "significant": bool(lo > 0 or hi < 0), "n": T}


def per_step_mse(pred: np.ndarray, truth: np.ndarray) -> np.ndarray:
    """每个 origin 的 MSE（对 H 与 C 求均方，保留 T 维用于 bootstrap）。

    pred, truth: (T, H, C) → 返回 (T,)
    """
    return ((pred.astype(np.float64) - truth.astype(np.float64)) ** 2
            ).mean(axis=(1, 2))


def standardized_mse(pred: np.ndarray, truth: np.ndarray,
                     scale: np.ndarray | float) -> float:
    """standardized MSE = MSE / scale。

    审计方口径：standardized MSE over the full online stream。
    scale 通常取 seasonal-naive 的 MSE，以便跨数据集比较。
    """
    m = float(((pred.astype(np.float64) - truth.astype(np.float64)) ** 2).mean())
    s = float(np.mean(scale)) if isinstance(scale, np.ndarray) else float(scale)
    return m / s if s > 0 else float("inf")


# --------------------------------------------------------------------------
# 5. 一站式评测
# --------------------------------------------------------------------------
@dataclass
class OnlineEvalResult:
    dataset: str
    split_tag: str
    backbone: str
    recipe_tag: str
    delay: int
    n_origins: int
    mse_frozen: float
    mse_persistence: float
    mse_seasonal_naive: float
    mse_rls_bank: float | None
    std_mse_frozen: float
    sig_vs_frozen: dict | None = None
    wall_seconds: float = 0.0


def evaluate_online(model: torch.nn.Module, values_std: np.ndarray,
                    origins: np.ndarray, lookback: int, horizon: int,
                    season: int, device: str = "cuda",
                    delay: int | None = None, with_rls: bool = True,
                    rls_origin_cap: int | None = None) -> dict:
    """跑一次完整在线评测，返回各基线的 per-step MSE 与汇总 MSE。

    参数
    ----
    values_std : (N, C) 标准化后的完整序列（供 frozen 前向与真值）
    origins    : (T,) 在线流上的 forecast origin（须满足 origins+H <= N）
    delay      : RLS-Bank 的标签延迟；默认 = horizon（最小因果延迟）
    with_rls   : 是否跑 RLS-Bank。⚠️ 宽通道数据集上耗时随 C 线性增长，
                 electricity(321)/traffic(862) 建议先用 rls_origin_cap 限时试跑
    rls_origin_cap : 若给定，RLS-Bank 只在前 N 个 origin 上运行（用于预扫）

    返回 dict，键 "frozen"/"persistence"/"snaive"/"rls"，各含 per_step 与 mse。
    """
    import time
    d = horizon if delay is None else delay
    idx = origins[:, None] + np.arange(horizon)[None, :]
    idx = np.clip(idx, 0, values_std.shape[0] - 1)
    truth = values_std[idx].astype(np.float32)                    # (T, H, C)

    t0 = time.time()
    preds = frozen_forecast_stream(model, values_std, origins, lookback,
                                   horizon, device)
    out: dict = {
        "preds": preds, "truth": truth, "delay": d,
        "frozen": {"per_step": per_step_mse(preds, truth),
                   "mse": float(((preds - truth) ** 2).mean())},
        "wall_seconds_frozen": time.time() - t0,
    }
    ps = persistence_forecast(values_std, origins, horizon)
    sn = seasonal_naive_forecast(values_std, origins, horizon, season)
    out["persistence"] = {"per_step": per_step_mse(ps, truth),
                          "mse": float(((ps - truth) ** 2).mean())}
    out["snaive"] = {"per_step": per_step_mse(sn, truth),
                     "mse": float(((sn - truth) ** 2).mean())}
    out["rls"] = None
    if with_rls:
        t1 = time.time()
        if rls_origin_cap is not None and rls_origin_cap < len(origins):
            rc = rls_bank_correct(preds[:rls_origin_cap], values_std,
                                  origins[:rls_origin_cap], horizon, season,
                                  delay=d)
            r_per = per_step_mse(rc, truth[:rls_origin_cap])
            r_mse = float(((rc - truth[:rls_origin_cap]) ** 2).mean())
            n_used = rls_origin_cap
        else:
            rc = rls_bank_correct(preds, values_std, origins, horizon, season,
                                  delay=d)
            r_per = per_step_mse(rc, truth)
            r_mse = float(((rc - truth) ** 2).mean())
            n_used = len(origins)
        out["rls"] = {"per_step": r_per, "mse": r_mse, "n_origins": n_used,
                      "wall_seconds": time.time() - t1}
    return out
