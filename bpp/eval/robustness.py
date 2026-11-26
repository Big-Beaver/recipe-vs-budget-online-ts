"""L3-② 验证集可估的在线鲁棒性预测指标。

研究问题：部署前只有 pretrain + val，看不到在线流。能否用**验证集上可计算的量**
预测该配方在在线流上的 frozen 误差？若能，从业者无需在线试错即可选配方。

⚠️ 核心方法论要求（第四轮评审修正二，必须遵守）：
  1. **Baseline-0**：验证集 MSE 本身。不设对照则所有指标都会"平凡地有效"
     （无漂移时 val MSE 就能预测在线误差），这是循环论证。
  2. **增量预测力**：Δρ = ρ(指标) − ρ(Baseline-0)。指标只有 Δρ 显著为正才有价值。
  3. **联合回归 ΔR²**：在已含 val MSE 的回归中加入该指标，看偏回归系数是否显著、
     ΔR² 是否可观 —— Δρ 只看边际相关，联合回归才能证明"已知 val MSE 后仍有独立信息"。
  4. **按漂移强度分层**：指标价值恰恰在强漂移档才成立。若无漂移档 ρ 高、
     强漂移档 ρ 崩，如实报告。

候选指标（全部只用训练后可得信息，不含任何未来观测）：
  D1  分布距离：val 段 vs pretrain 段的 MMD / KS / 均值方差漂移
  D2  残差尾部厚度：kurtosis、经验分位数比 q99/q50
  D3  残差自相关：ACF(1) 与 ACF 衰减率
  D4  时序交叉验证误差比：val 段内"用前半预测后半"的误差 / 全 val 误差
  D5  扰动敏感度：加性高斯噪声下的误差增幅

用法（作为库）：
    from bpp.eval.robustness import compute_indicators, evaluate_predictive_power
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


# ==========================================================================
# 单个指标
# ==========================================================================
def _safe_div(a: float, b: float, default: float = 0.0) -> float:
    return float(a) / float(b) if abs(b) > 1e-12 else default


def _sq_pdist(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """成对平方欧氏距离，用核技巧 ||a-b||² = ||a||² + ||b||² - 2a·b。

    避免构造 (n, m, d) 三维张量 —— 后者在 n=m=2000, d=321 时需 25 GB。
    结果 clip 到 0 以吸收浮点误差产生的微小负值。
    """
    a2 = (A ** 2).sum(axis=1)[:, None]        # (n, 1)
    b2 = (B ** 2).sum(axis=1)[None, :]        # (1, m)
    return np.maximum(a2 + b2 - 2.0 * (A @ B.T), 0.0)


def drift_mmd(train: np.ndarray, val: np.ndarray, sigma: float | None = None,
              n_max: int = 1000, seed: int = 0) -> float:
    """线性核 + RBF 核的 MMD²（有偏估计），衡量 val 与 pretrain 的分布距离。

    train, val: (n, C)。为控成本对每侧最多采样 n_max 行；
    带宽 sigma 用 median heuristic（在至多 150 行的子样本上估计）。
    """
    rng = np.random.default_rng(seed)
    A = np.asarray(train, dtype=np.float64)
    B = np.asarray(val, dtype=np.float64)
    if A.ndim == 1:
        A = A[:, None]
    if B.ndim == 1:
        B = B[:, None]
    if len(A) > n_max:
        A = A[rng.choice(len(A), n_max, replace=False)]
    if len(B) > n_max:
        B = B[rng.choice(len(B), n_max, replace=False)]
    if len(A) < 2 or len(B) < 2:
        return 0.0
    d = A.shape[1]

    if sigma is None:
        # median heuristic：在小子样本上估计，避免大矩阵
        sa = A[:150] if len(A) > 150 else A
        sb = B[:150] if len(B) > 150 else B
        sub = np.vstack([sa, sb])
        pd = _sq_pdist(sub, sub)
        pos = pd[pd > 0]
        med = float(np.median(pos)) if pos.size else 1.0
        sigma = float(np.sqrt(max(med, 1e-8) / 2))

    two_s2 = 2.0 * sigma ** 2

    def k(X, Y):
        lin = (X @ Y.T) / d
        rbf = np.exp(-_sq_pdist(X, Y) / two_s2)
        return lin + rbf

    return float(k(A, A).mean() + k(B, B).mean() - 2.0 * k(A, B).mean())


def drift_ks(train: np.ndarray, val: np.ndarray, n_max: int = 5000) -> float:
    """逐通道 KS 统计量的均值（无需 scipy，自实现两样本 KS）。"""
    A = np.asarray(train, dtype=np.float64)
    B = np.asarray(val, dtype=np.float64)
    A = A[:: max(1, len(A) // n_max)]
    B = B[:: max(1, len(B) // n_max)]
    if len(A) < 2 or len(B) < 2:
        return 0.0
    ks = np.empty(A.shape[1], dtype=np.float64)
    for c in range(A.shape[1]):
        a, b = np.sort(A[:, c]), np.sort(B[:, c])
        allv = np.concatenate([a, b])
        cdf_a = np.searchsorted(a, allv, side="right") / len(a)
        cdf_b = np.searchsorted(b, allv, side="right") / len(b)
        ks[c] = np.abs(cdf_a - cdf_b).max()
    return float(ks.mean())


def drift_moments(train: np.ndarray, val: np.ndarray) -> dict:
    """均值与方差的相对漂移量（逐通道后取均值）。"""
    A = np.asarray(train, dtype=np.float64)
    B = np.asarray(val, dtype=np.float64)
    ma, mb = A.mean(0), B.mean(0)
    sa, sb = A.std(0) + 1e-8, B.std(0) + 1e-8
    return {
        # 逐通道相对均值漂移，再取均值（标准化尺度，可跨数据集比较）
        "mean_drift": float(np.mean(np.abs(mb - ma) / sa)) if sa.size else 0.0,
        "std_ratio": float(np.mean(sb / sa)) if sa.size else 1.0,
    }


def residual_tail(resid: np.ndarray) -> dict:
    """残差尾部厚度：超额峰度 + 经验分位数比。resid: (n, H, C) 或 (n, C)。"""
    r = np.asarray(resid, dtype=np.float64).ravel()
    r = r[np.isfinite(r)]
    if len(r) < 10:
        return {"kurtosis": 0.0, "q99_q50": 0.0, "q95_q50": 0.0}
    mu, sd = r.mean(), r.std() + 1e-12
    z = (r - mu) / sd
    kurt = float((z ** 4).mean() - 3.0)          # 超额峰度
    a = np.abs(r)
    q50, q95, q99 = np.quantile(a, [0.50, 0.95, 0.99])
    return {"kurtosis": kurt,
            "q99_q50": _safe_div(q99, q50),
            "q95_q50": _safe_div(q95, q50)}


def residual_acf(resid: np.ndarray, max_lag: int = 12) -> dict:
    """残差自相关：ACF(1) 与 ACF 衰减率（按通道后取均值）。

    resid: (n, H, C) —— 在 H 维（horizon）上算 ACF，这是最直接的误差结构信号。
    """
    r = np.asarray(resid, dtype=np.float64)
    if r.ndim == 3:                                  # (n, H, C) -> (n*C, H)
        n, H, C = r.shape
        r2 = r.transpose(0, 2, 1).reshape(n * C, H)
    elif r.ndim == 2:
        r2 = r
    else:
        return {"acf1": 0.0, "acf_decay": 0.0}
    if r2.shape[1] < max_lag + 2:
        return {"acf1": 0.0, "acf_decay": 0.0}
    r2 = r2 - r2.mean(axis=1, keepdims=True)
    var = (r2 ** 2).sum(axis=1) + 1e-12
    acfs = []
    for lag in range(1, max_lag + 1):
        num = (r2[:, :-lag] * r2[:, lag:]).sum(axis=1)
        acfs.append(float(np.mean(num / var)))
    acf1 = acfs[0] if acfs else 0.0
    # 衰减率：log|acf| 对 lag 的线性斜率（越负衰减越快）
    ys = np.log(np.maximum(np.abs(np.asarray(acfs)), 1e-6))
    xs = np.arange(1, len(acfs) + 1, dtype=np.float64)
    if len(xs) >= 2:
        slope = float(np.polyfit(xs, ys, 1)[0])
    else:
        slope = 0.0
    return {"acf1": float(acf1), "acf_decay": slope}


def temporal_cv_ratio(pred: np.ndarray, truth: np.ndarray,
                      eps: float = 1e-12) -> float:
    """D4 时序交叉验证误差比：val 段**后半误差相对前半误差的增幅**。

    pred, truth: (n, H, C)，n 为 val 段窗口数（按时间序排列）。

    定义：tcv_ratio = err_second / err_first − 1
      - 误差在 val 段内均匀 → **0**
      - 后半误差是前半的 2 倍 → **+1**
      - 后半误差小于前半 → 负值
    直觉：若模型在 val 段内部就已出现时序外推退化，该值 > 0，
    提示在线流上会继续退化 —— 这是**不看在线流也能得到的漂移前兆信号**。

    ⚠️ 早前版本误用 `err_second/err_all*2-1`，在误差均匀时返回 1.0 而非 0，
       语义与文档承诺不符，已修正（由 test_robustness.py 的用例捕获）。
    """
    p = np.asarray(pred, dtype=np.float64)
    t = np.asarray(truth, dtype=np.float64)
    n = len(p)
    if n < 20:
        return float("nan")
    half = n // 2
    err_first = float(((p[:half] - t[:half]) ** 2).mean())
    err_second = float(((p[half:] - t[half:]) ** 2).mean())
    if err_first <= eps:
        # 前半几乎无误差：比值无意义，退化为返回后半绝对误差的相对量级
        return float("nan") if err_second <= eps else float("inf")
    return err_second / err_first - 1.0


def perturbation_sensitivity(model_predict, x_val: np.ndarray,
                             truth_val: np.ndarray, noise_levels=(0.05, 0.1, 0.25),
                             seed: int = 0) -> dict:
    """D5 扰动敏感度：加性高斯噪声下的误差增幅。

    model_predict: callable (n, L, C) -> (n, H, C)
    返回各噪声水平下的相对误差增幅，以及斜率（鲁棒性代理）。
    """
    rng = np.random.default_rng(seed)
    x = np.asarray(x_val, dtype=np.float64)
    t = np.asarray(truth_val, dtype=np.float64)
    base = model_predict(x)
    e0 = float(((base - t) ** 2).mean()) + 1e-12
    out = {}
    ratios = []
    for lv in noise_levels:
        scale = float(np.abs(x).std()) * lv + 1e-9
        xn = x + rng.normal(scale=scale, size=x.shape)
        en = float(((model_predict(xn) - t) ** 2).mean())
        r = en / e0
        out[f"amp_{lv}"] = float(r)
        ratios.append(r)
    if len(ratios) >= 2:
        out["amp_slope"] = float(np.polyfit(np.asarray(noise_levels),
                                            np.asarray(ratios), 1)[0])
    else:
        out["amp_slope"] = 0.0
    return out


# ==========================================================================
# 汇总：一个 run 的全部指标
# ==========================================================================
INDICATOR_NAMES = (
    "val_mse",            # ⭐ Baseline-0
    "drift_mmd", "drift_ks", "drift_mean", "drift_stdratio",
    "res_kurtosis", "res_q99_q50", "res_q95_q50",
    "res_acf1", "res_acf_decay",
    "tcv_ratio",
    "pert_amp_slope",
)


def compute_indicators(train_raw: np.ndarray, val_raw: np.ndarray,
                       val_pred: np.ndarray, val_truth: np.ndarray,
                       model_predict=None, x_val: np.ndarray | None = None,
                       ) -> dict:
    """计算一个 run 的全部验证集可估指标。

    参数
    ----
    train_raw : (n_tr, C) pretrain 段原始（标准化后）数值，用于分布距离
    val_raw   : (n_va, C) val 段原始（标准化后）数值
    val_pred  : (n_win, H, C) 模型在 val 窗口上的预测
    val_truth : (n_win, H, C) 对应真值
    model_predict, x_val : 供 D5 扰动敏感度使用（可选）

    返回 {indicator_name: value}
    """
    resid = np.asarray(val_pred, dtype=np.float64) - np.asarray(val_truth, dtype=np.float64)
    out: dict = {}
    out["val_mse"] = float((resid ** 2).mean())          # ⭐ Baseline-0
    out["drift_mmd"] = drift_mmd(train_raw, val_raw)
    out["drift_ks"] = drift_ks(train_raw, val_raw)
    m = drift_moments(train_raw, val_raw)
    out["drift_mean"] = m["mean_drift"]
    out["drift_stdratio"] = m["std_ratio"]
    t = residual_tail(resid)
    out["res_kurtosis"] = t["kurtosis"]
    out["res_q99_q50"] = t["q99_q50"]
    out["res_q95_q50"] = t["q95_q50"]
    a = residual_acf(resid)
    out["res_acf1"] = a["acf1"]
    out["res_acf_decay"] = a["acf_decay"]
    out["tcv_ratio"] = temporal_cv_ratio(val_pred, val_truth)
    if model_predict is not None and x_val is not None:
        ps = perturbation_sensitivity(model_predict, x_val, val_truth)
        out["pert_amp_slope"] = ps.get("amp_slope", float("nan"))
    else:
        out["pert_amp_slope"] = float("nan")
    return out


# ==========================================================================
# 预测力评估：ρ / τ / Δρ / 联合回归 ΔR²
# ==========================================================================
def _rankdata(x: np.ndarray) -> np.ndarray:
    """平均秩（处理并列），不依赖 scipy。"""
    x = np.asarray(x, dtype=np.float64)
    order = np.argsort(x, kind="mergesort")
    ranks = np.empty(len(x), dtype=np.float64)
    ranks[order] = np.arange(1, len(x) + 1, dtype=np.float64)
    # 并列取平均秩
    sx = x[order]
    i = 0
    while i < len(sx):
        j = i
        while j + 1 < len(sx) and sx[j + 1] == sx[i]:
            j += 1
        if j > i:
            ranks[order[i:j + 1]] = (i + 1 + j + 1) / 2.0
        i = j + 1
    return ranks


def spearman(x: np.ndarray, y: np.ndarray) -> float:
    m = np.isfinite(x) & np.isfinite(y)
    if m.sum() < 3:
        return float("nan")
    rx, ry = _rankdata(x[m]), _rankdata(y[m])
    rx = rx - rx.mean(); ry = ry - ry.mean()
    den = np.sqrt((rx ** 2).sum() * (ry ** 2).sum())
    return float((rx * ry).sum() / den) if den > 0 else float("nan")


def kendall_tau(x: np.ndarray, y: np.ndarray) -> float:
    """Kendall tau-b（处理并列）。O(n²)，n 为配方×数据集组合数，规模可控。"""
    m = np.isfinite(x) & np.isfinite(y)
    x, y = np.asarray(x)[m], np.asarray(y)[m]
    n = len(x)
    if n < 3:
        return float("nan")
    conc = disc = tx = ty = 0
    for i in range(n):
        for j in range(i + 1, n):
            dx = x[i] - x[j]; dy = y[i] - y[j]
            s = np.sign(dx) * np.sign(dy)
            if s > 0:
                conc += 1
            elif s < 0:
                disc += 1
            else:
                if dx == 0:
                    tx += 1
                if dy == 0:
                    ty += 1
    n0 = n * (n - 1) / 2
    den = np.sqrt((n0 - tx) * (n0 - ty))
    return float((conc - disc) / den) if den > 0 else float("nan")


def _ols_r2(X: np.ndarray, y: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
    """最小二乘 + R²。X 不含截距列，函数内部添加。返回 (R², coef, se)。"""
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    m = np.isfinite(y) & np.isfinite(X).all(axis=1)
    X, y = X[m], y[m]
    n, k = X.shape
    if n <= k + 1:
        return float("nan"), np.full(k + 1, np.nan), np.full(k + 1, np.nan)
    A = np.hstack([np.ones((n, 1)), X])
    coef, *_ = np.linalg.lstsq(A, y, rcond=None)
    resid = y - A @ coef
    sst = float(((y - y.mean()) ** 2).sum())
    r2 = 1.0 - float((resid ** 2).sum()) / sst if sst > 0 else float("nan")
    dof = n - k - 1
    if dof > 0:
        try:
            cov = np.linalg.inv(A.T @ A) * (resid ** 2).sum() / dof
            se = np.sqrt(np.clip(np.diag(cov), 0, None))
        except np.linalg.LinAlgError:
            se = np.full(k + 1, np.nan)
    else:
        se = np.full(k + 1, np.nan)
    return float(r2), coef, se


def _t_pvalue(t: float, dof: int) -> float:
    """双尾 t 检验 p 值。优先用 scipy，缺失时用正态近似并标注。"""
    if not np.isfinite(t) or dof <= 0:
        return float("nan")
    try:
        from scipy import stats as _st
        return float(2 * _st.t.sf(abs(t), dof))
    except Exception:
        # 正态近似（dof 较大时可用）
        from math import erfc, sqrt
        return float(erfc(abs(t) / sqrt(2.0)))


@dataclass
class IndicatorVerdict:
    name: str
    rho: float
    tau: float
    rho_baseline: float
    delta_rho: float
    r2_alone: float
    r2_with_baseline: float
    delta_r2: float
    partial_coef: float
    partial_se: float
    partial_t: float
    partial_p: float
    n: int
    frac_residual_variance: float = float("nan")
    verdict: str = ""


def evaluate_predictive_power(ind: np.ndarray, target: np.ndarray,
                              names: tuple[str, ...] = INDICATOR_NAMES,
                              baseline: str = "val_mse",
                              strat: np.ndarray | None = None,
                              strata_labels: tuple[str, ...] = ()) -> dict:
    """评估各指标对在线误差的预测力，含 Baseline-0 增量检验。

    参数
    ----
    ind    : (n, len(names)) 指标矩阵，列序与 names 一致
    target : (n,) 在线 frozen MSE（或其 log）
    strat  : (n,) 漂移强度档位索引（0=弱, 1=中, 2=强），用于分层报告

    返回
    ----
    {"overall": [IndicatorVerdict...], "by_stratum": {...}, "baseline": {...}}
    """
    ind = np.asarray(ind, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    n = len(target)
    if n < 5:
        return {"error": f"样本数 {n} < 5，无法评估预测力", "n": n}

    names = list(names)
    i_base = names.index(baseline) if baseline in names else None
    if i_base is None:
        return {"error": f"Baseline-0 '{baseline}' 不在 names 中"}

    base_col = ind[:, i_base]
    rho_base = spearman(base_col, target)
    r2_base, _, _ = _ols_r2(base_col[:, None], target)

    verdicts: list[IndicatorVerdict] = []
    for j, nm in enumerate(names):
        col = ind[:, j]
        rho = spearman(col, target)
        tau = kendall_tau(col, target)
        r2_alone, _, _ = _ols_r2(col[:, None], target)
        # 联合回归：Baseline-0 + 该指标
        if j == i_base:
            r2_joint, coef, se = r2_base, np.array([np.nan, 1.0]), np.array([np.nan, np.nan])
            d_r2 = 0.0
        else:
            r2_joint, coef, se = _ols_r2(np.column_stack([base_col, col]), target)
            d_r2 = (r2_joint - r2_base) if np.isfinite(r2_joint) and np.isfinite(r2_base) else float("nan")
        p_coef = coef[2] if len(coef) > 2 else float("nan")
        p_se = se[2] if len(se) > 2 else float("nan")
        dof = max(n - 3, 1)
        t_stat = _safe_div(p_coef, p_se, float("nan"))
        p_val = _t_pvalue(t_stat, dof)
        d_rho = (rho - rho_base) if np.isfinite(rho) and np.isfinite(rho_base) else float("nan")

        # ---- 增量判定（v2 修正）----
        # ⚠️ 不能用绝对 ΔR² > 0.05：当 Baseline-0 的 R² 已高达 ~0.97 时，
        #    剩余可解释方差只有 ~0.03，任何真实增量指标的绝对 ΔR² 都不可能超过 0.05。
        # 正确准则：**该指标解释了 Baseline-0 未解释方差的多少比例**
        #    frac_residual = ΔR² / (1 − R²_baseline)
        # 并要求偏回归系数显著（p < 0.05）。
        frac_residual = float("nan")
        if np.isfinite(d_r2) and np.isfinite(r2_base) and r2_base < 1.0:
            frac_residual = d_r2 / (1.0 - r2_base)
        if j == i_base:
            v = "BASELINE-0"
        elif not (np.isfinite(frac_residual) and np.isfinite(p_val)):
            v = "无法判定"
        elif frac_residual > 0.10 and p_val < 0.05 and p_coef != 0:
            v = "有价值（增量显著）"
        elif np.isfinite(d_rho) and abs(d_rho) < 0.05 and frac_residual < 0.05:
            v = "无增量（≈Baseline-0）"
        else:
            v = "增量不足（未同时满足解释余方差>10% 与 p<0.05）"
        verdicts.append(IndicatorVerdict(
            name=nm, rho=rho, tau=tau, rho_baseline=rho_base, delta_rho=d_rho,
            r2_alone=r2_alone, r2_with_baseline=r2_joint, delta_r2=d_r2,
            partial_coef=p_coef, partial_se=p_se, partial_t=t_stat,
            partial_p=p_val, n=n, frac_residual_variance=frac_residual,
            verdict=v))

    out = {"overall": verdicts, "n": n,
           "baseline": {"name": baseline, "rho": rho_base, "r2": r2_base}}

    # 分层报告
    if strat is not None:
        by = {}
        strat = np.asarray(strat)
        for k in sorted(set(strat[np.isfinite(strat)].tolist())):
            m = strat == k
            if m.sum() < 4:
                continue
            lbl = strata_labels[int(k)] if int(k) < len(strata_labels) else f"档{int(k)}"
            sub = evaluate_predictive_power(ind[m], target[m], tuple(names),
                                            baseline)
            if "overall" in sub:
                by[lbl] = sub
        out["by_stratum"] = by
    return out


def format_verdict_table(res: dict) -> str:
    """把 evaluate_predictive_power 的结果格式化为论文 Table 5 草稿。"""
    if "overall" not in res:
        return f"Cannot build table: {res.get('error', 'unknown error')}"
    lines = []
    b = res["baseline"]
    lines.append(f"n = {res['n']}; Baseline-0 = {b['name']}"
                 f" (rho = {b['rho']:.3f}, R2 = {b['r2']:.3f})\n")
    lines.append(f"{'indicator':<18}{'rho':>8}{'tau':>8}{'dRho':>8}{'R2_solo':>9}"
                 f"{'R2_joint':>9}{'dR2':>8}{'fracRes':>9}{'t':>9}{'p':>8}  verdict")
    lines.append("-" * 118)
    for v in res["overall"]:
        lines.append(
            f"{v.name:<18}{v.rho:>8.3f}{v.tau:>8.3f}{v.delta_rho:>+8.3f}"
            f"{v.r2_alone:>9.3f}{v.r2_with_baseline:>9.3f}{v.delta_r2:>+8.3f}"
            f"{v.frac_residual_variance:>9.3f}{v.partial_t:>9.2f}{v.partial_p:>8.3f}"
            f"  {v.verdict}")
    if "by_stratum" in res:
        lines.append("\nBy drift stratum (delta-rho vs Baseline-0):")
        for lbl, sub in res["by_stratum"].items():
            bb = sub["baseline"]
            row = f"  {lbl:<10} n={sub['n']:<4d} Baseline-0 rho={bb['rho']:>6.3f} | "
            row += "  ".join(f"{v.name}:{v.delta_rho:+.3f}"
                             for v in sub["overall"] if v.name != bb["name"])
            lines.append(row)
    return "\n".join(lines)
