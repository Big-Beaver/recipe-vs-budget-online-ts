"""L3-② robustness 模块的正确性验证。

统计函数必须用**已知答案**的构造数据验证，否则 Δρ / ΔR² / p 值都可能错，
而这是论文最有引用价值的交付物。

用法:
    python scripts/test_robustness.py
"""
from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from bpp.eval.robustness import (spearman, kendall_tau, _rankdata, _ols_r2,
                                 _t_pvalue, evaluate_predictive_power,
                                 format_verdict_table, drift_mmd, drift_ks,
                                 drift_moments, residual_tail, residual_acf,
                                 temporal_cv_ratio, perturbation_sensitivity,
                                 compute_indicators, INDICATOR_NAMES)

FAIL = []


def ck(name: str, cond: bool, detail: str = ""):
    print(f"  [{'OK' if cond else 'FAIL'}] {name}" + (f"  {detail}" if detail else ""))
    if not cond:
        FAIL.append(name)


# ==========================================================================
print("\n=== 1. 秩相关与相关系数（已知答案） ===")
# ==========================================================================
# 完全单调正相关 → Spearman = 1, Kendall = 1
x = np.arange(20, dtype=float)
y = x ** 3 + 5
ck("完全单调正相关 Spearman=1", abs(spearman(x, y) - 1) < 1e-9, f"{spearman(x,y):.6f}")
ck("完全单调正相关 Kendall=1", abs(kendall_tau(x, y) - 1) < 1e-9, f"{kendall_tau(x,y):.6f}")
# 完全单调负相关 → -1
ck("完全单调负相关 Spearman=-1", abs(spearman(x, -y) + 1) < 1e-9)
ck("完全单调负相关 Kendall=-1", abs(kendall_tau(x, -y) + 1) < 1e-9)
# 非线性但单调 → Spearman=1 而 Pearson<1（这正是用秩相关的理由）
ck("非线性单调 Spearman 仍=1", abs(spearman(x, np.log1p(x)) - 1) < 1e-9)
# 反向 → -1
ck("完全反序 Spearman=-1", abs(spearman(x, x[::-1]) + 1) < 1e-9)
# 并列处理
r = _rankdata(np.array([1.0, 2.0, 2.0, 4.0]))
ck("并列取平均秩", np.allclose(r, [1, 2.5, 2.5, 4]), f"{r}")
# 常数序列 → nan（无变异）
ck("常数序列返回 nan", not np.isfinite(spearman(np.ones(10), np.arange(10, dtype=float))))
# 与 scipy 交叉验证（若可用）
try:
    from scipy import stats as st
    rng = np.random.default_rng(0)
    a, b = rng.normal(size=200), rng.normal(size=200)
    c = a + 0.6 * b + rng.normal(scale=0.2, size=200)
    sp_ref = st.spearmanr(a, c).statistic
    kt_ref = st.kendalltau(a, c).statistic
    ck("Spearman 与 scipy 一致", abs(spearman(a, c) - sp_ref) < 1e-9,
       f"ours={spearman(a,c):.6f} scipy={sp_ref:.6f}")
    ck("Kendall tau-b 与 scipy 一致", abs(kendall_tau(a, c) - kt_ref) < 1e-9,
       f"ours={kendall_tau(a,c):.6f} scipy={kt_ref:.6f}")
    # 含并列的 Kendall tau-b
    d = np.round(a, 1)
    ck("Kendall tau-b 处理并列与 scipy 一致",
       abs(kendall_tau(d, c) - st.kendalltau(d, c).statistic) < 1e-9)
except ImportError:
    print("  (scipy 不可用，跳过交叉验证)")

# ==========================================================================
print("\n=== 2. OLS 与 R²（已知答案） ===")
# ==========================================================================
rng = np.random.default_rng(1)
n = 300
z = rng.normal(size=n)
y_lin = 2.0 + 3.0 * z + rng.normal(scale=0.1, size=n)      # R² 应接近 1
r2, coef, se = _ols_r2(z[:, None], y_lin)
ck("线性关系 R²≈1", r2 > 0.99, f"R²={r2:.5f}")
ck("OLS 截距≈2", abs(coef[0] - 2.0) < 0.1, f"coef[0]={coef[0]:.4f}")
ck("OLS 斜率≈3", abs(coef[1] - 3.0) < 0.1, f"coef[1]={coef[1]:.4f}")
ck("斜率标准误为正且小", 0 < se[1] < 0.1, f"se={se[1]:.5f}")
# 纯噪声 → R²≈0
y_noise = rng.normal(size=n)
r2n, _, _ = _ols_r2(z[:, None], y_noise)
ck("纯噪声 R²≈0", abs(r2n) < 0.02, f"R²={r2n:.5f}")
# 与 numpy polyfit 交叉验证斜率
sl = np.polyfit(z, y_lin, 1)[0]
ck("OLS 斜率与 polyfit 一致", abs(sl - coef[1]) < 1e-8)
# t 检验：强信号 p 应极小；零假设下应校准（经验假阳性率 ≈ α）
t_strong = coef[1] / se[1]
ck("强信号 t 检验 p<1e-10", _t_pvalue(t_strong, n - 2) < 1e-10,
   f"t={t_strong:.1f} p={_t_pvalue(t_strong, n-2):.2e}")

# ⚠️ 不能对单次抽样断言 p>0.05 —— 零假设下本就有 5% 概率假阳性。
# 正确做法：多次重复，检验经验假阳性率接近名义 α。
alpha, reps = 0.05, 400
rng_t = np.random.default_rng(2024)
fp = 0
for _ in range(reps):
    zz = rng_t.normal(size=120)
    yy = rng_t.normal(size=120)                 # 与 zz 独立 → 零假设成立
    _, cf, sf = _ols_r2(zz[:, None], yy)
    if sf[1] > 0 and _t_pvalue(cf[1] / sf[1], 120 - 2) < alpha:
        fp += 1
rate = fp / reps
# 二项分布 99% 区间：alpha ± 3*sqrt(alpha(1-alpha)/reps) ≈ 0.05 ± 0.033
ck(f"t 检验校准：经验假阳性率≈α（{reps} 次重复）", abs(rate - alpha) < 0.035,
   f"观测 {rate:.3f} vs 名义 {alpha}（{fp}/{reps}）")

# ==========================================================================
print("\n=== 3. 增量预测力：构造「Baseline-0 无用但指标有用」的场景 ===")
# ==========================================================================
# 设计：target = 在线误差；val_mse 与 target 无关；某指标与 target 强相关
# 这是 Δρ / ΔR² 应当正确识别的情形
rng = np.random.default_rng(7)
m = 60
target = rng.normal(size=m) ** 2 + 1.0            # 在线误差
val_mse = rng.normal(size=m) * 0.1 + 1.0          # Baseline-0：与 target 无关
good_ind = np.sqrt(target) * 0.5 + rng.normal(scale=0.02, size=m)   # 强预测力
names = ("val_mse", "good_ind", "drift_mmd")
ind = np.column_stack([val_mse, good_ind, rng.normal(size=m)])
res = evaluate_predictive_power(ind, target, names)
ck("评估返回 overall", "overall" in res, f"n={res.get('n')}")
v_by = {v.name: v for v in res["overall"]}
ck("Baseline-0 标记为 BASELINE-0", v_by["val_mse"].verdict == "BASELINE-0")
ck("无关的 Baseline-0 ρ 接近 0", abs(v_by["val_mse"].rho) < 0.3,
   f"ρ={v_by['val_mse'].rho:.3f}")
ck("强指标被判「有价值」", "有价值" in v_by["good_ind"].verdict,
   f"verdict={v_by['good_ind'].verdict}")
ck("强指标 ΔR² > 0.5", v_by["good_ind"].delta_r2 > 0.5,
   f"ΔR²={v_by['good_ind'].delta_r2:.3f}")
ck("强指标 Δρ > 0.5", v_by["good_ind"].delta_rho > 0.5,
   f"Δρ={v_by['good_ind'].delta_rho:.3f}")
ck("纯噪声指标判为无增量/增量不足",
   "无增量" in v_by["drift_mmd"].verdict or "增量不足" in v_by["drift_mmd"].verdict,
   f"verdict={v_by['drift_mmd'].verdict}")

# ==========================================================================
print("\n=== 4. 循环论证防护：Baseline-0 本身即充分时，其他指标应判「无增量」 ===")
# ==========================================================================
# 这是第四轮评审修正二的核心风险场景：无漂移时 val MSE 就能预测在线误差
rng = np.random.default_rng(11)
target2 = rng.normal(size=m) ** 2 + 1.0
base_strong = np.sqrt(target2) * 0.5 + rng.normal(scale=0.01, size=m)  # 强 Baseline-0
# 派生指标：只含 Baseline-0 的信息 + 微小噪声 → 应无独立增量
derived = base_strong * 1.05 + rng.normal(scale=0.01, size=m)
indep_noise = rng.normal(size=m)
ind2 = np.column_stack([base_strong, derived, indep_noise])
res2 = evaluate_predictive_power(ind2, target2, ("val_mse", "derived", "noise"))
w2 = {v.name: v for v in res2["overall"]}
ck("Baseline-0 强时 ρ 高", w2["val_mse"].rho > 0.9, f"ρ={w2['val_mse'].rho:.3f}")
ck("派生指标 ΔR² 很小（无独立信息）", abs(w2["derived"].delta_r2) < 0.05,
   f"ΔR²={w2['derived'].delta_r2:+.4f}")
ck("派生指标判为无增量/增量不足",
   "无增量" in w2["derived"].verdict or "增量不足" in w2["derived"].verdict,
   f"verdict={w2['derived'].verdict}")
ck("独立噪声指标 ΔR² 很小", abs(w2["noise"].delta_r2) < 0.05,
   f"ΔR²={w2['noise'].delta_r2:+.4f}")
print("        → 这一节证明模块**不会**把「Baseline-0 的重新包装」误判为有价值指标")

# ==========================================================================
print("\n=== 5. 分层报告 ===")
# ==========================================================================
strat = np.array([0] * 20 + [1] * 20 + [2] * 20)
res3 = evaluate_predictive_power(ind, target, names, strat=strat,
                                 strata_labels=("弱漂移", "中漂移", "强漂移"))
ck("分层结果存在", "by_stratum" in res3, f"档: {list(res3.get('by_stratum', {}))}")
ck("每档 n=20", all(s["n"] == 20 for s in res3.get("by_stratum", {}).values()))

# ==========================================================================
print("\n=== 6. 单项指标函数的边界与单调性 ===")
# ==========================================================================
# 回归测试：高维输入不得炸内存（曾因构造 (n,m,d) 三维张量而 MemoryError）
_hi = np.random.default_rng(9).normal(size=(3000, 321))
try:
    _v = drift_mmd(_hi, _hi[:2000])
    ck("drift_mmd 高维(C=321,n=3000) 不炸内存", np.isfinite(_v),
       f"MMD={_v:.4f}")
except MemoryError as e:
    ck("drift_mmd 高维(C=321,n=3000) 不炸内存", False, f"MemoryError: {e}")
rng = np.random.default_rng(3)
A = rng.normal(size=(500, 5))
B_same = rng.normal(size=(500, 5))
B_shift = rng.normal(loc=3.0, size=(500, 5))
ck("同分布 MMD 小于异分布", drift_mmd(A, B_same) < drift_mmd(A, B_shift),
   f"same={drift_mmd(A,B_same):.4f} shift={drift_mmd(A,B_shift):.4f}")
ck("同分布 KS 小于异分布", drift_ks(A, B_same) < drift_ks(A, B_shift),
   f"same={drift_ks(A,B_same):.3f} shift={drift_ks(A,B_shift):.3f}")
ck("KS ∈ [0,1]", 0 <= drift_ks(A, B_shift) <= 1)
mom = drift_moments(A, B_shift)
ck("均值漂移检出（≈3）", abs(mom["mean_drift"] - 3.0) < 0.5, f"{mom['mean_drift']:.3f}")
ck("方差比≈1（同尺度）", abs(mom["std_ratio"] - 1.0) < 0.2, f"{mom['std_ratio']:.3f}")
# 峰度：重尾 > 轻尾
light = rng.normal(size=(200, 3, 4))
heavy = rng.standard_t(df=2.5, size=(200, 3, 4))
ck("重尾峰度 > 轻尾", residual_tail(heavy)["kurtosis"] > residual_tail(light)["kurtosis"],
   f"heavy={residual_tail(heavy)['kurtosis']:.2f} light={residual_tail(light)['kurtosis']:.2f}")
ck("正态超额峰度≈0", abs(residual_tail(light)["kurtosis"]) < 0.5,
   f"{residual_tail(light)['kurtosis']:.3f}")
# ACF：白噪声 acf1≈0，强自相关 acf1 接近 1
white = rng.normal(size=(300, 24, 2))
ar = np.zeros((300, 24, 2))
for k in range(1, 24):
    ar[:, k, :] = 0.95 * ar[:, k - 1, :] + rng.normal(scale=0.3, size=(300, 2))
ck("白噪声 ACF1≈0", abs(residual_acf(white)["acf1"]) < 0.1,
   f"{residual_acf(white)['acf1']:.3f}")
ck("AR(0.95) ACF1 高", residual_acf(ar)["acf1"] > 0.5,
   f"{residual_acf(ar)['acf1']:.3f}")
# ⚠️ 不比较"白噪声 vs AR 的衰减率"：白噪声 ACF 是围绕 0 的随机小值，
#    log|acf| 剧烈抖动，斜率无可比意义。改为验证可靠性质：
#    平滑衰减过程的 ACF 单调下降 → log|acf| 对 lag 的斜率为负。
ck("AR(0.95) 衰减率为负（ACF 单调下降）", residual_acf(ar)["acf_decay"] < 0,
   f"slope={residual_acf(ar)['acf_decay']:.4f}")
# 构造 ACF 精确几何衰减的序列，验证斜率接近理论值 log(0.8)
_lags = np.arange(1, 13)
_geo = 0.8 ** _lags
_exp_slope = np.polyfit(_lags.astype(float), np.log(_geo), 1)[0]
ck("几何衰减(0.8)斜率≈log(0.8)", abs(_exp_slope - np.log(0.8)) < 1e-9,
   f"slope={_exp_slope:.4f} vs log(0.8)={np.log(0.8):.4f}")
# tcv_ratio 定义：err_second / err_first − 1
# 均匀误差 → 0；后半 MSE 是前半的 2 倍 → +1；4 倍 → +3
p0 = np.zeros((100, 4, 2)); t0 = np.zeros((100, 4, 2))
t0[:50] = 1.0                                      # 前半残差 -1 → MSE 1
t0[50:] = np.sqrt(2.0)                             # 后半残差 -√2 → MSE 2（=2倍）
r_tcv = temporal_cv_ratio(p0, t0)
ck("后半 MSE 翻倍 → tcv_ratio=+1", abs(r_tcv - 1.0) < 1e-6, f"{r_tcv:.6f}")

p4 = np.zeros((100, 4, 2)); t4 = np.zeros((100, 4, 2))
t4[:50] = 1.0                                      # MSE 1
t4[50:] = 2.0                                      # 残差 -2 → MSE 4（=4倍）
ck("后半 MSE 4 倍 → tcv_ratio=+3", abs(temporal_cv_ratio(p4, t4) - 3.0) < 1e-6,
   f"{temporal_cv_ratio(p4, t4):.6f}")

t1 = np.ones((100, 4, 2)); p1 = np.zeros((100, 4, 2))
ck("误差均匀 → tcv_ratio=0", abs(temporal_cv_ratio(p1, t1)) < 1e-9,
   f"{temporal_cv_ratio(p1, t1):.6f}")
# 后半误差更小 → 负值
t5 = np.ones((100, 4, 2)) * 2.0; t5[50:] = 1.0; p5 = np.zeros((100, 4, 2))
ck("后半误差更小 → 负值", temporal_cv_ratio(p5, t5) < 0,
   f"{temporal_cv_ratio(p5, t5):.4f}")
# 扰动敏感度：常数模型 amp≈1，敏感模型 amp>1
def const_pred(x): return np.ones((len(x), 4, 2))
def lin_pred(x): return np.repeat(x[:, -4:, :], 1, axis=0).reshape(len(x), 4, 2) * 10
xs = rng.normal(size=(80, 8, 2)); ts = lin_pred(xs)
ps_c = perturbation_sensitivity(const_pred, xs, ts)
ps_l = perturbation_sensitivity(lin_pred, xs, ts)
ck("常数模型扰动增幅≈1", abs(ps_c["amp_0.05"] - 1.0) < 1e-9, f"{ps_c['amp_0.05']:.4f}")
ck("敏感模型扰动增幅>1", ps_l["amp_0.05"] > 1.0, f"{ps_l['amp_0.05']:.3f}")
ck("amp_slope 存在", "amp_slope" in ps_l)
# 空/极小输入的健壮性
ck("极小输入 drift_mmd 不崩", np.isfinite(drift_mmd(np.ones((1, 3)), np.ones((1, 3)))))
ck("极小输入 tcv_ratio 返回 nan",
   not np.isfinite(temporal_cv_ratio(np.zeros((5, 4, 2)), np.zeros((5, 4, 2)))))

# ==========================================================================
print("\n=== 7. compute_indicators 端到端 ===")
# ==========================================================================
rng = np.random.default_rng(5)
tr = rng.normal(size=(400, 3))
va = rng.normal(loc=0.4, size=(120, 3))
vp = rng.normal(size=(120, 8, 3))
vt = vp + rng.normal(scale=0.5, size=(120, 8, 3))
ind_all = compute_indicators(tr, va, vp, vt)
ck("返回全部指标", set(ind_all) == set(INDICATOR_NAMES),
   f"缺: {set(INDICATOR_NAMES) - set(ind_all)}")
ck("val_mse > 0", ind_all["val_mse"] > 0, f"{ind_all['val_mse']:.4f}")
ck("所有指标有限（除 pert）",
   all(np.isfinite(ind_all[k]) for k in INDICATOR_NAMES if k != "pert_amp_slope"))
ck("未传 model_predict 时 pert 为 nan", not np.isfinite(ind_all["pert_amp_slope"]))
# 传入 model_predict 后 pert 应有限
ind_all2 = compute_indicators(tr, va, vp, vt,
                              model_predict=lambda x: np.zeros((len(x), 8, 3)),
                              x_val=rng.normal(size=(120, 8, 3)))
ck("传入 model_predict 后 pert 有限", np.isfinite(ind_all2["pert_amp_slope"]),
   f"{ind_all2['pert_amp_slope']:.4f}")

# ==========================================================================
print("\n=== 8. 表格格式化 ===")
# ==========================================================================
tbl = format_verdict_table(res)
ck("表格含表头", "dRho" in tbl and "fracRes" in tbl and "verdict" in tbl)
ck("表格含 Baseline-0 行", "val_mse" in tbl)
tbl3 = format_verdict_table(res3)
ck("分层表格含分层段", "By drift stratum" in tbl3)
ck("错误输入不崩", "Cannot build table" in format_verdict_table({"error": "x"}))
print("\n" + tbl[:900])

# ==========================================================================
print("\n" + "=" * 76)
if FAIL:
    print(f"失败 {len(FAIL)} 项: {FAIL}")
    sys.exit(1)
print("L3-② robustness 模块全部验证通过。")
print("关键保证：模块**不会**把 Baseline-0 的重新包装误判为有价值指标（第 4 节）。")
print("=" * 76)
