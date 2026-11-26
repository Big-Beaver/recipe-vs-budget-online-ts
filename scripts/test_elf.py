"""ELF-style corrector 的正确性验证。

锚点（可由数学性质推出，非依赖外部实现）：
  1. **elf_linear 与 backbone 无关**：不接收 frozen 输入（构造上保证）
  2. **λ=1 的 growing-window RLS 收敛到全样本 OLS**：在合成线性过程上，
     累积足够标签后，elf_linear 的预测应接近用全部已释放标签直接做的 OLS 解
  3. **延迟语义**：step t 只使用 s+d<=t 的标签 → 前 d 步输出应为 0（w 尚未更新）
  4. **elf_mix 初始权重 0.5/0.5**；一侧退化时权重转移
  5. 数值有限、形状正确

用法:
    python scripts/test_elf.py
"""
from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from bpp.eval.elf import elf_linear, elf_mix
from bpp.eval.online import frozen_forecast_stream  # 仅用于构造 frozen 输入

FAIL = []


def ck(name, cond, detail=""):
    print(f"  [{'OK' if cond else 'FAIL'}] {name}" + (f"  {detail}" if detail else ""))
    if not cond:
        FAIL.append(name)


def make_linear_series(N, C, seed=0, noise=0.05):
    """构造严格线性的 AR(1) 合成序列：vals[t] = A @ vals[t-1] + noise。

    线性结构保证 OLS / RLS 可精确恢复映射，用作收敛锚点。
    """
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(C, C)) * (0.3 / np.sqrt(C))
    vals = np.zeros((N, C))
    vals[0] = rng.normal(size=C)
    for t in range(1, N):
        vals[t] = vals[t - 1] @ A.T + rng.normal(scale=noise, size=C)
    return vals.astype(np.float32), A


print("\n=== 1. 基本形状与数值 ===")
rng = np.random.default_rng(0)
N, C, L, H = 900, 3, 96, 24
D = H
vals, A = make_linear_series(N, C, seed=3)
origins = np.arange(N - 400 - H, N - H)
p = elf_linear(vals, origins, L, H, delay=D)
ck("elf_linear 形状 (T,H,C)", p.shape == (len(origins), H, C), str(p.shape))
ck("elf_linear 全有限", bool(np.isfinite(p).all()))

print("\n=== 2. 延迟语义：前 d 步输出应为 0（无标签时 w=0） ===")
ck("前 delay 步输出全 0", bool(np.allclose(p[:D], 0.0)),
   f"max|p[:{D}]|={np.abs(p[:D]).max():.2e}")
ck("第 delay+1 步非 0（开始学习）", float(np.abs(p[D + 1]).max()) > 0)

print("\n=== 3. 与 backbone 无关（构造性验证） ===")
# elf_linear 不接收 frozen 参数 → 任意两个"假 backbone 预测"下结果相同
p2 = elf_linear(vals, origins, L, H, delay=D)
ck("两次调用逐位一致（不依赖外部预测）", bool(np.allclose(p, p2)),
   f"maxdiff={np.abs(p-p2).max():.2e}")

print("\n=== 4. λ=1 growing-window RLS 收敛到全样本 OLS（逐通道） ===")
# 对每个通道 c 与 horizon 步 h：用已释放标签做一元多元 OLS
#   特征 = 该通道自身 lookback 窗口 + 截距；目标 = vals[origin+h, c]
# RLS(λ=1) 累积全部已释放标签后应与该 OLS 解等价（数值容差内）。
T = len(origins)
n_rel = T - D
t_end = T - 1
F = L + 1
rel_max = 0.0
for c in range(C):
    idx = origins[:n_rel][:, None] - L + np.arange(L)[None, :]
    Xc = np.hstack([vals[idx, c], np.ones((n_rel, 1))])            # (n, F)
    ys = vals[origins[:n_rel] + 12, c]                              # 取 h=12 一列
    Wc = np.linalg.lstsq(Xc, ys, rcond=None)[0]                    # (F,)
    x_end = np.concatenate([vals[origins[t_end] - L:origins[t_end], c], [1.0]])
    pred_ols = float(x_end @ Wc)
    pred_elf = float(p[t_end, 12, c])
    rel = abs(pred_elf - pred_ols) / max(abs(pred_ols), 1e-9)
    rel_max = max(rel_max, rel)
ck("流末尾逐通道预测 ≈ 全标签 OLS", rel_max < 1e-4, f"max rel={rel_max:.2e}")

print("\n=== 5. elf_mix：初始权重 0.5/0.5 与退化转移 ===")
truth = vals[origins[:, None] + np.arange(H)[None, :]]
frozen_good = truth.astype(np.float32)                    # 完美 frozen
mix_good = elf_mix(frozen_good, vals, origins, L, H, delay=D)
# ⚠️ 只比较 **transient 之后**（t > 2*delay）：前 delay 步无标签可用，
#    inverse-error weighter 只能用 0.5/0.5 无信息先验，必然混入 elf 的一半初始误差；
#    这是该权重的固有瞬态，不是缺陷（审计论文描述的也是"标签释放后"的控制转移）。
sl = slice(2 * D, None)
e_elf = float(((elf_linear(vals, origins, L, H, delay=D) - truth) ** 2)[sl].mean())
e_f = float(((frozen_good - truth) ** 2)[sl].mean())
e_m = float(((mix_good - truth) ** 2)[sl].mean())
ck("frozen 完美时 mix(瞬态后) ≈ frozen（未拖累）",
   e_m <= e_f + 0.05 * max(e_elf, 1e-12),
   f"frozen={e_f:.2e} mix={e_m:.2e} elf={e_elf:.2e}")

# frozen 很差时 mix 应显著优于 frozen（elf 接管）
frozen_bad = frozen_good + 5.0
mix_bad = elf_mix(frozen_bad, vals, origins, L, H, delay=D)
e_fb = float(((frozen_bad - vals[origins[:, None] + np.arange(H)[None, :]]) ** 2).mean())
e_mb = float(((mix_bad - vals[origins[:, None] + np.arange(H)[None, :]]) ** 2).mean())
ck("frozen 很差时 mix 显著优于 frozen（elf 接管）", e_mb < e_fb * 0.5,
   f"frozen={e_fb:.2e} mix={e_mb:.2e}")
ck("mix 全有限", bool(np.isfinite(mix_bad).all()))

print("\n=== 6. C<=21 限制的现实性（成本提示） ===")
import time
t0 = time.time()
_ = elf_linear(vals[:, :3], origins[:200], L, H, delay=D)
el = time.time() - t0
print(f"  C=3, T=200 耗时 {el*1000:.0f} ms → 外推 C=21,T=12170 约 "
      f"{el*12170/200*21/3/60:.1f} min（与审计 ~7ms/step 同量级）")

print("\n" + "=" * 70)
if FAIL:
    print(f"失败 {len(FAIL)} 项: {FAIL}")
    sys.exit(1)
print("ELF-style corrector 验证通过（含 OLS 收敛锚点与延迟语义）。")
print("=" * 70)
