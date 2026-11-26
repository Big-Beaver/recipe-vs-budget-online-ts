"""RLS-Bank 正确性与性能验证。

必须回答两个问题：
  1. **向量化版本与朴素版本是否数值等价？**（否则是拿正确性换速度）
  2. **在真实规模 T 上耗时多少？**（决定 G1~G5 网格的可行性）

用法:
    python scripts/test_rls_bank.py
"""
from __future__ import annotations

import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from bpp.configs.splits import split_A, HORIZON
from bpp.data.series import load_dataset, Standardizer
from bpp.eval.online import rls_bank_correct, _rls_bank_naive

FAIL = []


def check_equiv(T: int, C: int, H: int, season: int, seed: int = 0):
    """向量化 vs 朴素：必须逐元素接近。"""
    rng = np.random.default_rng(seed)
    N = 3000 + T
    values = rng.normal(size=(N, C)).cumsum(axis=0).astype(np.float32)
    origins = np.arange(N - T - H, N - H, dtype=np.int64)
    assert len(origins) == T, f"{len(origins)} != {T}"
    frozen = (values[origins[:, None] + np.arange(H)[None, :]]
              + rng.normal(scale=0.1, size=(T, H, C))).astype(np.float32)

    t0 = time.time()
    fast = rls_bank_correct(frozen, values, origins, H, season, delay=H)
    t_fast = time.time() - t0

    t0 = time.time()
    slow = _rls_bank_naive(frozen, values, origins, H, season, delay=H)
    t_slow = time.time() - t0

    diff = np.abs(fast.astype(np.float64) - slow.astype(np.float64))
    md = float(diff.max())
    rel = float(diff.max() / max(np.abs(slow).max(), 1e-9))
    ok = md < 1e-6 or rel < 1e-6
    print(f"  [{'OK' if ok else 'FAIL'}] T={T:<5d} C={C:<4d} H={H} season={season:<4d} "
          f"maxdiff={md:.3e} rel={rel:.3e}  fast={t_fast:.2f}s slow={t_slow:.2f}s "
          f"speedup={t_slow/max(t_fast,1e-9):.0f}x")
    if not ok:
        FAIL.append(f"等价性 T={T} C={C}: maxdiff={md:.3e}")
    return t_fast, md


def check_passthrough(T: int = 3, C: int = 7, H: int = HORIZON, season: int = 24):
    """首步（尚无任何标签释放）必须复现 frozen：w=[1,0,0,0] 的 passthrough 初始化。"""
    rng = np.random.default_rng(0)
    N = 500
    values = rng.normal(size=(N, C)).astype(np.float32)
    origins = np.arange(200, 200 + T, dtype=np.int64)
    frozen = rng.normal(size=(T, H, C)).astype(np.float32)
    # delay 极大 → 循环内永不释放任何标签 → 全程 passthrough
    out = rls_bank_correct(frozen, values, origins, H, season, delay=10**6)
    d = float(np.abs(out - frozen).max())
    ok = d < 1e-6
    print(f"  [{'OK' if ok else 'FAIL'}] passthrough 初始化（delay=1e6，无标签释放）"
          f" maxdiff={d:.3e}")
    if not ok:
        FAIL.append(f"passthrough: maxdiff={d:.3e}")


def check_median_absorbs_explosion(C: int = 321, T: int = 300, H: int = HORIZON,
                                   season: int = 24):
    """审计方称 per-coordinate median 能吸收爆炸的专家。构造重尾流验证输出有限。"""
    rng = np.random.default_rng(1)
    N = 2000 + T
    # 重尾 + level shift，模仿 Electricity 的困难特性
    values = rng.standard_t(df=2.5, size=(N, C)).cumsum(axis=0).astype(np.float32)
    values[N // 2:] += 50.0
    origins = np.arange(N - T - H, N - H, dtype=np.int64)
    frozen = (values[origins[:, None] + np.arange(H)[None, :]]
              + rng.normal(scale=1.0, size=(T, H, C))).astype(np.float32)
    t0 = time.time()
    out = rls_bank_correct(frozen, values, origins, H, season, delay=H)
    el = time.time() - t0
    finite = bool(np.isfinite(out).all())
    bounded = float(np.abs(out).max()) < 1e6
    ok = finite and bounded
    print(f"  [{'OK' if ok else 'FAIL'}] 重尾+level shift (C={C}, T={T}): "
          f"finite={finite} max|out|={np.abs(out).max():.3e} bounded={bounded} "
          f"{el:.2f}s")
    if not ok:
        FAIL.append(f"重尾吸收: finite={finite} bounded={bounded}")


def bench_realistic(dataset: str, T: int, seed: int = 0):
    """在真实数据集上测 RLS-Bank 耗时，推算全网格开销。"""
    sd = load_dataset(dataset)
    sp = split_A(sd.n)
    st = Standardizer(sd.slice_(*sp.pretrain), "global_std")
    v = st.transform(sd.values)
    origins = np.arange(sp.online[0] + 96, sp.online[1] - HORIZON, dtype=np.int64)
    origins = origins[:T]
    idx = origins[:, None] + np.arange(HORIZON)[None, :]
    frozen = v[np.clip(idx, 0, sd.n - 1)].astype(np.float32)
    rng = np.random.default_rng(seed)
    frozen = frozen + rng.normal(scale=0.1, size=frozen.shape).astype(np.float32)

    t0 = time.time()
    out = rls_bank_correct(frozen, v, origins, HORIZON, sd.season, delay=HORIZON)
    el = time.time() - t0
    per_step = el / max(T, 1) * 1e6     # μs/step（全通道）
    print(f"  [BENCH] {dataset:<12s} C={sd.n_channels:<4d} T={T:<6d} "
          f"耗时={el:7.2f}s  = {per_step:8.1f} μs/step  finite={np.isfinite(out).all()}")
    return el, sd.n_channels, T


if __name__ == "__main__":
    print("\n=== 1. 向量化 vs 朴素实现的数值等价性 ===")
    check_equiv(T=40, C=2, H=4, season=8)
    check_equiv(T=60, C=3, H=6, season=12)
    check_equiv(T=50, C=7, H=HORIZON, season=24)
    # 不同 delay 语义
    print("\n=== 2. 不同 delay 下的等价性 ===")
    for d in (4, 8, 16):
        rng = np.random.default_rng(7)
        N, T, C, H, S = 2000, 40, 3, 6, 12
        values = rng.normal(size=(N, C)).cumsum(axis=0).astype(np.float32)
        origins = np.arange(N - T - H, N - H, dtype=np.int64)
        frozen = (values[origins[:, None] + np.arange(H)[None, :]]
                  + rng.normal(scale=0.1, size=(T, H, C))).astype(np.float32)
        f = rls_bank_correct(frozen, values, origins, H, S, delay=d)
        s = _rls_bank_naive(frozen, values, origins, H, S, delay=d)
        md = float(np.abs(f - s).max())
        ok = md < 1e-6
        print(f"  [{'OK' if ok else 'FAIL'}] delay={d:<3d} maxdiff={md:.3e}")
        if not ok:
            FAIL.append(f"delay={d}: maxdiff={md:.3e}")

    print("\n=== 3. passthrough 初始化 ===")
    check_passthrough()

    print("\n=== 4. 重尾 + level shift 下 median 吸收爆炸专家 ===")
    check_median_absorbs_explosion()

    print("\n=== 5. 真实数据集性能基准 ===")
    bench_realistic("ETTh2", T=12170)          # 全量在线流
    bench_realistic("ETTm1", T=4000)           # 抽样（全量 48752 太久）
    bench_realistic("electricity", T=500)      # C=321 宽流抽样

    print("\n" + "=" * 76)
    if FAIL:
        print(f"失败 {len(FAIL)} 项:")
        for f in FAIL:
            print(f"  ✗ {f}")
        sys.exit(1)
    print("RLS-Bank 向量化实现：数值等价性通过，可用于全网格。")
    print("=" * 76)
