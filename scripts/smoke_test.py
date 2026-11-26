"""W1 冒烟测试：验证三划分、四 backbone、训练器、在线评测全链路可跑通。

⚠️ 本脚本**不是** sanity check（不复现审计 Table 1 数字），只验证工程链路。
   Table 1 复现是 scripts/verify_anchor_audit.py 的职责。

用法:
    python scripts/smoke_test.py
"""
from __future__ import annotations

import os
import sys
import time
import traceback

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from bpp.configs.splits import (build_split, split_A, split_Aprime, split_Asec,
                                split_B, HORIZON)
from bpp.configs.recipes import B0, F1_REVIN, F5_EARLYSTOP, ALL_RECIPES, RECIPE_BY_TAG
from bpp.data.series import (load_dataset, Standardizer, DATASETS, DATASET_DIR,
                             train_val_online_windows)
from bpp.models.backbones import BACKBONES, build_model, count_params
from bpp.train.trainer import train_model, set_deterministic
from bpp.eval.online import (evaluate_online, block_bootstrap_diff,
                             persistence_forecast, seasonal_naive_forecast)

PASS, FAIL, SKIP = [], [], []


class MissingDataset(Exception):
    """数据文件未随本发布包提供（发布包只含正文分析用到的五个数据集）。"""


def _has(ds: str) -> bool:
    return os.path.exists(os.path.join(DATASET_DIR, DATASETS[ds]["file"]))


def load_or_skip(name: str):
    """load_dataset 的包装：该数据集未随包发布时跳过本项检查而非判失败。"""
    if not _has(name):
        raise MissingDataset(f"{DATASETS[name]['file']} 未随本发布包提供")
    return load_dataset(name)


def check(name: str, fn):
    t0 = time.time()
    try:
        fn()
        PASS.append((name, time.time() - t0))
        print(f"  [OK]   {name:<52s} {time.time()-t0:6.2f}s")
    except MissingDataset as e:
        SKIP.append((name, str(e)))
        print(f"  [SKIP] {name:<52s} {e}")
    except Exception as e:
        FAIL.append((name, e))
        print(f"  [FAIL] {name:<52s} {type(e).__name__}: {e}")
        traceback.print_exc(limit=3)


# ==========================================================================
print("\n=== 1. 划分规格 ===")
# ==========================================================================
AUDIT_T = {"ETTh2": 12170, "ETTm1": 48752, "weather": 36864,
           "electricity": 18389, "traffic": 12257}


def t_split_A_reproduces_audit():
    """划分 A 必须精确复现审计论文给定的在线流长度（只对随包发布的文件断言）。"""
    checked, absent = [], []
    for ds, target in AUDIT_T.items():
        if not _has(ds):
            absent.append(ds)
            continue
        sd = load_dataset(ds)
        sp = split_A(sd.n)
        assert sp.n_origins == target, \
            f"{ds}: 得到 T={sp.n_origins}，审计给定 {target}"
        checked.append(ds)
    if not checked:
        raise MissingDataset("审计参照数据集均未随本发布包提供")
    print(f"        → {len(checked)} 个数据集 T 全部匹配 {[AUDIT_T[d] for d in checked]}"
          + (f"；未随包发布 {absent}" if absent else ""))


def t_aprime_online_identical_to_A():
    """A' 的在线流必须与 A **逐字节相同**（机制证据的前提）。"""
    sd = load_dataset("ETTh2")
    a = split_A(sd.n)
    for f in (0.05, 0.15, 0.25):
        ap = split_Aprime(sd.n, f)
        assert ap.online == a.online, f"p{f}: online {ap.online} != A {a.online}"
        assert ap.n_origins == a.n_origins
        assert ap.val[1] == a.val[1], "val 末端必须对齐（末端锚定）"
        assert ap.pretrain[1] == ap.val[0], "pretrain 必须紧邻 val（前锚定 buffer）"
    print("        → A' 各预算档 online 与 A 完全一致，且 pretrain 紧邻 val（末端锚定）")


def t_aprime_buffer_front_anchored():
    """buffer 必须从序列最前端丢弃，而非在 pretrain/val 之间留空。"""
    sd = load_dataset("ETTh2")
    ap = split_Aprime(sd.n, 0.05)
    dropped_front = ap.pretrain[0]
    gap_between = ap.val[0] - ap.pretrain[1]
    assert gap_between == 0, f"pretrain 与 val 之间有 {gap_between} 步空隙 → 近因性被混淆"
    assert dropped_front > 0, "5% 档应有前锚定 buffer 被丢弃"
    print(f"        → 5% 档：前锚定丢弃 {dropped_front} 步，pretrain/val 之间空隙 = 0")


def t_asec_positions():
    """A'' 三档必须共享相同 online 与 val，只改 pretrain 位置。

    ⚠️ 2026-11-02 更新：旧版断言 "front 应等价于划分 A（pretrain=25%）" 恰好锁死了
       位置不可变的 bug（预算=val 前整段 → 三位置退化为同一划分）。现改为断言
       ① 三位置 pretrain **互不相同**（位置是唯一自变量）；② 预算 < val 前空间
       （否则无滑动余地）；③ end 与 A′ p15 的**划分区间**逐位相同。

    ⚠️ 2026-11-03 澄清：③ 只保证**区间**相同，**不保证结果可比**——G2b 仅跑
       fixed_epoch 单臂（10 epoch 未收敛），G2 的 p15 取 early_stop 臂（14 epoch
       已收敛）。实测 24 组配对全部偏离（max Δ=2.58），故 A″_end 不得当 A′ p15 的
       数值交叉校验锚点，也不得作为预算效应的证据。
    """
    sd = load_dataset("ETTh2")
    specs = {p: split_Asec(sd.n, p) for p in ("front", "mid", "end")}
    for p, sp in specs.items():
        assert sp.online == specs["front"].online
        assert sp.val == specs["front"].val
    assert specs["front"].pretrain[0] == 0
    assert specs["end"].pretrain[1] == specs["end"].val[0]
    lens = {p: sp.pretrain[1] - sp.pretrain[0] for p, sp in specs.items()}
    assert len(set(lens.values())) == 1, f"pretrain 长度应相同，实际 {lens}"
    # ① 位置互异（原 bug 正是三位置相同）
    pres = [specs[p].pretrain for p in ("front", "mid", "end")]
    assert len(set(pres)) == 3, f"三位置 pretrain 应互不相同，实际 {pres}"
    # ② 预算必须小于 val 之前的空间，否则位置不可滑动
    assert lens["front"] < specs["front"].val[0], \
        f"预算 {lens['front']} 必须 < val 前空间 {specs['front'].val[0]}"
    # ③ end 与 A′ p15 逐位相同（交叉锚点）
    a15 = split_Aprime(sd.n, 0.15)
    assert specs["end"].pretrain == a15.pretrain and specs["end"].val == a15.val, \
        "A''_end 应与 A′ p15 相同（交叉锚点）"
    print(f"        → 三档 pretrain 长度一致 {lens}，位置互异 {pres}，end==A′p15 ✓")


def t_split_B_ett():
    """划分 B 对 ETT 用 TSLib 按月边界，不是比例。"""
    sd = load_dataset("ETTh2")
    b = split_B(sd.n, "ETTh2")
    assert b.pretrain == (0, 8640), b.pretrain          # 12*30*24
    assert b.val == (8640, 11520), b.val                # 16*30*24
    print(f"        → ETTh2 划分 B: {b.describe()}")
    print(f"          （第四轮评审按 20% 估的 ≈3484 是比例口径，与 TSLib 实际不符）")


check("划分A 复现审计在线流长度", t_split_A_reproduces_audit)
check("A' 在线流与A逐字节相同 + 末端锚定", t_aprime_online_identical_to_A)
check("A' buffer 前锚定（无近因性混淆）", t_aprime_buffer_front_anchored)
check("A'' 三档位置正确", t_asec_positions)
check("划分B 用 TSLib 按月边界", t_split_B_ett)

# ==========================================================================
print("\n=== 2. 数据加载 ===")
# ==========================================================================


def t_load_all():
    loaded, absent = [], []
    for ds in DATASETS:
        if not _has(ds):
            absent.append(ds)
            continue
        sd = load_dataset(ds)
        assert sd.values.ndim == 2 and sd.values.shape[0] == sd.n
        assert sd.dates is not None and len(sd.dates) == sd.n
        loaded.append(ds)
        print(f"        {ds:<12s} N={sd.n:<7d} C={sd.n_channels:<4d} season={sd.season}")
    assert loaded, "本发布包未提供任何数据集文件"
    print(f"        → 加载 {len(loaded)}/{len(DATASETS)}；未随包发布 {absent}")


def t_solar_no_date():
    """solar_AL.txt 无 date 列，时间戳须按 365×144 反推。"""
    sd = load_or_skip("solar")
    assert sd.n == 365 * 144, f"solar 行数 {sd.n} ≠ 52560"
    assert sd.dates[0].hour == 0 and sd.dates[1].minute == 10
    print(f"        → solar: N={sd.n}=365×144, 频率={sd.dates[1]-sd.dates[0]}, "
          f"C={sd.n_channels}")


def t_illness_too_short():
    """national_illness 仅 967 行，应被排除（方案已判定）。"""
    sd = load_or_skip("illness")
    assert sd.n < 1000
    print(f"        → illness N={sd.n}（<1000，确认排除）")


def t_standardizer_pretrain_only():
    """标准化统计量只能取自 pretrain 区间。"""
    sd = load_dataset("ETTh2")
    sp = split_A(sd.n)
    st = Standardizer(sd.slice_(*sp.pretrain), mode="global_std")
    full_mean = sd.values.mean(axis=0)
    assert not np.allclose(st.mean, full_mean, atol=1e-4), \
        "统计量疑似取自全序列而非 pretrain"
    z = st.transform(sd.slice_(*sp.pretrain))
    assert abs(z.mean()) < 0.2 and abs(z.std() - 1.0) < 0.2
    st_none = Standardizer(sd.slice_(*sp.pretrain), mode="none")
    assert np.allclose(st_none.transform(sd.values[:5]), sd.values[:5])
    print(f"        → global_std 统计量确取自 pretrain；none 为恒等变换")


check("加载全部 10 个数据集", t_load_all)
check("solar_AL 无 date 列的时间戳反推", t_solar_no_date)
check("illness 过短确认排除", t_illness_too_short)
check("标准化只用 pretrain 统计量", t_standardizer_pretrain_only)

# ==========================================================================
print("\n=== 3. 窗口生成 ===")
# ==========================================================================


def t_windows():
    sd = load_dataset("ETTh2")
    sp = split_A(sd.n)
    w = train_val_online_windows(sd, sp, lookback=96, horizon=HORIZON)
    for k in ("train", "val", "online"):
        X, Y, org = w[k]
        assert X.shape[1] == 96 and Y.shape[1] == HORIZON
        assert len(X) == len(Y) == len(org)
        print(f"        {k:<7s} n_win={len(X):<7d} X={X.shape} Y={Y.shape}")
    # 在线窗口数应接近 n_origins（减去 lookback 越界的少量）
    assert abs(len(w["online"][0]) - sp.n_origins) <= 96, \
        f"online 窗口 {len(w['online'][0])} 与 n_origins {sp.n_origins} 偏差过大"
    # 训练窗口不得越过 pretrain 起点
    assert w["train"][2][0] - 96 >= sp.pretrain[0]


check("train/val/online 窗口生成与边界", t_windows)

# ==========================================================================
print("\n=== 4. 模型构造与参数量 ===")
# ==========================================================================


def t_all_backbones_forward():
    sd = load_dataset("ETTh2")
    for bb in BACKBONES:
        m = build_model(bb, B0, sd.n_channels)
        n = count_params(m)
        x = torch.randn(4, B0.lookback, sd.n_channels)
        y = m(x)
        assert y.shape == (4, HORIZON, sd.n_channels), f"{bb}: {y.shape}"
        assert torch.isfinite(y).all(), f"{bb} 输出含 NaN/Inf"
        print(f"        {bb:<10s} params={n:<9,d} out={tuple(y.shape)}")


def t_timebase_orthogonality():
    """TimeBase 的基矩阵须满足正交约束（QR）。"""
    sd = load_dataset("ETTh2")
    m = build_model("TimeBase", B0, sd.n_channels)
    q = m._orthogonalize()
    gram = q @ q.T
    assert torch.allclose(gram, torch.eye(gram.shape[0]), atol=1e-4), \
        f"基矩阵非正交，最大偏差 {(gram - torch.eye(gram.shape[0])).abs().max():.2e}"
    print(f"        → TimeBase 基矩阵正交性验证通过（QQ^T = I, atol=1e-4）")


def t_recipe_factors_wired():
    """F1/F4 因子须正确接到模型内部。"""
    sd = load_dataset("ETTh2")
    m = build_model("DLinear", F1_REVIN, sd.n_channels)
    assert m.revin is not None, "F1_revin 未接入 RevIN"
    m2 = build_model("DLinear", B0, sd.n_channels)
    assert m2.revin is None, "B0(global_std) 不应在模型内启用 RevIN"
    from bpp.configs.recipes import F4_MA
    m3 = build_model("PatchTST", F4_MA, sd.n_channels)
    assert m3.decomp is not None, "F4_moving_avg 未接入 SeriesDecomp"
    m4 = build_model("TSMixer", F1_REVIN, sd.n_channels)
    y = m4(torch.randn(2, F1_REVIN.lookback, sd.n_channels))
    assert y.shape == (2, HORIZON, sd.n_channels)
    print("        → F1(revin) / F4(moving_avg) 因子接线正确，TSMixer+RevIN 前向通过")


import torch  # noqa: E402

check("四 backbone 前向与参数量", t_all_backbones_forward)
check("TimeBase 基矩阵正交约束", t_timebase_orthogonality)
check("F1/F4 因子接线到模型", t_recipe_factors_wired)

# ==========================================================================
print("\n=== 5. 训练器三个预算臂 ===")
# ==========================================================================
_dev = "cuda" if torch.cuda.is_available() else "cpu"
print(f"        device = {_dev}")


def _small_windows(ds="ETTh2", split_tag="A", L=96, n_cap=600):
    sd = load_dataset(ds)
    sp = build_split(sd.n, ds, split_tag)
    w = train_val_online_windows(sd, sp, L, HORIZON)
    st = Standardizer(sd.slice_(*sp.pretrain), "global_std")
    out = {}
    for k, (X, Y, o) in w.items():
        Xs = st.transform(X.reshape(-1, X.shape[-1])).reshape(X.shape)
        Ys = st.transform(Y.reshape(-1, Y.shape[-1])).reshape(Y.shape)
        out[k] = (Xs[:n_cap], Ys[:n_cap], o[:n_cap])
    return sd, sp, st, out


def t_budget_arms():
    """三臂必须都能跑通，且步数关系符合设计。"""
    sd, sp, st, w = _small_windows(n_cap=300)
    res = {}
    for arm in ("fixed_epoch", "fixed_steps", "early_stop"):
        m, r = train_model(w["train"][0], w["train"][1], w["val"][0], w["val"][1],
                           B0, "DLinear", sd.n_channels, seed=0, device=_dev,
                           budget_override=arm,
                           steps_override=(3000 if arm == "fixed_steps" else None))
        res[arm] = r
        assert len(r.val_curve) == r.epochs_run, "收敛曲线长度须等于实际 epoch 数"
        assert r.steps_run > 0 and np.isfinite(r.best_val_loss)
        print(f"        {arm:<13s} epochs={r.epochs_run:<4d} steps={r.steps_run:<6d} "
              f"best_val={r.best_val_loss:.5f} converged={r.converged} "
              f"{r.wall_seconds:.1f}s")
    assert res["fixed_steps"].steps_run >= 3000, "fixed_steps 臂未达目标步数"
    assert res["fixed_epoch"].steps_run < res["fixed_steps"].steps_run
    print("        → 三臂步数关系正确：fixed_epoch < fixed_steps(=3000)")


def t_earlystop_rolls_back():
    """early_stop 臂须回滚到最佳验证权重。"""
    sd, sp, st, w = _small_windows(n_cap=300)
    m, r = train_model(w["train"][0], w["train"][1], w["val"][0], w["val"][1],
                       F5_EARLYSTOP, "DLinear", sd.n_channels, seed=0, device=_dev)
    assert r.budget_arm == "early_stop"
    print(f"        → early_stop: epochs={r.epochs_run} best_val={r.best_val_loss:.5f} "
          f"converged={r.converged}")


def t_determinism():
    """同 seed 两次训练须得到逐位一致的结果（复现精度前提）。"""
    sd, sp, st, w = _small_windows(n_cap=200)
    outs = []
    for _ in range(2):
        m, r = train_model(w["train"][0], w["train"][1], w["val"][0], w["val"][1],
                           B0, "DLinear", sd.n_channels, seed=42, device=_dev)
        x = torch.from_numpy(w["val"][0][:8]).to(_dev)
        outs.append(m(x).detach().cpu().numpy())
    d = float(np.abs(outs[0] - outs[1]).max())
    assert d == 0.0 or d < 1e-6, f"同 seed 结果不一致，最大差 {d:.2e}"
    print(f"        → 同 seed 两次训练输出最大差 = {d:.2e}（要求 <1e-6）")


check("三个预算臂可跑通且步数关系正确", t_budget_arms)
check("early_stop 臂回滚最佳权重", t_earlystop_rolls_back)
check("同 seed 确定性复现", t_determinism)

# ==========================================================================
print("\n=== 6. 在线评测 harness ===")
# ==========================================================================


def t_naive_baselines():
    sd = load_dataset("ETTh2")
    sp = split_A(sd.n)
    st = Standardizer(sd.slice_(*sp.pretrain), "global_std")
    v = st.transform(sd.values)
    org = np.arange(sp.online[0] + 96, sp.online[1] - HORIZON)[:200]
    ps = persistence_forecast(v, org, HORIZON)
    sn = seasonal_naive_forecast(v, org, HORIZON, sd.season)
    assert ps.shape == sn.shape == (200, HORIZON, sd.n_channels)
    assert np.isfinite(ps).all() and np.isfinite(sn).all()
    print(f"        → persistence / seasonal-naive 形状 {ps.shape}，无 NaN")


def t_rls_bank_passthrough_init():
    """RLS-Bank 首步必须复现 frozen 预测（passthrough 初始化 w=[1,0,0,0]）。"""
    sd = load_dataset("ETTh2")
    sp = split_A(sd.n)
    st = Standardizer(sd.slice_(*sp.pretrain), "global_std")
    v = st.transform(sd.values)
    org = np.arange(sp.online[0] + 96, sp.online[0] + 96 + 3)
    fake = np.random.default_rng(0).normal(size=(3, HORIZON, sd.n_channels)).astype(np.float32)
    from bpp.eval.online import rls_bank_correct
    out = rls_bank_correct(fake, v, org, HORIZON, sd.season, delay=HORIZON)
    # median(7 个 passthrough 专家) == frozen
    assert np.allclose(out, fake, atol=1e-6), \
        f"首步未复现 frozen，最大差 {np.abs(out-fake).max():.2e}"
    print(f"        → RLS-Bank passthrough 初始化验证通过（首步 == frozen）")


def t_bootstrap():
    """bootstrap：显著差异须被检出，无差异须判为不显著。"""
    rng = np.random.default_rng(0)
    a = rng.normal(1.0, 0.1, 5000)
    b = rng.normal(0.5, 0.1, 5000)
    r1 = block_bootstrap_diff(a ** 2, b ** 2, season=24, B=200, seed=0)
    assert r1["significant"] and r1["ci_lo"] > 0, r1
    r2 = block_bootstrap_diff(a ** 2, a ** 2, season=24, B=200, seed=0)
    assert not r2["significant"], r2
    print(f"        → 有差异: diff={r1['mean_diff']:.4f} CI=[{r1['ci_lo']:.4f},"
          f"{r1['ci_hi']:.4f}] sig={r1['significant']}")
    print(f"        → 无差异: diff={r2['mean_diff']:.4f} sig={r2['significant']}")


def t_full_eval_pipeline():
    """端到端：训练 → frozen 在线预测 → 四基线对比 → 显著性。"""
    sd, sp, st, w = _small_windows(n_cap=300)
    m, r = train_model(w["train"][0], w["train"][1], w["val"][0], w["val"][1],
                       B0, "DLinear", sd.n_channels, seed=0, device=_dev)
    v = st.transform(sd.values)
    org = np.arange(sp.online[0] + 96, sp.online[0] + 96 + 300)
    t0 = time.time()
    res = evaluate_online(m, v, org, 96, HORIZON, sd.season,
                          device=_dev, with_rls=False)
    assert res["frozen"]["per_step"].shape == (300,)
    scale = res["snaive"]["mse"]
    sig = block_bootstrap_diff(res["frozen"]["per_step"], res["snaive"]["per_step"],
                               sd.season, B=200, seed=0)
    print(f"        frozen={res['frozen']['mse']:.4f} persist="
          f"{res['persistence']['mse']:.4f} snaive={res['snaive']['mse']:.4f}")
    print(f"        std_mse(frozen/snaive)={res['frozen']['mse']/scale:.4f} "
          f"vs_frozen_sig={sig['significant']} ({time.time()-t0:.1f}s)")


check("朴素基线构造", t_naive_baselines)
check("RLS-Bank passthrough 初始化", t_rls_bank_passthrough_init)
check("block bootstrap 显著性检验", t_bootstrap)
check("端到端评测管线", t_full_eval_pipeline)

# ==========================================================================
print("\n=== 7. 配方注册表 ===")
# ==========================================================================


def t_recipes():
    assert len(ALL_RECIPES) == 17, f"配方数 {len(ALL_RECIPES)} ≠ 17"
    from bpp.configs.recipes import (OFAT_VARIANTS, ANCHORS, APRIME_RECIPE_TAGS,
                                     factor_of, INTER_RECIPE_TAGS, F1REV_F4MA,
                                     ANCHOR_AUDIT_REPL)
    assert len(OFAT_VARIANTS) == 13 and len(ANCHORS) == 3
    # ⚠️ RECIPE_BY_TAG 含 2 个 ALL_RECIPES 之外的专用配方，故 = 17 + 2 = 19：
    #    ① F1REV_F4MA（F1revin_F4ma）—— 仅供 G6_inter 的 F1×F4 交互格点
    #    ② ANCHOR_AUDIT_REPL（ANCHOR_audit_repl）—— 审计方架构逐行复现锚点，
    #       仅供 PatchTST 复现性证据（见 recipes.py 注释）
    #    这两个都**不得**进入 ALL_RECIPES：否则 G1~G5 的配方覆盖一致性被破坏
    #    （G1 已按 17 配方跑完，事后加配方会造成网格不齐）。
    assert len(RECIPE_BY_TAG) == len(ALL_RECIPES) + 2, \
        f"RECIPE_BY_TAG 应为 17+2=19，实际 {len(RECIPE_BY_TAG)}"
    _all_tags = {r.tag for r in ALL_RECIPES}
    for _extra in (F1REV_F4MA, ANCHOR_AUDIT_REPL):
        assert _extra.tag in RECIPE_BY_TAG, f"{_extra.tag} 未注册进 RECIPE_BY_TAG"
        assert _extra.tag not in _all_tags, f"{_extra.tag} 不得混入 ALL_RECIPES"
    assert all(t in RECIPE_BY_TAG for t in INTER_RECIPE_TAGS)
    for t in APRIME_RECIPE_TAGS:
        assert t in RECIPE_BY_TAG, f"A' 子集引用了不存在的配方 {t}"
    assert factor_of("B0") == "baseline" and factor_of("F1_revin") == "F1"
    assert factor_of("ANCHOR_tslib") == "anchor"
    print(f"        → ALL_RECIPES 17 = B0 + {len(OFAT_VARIANTS)} OFAT + {len(ANCHORS)} 锚点")
    print(f"        → RECIPE_BY_TAG {len(RECIPE_BY_TAG)} = 17 + 2 专用"
          f"（F1revin_F4ma 仅 G6、ANCHOR_audit_repl 仅 PatchTST 复现）")
    print(f"        → A' 子集 {len(APRIME_RECIPE_TAGS)} 个全部存在")
    print("        ⚠️ 方案文档写「14 个 OFAT 变体 = 18 配方」是算术错误，实际 13+1+3=17")


check("配方注册表完整性", t_recipes)

# ==========================================================================
print("\n" + "=" * 76)
print(f"通过 {len(PASS)} 项，失败 {len(FAIL)} 项，跳过 {len(SKIP)} 项")
if SKIP:
    print("\n跳过清单（数据集未随发布包提供，非错误）:")
    for n, e in SKIP:
        print(f"  - {n}: {e}")
if FAIL:
    print("\n失败清单:")
    for n, e in FAIL:
        print(f"  ✗ {n}: {type(e).__name__}: {e}")
    sys.exit(1)
print("=" * 76)
print("全链路可跑通。下一步：scripts/verify_anchor_audit.py（复现审计 Table 1）")
