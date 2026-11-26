"""网格运行器 —— G1~G5 的统一执行入口，支持断点续跑。

设计原则（可靠性优先）：
  1. **断点续跑**：每个 run 落盘为独立文件，存在即跳过；中断后可直接重跑同一命令
  2. **原子写入**：先写 .tmp 再 rename，避免中断产生半截文件被误判为已完成
  3. **单 run 隔离**：某个 run 抛异常只记录失败，不中断整个网格
  4. **全量留痕**：per-step MSE 数组存 npz（供 bootstrap 与 Fig 1~7），
     元数据与汇总追加到 meta.jsonl（供 L1/L2 汇总表）

网格定义（《最终方案》3.6）：
  pilot_minimal : B2 极简族 F5/F6 pilot（决定 Table 1 的因子排除依据）
  G1  划分 A 全因子      : 17 配方 × 4 backbone × {ETTh2, ETTm1} × 3 seed = 396
  G2  划分 A' 预算梯度   : 6 配方 × 3 预算档 × 4 backbone × {ETTh2, ETTm1} × 3 seed × 3 臂 = 1296
  G2b 划分 A'' 近因性    : B0 × 3 位置 × 4 backbone × {ETTh2, ETTm1} × 3 seed = 72
  G3  划分 B 生态效度    : ETTh2 全 17×4×3 + ETTm1 全 17×4×1 = 260
  G4  weather（仅划分 A）: 17 × 4 × 1 seed = 65
  G5  electricity 抽样   : 6 配方 × 2 backbone × 2 seed = 24
  ⚠️ G1/G3/G4 的审计锚点（ANCHOR_audit / ANCHOR_audit_repl）带 PatchTST 专用架构
     字段（d_model=128），须限定 PatchTST——否则传给 TSMixer 会命中同名形参被静默
     顶大（实测 29214→55838）。故这三网格 = 16配方×3bb + 17配方×PatchTST。

用法:
    python scripts/run_grid.py --grid pilot_minimal
    python scripts/run_grid.py --grid G1 --limit 4        # 先跑 4 个 run 试水
    python scripts/run_grid.py --grid G1 --dry-run        # 只列出计划，不执行
    python scripts/run_grid.py --grid G1 --force          # 忽略已完成，重跑
    python scripts/run_grid.py --grid G1 --no-rls         # 跳过 RLS-Bank（宽流省时）
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback
from dataclasses import asdict

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import torch

from bpp.configs.recipes import (ALL_RECIPES, RECIPE_BY_TAG, APRIME_RECIPE_TAGS,
                                 ELEC_RECIPE_TAGS)
from bpp.configs.splits import build_split, HORIZON, APRIME_FRACS
from bpp.data.series import (load_dataset, Standardizer, train_val_online_windows,
                             DATASETS)
from bpp.models.backbones import (MINIMAL_BACKBONES, DEEP_BACKBONES,
                                  BACKBONES, count_params)
from bpp.train.trainer import train_model
from bpp.eval.online import evaluate_online, block_bootstrap_diff

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS_DIR = os.path.join(ROOT, "results")
LOGS_DIR = os.path.join(ROOT, "logs")
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# 正式网格 backbone：2 继承 + 2 新增（CMoS 仅用于 pilot）
GRID_BACKBONES = ("DLinear", "PatchTST", "TimeBase", "TSMixer")
PILOT_MINIMAL_BACKBONES = ("DLinear", "TimeBase", "CMoS")


# ==========================================================================
# 网格定义
# ==========================================================================
def grid_runs(name: str) -> list[dict]:
    """返回一个网格的全部 run 规格列表。

    每个 run 规格: {dataset, split_tag, backbone, recipe_tag, seed, budget_arm, steps_override}
    """
    runs: list[dict] = []
    # 正式网格：2 继承（DLinear/PatchTST）+ 2 新增（TimeBase/TSMixer）
    # CMoS 按方案 3.1 节是 TimeBase 的"备选"，只在 pilot 中作极简族第二代表
    ALL_BB = list(GRID_BACKBONES)
    # 审计锚点带 PatchTST 专用架构字段（d_model=128 等），传给 TSMixer 会因同名形参
    # d_model 被静默顶大（实测 29214→55838），且审计方对照仅在 PatchTST 成立（§5.4）。
    # 故 ALL_RECIPES×ALL_BB 的网格须把锚点限定到 PatchTST。G1 分支内已有等价局部定义，
    # 此处供 G3/G4 复用，保持三网格配方集合一致、防 TSMixer 污染。
    AUDIT_ANCHORS = {"ANCHOR_audit", "ANCHOR_audit_repl"}

    def add(dataset, split_tag, backbone, recipe_tag, seed,
            budget_arm=None, steps_override=None):
        runs.append(dict(dataset=dataset, split_tag=split_tag, backbone=backbone,
                         recipe_tag=recipe_tag, seed=seed,
                         budget_arm=budget_arm, steps_override=steps_override))

    if name == "pilot_minimal":
        # B2：极简族对 F5/F6 是否敏感 → 决定 Table 1 的因子排除依据
        # 3 模型（含 CMoS）× 4 配方 × 3 seed = 36 次（秒级）
        for bb in PILOT_MINIMAL_BACKBONES:
            for rt in ("B0", "F5_epoch5", "F5_earlystop", "F6_tslib"):
                for s in (0, 1, 2):
                    add("ETTh2", "A", bb, rt, s)
        return runs

    if name == "G1":
        # 划分 A 全因子：17 配方 × 4 backbone × {ETTh2, ETTm1} × 3 seed = 408
        # ⚠️ 审计锚点限定：ANCHOR_audit / ANCHOR_audit_repl 带 PatchTST 专用架构字段
        #    （d_model=128/n_heads=8/patch=16/stride=8），若传给 TSMixer 会因同名形参
        #    被静默污染（实测 29214→55838）。且审计方 harness 只有 dlinear+patchtst，
        #    其"训练配方效应"对照只在 PatchTST 上成立（§5.4 原文）。
        #    故这两个锚点**仅**加到 PatchTST，不进 ALL_RECIPES 全 backbone 展开。
        AUDIT_ANCHORS = {"ANCHOR_audit", "ANCHOR_audit_repl"}
        for ds in ("ETTh2", "ETTm1"):
            for bb in ALL_BB:
                for r in ALL_RECIPES:
                    if r.tag in AUDIT_ANCHORS and bb != "PatchTST":
                        continue  # 审计锚点跳过非 PatchTST
                    for s in (0, 1, 2):
                        add(ds, "A", bb, r.tag, s)
                # ANCHOR_audit_repl 不在 ALL_RECIPES（沿用 F1REV_F4MA 先例，避免打乱
                # 17 配方网格计数），单独为 PatchTST 补上
                if bb == "PatchTST":
                    for s in (0, 1, 2):
                        add(ds, "A", bb, "ANCHOR_audit_repl", s)
        return runs

    if name == "G2":
        # 划分 A' 预算梯度：6 配方 × 3 预算档 × 4 backbone × 2 数据集 × 3 seed × 3 臂
        # ⚠️ 顺序关键：fixed_steps 臂的目标步数取自「25% 档 early_stop 的 steps_run」
        #    （见 _lookup_target_steps），故必须**先跑完所有 early_stop**（含 p25），
        #    再跑 fixed_epoch / fixed_steps。否则低预算档的 fixed_steps 会 lookup 落空、
        #    退化为估算，污染 A′ 的机制证据。
        # 趟 1：所有预算档的 early_stop（主臂，且 p25 为趟 2 提供目标步数）
        for ds in ("ETTh2", "ETTm1"):
            for f in APRIME_FRACS:
                tag = f"Aprime_p{int(round(f * 100)):02d}"
                for bb in ALL_BB:
                    for rt in APRIME_RECIPE_TAGS:
                        for s in (0, 1, 2):
                            add(ds, tag, bb, rt, s, budget_arm="early_stop")
        # 趟 2：fixed_epoch 与 fixed_steps（此时 p25 early_stop 已落盘）
        for ds in ("ETTh2", "ETTm1"):
            for f in APRIME_FRACS:
                tag = f"Aprime_p{int(round(f * 100)):02d}"
                for bb in ALL_BB:
                    for rt in APRIME_RECIPE_TAGS:
                        for arm in ("fixed_epoch", "fixed_steps"):
                            for s in (0, 1, 2):
                                add(ds, tag, bb, rt, s, budget_arm=arm)
        return runs

    if name == "G2c":
        # 第十轮外审建议 1：补 ETTh1 的 A' 预算梯度，拆"ETTh2-only"拒点。
        # 口径与 G2 的 early_stop 主臂完全一致（同 6 配方 × 3 档 × 3 seed），
        # 仅主臂（fixed_epoch/fixed_steps 侧臂不补：主结论由 early_stop 承载，
        # 侧臂只是上界证据，ETTh2/ETTm1 已有）。216 run，预计 ~30 min。
        for f in APRIME_FRACS:
            tag = f"Aprime_p{int(round(f * 100)):02d}"
            for bb in ALL_BB:
                for rt in APRIME_RECIPE_TAGS:
                    for s in (0, 1, 2):
                        add("ETTh1", tag, bb, rt, s, budget_arm="early_stop")
        return runs

    if name == "G2b":
        # 划分 A'' 近因性对照：B0 × 3 位置 × 4 backbone × 2 数据集 × 3 seed
        for ds in ("ETTh2", "ETTm1"):
            for pos in ("front", "mid", "end"):
                for bb in ALL_BB:
                    for s in (0, 1, 2):
                        add(ds, f"Asec_{pos}", bb, "B0", s)
        return runs

    if name == "G3":
        # 划分 B 生态效度：ETTh2 全量 3 seed；ETTm1 全量 1 seed
        # 审计锚点仅 PatchTST（同 G1，防 TSMixer d_model 污染）：16配方×3bb + 17×PatchTST
        for bb in ALL_BB:
            for r in ALL_RECIPES:
                if r.tag in AUDIT_ANCHORS and bb != "PatchTST":
                    continue
                for s in (0, 1, 2):
                    add("ETTh2", "B", bb, r.tag, s)
                add("ETTm1", "B", bb, r.tag, 0)
        return runs

    if name == "G4":
        # weather 仅划分 A：17 × 4 × 1 seed
        # 审计锚点仅 PatchTST（同 G1/G3，防 TSMixer d_model 污染）
        for bb in ALL_BB:
            for r in ALL_RECIPES:
                if r.tag in AUDIT_ANCHORS and bb != "PatchTST":
                    continue
                add("weather", "A", bb, r.tag, 0)
        return runs

    if name == "G5":
        # electricity 抽样：6 配方 × 2 backbone × 2 seed（宽流，不开 RLS）
        for bb in ("DLinear", "PatchTST"):
            for rt in ELEC_RECIPE_TAGS:
                for s in (0, 1):
                    add("electricity", "A", bb, rt, s)
        return runs

    if name == "G6_inter":
        # F1×F4 交互 2×2 补充实验（方案 3.4 节；OFAT 只探测一阶，交互需另设）
        # F1 ∈ {global_std, revin} × F4 ∈ {none, moving_avg} → 4 个组合
        # 用现有配方 tag 表达：B0(global_std+none) / F1_revin / F4_moving_avg /
        # 以及需要新增的组合 F1_revin+F4_moving_avg
        for ds in ("ETTh2", "ETTm1"):
            for bb in ALL_BB:
                for rt in ("B0", "F1_revin", "F4_moving_avg", "F1revin_F4ma"):
                    for s in (0, 1, 2):
                        add(ds, "A", bb, rt, s)
        return runs

    if name == "smoke_grid":
        # 端到端验证 runner 本身：极小规模，几分钟内完成
        for bb in ("DLinear", "TimeBase"):
            for rt in ("B0", "F1_revin", "F5_earlystop"):
                add("ETTh2", "A", bb, rt, 0)
        add("ETTh2", "Aprime_p25", "DLinear", "B0", 0, budget_arm="early_stop")
        add("ETTh2", "Asec_end", "DLinear", "B0", 0)
        return runs

    raise ValueError(f"未知网格: {name}")


GRIDS = ("pilot_minimal", "G1", "G2", "G2c", "G2b", "G3", "G4", "G5",
         "G6_inter", "smoke_grid")

# 宽流数据集默认关闭 RLS-Bank（耗时随 C 线性增长）
WIDE_DATASETS = {"electricity", "traffic", "solar"}
# 未实现的 backbone（当前为空：CMoS 已实现）
NOT_IMPLEMENTED: set[str] = set()


# ==========================================================================
# 单个 run
# ==========================================================================
def run_id_of(spec: dict) -> str:
    arm = spec.get("budget_arm") or ""
    return "__".join([spec["dataset"], spec["split_tag"], spec["backbone"],
                      spec["recipe_tag"], f"s{spec['seed']}"] +
                     ([arm] if arm else []))


def prepare_data(dataset: str, split_tag: str, lookback: int, norm_mode: str):
    """加载 + 划分 + 标准化 + 窗口生成。返回 (sd, sp, st, windows)。"""
    sd = load_dataset(dataset)
    sp = build_split(sd.n, dataset, split_tag)
    w = train_val_online_windows(sd, sp, lookback, HORIZON)
    if len(w["train"][0]) == 0:
        raise RuntimeError(f"{dataset}/{split_tag} 训练窗口为空")
    # 标准化：mode=none → 恒等；其余（含 revin / nonstationary）在数据侧仍做 global_std，
    # 实例级归一化由模型内部处理（见 backbones.build_model 的 norm 接线）
    data_mode = "none" if norm_mode == "none" else "global_std"
    st = Standardizer(sd.slice_(*sp.pretrain), mode=data_mode)
    return sd, sp, st, w


def standardize_windows(st: Standardizer, w: dict) -> dict:
    out = {}
    for k, (X, Y, o) in w.items():
        if len(X) == 0:
            out[k] = (X, Y, o)
            continue
        Xs = st.transform(X.reshape(-1, X.shape[-1])).reshape(X.shape)
        Ys = st.transform(Y.reshape(-1, Y.shape[-1])).reshape(Y.shape)
        out[k] = (Xs.astype(np.float32), Ys.astype(np.float32), o)
    return out


def execute_run(spec: dict, with_rls: bool = True,
                rls_cap: int | None = None) -> dict:
    """执行一个 run：训练 → frozen 在线评测 → 基线 → 显著性 → 落盘内容。"""
    ds, split_tag = spec["dataset"], spec["split_tag"]
    bb, rt, seed = spec["backbone"], spec["recipe_tag"], spec["seed"]
    recipe = RECIPE_BY_TAG[rt]

    sd, sp, st, w = prepare_data(ds, split_tag, recipe.lookback, recipe.norm)
    ws = standardize_windows(st, w)
    v = st.transform(sd.values).astype(np.float32)

    # fixed_steps 臂的目标步数：取该 (dataset, split, backbone) 在 25% 预算下
    # early_stop 主臂的 steps_run。若尚未跑过，则退化为 25% 档 fixed_epoch 的估算。
    steps_override = spec.get("steps_override")
    arm = spec.get("budget_arm") or recipe.budget_arm
    if arm == "fixed_steps" and steps_override is None:
        steps_override = _lookup_target_steps(ds, split_tag, bb, rt, seed,
                                              w["train"][0].shape[0], recipe)

    t0 = time.time()
    model, tr = train_model(ws["train"][0], ws["train"][1], ws["val"][0], ws["val"][1],
                            recipe, bb, sd.n_channels, seed=seed, device=DEVICE,
                            budget_override=arm, steps_override=steps_override,
                            season=sd.season)
    train_secs = time.time() - t0

    # 在线评测（origin 集合须与划分一致）
    origins = w["online"][2]
    if len(origins) == 0:
        raise RuntimeError(f"{ds}/{split_tag} 在线窗口为空")
    use_rls = with_rls and (ds not in WIDE_DATASETS)
    ev = evaluate_online(model, v, origins, recipe.lookback, HORIZON, sd.season,
                         device=DEVICE, delay=HORIZON, with_rls=use_rls,
                         rls_origin_cap=rls_cap)

    # 显著性：frozen vs seasonal-naive（审计建议 b：naive 基线必须同表）
    sig = block_bootstrap_diff(ev["frozen"]["per_step"], ev["snaive"]["per_step"],
                               sd.season, B=500, seed=0)
    scale = ev["snaive"]["mse"]
    std_mse = {k: (ev[k]["mse"] / scale if scale > 0 else float("inf"))
               for k in ("frozen", "persistence", "snaive") if ev.get(k)}
    if ev.get("rls"):
        std_mse["rls"] = ev["rls"]["mse"] / scale if scale > 0 else float("inf")

    # ---- L3-② 验证集可估指标（⚠️ 必须在跑网格时就存，否则事后需重跑全部 run）----
    # 只用 pretrain + val 段信息，不含任何在线流/未来观测。
    ind = None
    try:
        xv, yv, _ = ws["val"]
        if len(xv) >= 8:
            from bpp.eval.robustness import compute_indicators
            with torch.no_grad():
                model.eval()
                vp_chunks = []
                vbs = max(1, int(8192 // max(sd.n_channels, 1)))
                for j in range(0, len(xv), vbs):
                    xb = torch.from_numpy(np.ascontiguousarray(xv[j:j + vbs])).to(DEVICE)
                    vp_chunks.append(model(xb).float().cpu().numpy())
                val_pred = np.concatenate(vp_chunks, axis=0) if vp_chunks else np.empty((0,))
            # 分布距离用 pretrain / val 段的原始（标准化后）数值
            pre_raw = v[sp.pretrain[0]:sp.pretrain[1]]
            val_raw = v[sp.val[0]:sp.val[1]]
            ind = compute_indicators(pre_raw, val_raw, val_pred, yv)
            del val_pred, vp_chunks
    except Exception as e:      # 指标计算失败不应中断 run；记录后继续
        ind = {"_error": f"{type(e).__name__}: {e}"}

    meta = {k: spec[k] for k in spec}          # dataset/split_tag/backbone/recipe_tag/seed/...
    meta.update(
        run_id=run_id_of(spec), grid="",
        budget_arm=arm, steps_override=steps_override,
        n_channels=sd.n_channels, n_rows=sd.n, season=sd.season,
        split_pretrain=list(sp.pretrain), split_val=list(sp.val),
        split_online=list(sp.online), n_origins=int(sp.n_origins),
        lookback=recipe.lookback, horizon=HORIZON,
        n_params=int(tr.n_params), epochs_run=int(tr.epochs_run),
        steps_run=int(tr.steps_run), best_val_loss=float(tr.best_val_loss),
        final_train_loss=float(tr.final_train_loss),
        converged=bool(tr.converged),
        train_seconds=round(train_secs, 3),
        peak_mem_mb=round(float(tr.peak_mem_mb), 2),
        eval_seconds=round(float(ev["wall_seconds_frozen"]), 3),
        rls_seconds=round(float(ev["rls"]["wall_seconds"]), 3) if ev.get("rls") else None,
        mse_frozen=float(ev["frozen"]["mse"]),
        mse_persistence=float(ev["persistence"]["mse"]),
        mse_snaive=float(ev["snaive"]["mse"]),
        mse_rls=float(ev["rls"]["mse"]) if ev.get("rls") else None,
        std_mse_frozen=float(std_mse["frozen"]),
        std_mse_persistence=float(std_mse["persistence"]),
        std_mse_snaive=float(std_mse["snaive"]),
        std_mse_rls=float(std_mse["rls"]) if "rls" in std_mse else None,
        sig_frozen_vs_snaive=sig,
        indicators=ind,
        device=DEVICE, torch_version=torch.__version__,
        timestamp=time.strftime("%Y-%m-%dT%H:%M:%S"),
    )
    arrays = {
        "per_step_frozen": ev["frozen"]["per_step"].astype(np.float32),
        "per_step_persistence": ev["persistence"]["per_step"].astype(np.float32),
        "per_step_snaive": ev["snaive"]["per_step"].astype(np.float32),
        "origins": w["online"][2].astype(np.int64),
        "val_curve": np.asarray(tr.val_curve, dtype=np.float32),
        "train_curve": np.asarray(tr.train_curve, dtype=np.float32),
    }
    if ev.get("rls"):
        arrays["per_step_rls"] = ev["rls"]["per_step"].astype(np.float32)
    return {"meta": meta, "arrays": arrays}


def _lookup_target_steps(dataset: str, split_tag: str, backbone: str,
                         recipe_tag: str, seed: int, n_train_windows: int,
                         recipe) -> int:
    """为 fixed_steps 臂确定目标步数。

    设计：取「同 (dataset, backbone, recipe) 在 **25% 预算档** 下 early_stop 主臂
    的 steps_run」，若该 run 尚未完成则退化为固定 epoch 数的估算值。
    这样 fixed_steps 臂的含义是「保持 25% 档的优化预算，但只喂 5%/15% 的数据」，
    即第五轮评审指出的过拟合侧压力测试。
    """
    base_split = "Aprime_p25" if split_tag.startswith("Aprime") else split_tag
    for cand_arm in ("early_stop", "fixed_epoch"):
        rid = "__".join([dataset, base_split, backbone, recipe_tag, f"s{seed}", cand_arm])
        # 结果按 grid 分目录存放，需跨所有 grid 目录查找（早前写死 "_any" 永远命中不到）
        found = None
        if os.path.isdir(RESULTS_DIR):
            for gd in sorted(os.listdir(RESULTS_DIR)):
                cand = os.path.join(RESULTS_DIR, gd, f"{rid}.json")
                if os.path.exists(cand):
                    found = cand
                    break
        if found:
            try:
                with open(found, encoding="utf-8") as f:
                    m = json.load(f)
                if m.get("steps_run"):
                    return int(m["steps_run"])
            except Exception:
                pass
    # 退化估算：25% 档的窗口数 / batch × epochs
    bs = min(recipe.batch_size, max(n_train_windows, 1))
    spe = max(1, (n_train_windows + bs - 1) // bs)
    return int(spe * max(recipe.epochs, 1) * 4)


# ==========================================================================
# 落盘（原子写 + 断点续跑）
# ==========================================================================
def _atomic_write_text(path: str, text: str) -> None:
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(text)
    os.replace(tmp, path)


# 并发分片后缀（默认空 = 单进程旧行为）。多 worker 并行时由 main() 设为 f".shard{i}"，
# 使每个进程写**自己的**日志与 summary，避免多进程追加同一文件造成内容交错。
SHARD_SUFFIX = ""


def result_paths(grid: str, rid: str) -> tuple[str, str]:
    d = os.path.join(RESULTS_DIR, grid)
    ad = os.path.join(d, "arrays")
    os.makedirs(ad, exist_ok=True)
    return os.path.join(d, f"{rid}.json"), os.path.join(ad, f"{rid}.npz")


def is_done(grid: str, rid: str) -> bool:
    mp, ap = result_paths(grid, rid)
    return os.path.exists(mp) and os.path.exists(ap)


def save_run(grid: str, rid: str, payload: dict) -> None:
    mp, ap = result_paths(grid, rid)
    meta = dict(payload["meta"]); meta["grid"] = grid
    np.savez_compressed(ap + ".tmp.npz", **payload["arrays"])
    os.replace(ap + ".tmp.npz", ap)
    _atomic_write_text(mp, json.dumps(meta, ensure_ascii=False, indent=1))
    # 汇总追加（供 L1/L2 表生成；重复追加由 run_id 去重）
    # ⚠️ 并发时按 shard 隔离：summary.jsonl 已被证实是惰性死数据
    #    （analyze_grid.py / analyze_robustness.py 均显式跳过它、只读各 run 独立 JSON），
    #    故分片成 summary.shard{i}.jsonl 不影响任何下游分析。
    os.makedirs(RESULTS_DIR, exist_ok=True)
    summary = os.path.join(
        RESULTS_DIR, f"summary{SHARD_SUFFIX}.jsonl" if SHARD_SUFFIX else "summary.jsonl")
    with open(summary, "a", encoding="utf-8") as f:
        f.write(json.dumps(meta, ensure_ascii=False) + "\n")


def log_line(grid: str, msg: str) -> None:
    os.makedirs(LOGS_DIR, exist_ok=True)
    line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} {msg}"
    name = f"{grid}{SHARD_SUFFIX}.log" if SHARD_SUFFIX else f"{grid}.log"
    with open(os.path.join(LOGS_DIR, name), "a", encoding="utf-8") as f:
        f.write(line + "\n")
    print(line, flush=True)


# ==========================================================================
# 主入口
# ==========================================================================
def main() -> int:
    ap = argparse.ArgumentParser(description="B++ 网格运行器（支持断点续跑）")
    ap.add_argument("--grid", required=True, choices=GRIDS)
    ap.add_argument("--limit", type=int, default=0, help="只跑前 N 个待执行 run（0=全部）")
    ap.add_argument("--force", action="store_true", help="忽略已完成，重跑")
    ap.add_argument("--dry-run", action="store_true", help="只列计划，不执行")
    ap.add_argument("--no-rls", action="store_true", help="跳过 RLS-Bank")
    ap.add_argument("--rls-cap", type=int, default=None, help="RLS 只跑前 N 个 origin")
    ap.add_argument("--sleep", type=float, default=0.0, help="每个 run 后休眠秒数（散热）")
    ap.add_argument("--recipes", nargs="*", default=None,
                    help="只运行指定配方 tag（如 --recipes F1_nonstat），用于语义修复后的定点重跑")
    ap.add_argument("--missing-indicators", action="store_true",
                    help="只重跑「已存在结果但缺 indicators 字段」的 run（回填用）。"
                         "这些 run 早于 L3-② 指标接入前落盘，需补算指标")
    ap.add_argument("--shard-count", type=int, default=1,
                    help="并发分片总数（>1 时按 round-robin 切分待跑列表，多进程并行）")
    ap.add_argument("--shard-index", type=int, default=0,
                    help="本进程负责的分片序号（0-based，须 < --shard-count）")
    args = ap.parse_args()
    if args.shard_count < 1 or not (0 <= args.shard_index < args.shard_count):
        ap.error(f"分片参数非法：shard-index={args.shard_index} "
                 f"shard-count={args.shard_count}")

    specs = grid_runs(args.grid)
    if args.recipes:
        specs = [s for s in specs if s["recipe_tag"] in set(args.recipes)]
    todo, skipped, blocked = [], 0, []
    # ---- 并发分片：**先切确定性列表，再过滤已完成** ----
    # ⚠️ 顺序不可颠倒。若先按 is_done 过滤再切片，则各 worker 看到的 todo 长度会随
    #    彼此的进度变化 → 切片边界平移 → 两个 worker 可能领到同一 run_id，而
    #    save_run 的 .tmp 路径由 run_id 唯一决定，同路径并发写会产生损坏文件。
    #    改为对 grid_runs() 的确定性 spec 列表切片，边界只依赖索引、与文件系统状态无关，
    #    任何时刻都保证互不重叠。
    # round-robin（交错）而非连续块：单 run 耗时差异大（ETTh2/TSMixer 可达 66s，
    # DLinear 仅 ~7s），交错能让各分片总耗时更均衡。
    # ⚠️ 数值等价性：trainer.set_deterministic(seed) 在任何 RNG 消耗之前调用
    #    （trainer.py:127，早于 build_model），故每个 run 的随机流自包含，
    #    进程级分片**不改变**任何单 run 的结果。
    # ⚠️ 趟序依赖：G2 的 fixed_steps 臂需读取 p25 early_stop 的 steps_run，
    #    故 G2 不可分片并发（其趟序已在 grid_runs 内固化）。G2b/G3/G4/G5/G6
    #    彼此独立、无跨 run 依赖，可安全并发。
    my_specs = specs
    if args.shard_count > 1:
        global SHARD_SUFFIX
        SHARD_SUFFIX = f".shard{args.shard_index}"
        my_specs = specs[args.shard_index::args.shard_count]

    todo, skipped, blocked = [], 0, []
    for sp in my_specs:
        if sp["backbone"] in NOT_IMPLEMENTED:
            blocked.append(sp); continue
        rid = run_id_of(sp)
        if args.missing_indicators:
            # 回填模式：只挑已落盘但缺 indicators 的 run
            mp, _ = result_paths(args.grid, rid)
            if not os.path.exists(mp):
                skipped += 1; continue
            try:
                with open(mp, encoding="utf-8") as f:
                    m = json.load(f)
                ind = m.get("indicators")
                if isinstance(ind, dict) and "val_mse" in ind:
                    skipped += 1; continue      # 指标齐全，跳过
            except Exception:
                pass
            todo.append((rid, sp))
            continue
        if not args.force and is_done(args.grid, rid):
            skipped += 1; continue
        todo.append((rid, sp))
    if args.limit > 0:
        todo = todo[:args.limit]

    if args.shard_count > 1:
        log_line(args.grid, f"分片 {args.shard_index}/{args.shard_count}："
                            f"本分片负责 {len(my_specs)} run（全体 {len(specs)}），"
                            f"其中已完成跳过 {skipped}，待跑 {len(todo)}")

    log_line(args.grid, f"计划 {len(my_specs)} run；已完成跳过 {skipped}；"
                        f"本次待跑 {len(todo)}；未实现骨架阻塞 {len(blocked)}；"
                        f"device={DEVICE} torch={torch.__version__}")
    if blocked:
        names = sorted({s["backbone"] for s in blocked})
        log_line(args.grid, f"⚠️ 未实现 backbone 已跳过: {names}（见进度记录 B2）")
    if args.dry_run:
        for rid, sp in todo[:60]:
            log_line(args.grid, f"  [plan] {rid}")
        if len(todo) > 60:
            log_line(args.grid, f"  ... 另有 {len(todo) - 60} 个")
        return 0

    ok, fail = 0, []
    t_start = time.time()
    for i, (rid, sp) in enumerate(todo, 1):
        t0 = time.time()
        try:
            payload = execute_run(sp, with_rls=not args.no_rls, rls_cap=args.rls_cap)
            save_run(args.grid, rid, payload)
            m = payload["meta"]
            ok += 1
            eta = (time.time() - t_start) / i * (len(todo) - i)
            log_line(args.grid,
                     f"[{i}/{len(todo)}] OK {rid} "
                     f"std_mse={m['std_mse_frozen']:.4f} "
                     f"snaive={m['std_mse_snaive']:.4f} "
                     f"ep={m['epochs_run']} steps={m['steps_run']} "
                     f"mem={m['peak_mem_mb']:.0f}MB "
                     f"{time.time()-t0:.1f}s ETA={eta/60:.1f}min")
        except Exception as e:
            fail.append((rid, e))
            log_line(args.grid, f"[{i}/{len(todo)}] FAIL {rid} "
                                f"{type(e).__name__}: {e}")
            log_line(args.grid, traceback.format_exc(limit=4).replace("\n", " | "))
        if args.sleep > 0:
            time.sleep(args.sleep)

    log_line(args.grid, f"完成：成功 {ok}，失败 {len(fail)}，跳过 {skipped}，"
                        f"总耗时 {(time.time()-t_start)/60:.1f} 分钟")
    if fail:
        for rid, e in fail[:20]:
            log_line(args.grid, f"  ✗ {rid}: {type(e).__name__}: {e}")
    # 退出码语义（2026-11-03 修正）：原先 `1 if fail and ok == 0` 只在"全部失败"时
    # 返回非零，导致**部分失败被静默当成功**——G5 的 6 个 electricity×PatchTST run
    # 因主机内存 OOM 失败，worker 却返回 0，编排层只能靠落盘数发现缺口。
    # 现改为：有任何失败即返回非零（全部失败=2，部分失败=1），便于自动化与人工判断。
    if not fail:
        return 0
    return 2 if ok == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
