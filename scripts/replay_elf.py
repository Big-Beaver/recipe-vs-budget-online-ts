"""ELF-style corrector 的事后选择性重放（post-hoc replay）。

⚠️ 为何不放进 run_grid 的每个 run：
   elf_linear/elf_mix 为 O(C·H·L²)/step（实测 C=7 约 13 ms/step；ETTm1 T=48752
   单次约 10 min）。若 G2 的 1,296 run 都现算，开销不可接受。
   而 **elf_linear 与 recipe/backbone 无关**（不使用 backbone 预测），
   故每个 (dataset, split, delay) 只需算一次并缓存；elf_mix 只依赖 frozen 预测，
   按**选定的代表 run**（B0 + 每 cell 推荐配方）事后重放即可。

流程：
  1. 对每个 (dataset, split) 计算并缓存 elf_linear 预测 → results/elf_cache/
  2. 读取选定 run 的 npz（origins + per_step_frozen 不足以重放 mix，
     需 frozen 预测张量；故本脚本**重新前向**该 run 的模型取得 frozen 预测）
     —— 但 run_grid 不落盘权重。因此本脚本只重放**可复现训练**的 run：
     用相同 (recipe, backbone, seed, split) 重新训练（确定性已验证 maxdiff=0），
     得到 frozen 预测后再算 elf_mix。
  3. 输出 per_step_elf_linear / per_step_elf_mix 与对应 MSE，供 L1 表同列报告。

适用范围：仅 C ≤ 21 的流（ETTh1/h2/m1/m2、weather）。electricity/traffic 明确不适用。

用法:
    python scripts/replay_elf.py --grid G1 --recipes B0 F1_revin
    python scripts/replay_elf.py --grid G1 --per-cell-top 1   # 每 cell 取最优配方
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import torch

from bpp.configs.recipes import RECIPE_BY_TAG
from bpp.configs.splits import build_split, HORIZON
from bpp.data.series import load_dataset, Standardizer, train_val_online_windows
from bpp.models.backbones import build_model
from bpp.train.trainer import train_model
from bpp.eval.elf import elf_linear, elf_mix
from bpp.eval.online import per_step_mse

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS = os.path.join(ROOT, "results")
ELF_CACHE = os.path.join(ROOT, "results", "elf_cache")
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
MAX_CHANNELS = 21     # 审计方的适用上限


ELF_IMPL_VERSION = "infov2"    # v1=协方差形式(已证实 wind-up 爆炸), v2=信息形式+ridge


def cache_path(dataset: str, split_tag: str, delay: int, space: str) -> str:
    """⚠️ 缓存名含实现版本 + 标准化空间。

    space: "gs"（global_std 标准化空间）或 "raw"（F1_none 恒等变换空间）。
    elf_linear 的特征与标签必须在与被评 backbone 相同的空间，否则
    elf_mix 会把两个尺度的预测混在一起（曾致 TimeBase/F1_none elf_lin=646）。
    """
    os.makedirs(ELF_CACHE, exist_ok=True)
    return os.path.join(ELF_CACHE, f"{dataset}__{split_tag}__d{delay}__{space}__{ELF_IMPL_VERSION}.npz")


def get_elf_linear(dataset: str, split_tag: str, delay: int,
                   space: str = "gs") -> np.ndarray | None:
    """取（或计算并缓存）该 (dataset, split, delay, space) 的 elf_linear 预测。"""
    p = cache_path(dataset, split_tag, delay, space)
    if os.path.exists(p):
        with np.load(p) as z:
            return z["pred"]
    sd = load_dataset(dataset)
    if sd.n_channels > MAX_CHANNELS:
        print(f"  跳过 {dataset}：C={sd.n_channels} > {MAX_CHANNELS}（ELF 不适用）")
        return None
    sp = build_split(sd.n, dataset, split_tag)
    st = Standardizer(sd.slice_(*sp.pretrain), "none" if space == "raw" else "global_std")
    v = st.transform(sd.values).astype(np.float32)
    w = train_val_online_windows(sd, sp, 96, HORIZON)
    origins = w["online"][2]
    t0 = time.time()
    pred = elf_linear(v, origins, 96, HORIZON, delay=delay)
    np.savez_compressed(p, pred=pred, origins=origins.astype(np.int64))
    print(f"  缓存 elf_linear {dataset}/{split_tag} d={delay}: "
          f"{time.time()-t0:.0f}s → {p}")
    return pred


def rebuild_frozen(dataset: str, split_tag: str, backbone: str, recipe_tag: str,
                   seed: int, budget_arm: str | None) -> tuple[np.ndarray, np.ndarray]:
    """以确定性训练重建某 run 的 frozen 预测（用于 elf_mix 重放）。

    依赖已验证的确定性：同 seed 两次训练输出 maxdiff = 0.00e+00。
    """
    recipe = RECIPE_BY_TAG[recipe_tag]
    sd = load_dataset(dataset)
    sp = build_split(sd.n, dataset, split_tag)
    w = train_val_online_windows(sd, sp, recipe.lookback, HORIZON)
    st = Standardizer(sd.slice_(*sp.pretrain),
                      "none" if recipe.norm == "none" else "global_std")
    ws = {k: (st.transform(X.reshape(-1, X.shape[-1])).reshape(X.shape).astype(np.float32),
              st.transform(Y.reshape(-1, Y.shape[-1])).reshape(Y.shape).astype(np.float32), o)
          for k, (X, Y, o) in w.items()}
    v = st.transform(sd.values).astype(np.float32)
    model, _ = train_model(ws["train"][0], ws["train"][1], ws["val"][0], ws["val"][1],
                           recipe, backbone, sd.n_channels, seed=seed, device=DEVICE,
                           budget_override=budget_arm, season=sd.season)
    from bpp.eval.online import frozen_forecast_stream
    origins = w["online"][2]
    preds = frozen_forecast_stream(model, v, origins, recipe.lookback, HORIZON,
                                   device=DEVICE)
    idx = origins[:, None] + np.arange(HORIZON)[None, :]
    truth = v[np.clip(idx, 0, sd.n - 1)].astype(np.float32)
    return preds, truth


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--grid", default="G1")
    ap.add_argument("--recipes", nargs="*", default=None)
    ap.add_argument("--per-cell-top", type=int, default=1,
                    help="每 (dataset,split,backbone) 额外取最优 N 个配方重放")
    ap.add_argument("--seeds", nargs="*", type=int, default=(0,),
                    help="只重放指定 seed（默认仅 seed 0，控制重放成本）")
    ap.add_argument("--delay", type=int, default=HORIZON)
    args = ap.parse_args()

    metas = []
    for p in sorted(glob.glob(os.path.join(RESULTS, args.grid, "*.json"))):
        with open(p, encoding="utf-8") as f:
            metas.append(json.load(f))
    if not metas:
        print(f"网格 {args.grid} 无结果")
        return 1

    # 选定要重放的 run
    chosen = []
    for m in metas:
        if m.get("budget_arm") not in (None, "early_stop", "fixed_epoch"):
            continue                       # 只重放常规臂，避免 G2 三臂重复
        if m["seed"] not in set(args.seeds):
            continue                       # seed 过滤（默认仅 0）
        if m["dataset"] not in ("ETTh1", "ETTh2", "ETTm1", "ETTm2", "weather"):
            continue                       # C<=21 限制
        if args.recipes and m["recipe_tag"] not in args.recipes:
            continue
        chosen.append(m)
    if args.per_cell_top:
        by_cell = {}
        for m in metas:
            if m["dataset"] not in ("ETTh1", "ETTh2", "ETTm1", "ETTm2", "weather"):
                continue
            key = (m["dataset"], m["split_tag"], m["backbone"])
            by_cell.setdefault(key, []).append(m)
        for key, ms in by_cell.items():
            ms = sorted(ms, key=lambda x: x["std_mse_frozen"])
            for m in ms[:args.per_cell_top]:
                if m not in chosen:
                    chosen.append(m)

    print(f"将重放 {len(chosen)} 个 run 的 ELF 基线（delay={args.delay}）")
    os.makedirs(os.path.join(RESULTS, args.grid, "elf"), exist_ok=True)
    done = 0
    for m in chosen:
        ds, sp_tag = m["dataset"], m["split_tag"]
        space = "raw" if RECIPE_BY_TAG[m["recipe_tag"]].norm == "none" else "gs"
        elf_lin = get_elf_linear(ds, sp_tag, args.delay, space)
        if elf_lin is None:
            continue
        t0 = time.time()
        preds, truth = rebuild_frozen(ds, sp_tag, m["backbone"], m["recipe_tag"],
                                      m["seed"], m.get("budget_arm"))
        mix = _mix_from_cached(preds, ds, sp_tag, args.delay, elf_lin, space)
        out = {
            "run_id": m["run_id"], "dataset": ds, "split": sp_tag,
            "backbone": m["backbone"], "recipe": m["recipe_tag"], "seed": m["seed"],
            "mse_frozen": float(((preds - truth) ** 2).mean()),
            "mse_elf_linear": float(((elf_lin[:len(truth)] - truth) ** 2).mean()),
            "mse_elf_mix": float(((mix - truth) ** 2).mean()),
            "seconds": round(time.time() - t0, 1),
        }
        op = os.path.join(RESULTS, args.grid, "elf", f"{m['run_id']}.json")
        with open(op, "w", encoding="utf-8") as f:
            json.dump(out, f, ensure_ascii=False, indent=1)
        done += 1
        print(f"  [{done}/{len(chosen)}] {m['run_id']}  frozen={out['mse_frozen']:.4f} "
              f"elf_lin={out['mse_elf_linear']:.4f} elf_mix={out['mse_elf_mix']:.4f} "
              f"({out['seconds']}s)")
    print(f"完成 {done} 个 run 的 ELF 重放 → results/{args.grid}/elf/")
    return 0


def _mix_from_cached(preds: np.ndarray, dataset: str, split_tag: str,
                     delay: int, elf_pred: np.ndarray, space: str = "gs") -> np.ndarray:
    """用缓存的原始序列与**预计算 elf** 重放 elf_mix。

    ⚠️ 必须传入 elf_pred：否则 elf_mix 内部会重算 elf_linear，
    其 O(T·C·H·L²) 成本在 ETTm1 上约 10 min/次，重放将不可承受。
    ⚠️ space 必须与被评 run 的标准化空间一致（"raw" = F1_none）。
    """
    sd = load_dataset(dataset)
    sp = build_split(sd.n, dataset, split_tag)
    st = Standardizer(sd.slice_(*sp.pretrain), "none" if space == "raw" else "global_std")
    v = st.transform(sd.values).astype(np.float32)
    w = train_val_online_windows(sd, sp, 96, HORIZON)
    origins = w["online"][2]
    return elf_mix(preds, v, origins, 96, HORIZON, delay=delay,
                   elf_pred=elf_pred[:len(preds)])


if __name__ == "__main__":
    sys.exit(main())
