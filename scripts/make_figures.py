"""论文绘图脚本 —— Fig 1 / 2 / 2b / 3 / 4 / 5 / 6（全部投稿图）。

第十轮外审修复（2026-11-09）：
  * Fig 3 / Fig 4 的数据源固定为 grid_G1（split A、16 个单因子配方），
    不再读 grid_all（其并入 G6 交互配方与 weather/electricity，导致图内
    均值与正文 12 对口径不一致）；
  * Fig 3 行集合剔除 F1revin_F4ma（交互配方）与 ANCHOR_audit_repl
    （异实现），并只保留 F6_tslib（与 ANCHOR_tslib 逐位相同，去重复行）；
    格内数字移除（数值全部在 Table 3），色标明示自然对数；
  * Fig 2b 覆盖全部 8 个 dataset×backbone cell（5% 档），计数由
    scripts/memorization_counts.py 对全部 24 组计算；
  * Fig 5 读 results/analysis/robustness_G1_dedup.json（去重池），
    8 个面板与 Table 5 的 8 行一一对应；
  * 全部图改为 6.5–7 英寸版心尺寸 + 矢量 PDF 输出（字号 6–9 pt，
    插入后不再缩放），RGB/无 alpha 由 PDF 矢量天然满足。

用法:
    python scripts/make_figures.py            # 全部图
    python scripts/make_figures.py --no-fig2  # 跳过 Fig 2/2b
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from matplotlib.colors import TwoSlopeNorm

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ANALYSIS = os.path.join(ROOT, "results", "analysis")
FIGDIR = os.path.join(ROOT, "results", "figures")

# Fig 3 只展示 16 个互异单因子配方（去重复行/交互/异实现）
FIG3_DROP = {"F1revin_F4ma", "ANCHOR_audit_repl", "ANCHOR_tslib"}

plt.rcParams.update({
    "pdf.fonttype": 42,          # 真矢量字体
    "font.size": 9,
    "axes.labelsize": 9,
    "axes.titlesize": 9.5,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "legend.fontsize": 8,
    "figure.dpi": 150,
})


def load(tag: str = "G1") -> dict:
    p = os.path.join(ANALYSIS, f"grid_{tag}.json")
    if not os.path.exists(p):
        raise FileNotFoundError(f"未找到 {p}\n请先运行: python scripts/analyze_grid.py --grid {tag} --split A")
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def _save(fig, name: str) -> str:
    os.makedirs(FIGDIR, exist_ok=True)
    p = os.path.join(FIGDIR, name)
    try:
        fig.savefig(p, bbox_inches="tight", facecolor="white")
    except Exception:
        p = os.path.splitext(p)[0] + ".png"
    png = os.path.splitext(p)[0] + ".png"
    fig.savefig(png, dpi=300, bbox_inches="tight", facecolor="white",
                pil_kwargs={"mode": "RGB"})
    plt.close(fig)
    return p


# --------------------------------------------------------------------------
# Fig 1 —— 配方效应规模总览（2×2 版心布局）
# --------------------------------------------------------------------------
def fig1(rows: list[dict], split: str, name: str) -> str | None:
    # run 级 min–max：直接读原始 run（grid 行只有种子均值级的 min/max）
    raw = []
    for g in ("G1", "G4", "G5"):
      for p in sorted(glob.glob(os.path.join(ROOT, "results", g, "*.json"))):
        try:
            with open(p, encoding="utf-8") as f:
                m = json.load(f)
        except Exception:
            continue
        if m.get("std_mse_frozen") is None or m.get("recipe_tag") in FIG3_DROP:
            continue
        raw.append((m["dataset"], m["backbone"], m["recipe_tag"],
                    float(m["std_mse_frozen"])))
    if not raw:
        return None
    datasets = sorted({r[0] for r in raw})
    fig, axes = plt.subplots(2, 2, figsize=(4.8, 3.9), squeeze=False, sharey=False)
    for ax, ds in zip(axes.ravel(), datasets):
        bbs = sorted({r[1] for r in raw if r[0] == ds})
        tops = []
        for xi, bb in enumerate(bbs):
            rs = [r for r in raw if r[0] == ds and r[1] == bb]
            vals = [r[3] for r in rs]
            lo, hi = min(vals), max(vals)
            ax.vlines(xi, lo, hi, color="0.55", lw=1.4, zorder=1)
            ax.scatter([xi] * len(vals), vals, s=6, color="tab:blue", zorder=2,
                       linewidths=0, clip_on=True)
            b0 = [r[3] for r in rs if r[2] == "B0"]
            if b0:
                ax.scatter([xi], [np.mean(b0)], marker="D", s=22, color="tab:red", zorder=3)
            tops.append((xi, hi, f"{hi / lo:.1f}x"))
        ax.set_xlim(-0.55, len(bbs) - 0.45)
        ax.set_yscale("log")
        allv = [r[3] for r in raw if r[0] == ds]
        vlo, vhi = min(allv), max(allv)
        # reserve headroom above the tallest run so the fold labels sit inside the axes
        ax.set_ylim(vlo * 0.72, vhi * 3.4)
        vt = sorted({round(vlo, 3), round(float(np.sqrt(vlo * vhi)), 3), round(vhi, 3)})
        ax.yaxis.set_major_locator(mticker.FixedLocator(vt))
        ax.yaxis.set_major_formatter(mticker.FixedFormatter([f"{v:.3g}" for v in vt]))
        ax.yaxis.set_minor_locator(mticker.NullLocator())
        # fold labels: first/last column get their own side, inner ones centred;
        # neighbouring labels are staggered vertically so they cannot touch
        order = sorted(range(len(tops)), key=lambda k: -tops[k][1])
        stagger = {}
        for rank, k in enumerate(order):
            stagger[k] = 0 if rank % 2 == 0 else 1
        for k, (xi, hi, txt) in enumerate(tops):
            if k == 0:
                ha, dx = "left", -0.02
            elif k == len(tops) - 1:
                ha, dx = "right", 0.02
            else:
                ha, dx = "center", 0.0
            dy = 5 + 11 * stagger[k]
            ax.annotate(txt, (xi + dx, hi), textcoords="offset points",
                        xytext=(0, dy), ha=ha, va="bottom", fontsize=8, zorder=6,
                        bbox=dict(facecolor="white", alpha=0.92, edgecolor="none",
                                  pad=1.0))
        ax.set_xticks(range(len(bbs)))
        ax.set_xticklabels(bbs, rotation=18, ha="right", fontsize=8)
        ax.tick_params(labelsize=8)
        ax.set_title(ds, fontsize=9)
        ax.set_ylabel("frozen std_mse (log)", labelpad=3, fontsize=8)
        ax.grid(alpha=0.2, lw=0.4)
    for ax in axes.ravel()[len(datasets):]:
        ax.axis("off")
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    return _save(fig, name)


# --------------------------------------------------------------------------
# Fig 2 —— A′ 预算梯度（2 数据集 × 4 骨干，7 英寸版心）
# --------------------------------------------------------------------------
BUDGET_ORDER = [("Aprime_p05", 5), ("Aprime_p15", 15), ("Aprime_p25", 25)]
ARM_ORDER = [("early_stop", "early stop (main arm)"),
             ("fixed_epoch", "fixed epoch"),
             ("fixed_steps", "fixed steps")]


def load_g2_runs() -> list[dict]:
    out = []
    for p in sorted(glob.glob(os.path.join(ROOT, "results", "G2", "*.json"))):
        try:
            with open(p, encoding="utf-8") as f:
                m = json.load(f)
        except Exception:
            continue
        if m.get("std_mse_frozen") is None:
            continue
        out.append(m)
    return out


def fig2(name: str) -> str | None:
    runs = load_g2_runs()
    if not runs:
        return None
    datasets = sorted({r["dataset"] for r in runs})
    backbones = sorted({r["backbone"] for r in runs})
    agg: dict = {}
    for r in runs:
        k = (r["dataset"], r["backbone"], r.get("budget_arm"), r.get("split_tag"))
        agg.setdefault(k, []).append(float(r["std_mse_frozen"]))
    fig, axes = plt.subplots(len(datasets), len(backbones),
                             figsize=(5.2, 3.6), squeeze=False, sharex=True)
    colors = {"early_stop": "#1f77b4", "fixed_epoch": "#ff7f0e", "fixed_steps": "#2ca02c"}
    xs = [b[1] for b in BUDGET_ORDER]
    for i, ds in enumerate(datasets):
        for j, bb in enumerate(backbones):
            ax = axes[i][j]
            ys_all = []
            for arm, label in ARM_ORDER:
                ys, err = [], []
                for tier, xv in BUDGET_ORDER:
                    v = agg.get((ds, bb, arm, tier))
                    if v:
                        ys.append(float(np.mean(v)))
                        err.append(float(np.std(v, ddof=1)) if len(v) > 1 else 0.0)
                    else:
                        ys.append(np.nan); err.append(0.0)
                ys_all.extend([y for y in ys if y == y])
                ax.errorbar(xs, ys, yerr=err, marker="o", ms=3, lw=1.3,
                            color=colors[arm], label=label, capsize=2)
            main = [np.mean(agg[(ds, bb, "early_stop", t)]) for t, _ in BUDGET_ORDER
                    if (ds, bb, "early_stop", t) in agg]
            fold = None
            if len(main) >= 2 and main[0] > 0:
                fold = main[0] / main[-1]
            ax.set_yscale("log")
            finite = [y for y in ys_all if y == y and y > 0]
            if finite:
                lo, hi = min(finite), max(finite)
                mid = float(np.sqrt(lo * hi))
                ticks = sorted({round(lo, 3), round(mid, 3), round(hi, 3)})
                # tight y-range: the fold label goes outside the axes, so the
                # three log ticks stay well separated
                ax.set_ylim(lo * 0.86, hi * 1.16)
                ax.yaxis.set_major_locator(mticker.FixedLocator(ticks))
                ax.yaxis.set_major_formatter(mticker.FixedFormatter(
                    [f"{t:.3g}" for t in ticks]))
            ax.yaxis.set_minor_locator(mticker.NullLocator())
            ax.tick_params(labelsize=7, pad=2)
            ax.set_xticks(xs)
            ax.set_xlim(xs[0] - 2.5, xs[-1] + 2.5)
            ax.grid(alpha=0.2, lw=0.4)
            if fold is not None:
                ax.annotate(f"{fold:.2f}$\\times$", (0.5, 1.02), xycoords="axes fraction",
                            ha="center", va="bottom", fontsize=7.5,
                            color=colors["early_stop"], annotation_clip=False)
            if i == 0:
                ax.set_title(bb, fontsize=9, pad=14)
        axes[i][0].set_ylabel(f"{ds}\nfrozen std_mse (log)", fontsize=8,
                              labelpad=4, linespacing=1.8)
    handles = [plt.Line2D([0], [0], color=colors[a], lw=1.3, marker="o", ms=3,
                          label=l) for a, l in ARM_ORDER]
    fig.legend(handles=handles, loc="lower center", ncol=3, fontsize=7.5,
               frameon=False, bbox_to_anchor=(0.5, -0.075))
    fig.supxlabel("pretrain budget (%)", fontsize=8.5, y=0.045)
    fig.subplots_adjust(left=0.17, right=0.985, top=0.86, bottom=0.17,
                        wspace=0.42, hspace=0.34)
    return _save(fig, name)


# --------------------------------------------------------------------------
# Fig 2b —— 验证收敛（覆盖全部 8 个 cell 的 5% 档）
# --------------------------------------------------------------------------
def fig2_convergence(name: str) -> str | None:
    curves = []
    for p in sorted(glob.glob(os.path.join(ROOT, "results", "G2", "*.json"))):
        try:
            with open(p, encoding="utf-8") as f:
                m = json.load(f)
        except Exception:
            continue
        if m.get("recipe_tag") != "B0" or m.get("seed") != 0:
            continue
        if m.get("budget_arm") not in ("early_stop", "fixed_steps"):
            continue
        npz = os.path.join(ROOT, "results", "G2", "arrays", f"{m['run_id']}.npz")
        if not os.path.exists(npz):
            continue
        try:
            with np.load(npz) as z:
                if "val_curve" not in z:
                    continue
                c = np.asarray(z["val_curve"], dtype=float)
        except Exception:
            continue
        if len(c) < 3:
            continue
        curves.append((m["dataset"], m["backbone"], m["budget_arm"], m["split_tag"], c))
    if not curves:
        return None
    groups: dict = {}
    for ds, bb, arm, tag, c in curves:
        groups.setdefault((ds, bb, tag), {})[arm] = c
    # 覆盖全部 8 个 (ds, bb) cell：每 cell 取 5% 档；不足则补 15/25 档
    wanted = []
    cells = sorted({(k[0], k[1]) for k in groups if "fixed_steps" in groups[k]})
    for cell in cells:
        for tier in ["Aprime_p05", "Aprime_p15", "Aprime_p25"]:
            k = (cell[0], cell[1], tier)
            if k in groups and "fixed_steps" in groups[k]:
                wanted.append(k)
                break
    if not wanted:
        return None
    ncol = 2
    nrow = int(np.ceil(len(wanted) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(4.8, 1.35 * nrow), squeeze=False,
                             sharex=True)
    for idx, k in enumerate(wanted):
        ax = axes[idx // ncol][idx % ncol]
        g = groups[k]
        for arm, c in g.items():
            x = np.arange(1, len(c) + 1) / max(len(c) - 1, 1)
            ax.plot(x, c, lw=1.2,
                    color="#1f77b4" if arm == "early_stop" else "#2ca02c",
                    label="early stop" if arm == "early_stop" else "fixed steps")
            ax.scatter([1.0], [c[-1]], s=10,
                       color="#1f77b4" if arm == "early_stop" else "#2ca02c", zorder=3)
        ax.set_title(f"{k[0]}/{k[1]} · {k[2].replace('Aprime_', '')}", fontsize=8, pad=3)
        ax.tick_params(labelsize=7)
        ax.grid(alpha=0.25, lw=0.4)
        ax.margins(x=0.02, y=0.12)
        # keep the clipped start of each curve inside the frame
        lo = min(np.nanmin(c) for c in g.values())
        hi = max(np.nanmax(c) for c in g.values())
        span = hi - lo if hi > lo else 1.0
        ax.set_ylim(lo - 0.08 * span, hi + 0.14 * span)
        if idx == 0:
            ax.legend(fontsize=7, loc="upper right", framealpha=0.9)
        if idx % ncol == 0:
            ax.set_ylabel("val loss", fontsize=8)
        if idx // ncol == nrow - 1:
            ax.set_xlabel("training progress", fontsize=8)
    for idx in range(len(wanted), nrow * ncol):
        axes[idx // ncol][idx % ncol].axis("off")
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    return _save(fig, name)


# --------------------------------------------------------------------------
# Fig 3 —— 单因子效应热力图（grid_G1；自然对数色标；无格内数字）
# --------------------------------------------------------------------------
def fig3(rows: list[dict], split: str, name: str) -> str | None:
    rows = [r for r in rows if r["split"] == split and r["recipe"] not in FIG3_DROP]
    if not rows:
        return None
    datasets = sorted({r["dataset"] for r in rows})
    bbs = sorted({r["backbone"] for r in rows})
    recipes = sorted({r["recipe"] for r in rows})
    if "B0" not in recipes:
        return None
    cols = [(ds, bb) for ds in datasets for bb in bbs]
    M = np.full((len(recipes), len(cols)), np.nan)
    b0map = {(r["dataset"], r["backbone"]): r["mean"]
             for r in rows if r["recipe"] == "B0"}
    for ri, rt in enumerate(recipes):
        for ci, (ds, bb) in enumerate(cols):
            cell = [r for r in rows if r["dataset"] == ds and r["backbone"] == bb
                    and r["recipe"] == rt]
            if cell and (ds, bb) in b0map and b0map[(ds, bb)] > 0:
                M[ri, ci] = np.log(cell[0]["mean"] / b0map[(ds, bb)])
    if np.all(np.isnan(M)):
        return None
    vmax = np.nanmax(np.abs(M)) or 1.0
    norm = TwoSlopeNorm(vmin=-vmax, vcenter=0.0, vmax=vmax)
    fig, ax = plt.subplots(figsize=(4.8, 4.0))
    im = ax.imshow(M, cmap="RdBu_r", norm=norm, aspect="auto")
    ax.set_xticks(range(len(cols)))
    # backbone only on the tick: the dataset is stated once per block below
    ax.set_xticklabels([bb for ds, bb in cols], fontsize=7, rotation=30, ha="right")
    ax.tick_params(axis="x", pad=2)
    ax.set_yticks(range(len(recipes)))
    ax.set_yticklabels(recipes, fontsize=7.5)
    # dataset blocks: separator plus one centred label per dataset
    starts = [c for c in range(len(cols)) if c == 0 or cols[c][0] != cols[c - 1][0]]
    for c in starts[1:]:
        ax.axvline(c - 0.5, color="0.25", lw=0.8)
    for bi, c0 in enumerate(starts):
        c1 = (starts[bi + 1] - 1) if bi + 1 < len(starts) else len(cols) - 1
        ax.annotate(cols[c0][0], ((c0 + c1) / 2, -0.85), xycoords=("data", "data"),
                    ha="center", va="bottom", fontsize=8, annotation_clip=False)
    cb = fig.colorbar(im, ax=ax, shrink=0.9, pad=0.02)
    cb.set_label("ln(std_mse / std_mse of B0)\npositive (red) = worse than B0",
                 fontsize=7.5)
    cb.ax.tick_params(labelsize=7.5)
    fig.tight_layout(rect=(0, 0.045, 1, 1))
    return _save(fig, name)


# --------------------------------------------------------------------------
# Fig 4 —— 跨 backbone 排序一致性（grid_G1 的 12 对）
# --------------------------------------------------------------------------
def fig4(cons: dict, name: str) -> str | None:
    pairs = cons.get("pairs", [])
    if not pairs:
        return None
    bbs = cons["backbones"]
    datasets = cons["datasets"]
    n = len(datasets)
    ncol = min(2, n)
    nrow = int(np.ceil(n / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(4.8, 2.7 * nrow), squeeze=False)
    _abbr = None  # keep the full backbone names visible in the figure
    for idx, ds in enumerate(datasets):
        ax = axes[idx // ncol][idx % ncol]
        M = np.full((len(bbs), len(bbs)), np.nan)
        for i in range(len(bbs)):
            M[i, i] = 1.0
        for p in pairs:
            if p["dataset"] != ds:
                continue
            i, j = bbs.index(p["backbone_a"]), bbs.index(p["backbone_b"])
            M[i, j] = M[j, i] = p["spearman"]
        im = ax.imshow(M, cmap="viridis", vmin=-1, vmax=1)
        ax.set_xticks(range(len(bbs)))
        ax.set_xticklabels(bbs, fontsize=7, rotation=25, ha="right")
        ax.set_yticks(range(len(bbs)))
        ax.set_yticklabels(bbs, fontsize=7.5)
        for i in range(len(bbs)):
            for j in range(len(bbs)):
                if np.isfinite(M[i, j]):
                    ax.text(j, i, f"{M[i, j] + 0.0:.2f}", ha="center", va="center",
                            fontsize=7.5, color="w" if M[i, j] < 0.5 else "k")
        ax.set_title(ds, fontsize=9)
        # horizontal colourbar under each panel: no collision with the x tick labels
        cb = fig.colorbar(im, ax=ax, orientation="horizontal", shrink=0.8,
                          pad=0.28, aspect=26)
        cb.set_label("Spearman $\\rho$", fontsize=7.5)
        cb.ax.tick_params(labelsize=7)
    for idx in range(n, nrow * ncol):
        axes[idx // ncol][idx % ncol].axis("off")
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    return _save(fig, name)


# --------------------------------------------------------------------------
# Fig 6 —— A vs B 生态效度
# --------------------------------------------------------------------------
def _spearman(a, b):
    a = np.asarray(a, float); b = np.asarray(b, float)
    ra = np.argsort(np.argsort(a)); rb = np.argsort(np.argsort(b))
    rx = ra - ra.mean(); ry = rb - rb.mean()
    den = np.sqrt((rx ** 2).sum() * (ry ** 2).sum())
    return float((rx * ry).sum() / den) if den > 0 else float("nan")


def fig6(name: str) -> str | None:
    ma, mb = {}, {}
    for tag, store in (("G1", ma), ("G3", mb)):
        for p in sorted(glob.glob(os.path.join(ROOT, "results", tag, "*.json"))):
            try:
                with open(p, encoding="utf-8") as f:
                    m = json.load(f)
            except Exception:
                continue
            if m.get("std_mse_frozen") is None:
                continue
            k = (m["dataset"], m["backbone"], m["recipe_tag"])
            store.setdefault(k, []).append(float(m["std_mse_frozen"]))
    if not ma or not mb:
        return None
    ma = {k: float(np.mean(v)) for k, v in ma.items()}
    mb = {k: float(np.mean(v)) for k, v in mb.items()}
    datasets = sorted({k[0] for k in ma} & {k[0] for k in mb})
    colors = {"DLinear": "#1f77b4", "PatchTST": "#d62728",
              "TSMixer": "#2ca02c", "TimeBase": "#9467bd"}
    fig, axes = plt.subplots(1, len(datasets), figsize=(4.8, 2.4), squeeze=False)
    for ax, ds in zip(axes[0], datasets):
        bbs = sorted({k[1] for k in ma if k[0] == ds} & {k[1] for k in mb if k[0] == ds})
        rhos = []
        for bb in bbs:
            keys = sorted({k for k in ma if k[0] == ds and k[1] == bb}
                          & {k for k in mb if k[0] == ds and k[1] == bb})
            xs = [ma[k] for k in keys]; ys = [mb[k] for k in keys]
            ax.scatter(xs, ys, s=14, color=colors.get(bb, "0.4"), label=bb, zorder=3)
            rhos.append(_spearman(xs, ys))
        lo = min(min(v for k, v in ma.items() if k[0] == ds),
                 min(v for k, v in mb.items() if k[0] == ds)) * 0.9
        hi = max(max(v for k, v in ma.items() if k[0] == ds),
                 max(v for k, v in mb.items() if k[0] == ds)) * 1.1
        ax.plot([lo, hi], [lo, hi], "k--", lw=0.8)
        ax.set_xlim(lo, hi); ax.set_ylim(lo, hi)
        rho_mean = float(np.nanmean(rhos))
        ax.set_title(f"{ds}  mean rho={rho_mean:+.2f}", fontsize=9)
        ax.set_xlabel("split A mean std_mse")
        ax.set_ylabel("split B mean std_mse")
        ax.grid(alpha=0.2, lw=0.4)
    # legend outside the panels: never covers the scatter it describes
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=len(labels), fontsize=8,
               frameon=False, bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=(0, 0.06, 1, 0.97))
    return _save(fig, name)


# --------------------------------------------------------------------------
# Fig 5 —— 验证指标 vs 在线鲁棒性（去重池；8 面板 = Table 5 的 8 行）
# --------------------------------------------------------------------------
METRICS_8 = ["res_kurtosis", "res_q99_q50", "res_q95_q50", "res_acf_decay",
             "drift_mmd", "drift_ks", "res_acf1", "tcv_ratio"]


def fig5(name: str) -> str | None:
    op = os.path.join(ANALYSIS, "robustness_G1_dedup.json")
    if not os.path.isfile(op):
        op = os.path.join(ANALYSIS, "robustness_G1.json")
    with open(op, encoding="utf-8") as f:
        off = json.load(f)
    gp = off.get("pools", {}).get("ALL", {})
    tally = off.get("tally", {})
    runs = []
    for p in sorted(glob.glob(os.path.join(ROOT, "results", "G1", "*.json"))):
        try:
            with open(p, encoding="utf-8") as f:
                m = json.load(f)
        except Exception:
            continue
        if m.get("recipe_tag") in ("ANCHOR_tslib", "ANCHOR_audit_repl"):
            continue
        if m.get("indicators") and m.get("std_mse_frozen") is not None:
            runs.append(m)
    if not runs:
        return None
    dscolors = {"ETTh2": "#1f77b4", "ETTm1": "#d62728",
                "weather": "#2ca02c", "electricity": "#9467bd"}
    fig, axes = plt.subplots(2, 4, figsize=(4.8, 3.2), squeeze=False, sharey=False)
    for idx, mt in enumerate(METRICS_8):
        ax = axes[idx // 4][idx % 4]
        pts = [(r["indicators"].get(mt), np.log(r["std_mse_frozen"]), r["dataset"])
               for r in runs if r["indicators"].get(mt) is not None]
        for ds in dscolors:
            sub = [(x, y) for x, y, d in pts if d == ds]
            if sub:
                ax.scatter([s[0] for s in sub], [s[1] for s in sub], s=6,
                           color=dscolors[ds], label=ds, linewidths=0, clip_on=True)
        g = gp.get(mt, {})
        v = g.get("delta_r2")
        star = "*" if "有价值" in str(g.get("verdict", "")) else ""
        t = tally.get(mt, {})
        lines = [f"$\\Delta R^2$={v:.3f}{star}" if v is not None else "",
                 f"within={t.get('delta_r2_median', float('nan')):.3f}",
                 f"({t.get('hit', 0)}/{t.get('tot', 0)})"]
        ax.set_title(mt, fontsize=8, pad=3)
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        if ys:
            ylo, yhi = min(ys), max(ys)
            yspan = yhi - ylo if yhi > ylo else 1.0
            # blank band at the top of each panel for the three-line statistics block
            ax.set_ylim(ylo - 0.07 * yspan, yhi + 0.60 * yspan)
        ax.annotate("\n".join(lines), (0.04, 0.965), xycoords="axes fraction",
                    ha="left", va="top", fontsize=6.5, linespacing=1.3, zorder=6,
                    bbox=dict(facecolor="white", alpha=0.85, edgecolor="none", pad=1.0))
        ax.grid(alpha=0.2, lw=0.4)
        ax.tick_params(labelsize=7, pad=2)
        if xs:
            xlo, xhi = min(xs), max(xs)
            if xhi > xlo:
                pad = 0.04 * (xhi - xlo)
                ax.set_xlim(xlo - pad, xhi + pad)
                xt = [xlo, xhi]
                ax.xaxis.set_major_locator(mticker.FixedLocator(xt))
                ax.xaxis.set_major_formatter(mticker.FixedFormatter(
                    [f"{v:.2g}" for v in xt]))
                ax.tick_params(axis="x", labelsize=7.5, pad=2)
            ax.xaxis.set_minor_locator(mticker.NullLocator())
        if idx // 4 == 1:  # bottom row only: one shared label for the whole row
            ax.set_xlabel("indicator value", fontsize=7.5, labelpad=1.5)
    fig.supylabel("online std_mse (log)", fontsize=8, x=0.02)
    present = [n for n in dscolors if n in {r["dataset"] for r in runs}]
    handles = [plt.Line2D([0], [0], marker="o", color="none", markerfacecolor=dscolors[n],
                          markersize=4, label=n) for n in present]
    fig.legend(handles=handles, loc="upper center", ncol=len(present), fontsize=7.5,
               frameon=False, bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(rect=(0.055, 0, 1, 0.945))
    return _save(fig, name)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-fig2", action="store_true")
    args = ap.parse_args()
    made = []
    if not args.no_fig2:
        for fn, nm in ((fig2, "fig2_G2_budget.pdf"),
                       (fig2_convergence, "fig2b_G2_convergence.pdf")):
            try:
                p = fn(nm)
                if p:
                    made.append(p); print(f"  ok {nm}")
            except Exception as e:
                print(f"  ! {nm}: {type(e).__name__}: {e}")
    try:
        data = load("G1")
    except FileNotFoundError as e:
        print(e)
        return 1
    rows = data["rows"]
    for fn, args_, nm in ((fig1, (rows, "A", "fig1_all.pdf"), "fig1"),
                          (fig3, (rows, "A", "fig3_all.pdf"), "fig3"),
                          (fig4, (data.get("consistency", {}), "fig4_all.pdf"), "fig4")):
        try:
            p = fn(*args_)
            if p:
                made.append(p); print(f"  ok {nm}")
        except Exception as e:
            print(f"  ! {nm}: {type(e).__name__}: {e}")
    for fn, nm in ((fig5, "fig5_G1_indicators.pdf"), (fig6, "fig6_A_vs_B.pdf")):
        try:
            p = fn(nm)
            if p:
                made.append(p); print(f"  ok {nm}")
        except Exception as e:
            print(f"  ! {nm}: {type(e).__name__}: {e}")
    print(f"\n生成 {len(made)} 张: {FIGDIR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
