"""总控链：回填指标 → G1 → G2 → G2b → G3 → G4 → G5 → 分析 → 出图。

设计为**单一后台进程串行执行**，任一阶段失败不中断后续（记录后继续），
每阶段结束打印落盘 run 数与耗时。全部完成后再跑分析与绘图。

⚠️ 顺序约束（不可调整）：
  1. **先重跑 F1_nonstat 死数据**：v1 的 loss 接线缺陷使 F1_nonstat ≡ B0（逐位相同），
     G1 已落盘的 20 个 run 无效。loss 修复已通过 scripts/test_f1_nonstat_fix.py 验证
     （四配方两两不同、评测仍在 global_std 空间、确定性保持），故此处 --force 定点覆盖。
  2. 回填指标：G1 早期 run 可能落盘于 L3-② 指标接入之前，需补算
  3. G2 必须整体连续跑：其 fixed_steps 臂依赖同数据集 25% 档 early_stop 的
     steps_run，趟 1/趟 2 顺序已在 run_grid.grid_runs 内固化
  4. 分析与绘图放最后：避免中途读到半截网格

用法（后台）:
    python -u scripts/run_all.py *> logs\chain.out 2>&1
"""
from __future__ import annotations

import os
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PY = sys.executable
LOGS = os.path.join(ROOT, "logs")
os.makedirs(LOGS, exist_ok=True)

STAGES = [
    # ① 定点重跑 F1_nonstat 死数据（v1 loss 缺陷 → 与 B0 逐位相同；已修复并验证）
    ("rerun_F1nonstat", [PY, "-u", os.path.join(ROOT, "scripts", "run_grid.py"),
                         "--grid", "G1", "--recipes", "F1_nonstat", "--force"]),
    ("backfill_G1", [PY, "-u", os.path.join(ROOT, "scripts", "run_grid.py"),
                     "--grid", "G1", "--missing-indicators"]),
    ("G1",  [PY, "-u", os.path.join(ROOT, "scripts", "run_grid.py"), "--grid", "G1"]),
    ("G2",  [PY, "-u", os.path.join(ROOT, "scripts", "run_grid.py"), "--grid", "G2"]),
    ("G2b", [PY, "-u", os.path.join(ROOT, "scripts", "run_grid.py"), "--grid", "G2b"]),
    ("G3",  [PY, "-u", os.path.join(ROOT, "scripts", "run_grid.py"), "--grid", "G3"]),
    ("G4",  [PY, "-u", os.path.join(ROOT, "scripts", "run_grid.py"), "--grid", "G4"]),
    ("G5",  [PY, "-u", os.path.join(ROOT, "scripts", "run_grid.py"), "--grid", "G5",
             "--no-rls"]),          # electricity 宽流，关闭 RLS-Bank
]

ANALYZE = [
    ("analyze_grid_G1", [PY, "-u", os.path.join(ROOT, "scripts", "analyze_grid.py"),
                         "--grid", "G1", "--split", "A"]),
    ("analyze_grid_G2", [PY, "-u", os.path.join(ROOT, "scripts", "analyze_grid.py"),
                         "--grid", "G2", "--split", "Aprime_p05"]),
    ("analyze_grid_G2_earlystop", [PY, "-u", os.path.join(ROOT, "scripts", "analyze_grid.py"),
                                   "--grid", "G2", "--arm", "early_stop",
                                   "--split", "Aprime_p05"]),
    ("analyze_grid_all", [PY, "-u", os.path.join(ROOT, "scripts", "analyze_grid.py"),
                          "--all", "--split", "A"]),
    ("analyze_robustness_cell", [PY, "-u", os.path.join(ROOT, "scripts", "analyze_robustness.py"),
                                 "--all", "--log-target", "--pool", "cell"]),
    ("analyze_robustness_global", [PY, "-u", os.path.join(ROOT, "scripts", "analyze_robustness.py"),
                                   "--all", "--log-target", "--pool", "global"]),
    ("figures_G1", [PY, "-u", os.path.join(ROOT, "scripts", "make_figures.py"),
                    "--tag", "G1", "--split", "A"]),
    ("figures_all", [PY, "-u", os.path.join(ROOT, "scripts", "make_figures.py"),
                     "--tag", "all", "--split", "A"]),
]


def banner(msg: str) -> None:
    line = f"\n{'=' * 90}\n[{time.strftime('%H:%M:%S')}] {msg}\n{'=' * 90}"
    print(line, flush=True)


def count_runs(grid: str) -> int:
    d = os.path.join(ROOT, "results", grid)
    if not os.path.isdir(d):
        return 0
    return len([f for f in os.listdir(d) if f.endswith(".json")])


def main() -> int:
    t_all = time.time()
    fails = []
    for name, cmd in STAGES:
        banner(f"STAGE 启动: {name}")
        t0 = time.time()
        rc = subprocess.call(cmd, cwd=ROOT)
        el = time.time() - t0
        n = count_runs(name) if name.startswith("G") else None
        status = "OK" if rc == 0 else f"FAIL(rc={rc})"
        extra = f" 落盘 run 数={n}" if n is not None else ""
        banner(f"STAGE 结束: {name}  {status}  耗时 {el/60:.1f} min{extra}")
        if rc != 0:
            fails.append(name)
            print(f"  ⚠️ {name} 返回非零；继续下一阶段（结果已落盘部分可用）",
                  flush=True)

    banner("全部网格结束，开始分析与出图")
    for name, cmd in ANALYZE:
        rc = subprocess.call(cmd, cwd=ROOT)
        print(f"  [{'OK' if rc == 0 else f'FAIL(rc={rc})'}] {name}", flush=True)
        if rc != 0:
            fails.append(name)

    banner(f"CHAIN 完成：总耗时 {(time.time()-t_all)/3600:.2f} 小时；"
           f"失败阶段 {fails or '无'}")
    return 0 if not fails else 2


if __name__ == "__main__":
    sys.exit(main())
