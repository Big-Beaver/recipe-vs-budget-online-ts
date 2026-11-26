"""并行编排：G2b/G3/G4/G5/G6_inter 分片并发 → ELF 重放 → 分析 → 出图。

L2 门已 PASS（results/analysis/L2_verdict_early_stop.json），本脚本执行 stage_rest
的并行版本。与 run_gated.stage_rest 的区别：每个 grid 用 N 个独立进程按
run_grid 的 --shard-index/--shard-count 分片并发，GPU 利用率从 ~2% 提到接近饱和。

安全前提（已逐条验证）：
  1. 数值等价：trainer.set_deterministic(seed) 在任何 RNG 消耗前调用（trainer.py:127，
     早于 build_model），每个 run 随机流自包含 → 分片不改变任何单 run 结果。
  2. 任务不重叠：run_grid 对**确定性 spec 列表**先切片再过滤已完成，切片边界只依赖索引，
     与文件系统状态无关 → 任何时刻两个 worker 不会领到同一 run_id。
  3. 写盘隔离：结果 json/npz 按 run_id 唯一命名 + 原子写（.tmp → os.replace）；
     日志与 summary.jsonl 按 shard 加后缀，各写各的。
     summary.jsonl 已证实是惰性死数据（analyze_grid.py:46 / analyze_robustness.py:50
     均显式跳过它、只读各 run 独立 JSON），分片不影响下游。
  4. 趟序依赖：只有 G2 的 fixed_steps 臂依赖 p25 early_stop 的 steps_run；G2 已完成，
     本脚本涉及的 5 个 grid 彼此独立、无跨 run 依赖。

用法:
    python -u scripts/run_parallel_rest.py *> logs\\parallel.out 2>&1
    python -u scripts/run_parallel_rest.py --workers 8
    python -u scripts/run_parallel_rest.py --only G3,G4
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PY = sys.executable
RESULTS = os.path.join(ROOT, "results")
sys.path.insert(0, os.path.join(ROOT, "scripts"))
sys.path.insert(0, ROOT)

# grid → (目标 run 数, 额外参数, 建议 worker 数)
# ⚠️ 2026-11-02 实测教训：G3（划分 B，pretrain 2× 于 A）6 并发时 6 个 PatchTST
#    重进程同挤 GPU（显存 11.2/12.2GB、功耗仅 63W、单 run 从 ~30s 膨胀到 2152s），
#    争抢把并发收益全部吃掉。故按数据规模分级：重 grid 低并发、轻 grid 高并发。
PLAN = [
    ("G2b",      72,  [],           6),   # A″ 段数据小，实测 6 并发 6 run/min
    ("G3",       260, [],           3),   # 划分 B 数据量大 + PatchTST 集中 → 3
    ("G4",       65,  [],           3),   # weather 训练窗口 ~36k → 3
    ("G5",       24,  ["--no-rls"], 2),   # electricity 321 通道、单 run 显存最大 → 2
    ("G6_inter", 96,  [],           6),   # 划分 A 数据小 → 6
]


def banner(msg: str) -> None:
    print(f"\n{'=' * 90}\n[{time.strftime('%m-%d %H:%M:%S')}] {msg}\n{'=' * 90}",
          flush=True)


def count_runs(grid: str) -> int:
    d = os.path.join(RESULTS, grid)
    if not os.path.isdir(d):
        return 0
    return len([f for f in os.listdir(d) if f.endswith(".json")])


def preflight_shards() -> bool:
    """在进程内验证分片互不重叠且并集完整（用真实 grid_runs，不依赖 dry-run 截断输出）。"""
    banner("预检：分片互不重叠 / 并集完整")
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "rg", os.path.join(ROOT, "scripts", "run_grid.py"))
    rg = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(rg)

    ok = True
    for grid, target, _, workers in PLAN:
        specs = rg.grid_runs(grid)
        ids = [rg.run_id_of(s) for s in specs]
        union, seen = [], set()
        dup = 0
        for i in range(workers):
            part = ids[i::workers]
            union.extend(part)
            for x in part:
                if x in seen:
                    dup += 1
                seen.add(x)
        good = (len(specs) == target and dup == 0 and len(union) == len(ids)
                and sorted(union) == sorted(ids))
        ok &= good
        print(f"  [{'OK ' if good else 'FAIL'}] {grid:<10} specs={len(specs):<4}"
              f"target={target:<4}workers={workers} 重叠={dup} 并集完整={sorted(union)==sorted(ids)}")
    print(f"\n  预检结论：{'✅ 全部通过，可安全并发' if ok else '❌ 存在风险，拒绝启动'}")
    return ok


def run_shards(grid: str, target: int, extra: list[str], workers: int) -> int:
    """并发跑一个 grid 的全部分片，等所有 worker 结束后核对落盘数。"""
    n0 = count_runs(grid)
    if n0 >= target:
        banner(f"{grid} 已完成（{n0}/{target}），跳过")
        return 0

    banner(f"启动: {grid} · {target} run · {workers} 进程并发（已有 {n0}）")
    t0 = time.time()
    procs = []
    for i in range(workers):
        cmd = [PY, "-u", os.path.join(ROOT, "scripts", "run_grid.py"),
               "--grid", grid, "--shard-count", str(workers),
               "--shard-index", str(i)] + extra
        logp = os.path.join(ROOT, "logs", f"par_{grid}_s{i}.out")
        fh = open(logp, "w", encoding="utf-8")
        procs.append((i, subprocess.Popen(cmd, cwd=ROOT, stdout=fh, stderr=subprocess.STDOUT),
                      fh, logp))
        print(f"  → shard {i}/{workers} 启动 (pid={procs[-1][1].pid}, log={os.path.basename(logp)})",
              flush=True)

    # 轮询进度（不打扰 worker）
    last = -1
    while any(p.poll() is None for _, p, _, _ in procs):
        time.sleep(30)
        n = count_runs(grid)
        if n != last:
            rate = (n - n0) / max(time.time() - t0, 1)
            eta = (target - n) / rate / 60 if rate > 0 else float("nan")
            print(f"  [{time.strftime('%H:%M:%S')}] {grid} 落盘 {n}/{target} "
                  f"({rate*60:.1f} run/min) ETA {eta:.1f} min", flush=True)
            last = n

    rcs = []
    for i, p, fh, logp in procs:
        p.wait()
        fh.close()
        rcs.append((i, p.returncode))
    n = count_runs(grid)
    banner(f"结束: {grid}  落盘 {n}/{target}  耗时 {(time.time()-t0)/60:.1f} min  "
           f"退出码={rcs}")
    if n < target:
        print(f"  ⚠️ {grid} 未跑满（{n} < {target}）。失败分片日志：", flush=True)
        for i, rc in rcs:
            if rc != 0:
                lp = os.path.join(ROOT, "logs", f"par_{grid}_s{i}.out")
                print(f"    shard{i} rc={rc} → {lp}", flush=True)
        return 1
    return 0


def run(cmd: list[str], label: str) -> int:
    banner(f"启动: {label}")
    t0 = time.time()
    rc = subprocess.call(cmd, cwd=ROOT)
    banner(f"结束: {label}  rc={rc}  耗时 {(time.time()-t0)/60:.1f} min")
    return rc


def downstream() -> None:
    """ELF 重放 + 分析 + 出图（与 run_gated.stage_rest 的下游段一致）。"""
    run([PY, "-u", os.path.join(ROOT, "scripts", "replay_elf.py"),
         "--grid", "G1", "--per-cell-top", "1"], "ELF 重放（G1 代表 run）")
    for tag, split in (("G1", "A"), ("G2", "Aprime_p05")):
        run([PY, "-u", os.path.join(ROOT, "scripts", "analyze_grid.py"),
             "--grid", tag, "--split", split], f"analyze_grid {tag}")
    run([PY, "-u", os.path.join(ROOT, "scripts", "analyze_grid.py"),
         "--grid", "G2", "--arm", "early_stop", "--split", "Aprime_p05"],
        "analyze_grid G2/early_stop")
    run([PY, "-u", os.path.join(ROOT, "scripts", "analyze_grid.py"),
         "--all", "--split", "A"], "analyze_grid 全部")
    for tag, split in (("G3", "B"), ("G4", "A"), ("G5", "A"), ("G6_inter", "A"),
                       ("G2b", "Asec_front")):
        run([PY, "-u", os.path.join(ROOT, "scripts", "analyze_grid.py"),
             "--grid", tag, "--split", split], f"analyze_grid {tag}")
    run([PY, "-u", os.path.join(ROOT, "scripts", "analyze_robustness.py"),
         "--all", "--log-target", "--pool", "cell"], "L3-② cell 池")
    run([PY, "-u", os.path.join(ROOT, "scripts", "analyze_robustness.py"),
         "--all", "--log-target", "--pool", "global"], "L3-② global 池")
    run([PY, "-u", os.path.join(ROOT, "scripts", "make_figures.py"),
         "--tag", "G1", "--split", "A"], "Fig G1")
    run([PY, "-u", os.path.join(ROOT, "scripts", "make_figures.py"),
         "--tag", "all", "--split", "A"], "Fig 全部")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=0,
                    help="覆盖所有 grid 的并发进程数（0=用各 grid 的建议值）")
    ap.add_argument("--only", default="",
                    help="只跑指定 grid，逗号分隔（如 G3,G4）")
    ap.add_argument("--skip-preflight", action="store_true")
    ap.add_argument("--skip-downstream", action="store_true")
    args = ap.parse_args()

    t0 = time.time()
    banner(f"并行编排启动（L2 门已 PASS）：G2b/G3/G4/G5/G6_inter → ELF → 分析 → 出图")

    if not args.skip_preflight and not preflight_shards():
        print("  ⛔ 预检未通过，拒绝启动并发。", flush=True)
        return 2

    only = {s.strip() for s in args.only.split(",") if s.strip()}
    failed = []
    for grid, target, extra, workers in PLAN:
        if only and grid not in only:
            continue
        w = args.workers or workers
        rc = run_shards(grid, target, extra, w)
        if rc != 0:
            failed.append(grid)

    if failed:
        banner(f"⚠️ 以下 grid 未跑满：{failed}。下游分析仍会执行（幂等，可续跑后重跑）")

    if not args.skip_downstream:
        downstream()

    banner(f"并行编排完成。总耗时 {(time.time()-t0)/60:.1f} min"
           + (f"（未跑满: {failed}）" if failed else ""))
    return 0 if not failed else 1


if __name__ == "__main__":
    sys.exit(main())
