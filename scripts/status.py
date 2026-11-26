"""B++ 论文流水线 · 后台状态监视器（只读，零副作用）。

用途：随时查看门控编排（run_gated.py）当前跑到哪个阶段、进度、ETA、GPU、L2 门判定。
不修改任何文件、不联网、不占用 GPU，可安全地在 G2/G3 跑动期间反复运行。

用法：
    python scripts/status.py                 # 单次快照
    python scripts/status.py --watch 20      # 每 20 秒自动刷新（Ctrl+C 退出）
    python scripts/status.py --log logs/gated2.out
    python scripts/status.py --ascii         # 用纯 ASCII 字符（终端不支持方块时）
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS = os.path.join(ROOT, "results")
DEFAULT_LOG = os.path.join(ROOT, "logs", "gated2.out")

# 已确定的阶段目标数（其余从未开始→显示 "—"，开始后从日志 [i/total] 动态读取）
KNOWN_TARGETS = {"G1": 396, "G2": 1296,
                 "G2b": 72, "G3": 260, "G4": 65, "G5": 24, "G6_inter": 96}

# 阶段定义：(键, 显示名, 对应 results 子目录 or None, banner label 前缀匹配函数)
def _mk(prefixes, exclude=()):
    def f(label: str) -> bool:
        return any(label.startswith(p) for p in prefixes) and \
               not any(x in label for x in exclude)
    return f

STAGES = [
    ("G1",  "G1  补齐主表",      "G1",       _mk(["G1 ·"])),
    ("G2",  "G2  预算梯度",      "G2",       _mk(["G2 ·"], exclude=["G2b"])),
    ("L2",  "L2  判定门",        None,       None),  # 特殊处理
    ("G2b", "G2b 近因性对照",    "G2b",      _mk(["G2b ·"])),
    ("G3",  "G3  生态效度",      "G3",       _mk(["G3 ·"])),
    ("G4",  "G4  weather",       "G4",       _mk(["G4 ·"])),
    ("G5",  "G5  electricity",   "G5",       _mk(["G5 ·"])),
    ("G6",  "G6  F1×F4 交互",    "G6_inter", _mk(["G6 ·"])),
    ("ELF", "ELF 重放",          None,       _mk(["ELF 重放"])),
    ("ANZ", "分析 analyze",      None,       _mk(["analyze_grid", "analyze_robustness", "L3-"])),
    ("FIG", "出图 figures",      None,       _mk(["Fig "])),
]

RUN_RE = re.compile(
    r"\[(\d+)/(\d+)\]\s+(OK|FAIL)\s+(\S+).*?std_mse=([\d.]+).*?([\d.]+)s\s+ETA=([\d.]+)min")
TS_RE = re.compile(r"^(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2})")
# 并行编排（run_parallel_rest.py）的进度行：  [18:44:11] G3 落盘 8/260 (16.0 run/min) ETA 15.8 min
PAR_RE = re.compile(
    r"^\s*\[(\d{2}:\d{2}:\d{2})\]\s+(\w+)\s+落盘\s+(\d+)/(\d+)\s+"
    r"\(([\d.]+)\s+run/min\)\s+ETA\s+([\d.]+)\s+min")
# 并行编排的完成 banner：结束: G2b  落盘 72/72  耗时 x min  退出码=[(0, 0), ...]
PAR_END_RE = re.compile(r"结束:\s*(\S+?)\s+落盘\s+\d+/\d+.*退出码=\[(.*?)\]", re.S)
PAR_TS_RE = re.compile(r"\[(\d{2}-\d{2} \d{2}:\d{2}:\d{2})\]")


def read_text(path: str) -> str:
    """容忍 utf-8 / utf-16 / gbk 的日志读取（PowerShell *> 重定向可能是 UTF-16LE）。"""
    try:
        with open(path, "rb") as f:
            raw = f.read()
    except OSError:
        return ""
    if raw[:2] == b"\xff\xfe":
        return raw.decode("utf-16-le", "replace")
    if raw[:2] == b"\xfe\xff":
        return raw.decode("utf-16-be", "replace")
    if raw[:3] == b"\xef\xbb\xbf":
        return raw.decode("utf-8-sig", "replace")
    if raw[:4096].count(b"\x00") > 20:      # 大量 null 字节 → 极可能 utf-16
        return raw.decode("utf-16", "replace")
    return raw.decode("utf-8", "replace")


def count_json(grid: str) -> int:
    d = os.path.join(RESULTS, grid)
    if not os.path.isdir(d):
        return 0
    return len(glob.glob(os.path.join(d, "*.json")))


def parse_log(text: str):
    """解析日志：返回 (各阶段状态dict, 最后一条 run 行信息, 各grid动态target, 最后时间戳)。"""
    lines = text.splitlines()
    stage_state = {}          # key -> ("done", rc) | ("running",) | ("pending",)
    started, ended = {}, {}
    for ln in lines:
        m = re.search(r"启动:\s*(.+?)\s*$", ln)
        if m:
            started[m.group(1).strip()] = True
        m = re.search(r"结束:\s*(.+?)\s+rc=(-?\d+)", ln)
        if m:
            ended[m.group(1).strip()] = int(m.group(2))

    for key, _disp, _grid, matcher in STAGES:
        if matcher is None:
            continue
        st = ("pending",)
        for label in started:
            if matcher(label):
                st = ("running",)
        for label, rc in ended.items():
            if matcher(label):
                st = ("done", rc)
        stage_state[key] = st

    # ---- 并行编排（run_parallel_rest.py）日志 ----
    par_progress = None      # {"grid":..,"n":..,"total":..,"rate":..,"eta":..}
    par_done = {}            # grid -> 退出码列表文本
    for ln in lines:
        pm = PAR_RE.match(ln)
        if pm:
            _ts, grid, n, total, rate, eta = pm.groups()
            par_progress = {"grid": grid, "n": int(n), "total": int(total),
                            "rate": float(rate), "eta": float(eta)}
        em = PAR_END_RE.search(ln)
        if em:
            par_done[em.group(1)] = em.group(2)
    if par_progress:
        g = par_progress["grid"]
        if stage_state.get(g, ("pending",))[0] != "done":
            stage_state[g] = ("running",)
    for g, codes in par_done.items():
        # banner 形如 退出码=[(0, 0), (1, 0), ...] = (shard号, rc)；只取 rc 部分
        rcs = [int(m.group(2)) for m in re.finditer(r"\((\d+),\s*(-?\d+)\)", codes)]
        bad = [rc for rc in rcs if rc != 0]
        stage_state[g] = ("done", 0 if not bad else bad[0])

    # L2 门特殊：优先读 verdict json，其次看 banner 文本
    l2 = ("pending",)
    vpath = os.path.join(RESULTS, "analysis", "L2_verdict_early_stop.json")
    gate_from_file = None
    if os.path.isfile(vpath):
        try:
            with open(vpath, "r", encoding="utf-8") as f:
                gate_from_file = json.load(f).get("gate")
        except Exception:
            pass
    if any("L2 判定门结果" in ln for ln in lines):
        for ln in lines:
            if "L2 判定门结果" in ln:
                gm = re.search(r"\*\*(\w+)\*\*", ln)
                l2 = ("done", gm.group(1) if gm else (gate_from_file or "?"))
    elif any("L2 门：运行主结论判定" in ln for ln in lines):
        l2 = ("running",)
    elif any("L2 门：G2 未完成" in ln for ln in lines):
        l2 = ("incomplete",)
    elif gate_from_file:
        l2 = ("done", gate_from_file)
    stage_state["L2"] = l2

    # 最后一条 run 行 + 各 grid 动态 target
    last_run = None
    dyn_target = {}
    cur_grid_hint = None
    for ln in lines:
        sm = re.search(r"启动:\s*(G\d\w*)\s*·", ln)
        if sm:
            cur_grid_hint = sm.group(1)
        rm = RUN_RE.search(ln)
        if rm:
            i, total, okfail, rid, mse, sec, eta = rm.groups()
            last_run = {"i": int(i), "total": int(total), "state": okfail,
                        "rid": rid, "mse": float(mse), "sec": float(sec),
                        "eta": float(eta)}
            if cur_grid_hint:
                dyn_target[cur_grid_hint] = int(total)

    last_ts = None
    for ln in reversed(lines):
        tm = TS_RE.match(ln.strip())
        if tm:
            last_ts = tm.group(1)
            break
        pm2 = PAR_TS_RE.search(ln)
        if pm2:
            last_ts = pm2.group(1)
            break
    return stage_state, last_run, dyn_target, last_ts, par_progress


def gpu_line() -> str:
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=utilization.gpu,memory.used,memory.total",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=4)
        if out.returncode == 0 and out.stdout.strip():
            util, mu, mt = [x.strip() for x in out.stdout.strip().split(",")[:3]]
            return f"{util}%   显存 {mu}/{mt} MiB"
    except Exception:
        pass
    return "n/a"


def render(log_path: str, ascii_only: bool) -> str:
    if ascii_only:
        FILL, EMPTY, DONE, RUN, PEND = "#", "-", "OK", ">>", "."
        BULLET = "*"
    else:
        FILL, EMPTY, DONE, RUN, PEND = "█", "░", "✔", "▶", "○"
        BULLET = "●"

    text = read_text(log_path)
    stage_state, last_run, dyn_target, last_ts, par_progress = parse_log(text)

    # 进程活跃度：日志 mtime
    alive = "未知"
    try:
        age = time.time() - os.path.getmtime(log_path)
        if age < 150:
            alive = f"{BULLET} 活跃（日志 {int(age)}s 前更新）"
        else:
            alive = f"{PEND} 静默（日志 {int(age//60)} 分 {int(age%60)}s 前更新，可能已停/超时）"
    except OSError:
        alive = f"{PEND} 日志文件不存在"

    now = time.strftime("%Y-%m-%d %H:%M:%S")
    out = []
    out.append("=" * 68)
    out.append(f"  B++ 论文流水线 · 后台状态        {now}")
    out.append("=" * 68)
    out.append(f"  进程   {alive}")
    out.append(f"  日志   {os.path.relpath(log_path, ROOT)}"
               + (f"   末尾时间 {last_ts}" if last_ts else ""))
    out.append(f"  GPU    {gpu_line()}")
    out.append("")

    # 当前 running 阶段
    cur = None
    for key, disp, _g, _m in STAGES:
        st = stage_state.get(key, ("pending",))
        if st[0] == "running" or (key == "L2" and st[0] == "running"):
            cur = (key, disp)
            break

    # 当前 grid 进度（用 running 阶段对应的 results 目录）
    cur_grid = None
    for key, disp, grid, _m in STAGES:
        if grid and stage_state.get(key, ("pending",))[0] in ("running",):
            cur_grid = (key, disp, grid)
            break
    if cur_grid:
        key, disp, grid = cur_grid
        n = count_json(grid)
        tgt = KNOWN_TARGETS.get(grid) or dyn_target.get(grid) or \
              dyn_target.get({"G2b": "G2b", "G6": "G6_inter"}.get(key, key))
        frac = (n / tgt) if tgt else 0.0
        barw = 26
        filled = int(round(frac * barw)) if tgt else 0
        bar = FILL * filled + EMPTY * (barw - filled)
        pct = f"{frac*100:.1f}%" if tgt else "—"
        tgt_s = str(tgt) if tgt else "—"
        out.append(f"  当前阶段  {disp}")
        out.append(f"  进度      [{bar}] {n}/{tgt_s} ({pct})")
        if par_progress and par_progress["grid"] == grid:
            out.append(f"  并行吞吐  {par_progress['rate']:.1f} run/min   "
                       f"ETA ~{par_progress['eta']:.0f} min   "
                       f"落盘 {par_progress['n']}/{par_progress['total']}")
        if last_run:
            out.append(f"  本次进程  {last_run['i']}/{last_run['total']}   "
                       f"ETA ~{last_run['eta']:.0f} min   "
                       f"最近 {last_run['sec']:.1f}s/run")
            out.append(f"  最近 run  {last_run['rid']}  std_mse={last_run['mse']:.4f}")
        out.append("")

    # 阶段清单
    out.append("  阶段清单")
    for key, disp, grid, _m in STAGES:
        st = stage_state.get(key, ("pending",))
        if st[0] == "done":
            if key == "L2":
                mark, extra = DONE, f"判定={st[1]}"
            else:
                rc = st[1]
                mark = DONE if rc == 0 else "!"
                extra = f"rc={rc}" if rc != 0 else ""
        elif st[0] == "running":
            mark, extra = RUN, "进行中"
        elif st[0] == "incomplete":
            mark, extra = "…", "G2 未达 1200，停等续跑"
        else:
            mark, extra = PEND, ""
        n_str = ""
        if grid:
            n = count_json(grid)
            tgt = KNOWN_TARGETS.get(grid) or dyn_target.get(grid)
            n_str = f"{n}/{tgt}" if tgt else f"{n}/—"
        line = f"    {mark} {disp:<16}"
        if n_str:
            line += f" {n_str:<12}"
        if extra:
            line += f" {extra}"
        out.append(line.rstrip())
    out.append("")

    # L2 判定详情
    vpath = os.path.join(RESULTS, "analysis", "L2_verdict_early_stop.json")
    if os.path.isfile(vpath):
        try:
            with open(vpath, "r", encoding="utf-8") as f:
                v = json.load(f)
            out.append(f"  L2 判定   gate={v.get('gate')}  n_runs={v.get('n_runs')}")
        except Exception:
            pass
    else:
        g2n = count_json("G2")
        out.append(f"  L2 判定   未产生（G2={g2n}，需 ≥1200 才触发方差分解门）")

    # 下一步提示
    out.append("")
    out.append("  下一步")
    if cur and cur[0] == "G2":
        out.append("    G2 跑满 1296 → 自动触发 L2 方差分解门（配方效应 vs 数据预算）。")
        out.append("    PASS 才放行 G2b/G3/G4/G5/G6；REVIEW 会停在门口等人工。")
    elif stage_state.get("L2", ("pending",))[0] == "done":
        g = stage_state["L2"][1]
        if g == "PASS":
            out.append("    L2=PASS，正在按序执行 G2b→G3→G4→G5→G6→ELF→分析→出图。")
        else:
            out.append(f"    L2={g}：已停在门口，未放行 G3~G6，等你决策。")
    elif cur:
        out.append(f"    正在执行：{cur[1]}。完成后按门控顺序推进下一阶段。")
    else:
        out.append("    无进行中阶段。若进程活跃可能处于阶段切换/分析中；若静默见上方进程行。")
    out.append("=" * 68)
    return "\n".join(out)


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(encoding="utf-8")
        except Exception:
            pass
    ap = argparse.ArgumentParser()
    ap.add_argument("--log", default=DEFAULT_LOG)
    ap.add_argument("--watch", type=int, default=0, help="自动刷新间隔秒（0=单次）")
    ap.add_argument("--ascii", action="store_true")
    args = ap.parse_args()

    log_path = args.log if os.path.isabs(args.log) else os.path.join(ROOT, args.log)

    # 未显式指定时：自动选最新修改的编排日志（门控 / 并行）
    if args.log == DEFAULT_LOG:
        cands = [os.path.join(ROOT, "logs", n)
                 for n in ("gated2.out", "parallel.out", "gated.out")]
        cands = [c for c in cands if os.path.isfile(c)]
        if cands:
            log_path = max(cands, key=os.path.getmtime)

    if args.watch <= 0:
        print(render(log_path, args.ascii))
        return 0
    try:
        while True:
            os.system("cls" if os.name == "nt" else "clear")
            print(render(log_path, args.ascii))
            print(f"\n  每 {args.watch}s 刷新 · Ctrl+C 退出")
            time.sleep(args.watch)
    except KeyboardInterrupt:
        print("\n已退出监视。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
