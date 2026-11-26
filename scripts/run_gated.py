"""门控编排（第六轮 Q3 方案 B 的落地）：G1补齐 → G2 → **L2判定门** → 条件放行 G3~G6。

与原 run_all.py 的关键区别：**不再盲跑到底**。G2 之后插入 L2 主结论判定，
只有判定 PASS（配方效应能与数据预算分解）才继续 G2b/G3/G4/G5/G6_inter；
否则停在门口等人工，避免"主结论不成立却把 G3~G6 全烧了"。

幂等性：每阶段都是 run_grid 的 skip-existing 调用，进程超时被杀后**重跑本脚本即可续跑**
（已完成的 run 自动跳过，L2 门会重新判定）。

顺序约束：
  1. G1 必须先补齐到 408（含 floor 版 F1_nonstat），否则 L1 主表缺一列
  2. G2 整体连续跑（fixed_steps 臂依赖 25% 档 early_stop 的 steps_run，
     趟序已在 run_grid.grid_runs 内固化）
  3. L2 门：G2 落盘数须 ≥ MIN_G2（默认 1200/1296）才判定，否则视为未完成、停等续跑
  4. G3~G6 + 分析 + 出图：仅 L2 PASS 后执行

用法（后台）:
    python -u scripts/run_gated.py *> logs\gated.out 2>&1
可选:
    --skip-g1          G1 已确认 408 时跳过补齐
    --force-g3-on-review  即使 L2 判 REVIEW 也放行 G3~G6（默认不放行）
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PY = sys.executable
LOGS = os.path.join(ROOT, "logs")
RESULTS = os.path.join(ROOT, "results")
os.makedirs(LOGS, exist_ok=True)

RUN_GRID = os.path.join(ROOT, "scripts", "run_grid.py")
ANALYZE_L2 = os.path.join(ROOT, "scripts", "analyze_L2.py")
ANALYZE_GRID = os.path.join(ROOT, "scripts", "analyze_grid.py")
ANALYZE_ROBUST = os.path.join(ROOT, "scripts", "analyze_robustness.py")
MAKE_FIGS = os.path.join(ROOT, "scripts", "make_figures.py")
REPLAY_ELF = os.path.join(ROOT, "scripts", "replay_elf.py")

G1_TARGET = 396          # 审计锚点限定 PatchTST 后：16配方×3bb + 18配方×PatchTST，×2ds×3seed
G2_TARGET = 1296         # G2 = 6配方×3预算档×4bb×2ds×3seed×3臂
MIN_G2 = 1200            # 语义A：G2 **落盘总数** ≥1200（93%）才做正式 L2 判定
MIN_G2_ARM = 400         # 语义B：L2 只用 early_stop 主臂，其**完整设计规模 = 1296/3 = 432**；
                         #         ≥400（93%）即视为主臂齐全。
                         # ⚠️ 历史 bug：曾把 MIN_G2(1200) 同时当 --min-runs 传给 analyze_L2，
                         #    而那里 len(runs) 是 arm 过滤后的 432 → 432<1200 恒真 → 门永久
                         #    INCOMPLETE，G2 明明跑满 1296 也无法放行。两个语义不可混用。


def banner(msg: str) -> None:
    print(f"\n{'=' * 90}\n[{time.strftime('%m-%d %H:%M:%S')}] {msg}\n{'=' * 90}",
          flush=True)


def count_runs(grid: str) -> int:
    d = os.path.join(RESULTS, grid)
    if not os.path.isdir(d):
        return 0
    return len([f for f in os.listdir(d) if f.endswith(".json")])


def run(cmd: list[str], label: str) -> int:
    banner(f"启动: {label}")
    t0 = time.time()
    rc = subprocess.call(cmd, cwd=ROOT)
    banner(f"结束: {label}  rc={rc}  耗时 {(time.time()-t0)/60:.1f} min")
    return rc


def stage_g1(skip: bool) -> int:
    if skip:
        banner("跳过 G1 补齐（--skip-g1）")
        return 0
    # 先 force 重跑 F1_nonstat（floor 版，覆盖爆炸残留），再 skip-existing 补齐其余缺口
    run([PY, "-u", RUN_GRID, "--grid", "G1", "--recipes", "F1_nonstat", "--force"],
        "G1 · F1_nonstat 定点重跑（floor 版）")
    run([PY, "-u", RUN_GRID, "--grid", "G1"], "G1 · 补齐其余缺口")
    n = count_runs("G1")
    banner(f"G1 落盘 {n}/{G1_TARGET}")
    if n < G1_TARGET:
        print(f"  ⚠️ G1 未补齐（{n} < {G1_TARGET}）——可能超时中断，重跑本脚本续跑", flush=True)
    return 0 if n >= G1_TARGET else 1


def stage_g2() -> int:
    run([PY, "-u", RUN_GRID, "--grid", "G2"], "G2 · A′ 预算梯度（1296 run）")
    n = count_runs("G2")
    banner(f"G2 落盘 {n}/1296")
    return n


def l2_gate(force_on_review: bool) -> str:
    """运行 L2 判定，返回 'PASS' / 'REVIEW' / 'INCOMPLETE'。"""
    n = count_runs("G2")
    if n < MIN_G2:
        banner(f"L2 门：G2 未完成（{n} < {MIN_G2}）→ INCOMPLETE，停等续跑")
        return "INCOMPLETE"
    banner("L2 门：运行主结论判定（early_stop 主臂）")
    rc = subprocess.call([PY, "-u", ANALYZE_L2, "--arm", "early_stop",
                          "--min-runs", str(MIN_G2_ARM)], cwd=ROOT)
    # analyze_L2 退出码：0=PASS, 4=REVIEW, 3=数据不足
    gate = {0: "PASS", 4: "REVIEW", 3: "INCOMPLETE"}.get(rc, f"UNKNOWN(rc={rc})")
    banner(f"L2 判定门结果：**{gate}**")
    if gate == "PASS":
        print("  ✅ 主论点成立 → 放行 G3~G6", flush=True)
    elif gate == "REVIEW":
        if force_on_review:
            print("  ⚠️ REVIEW 但 --force-g3-on-review 已开 → 仍放行 G3~G6", flush=True)
            return "PASS"
        print("  ⛔ REVIEW：效应普遍弱，需人工判断是否值得跑 G3~G6。**已停在门口。**", flush=True)
        print("     查看 results/analysis/L2_verdict_early_stop.json 后，"
              "如决定继续：重跑本脚本并加 --force-g3-on-review", flush=True)
    return gate


def stage_rest() -> None:
    """L2 PASS 后：G2b/G3/G4/G5/G6 + ELF 重放 + 分析 + 出图。"""
    run([PY, "-u", RUN_GRID, "--grid", "G2b"], "G2b · A″ 近因性对照")
    run([PY, "-u", RUN_GRID, "--grid", "G3"], "G3 · 划分 B 生态效度")
    run([PY, "-u", RUN_GRID, "--grid", "G4"], "G4 · weather")
    run([PY, "-u", RUN_GRID, "--grid", "G5", "--no-rls"], "G5 · electricity 抽样")
    run([PY, "-u", RUN_GRID, "--grid", "G6_inter"], "G6 · F1×F4 交互补充")
    # ELF 事后重放（仅 C≤21 流；缓存 elf_linear，成本控制）
    run([PY, "-u", REPLAY_ELF, "--grid", "G1", "--per-cell-top", "1"],
        "ELF 重放（G1 代表 run）")
    # 分析
    for tag, split in (("G1", "A"), ("G2", "Aprime_p05")):
        run([PY, "-u", ANALYZE_GRID, "--grid", tag, "--split", split],
            f"analyze_grid {tag}")
    run([PY, "-u", ANALYZE_GRID, "--grid", "G2", "--arm", "early_stop",
         "--split", "Aprime_p05"], "analyze_grid G2/early_stop")
    run([PY, "-u", ANALYZE_GRID, "--all", "--split", "A"], "analyze_grid 全部")
    run([PY, "-u", ANALYZE_ROBUST, "--all", "--log-target", "--pool", "cell"],
        "L3-② cell 池")
    run([PY, "-u", ANALYZE_ROBUST, "--all", "--log-target", "--pool", "global"],
        "L3-② global 池")
    # 出图
    run([PY, "-u", MAKE_FIGS, "--tag", "G1", "--split", "A"], "Fig G1")
    run([PY, "-u", MAKE_FIGS, "--tag", "all", "--split", "A"], "Fig 全部")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-g1", action="store_true")
    ap.add_argument("--force-g3-on-review", action="store_true")
    args = ap.parse_args()

    t0 = time.time()
    banner("门控编排启动：G1补齐 → G2 → L2门 → 条件放行 G3~G6")

    rc1 = stage_g1(args.skip_g1)
    if rc1 != 0:
        print("  G1 未补齐，但继续尝试 G2（run_grid 幂等，重跑本脚本可续）", flush=True)

    stage_g2()
    gate = l2_gate(args.force_g3_on_review)

    if gate == "PASS":
        stage_rest()
        banner(f"门控编排完成：L2=PASS，全部阶段执行完毕。总耗时 {(time.time()-t0)/3600:.2f} h")
        return 0
    elif gate == "INCOMPLETE":
        banner(f"门控编排暂停：G2 未完成（超时中断）。**重跑本脚本续跑**。"
               f"已耗时 {(time.time()-t0)/3600:.2f} h")
        return 10
    else:  # REVIEW
        banner(f"门控编排停在 L2 门口：判定 REVIEW，未放行 G3~G6。"
               f"已耗时 {(time.time()-t0)/3600:.2f} h")
        return 4


if __name__ == "__main__":
    sys.exit(main())
