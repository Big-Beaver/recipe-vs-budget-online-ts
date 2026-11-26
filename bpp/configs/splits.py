"""划分规格定义 —— B++ 的三划分设计（A / A' / A'' / B）。

已验证：划分 A 的规则可精确复现 arXiv:2610.12232 §3 给定的全部五个在线流长度
（ETTh2 12170 / ETTm1 48752 / weather 36864 / electricity 18389 / traffic 12257）。

三划分的角色分工（见《最终方案》3.3 节）：
  A   —— 可比性 + 全因子基底（继承审计设置，前端锚定 25%）
  A'  —— 机制证据：在线流与 A 逐字节相同，只扫 pretrain 预算；buffer 前锚定（丢弃最旧数据）
  A'' —— 近因性对照：固定 pretrain=25%，只改其在序列中的位置
  B   —— 生态效度：标准 LTSF 切分（Time-Series-Library 口径）

⚠️ 机制证据只能由 A' 承担，不能由 A vs B 承担 —— 二者在线流长度不同，
   会混入 block-bootstrap 统计功效与漂移暴露程度两个混淆变量。
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

HORIZON = 24
LOOKBACK_DEFAULT = 96

# Time-Series-Library 的 ETT 标准边界（按月，非按比例）
_ETT_BORDERS = {
    # (train_end, val_end) —— 12 个月训练 / 4 个月验证 / 余下测试
    "ETTh1": (12 * 30 * 24, 16 * 30 * 24),
    "ETTh2": (12 * 30 * 24, 16 * 30 * 24),
    "ETTm1": (10 * 30 * 24 * 4, 14 * 30 * 24 * 4),
    "ETTm2": (10 * 30 * 24 * 4, 14 * 30 * 24 * 4),
}

SplitKind = Literal["A", "Aprime", "Asec", "B"]


@dataclass(frozen=True)
class SplitSpec:
    """一个划分的完整定义。所有索引均为半开区间 [start, end)。

    属性
    ----
    kind        : 划分族标识
    tag         : 唯一名，用于结果文件命名（如 "A", "Aprime_p05", "Asec_end"）
    pretrain    : (start, end) 训练区间；标准化统计量**只**取自此区间
    val         : (start, end) 验证区间，用于 early stop / 配方选择 / L3-② 指标
    online      : (start, end) 在线流区间；评测的 forecast origin 落在此区间内
    n_origins   : 在线流上可用的 forecast origin 数 = len(online) - HORIZON
    """
    kind: SplitKind
    tag: str
    pretrain: tuple[int, int]
    val: tuple[int, int]
    online: tuple[int, int]

    @property
    def n_origins(self) -> int:
        return (self.online[1] - self.online[0]) - HORIZON

    def describe(self) -> str:
        return (f"[{self.tag}] pretrain={self.pretrain} "
                f"val={self.val} online={self.online} T={self.n_origins}")


# --------------------------------------------------------------------------
# 划分 A —— 继承 arXiv:2610.12232（已验证可复现其在线流长度）
# --------------------------------------------------------------------------
def split_A(n: int) -> SplitSpec:
    """审计方设置：pretrain 25% / val 5% / online 70%（前端锚定）。

    边界规则（逆向验证通过）：
        pretrain_end = int(n * 0.25)
        val_end      = int(n * 0.30)
        online       = [val_end, n)
        T            = len(online) - HORIZON
    """
    pre_end = int(n * 0.25)
    val_end = int(n * 0.30)
    return SplitSpec(
        kind="A", tag="A",
        pretrain=(0, pre_end),
        val=(pre_end, val_end),
        online=(val_end, n),
    )


# --------------------------------------------------------------------------
# 划分 A' —— 数据预算梯度（机制证据来源）
# --------------------------------------------------------------------------
def split_Aprime(n: int, pretrain_frac: float) -> SplitSpec:
    """在线流与划分 A **逐字节相同**，只改变 pretrain 长度。

    ⚠️ 两处关键设计控制（《最终方案》3.3 节）：
    1. **末端锚定**：val 紧邻 online，pretrain 紧邻 val。
       由此各预算档的「近因性」完全一致 —— 只有数据量在变。
    2. **buffer 前锚定**：未使用的数据一律从**序列最前端**丢弃。
       若在 pretrain 与 val 之间留空，低预算档将从未见过靠近在线流的数据，
       「数据量」与「数据新旧」被混淆，斜率无法解释。

    pretrain_frac = 0.25 时，本划分 ≠ 划分 A（A 是前端锚定）；
    二者的差异正是 A'' 要测的「近因性效应」。
    """
    val_end = int(n * 0.30)                 # 与 A 相同 → online 相同
    val_len = val_end - int(n * 0.25)       # 与 A 相同的 val 长度
    val_start = val_end - val_len
    pre_len = int(n * pretrain_frac)
    pre_start = val_start - pre_len
    if pre_start < 0:
        raise ValueError(
            f"pretrain_frac={pretrain_frac} 在 n={n} 上无法末端锚定"
            f"（需 {pre_len} 步，仅剩 {val_start} 步）；前锚定 buffer 不足"
        )
    tag = f"Aprime_p{int(round(pretrain_frac * 100)):02d}"
    return SplitSpec(
        kind="Aprime", tag=tag,
        pretrain=(pre_start, val_start),
        val=(val_start, val_end),
        online=(val_end, n),
    )


# A' 的预算档位（25% 档即 A' 的基准；5%/15% 为梯度点）
APRIME_FRACS = (0.05, 0.15, 0.25)


# --------------------------------------------------------------------------
# 划分 A'' —— 近因性对照（固定 pretrain=15%，只改位置）
# --------------------------------------------------------------------------
def split_Asec(n: int, position: Literal["front", "mid", "end"]) -> SplitSpec:
    """固定 pretrain 长度 = int(n*0.15)，改变其在序列中的位置。

    online 与 val 始终与划分 A 相同 → 唯一自变量是「训练数据离在线流多近」。

    ⚠️ 历史 bug（2026-11-02 修复）：原实现 pre_len = pre_end = 25%n 且
       val_start = 25%n，即 pretrain 长度**恰等于 val 之前的整个区间**，三位置
       无滑动空间 → front == mid == end == 划分 A，近因性对照完全空洞
       （G2b 72 run 实测三位置 std_mse 逐位相同，由此暴露）。
       修复：固定预算为 **15%**（对齐 A′ 中档），在 [0, val_start) 内滑动：
         front : pretrain = [0, 15%)              —— 数据最旧
         mid   : pretrain 居中于 [0, val_start)
         end   : pretrain 紧邻 val = [10%, 25%)   —— **划分区间**与 A′ p15 逐位相同
                 （已验证；但 G2b 只跑 fixed_epoch 单臂，G2 的 p15 取 early_stop 臂，
                  故**结果不可互比**，不得当数值交叉校验锚点使用）
    """
    pre_end = int(n * 0.25)
    val_end = int(n * 0.30)
    val_start = pre_end
    pre_len = int(n * 0.15)                 # ⚠️ 必须 < val_start，否则位置不可变
    if position == "front":
        pre = (0, pre_len)
    elif position == "mid":
        lo = (val_start - pre_len) // 2
        pre = (lo, lo + pre_len)
    elif position == "end":
        pre = (val_start - pre_len, val_start)
    else:
        raise ValueError(position)
    return SplitSpec(
        kind="Asec", tag=f"Asec_{position}",
        pretrain=pre,
        val=(val_start, val_end),
        online=(val_end, n),
    )


# --------------------------------------------------------------------------
# 划分 B —— 标准 LTSF 切分（生态效度检查，不作机制证据）
# --------------------------------------------------------------------------
def split_B(n: int, dataset: str) -> SplitSpec:
    """ETT 用 Time-Series-Library 的按月固定边界；其余用 70/10/20 时序切分。

    ⚠️ ETT 的 test 段由「月数」决定而非比例：ETTh2 为 [11520, 17420) → T=5876。
       （第四轮评审按 20% 估的 ≈3484 是比例口径，与 TSLib 实际不符。）
    """
    if dataset in _ETT_BORDERS:
        tr_end, va_end = _ETT_BORDERS[dataset]
        tr_end = min(tr_end, n)
        va_end = min(va_end, n)
    else:
        tr_end = int(n * 0.70)
        va_end = int(n * 0.80)
    return SplitSpec(
        kind="B", tag="B",
        pretrain=(0, tr_end),
        val=(tr_end, va_end),
        online=(va_end, n),
    )


# --------------------------------------------------------------------------
# 工厂
# --------------------------------------------------------------------------
def build_split(n: int, dataset: str, tag: str) -> SplitSpec:
    """按 tag 构造划分。

    合法 tag: "A" | "Aprime_p05" | "Aprime_p15" | "Aprime_p25"
            | "Asec_front" | "Asec_mid" | "Asec_end" | "B"
    """
    if tag == "A":
        return split_A(n)
    if tag.startswith("Aprime_p"):
        frac = int(tag.split("_p")[1]) / 100.0
        return split_Aprime(n, frac)
    if tag.startswith("Asec_"):
        return split_Asec(n, tag.split("_", 1)[1])  # type: ignore[arg-type]
    if tag == "B":
        return split_B(n, dataset)
    raise ValueError(f"unknown split tag: {tag}")


ALL_SPLIT_TAGS = (
    "A",
    *(f"Aprime_p{int(f * 100):02d}" for f in APRIME_FRACS),
    "Asec_front", "Asec_mid", "Asec_end",
    "B",
)
