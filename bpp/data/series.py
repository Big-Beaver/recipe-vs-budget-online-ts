"""数据加载与标准化 —— 支持三划分 + 四因子（前锚定 buffer / 末端锚定）。

关键实现约束：
1. 标准化统计量**只**取自 pretrain 区间（与审计方一致：
   "standardization uses pretraining statistics only"）。
2. RevIN / non-stationary 属实例级归一化，在模型内部处理，此处只提供 global_std。
3. 窗口采样时，lookback 允许回看到 pretrain 尾部之前的数据吗？—— 不允许。
   origin 落在 online 区间内，lookback 从 origin 向前取；若越过 online 起点，
   则用 pretrain+val 段的数据填充（这是审计方 "always sees fresh inputs" 的实现）。
   为避免歧义，本模块显式区分：
     - **训练窗口**：完全落在 pretrain 内
     - **验证窗口**：完全落在 val 内（lookback 可回看到 pretrain 尾部）
     - **在线窗口**：origin ∈ online，lookback 可回看到 val 尾部
4. solar_AL.txt 无 date 列，需按 52560 = 365 × 144 反推 10 分钟级时间戳。
"""
from __future__ import annotations

import os
from dataclasses import dataclass

import numpy as np
import pandas as pd

DATASET_DIR = os.path.join(os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__)))), "dataset")

# 数据集元信息：文件名、是否含 date 列、季节周期（block-bootstrap 用）
DATASETS: dict[str, dict] = {
    "ETTh1":       {"file": "ETTh1.csv",       "has_date": True,  "season": 24},
    "ETTh2":       {"file": "ETTh2.csv",       "has_date": True,  "season": 24},
    "ETTm1":       {"file": "ETTm1.csv",       "has_date": True,  "season": 96},
    "ETTm2":       {"file": "ETTm2.csv",       "has_date": True,  "season": 96},
    "weather":     {"file": "weather.csv",     "has_date": True,  "season": 144},
    "electricity": {"file": "electricity.csv", "has_date": True,  "season": 24},
    "traffic":     {"file": "traffic.csv",     "has_date": True,  "season": 24},
    "exchange":    {"file": "exchange_rate.csv", "has_date": True, "season": 1},
    "solar":       {"file": "solar_AL.txt",    "has_date": False, "season": 144},
    "illness":     {"file": "national_illness.csv", "has_date": True, "season": 1},
}

# 主实验用的数据集（见《最终方案》3.4）
MAIN_DATASETS = ("ETTh2", "ETTm1")
SECONDARY_DATASETS = ("weather",)
SAMPLED_DATASETS = ("electricity",)


@dataclass
class SeriesData:
    """一个数据集的原始数值矩阵 + 时间戳（若有）。"""
    name: str
    values: np.ndarray          # (N, C) float32，已去除 date 列
    dates: pd.DatetimeIndex | None
    n: int
    n_channels: int
    season: int

    def slice_(self, lo: int, hi: int) -> np.ndarray:
        """半开区间 [lo, hi) 的数值切片。"""
        return self.values[lo:hi]


def load_dataset(name: str, dataset_dir: str | None = None) -> SeriesData:
    """加载数据集为 (N, C) float32 矩阵。

    solar_AL 特殊处理：无 date 列、以空白分隔；
    按 52560 = 365 × 144 反推 10 分钟级时间戳（起始日按惯例取 2004-01-01）。
    """
    meta = DATASETS[name]
    path = os.path.join(dataset_dir or DATASET_DIR, meta["file"])
    if not os.path.exists(path):
        raise FileNotFoundError(f"数据集文件不存在: {path}")

    if meta["has_date"]:
        df = pd.read_csv(path)
        date_col = df.columns[0]
        dates = pd.to_datetime(df[date_col])
        values = df.drop(columns=[date_col]).to_numpy(dtype=np.float32)
    else:
        # solar_AL.txt：无表头、无 date 列、**逗号分隔**（非空白分隔）
        values = np.loadtxt(path, dtype=np.float32, ndmin=2, delimiter=",")
        n_rows = values.shape[0]
        # 反推时间戳：n_rows 应为 365*144 = 52560
        dates = pd.date_range("2004-01-01", periods=n_rows, freq="10min")
        if n_rows != 365 * 144:
            import warnings
            warnings.warn(
                f"solar_AL 行数 {n_rows} ≠ 365*144=52560，"
                f"时间戳按 10 分钟频率外推，仅供协变量构造参考"
            )

    values = np.ascontiguousarray(values, dtype=np.float32)
    if not np.isfinite(values).all():
        nan_ct = int((~np.isfinite(values)).sum())
        import warnings
        warnings.warn(f"{name} 含 {nan_ct} 个非有限值；将保留 NaN 由模型/掩码处理")

    return SeriesData(
        name=name, values=values, dates=pd.DatetimeIndex(dates),
        n=values.shape[0], n_channels=values.shape[1], season=meta["season"],
    )


class Standardizer:
    """global standardization：统计量只取自 pretrain 区间。

    mode:
      "global_std"   —— (x - mean) / std，mean/std 取自 pretrain 全段（逐通道）
      "none"         —— 恒等变换（F1_none 配方）
    revin / nonstationary 为实例级，由模型内部处理，不在此实现。
    """

    def __init__(self, train_slice: np.ndarray, mode: str = "global_std",
                 eps: float = 1e-5):
        self.mode = mode
        if mode == "none":
            self.mean = np.zeros(train_slice.shape[1], dtype=np.float32)
            self.std = np.ones(train_slice.shape[1], dtype=np.float32)
        elif mode == "global_std":
            finite = train_slice[np.isfinite(train_slice).all(axis=1)]
            if len(finite) == 0:
                finite = train_slice
            self.mean = finite.mean(axis=0).astype(np.float32)
            self.std = finite.std(axis=0).astype(np.float32)
            self.std[self.std < eps] = eps
        else:
            raise ValueError(f"Standardizer 不支持 mode={mode}"
                             f"（revin/nonstationary 应在模型内实现）")

    def transform(self, x: np.ndarray) -> np.ndarray:
        if self.mode == "none":
            return x.astype(np.float32, copy=False)
        return ((x - self.mean) / self.std).astype(np.float32)

    def inverse(self, x: np.ndarray) -> np.ndarray:
        if self.mode == "none":
            return x
        return (x * self.std + self.mean).astype(np.float32)


def make_windows(values: np.ndarray, lookback: int, horizon: int,
                 origin_lo: int, origin_hi: int,
                 history_floor: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """从 [origin_lo, origin_hi) 内的每个 origin 生成 (x, y) 窗口。

    参数
    ----
    origin_lo/hi : forecast origin 的半开区间；origin t 的输入为 values[t-L : t]，
                   目标为 values[t : t+H]
    history_floor: lookback 允许回看的最早索引（用于保证训练窗口不越过 pretrain 起点，
                   而在线窗口可回看到 val 段）

    返回
    ----
    X : (n_win, L, C) float32
    Y : (n_win, H, C) float32
    origins : (n_win,) int64
    """
    L, H = lookback, horizon
    origins = np.arange(origin_lo, origin_hi, dtype=np.int64)
    # 过滤：输入窗口不得早于 history_floor，输出窗口不得越过序列末尾
    N = values.shape[0]
    valid = (origins - L >= history_floor) & (origins + H <= N)
    origins = origins[valid]
    if len(origins) == 0:
        return (np.empty((0, L, values.shape[1]), np.float32),
                np.empty((0, H, values.shape[1]), np.float32),
                np.empty((0,), np.int64))
    idx_in = origins[:, None] - L + np.arange(L)[None, :]      # (n, L)
    idx_out = origins[:, None] + np.arange(H)[None, :]         # (n, H)
    X = values[idx_in].astype(np.float32)
    Y = values[idx_out].astype(np.float32)
    return X, Y, origins


def train_val_online_windows(sd: SeriesData, split, lookback: int,
                             horizon: int) -> dict[str, tuple]:
    """按给定划分生成 train / val / online 三组窗口（均为标准化前）。

    历史回看下界：
      train  : pretrain 起点（窗口完全落在 pretrain 内）
      val    : pretrain 起点（允许回看 pretrain 尾部）
      online : pretrain 起点（允许回看 val 尾部）—— 审计方 "forecaster always
               sees fresh inputs"，且在线流起点之前的数据在部署时确实可见
    """
    pre_lo = split.pretrain[0]
    tr = make_windows(sd.values, lookback, horizon,
                      origin_lo=split.pretrain[0] + lookback,
                      origin_hi=split.pretrain[1],
                      history_floor=pre_lo)
    va = make_windows(sd.values, lookback, horizon,
                      origin_lo=max(split.val[0], pre_lo + lookback),
                      origin_hi=split.val[1],
                      history_floor=pre_lo)
    on = make_windows(sd.values, lookback, horizon,
                      origin_lo=max(split.online[0], pre_lo + lookback),
                      origin_hi=split.online[1] - horizon,
                      history_floor=pre_lo)
    return {"train": tr, "val": va, "online": on}
