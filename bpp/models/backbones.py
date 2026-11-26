"""四个 backbone：DLinear（继承）、PatchTST（继承）、TimeBase（新增）、TSMixer（新增）。

选型依据（《最终方案》3.1）：
  - DLinear / PatchTST 继承自 arXiv:2610.12232 的内部网格，保证 frozen 数字可比
  - TimeBase（极简/周期基，<0.4k 参数）与 TSMixer（MLP-Mixer 类）为新增，
    用于回答「配方效应是否跨 backbone 家族一致」

所有模型统一接口：forward(x) -> y
  x: (B, L, C)  y: (B, H, C)
通道策略统一为 channel-independent 可选开关（默认 CI，与 PatchTST 原文一致），
便于后续做 CI/CD 消融。
"""
from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# --------------------------------------------------------------------------
# 通用组件
# --------------------------------------------------------------------------
class RevIN(nn.Module):
    """可逆实例归一化（F1_revin 配方）。"""

    def __init__(self, n_channels: int, eps: float = 1e-5, affine: bool = False):
        super().__init__()
        self.eps = eps
        self.affine = affine
        if affine:
            self.weight = nn.Parameter(torch.ones(n_channels))
            self.bias = nn.Parameter(torch.zeros(n_channels))

    def forward(self, x: np.ndarray | torch.Tensor, mode: str):
        # x: (B, L, C)
        if mode == "norm":
            self.mean = x.mean(dim=1, keepdim=True).detach()
            self.std = torch.sqrt(x.var(dim=1, keepdim=True, unbiased=False) + self.eps).detach()
            x = (x - self.mean) / self.std
            if self.affine:
                x = x * self.weight + self.bias
            return x
        elif mode == "denorm":
            if self.affine:
                x = (x - self.bias) / (self.weight + self.eps)
            x = x * self.std + self.mean
            return x
        raise ValueError(mode)


class SeriesDecomp(nn.Module):
    """moving-average 分解（F4_moving_avg）。"""

    def __init__(self, kernel_size: int = 25):
        super().__init__()
        self.kernel_size = kernel_size
        self.avg = nn.AvgPool1d(kernel_size=kernel_size, stride=1, padding=0)

    def forward(self, x: torch.Tensor):
        # x: (B, L, C) -> trend, seasonal
        pad = (self.kernel_size - 1) // 2
        front = x[:, :1, :].repeat(1, pad, 1)
        end = x[:, -1:, :].repeat(1, self.kernel_size - 1 - pad, 1)
        xp = torch.cat([front, x, end], dim=1)
        trend = self.avg(xp.transpose(1, 2)).transpose(1, 2)   # (B, L, C)
        seasonal = x - trend
        return trend, seasonal


class TrendSeasonalDecomp(nn.Module):
    """季节-趋势分解：trend = 居中移动平均；seasonal = 同相位（t mod P）残差均值。

    ⚠️ 2026-11-03 新增：修复 F4_trend_seasonal 此前被 SeriesDecomp 静默吞并的
       实现 bug（两配方 24/24 组结果逐位相同）。季节分量在**单条序列内**按相位
       平均，不跨样本、不用未来信息，与 moving-average 分支同为输入侧确定性变换。
       无可学习参数、不消耗 RNG，故不影响默认路径的初始化可复现性。
    周期 P > lookback 时（weather P=144 > L=96）用截断相位 P'=min(P, L)，
       在表注中一句话说明，不做未定义的分解。
    """

    def __init__(self, period: int, kernel_size: int = 25):
        super().__init__()
        self.period = int(period)
        self.kernel_size = kernel_size
        self.avg = nn.AvgPool1d(kernel_size=kernel_size, stride=1, padding=0)

    def forward(self, x: torch.Tensor):
        B, L, C = x.shape
        P = min(self.period, L)
        pad = (self.kernel_size - 1) // 2
        front = x[:, :1, :].repeat(1, pad, 1)
        end = x[:, -1:, :].repeat(1, self.kernel_size - 1 - pad, 1)
        trend = self.avg(torch.cat([front, x, end], dim=1).transpose(1, 2)).transpose(1, 2)
        resid = x - trend                                   # (B, L, C)
        pos = torch.arange(L, device=x.device) % P          # (L,)
        onehot = (pos[:, None] == torch.arange(P, device=x.device)[None, :]).to(x.dtype)
        cnt = onehot.sum(dim=0).clamp_min(1.0)              # (P,)
        sums = resid.transpose(1, 2) @ onehot               # (B, C, P)
        smean = sums / cnt                                  # (B, C, P)
        seasonal = smean[:, :, pos].transpose(1, 2)         # (B, L, C)
        return trend, seasonal


def _make_decomp(decomp: str, season: int) -> nn.Module | None:
    """按配方 decomp 字段构造分解模块；显式区分两种分解。

    ⚠️ 历史上 `decomp != "none"` 一律走 SeriesDecomp，使 trend_seasonal 与
       moving_avg 逐位相同（实现 bug）。现 trend_seasonal 走 TrendSeasonalDecomp。
    """
    if not decomp or decomp == "none":
        return None
    if decomp == "trend_seasonal":
        return TrendSeasonalDecomp(season)
    return SeriesDecomp(25)


# --------------------------------------------------------------------------
# 1. DLinear（Zeng et al., AAAI 2023）—— 闭式线性，审计方已用
# --------------------------------------------------------------------------
class DLinear(nn.Module):
    def __init__(self, lookback: int, horizon: int, n_channels: int,
                 individual: bool = False, decomp: str = "none",
                 norm: str = "global_std", season: int = 24):
        super().__init__()
        self.lookback, self.horizon = lookback, horizon
        self.n_channels = n_channels
        self.norm = norm
        self.revin = RevIN(n_channels) if norm == "revin" else None
        self.decomp = _make_decomp(decomp, season)

        if individual:
            self.lt = nn.ModuleList([nn.Linear(lookback, horizon) for _ in range(n_channels)])
            self.ls = nn.ModuleList([nn.Linear(lookback, horizon) for _ in range(n_channels)])
        else:
            self.lt = nn.Linear(lookback, horizon)
            self.ls = nn.Linear(lookback, horizon)
        self.individual = individual

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, L, C)
        if self.revin is not None:
            x = self.revin(x, "norm")
        if self.decomp is not None:
            trend, seasonal = self.decomp(x)
        else:
            trend, seasonal = x, torch.zeros_like(x)

        B, L, C = x.shape
        if self.individual:
            out_t = torch.stack([self.lt[i](trend[:, :, i]) for i in range(C)], dim=-1)
            out_s = torch.stack([self.ls[i](seasonal[:, :, i]) for i in range(C)], dim=-1)
        else:
            out_t = self.lt(trend.transpose(1, 2)).transpose(1, 2)       # (B,H,C)
            out_s = self.ls(seasonal.transpose(1, 2)).transpose(1, 2)
        y = out_t + out_s
        if self.revin is not None:
            y = self.revin(y, "denorm")
        return y


# --------------------------------------------------------------------------
# 2. PatchTST（Nie et al., ICLR 2023）—— 审计方主 backbone
# --------------------------------------------------------------------------
class PatchTST(nn.Module):
    """channel-independent patch Transformer，简化但忠实的实现。

    默认超参对齐 PatchTST 原文 ETTh 设置：patch_len=16, stride=8, d_model=128,
    n_heads=16, e_layers=3, dropout=0.2。
    """

    def __init__(self, lookback: int, horizon: int, n_channels: int,
                 patch_len: int = 16, stride: int = 8, d_model: int = 128,
                 n_heads: int = 16, e_layers: int = 3, dropout: float = 0.2,
                 decomp: str = "none", norm: str = "global_std",
                 # ---- 架构开关：默认值 == 本仓库既有口径，OFAT 网格一律走默认 ----
                 # 只有 ANCHOR_audit_repl 会全部翻转，用以逐行复现审计方
                 # notebook（rls_delay_tta_full_run.ipynb 第 239~254 行）的内联 PatchTST。
                 patch_padding: bool = True,     # False → n_patches=11，审计方第 243 行
                 pos_init: str = "randn",        # "zeros" → 审计方第 245 行
                 emb_dropout: bool = True,       # False → 审计方无 embedding dropout
                 activation: str = "gelu",       # "relu" → 审计方未传 activation，走 PyTorch 默认
                 season: int = 24):              # 季节性分解周期（F4_trend_seasonal 用）
        super().__init__()
        self.lookback, self.horizon = lookback, horizon
        self.patch_len, self.stride = patch_len, stride
        self.norm = norm
        self.revin = RevIN(n_channels) if norm == "revin" else None
        self.decomp = _make_decomp(decomp, season)
        self.patch_padding, self.pos_init = patch_padding, pos_init
        self.emb_dropout_on, self.activation = emb_dropout, activation

        # patch_padding=True  → ReplicationPad1d 后 (L-p)//s + 2 = 12（本仓库既有口径）
        # patch_padding=False → (L-p)//s + 1     = 11（审计方，无 padding）
        self.n_patches = (lookback - patch_len) // stride + (2 if patch_padding else 1)
        self.padding = nn.ReplicationPad1d((0, stride)) if patch_padding else None
        self.embed = nn.Linear(patch_len, d_model)
        # ⚠️ pos_init="randn" 分支必须保留 torch.randn 调用本身：它决定了 __init__ 内
        #    RNG 的消耗次序，改成条件外构造会让默认路径的 encoder 权重发生数值漂移，
        #    从而静默推翻已落盘的 379 个结果。
        if pos_init == "randn":
            self.pos = nn.Parameter(torch.randn(1, self.n_patches, d_model) * 0.02)
        elif pos_init == "zeros":
            self.pos = nn.Parameter(torch.zeros(1, self.n_patches, d_model))
        else:
            raise ValueError(f"未知 pos_init: {pos_init}（可选 randn / zeros）")
        # nn.Dropout 构造不消耗 RNG，故置 None 不影响默认路径的初始化可复现性
        self.dropout = nn.Dropout(dropout) if emb_dropout else None
        enc = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=n_heads, dim_feedforward=d_model * 4,
            dropout=dropout, activation=activation, batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(enc, num_layers=e_layers)
        self.head = nn.Flatten(start_dim=1)
        self.proj = nn.Linear(self.n_patches * d_model, horizon)
        # DLinear 式双分支（仅 trend_seasonal）：塔身吃季节分量，trend 走线性分支求和。
        # ⚠️ 条件构造：moving_avg / none 路径不建该层 → RNG 消耗序与旧版完全一致，
        #    既有 2100+ 落盘结果逐位保留；只有 trend_seasonal 的 run 行为改变（待重跑）。
        self.trend_head = nn.Linear(lookback, horizon) if decomp == "trend_seasonal" else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, L, C) -> channel independent -> (B*C, L)
        B, L, C = x.shape
        if self.revin is not None:
            x = self.revin(x, "norm")
        trend = None
        if self.decomp is not None:
            tr, se = self.decomp(x)
            if self.trend_head is not None:
                trend, x = tr, se          # trend_seasonal：塔身吃季节分量 + trend 分支
            else:
                x = tr                     # moving_avg：塔身吃趋势分量（旧语义不变）
        xc = x.permute(0, 2, 1).reshape(B * C, L)             # (B*C, L)
        if self.padding is not None:                          # 默认口径：右侧 replicate 补一个 stride
            xc = xc.unsqueeze(1)                              # (B*C, 1, L)
            xc = self.padding(xc).squeeze(1)                  # (B*C, L+stride)
        patches = xc.unfold(dimension=1, size=self.patch_len, step=self.stride)
        patches = patches[:, :self.n_patches, :]              # (B*C, np, pl)
        z = self.embed(patches) + self.pos
        if self.dropout is not None:                          # 审计方架构：无 embedding dropout
            z = self.dropout(z)
        z = self.encoder(z)
        z = self.head(z)
        y = self.proj(z).view(B * C, self.horizon)              # (B*C, H)
        y = y.view(B, C, self.horizon).permute(0, 2, 1)         # (B, H, C)
        if self.trend_head is not None:
            y = y + self.trend_head(trend.transpose(1, 2)).transpose(1, 2)
        if self.revin is not None:
            y = self.revin(y, "denorm")
        return y


# --------------------------------------------------------------------------
# 3. TimeBase（Huang et al., ICML 2025）—— 极简周期基，新增
# --------------------------------------------------------------------------
class TimeBase(nn.Module):
    """超轻量周期基模型：提取全秩典型周期表示 + 正交约束。

    实现要点（依 arXiv 2411 版本描述）：
      - 用 k 个可学习基向量（周期分量）在正交约束下表示输入
      - segment-level 预测而非 point-level，参数量 <0.4k
    本实现为忠实简化版：基矩阵 (k, L) 经 QR 正交化后做线性映射到 (k, H)。
    """

    def __init__(self, lookback: int, horizon: int, n_channels: int,
                 n_basis: int = 4, decomp: str = "none", norm: str = "global_std",
                 season: int = 24):
        super().__init__()
        self.lookback, self.horizon = lookback, horizon
        self.n_basis = n_basis
        self.norm = norm
        self.revin = RevIN(n_channels) if norm == "revin" else None
        self.decomp = _make_decomp(decomp, season)
        # 可学习基（未正交化）
        self.basis = nn.Parameter(torch.randn(n_basis, lookback) * 0.1)
        self.out = nn.Parameter(torch.randn(n_basis, horizon) * 0.1)
        # DLinear 式双分支（仅 trend_seasonal）：条件构造保持其余路径 RNG 序不变
        self.trend_head = nn.Linear(lookback, horizon) if decomp == "trend_seasonal" else None

    def _orthogonalize(self) -> torch.Tensor:
        """QR 正交化 → 全秩正交基（TimeBase 的核心约束）。"""
        q, _ = torch.linalg.qr(self.basis.T)     # (L, k)
        return q.T                                # (k, L)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, L, C)
        if self.revin is not None:
            x = self.revin(x, "norm")
        trend = None
        if self.decomp is not None:
            tr, se = self.decomp(x)
            if self.trend_head is not None:
                trend, x = tr, se
            else:
                x = tr
        basis = self._orthogonalize()             # (k, L)
        B, L, C = x.shape
        xc = x.permute(0, 2, 1).reshape(B * C, L)  # (B*C, L)
        coef = xc @ basis.T                        # (B*C, k)
        y = coef @ self.out                        # (B*C, k) @ (k, H) -> (B*C, H)
        y = y.view(B, C, self.horizon).permute(0, 2, 1)
        if self.trend_head is not None:
            y = y + self.trend_head(trend.transpose(1, 2)).transpose(1, 2)
        if self.revin is not None:
            y = self.revin(y, "denorm")
        return y


# --------------------------------------------------------------------------
# 3b. CMoS（Si et al., ICML 2025）—— 块间空间相关，极简族第二个代表
# --------------------------------------------------------------------------
class CMoS(nn.Module):
    """Chunk-wise spatial correlation：直接建模不同 chunk 之间的空间相关性。

    依 arXiv:2505.19090 的核心思路（忠实简化实现）：
      - 不学习 shape embedding，而是把序列切成 n_chunk 个 chunk，
        在 **chunk × horizon** 上做相关性混合（Correlation Mixing）
      - 参数量远小于 DLinear（论文称约为其 1%）
      - 可选 Periodicity Injection：注入周期先验以加速收敛

    实现：输入 (B, L, C) → CI 展开为 (B*C, L) → 视为 (n_chunk, chunk_len)
          → 学习 chunk 维到 horizon 维的混合矩阵 → (B*C, H)
    """

    def __init__(self, lookback: int, horizon: int, n_channels: int,
                 n_chunk: int = 4, periodicity: int = 0,
                 decomp: str = "none", norm: str = "global_std", season: int = 24):
        super().__init__()
        self.lookback, self.horizon = lookback, horizon
        self.n_chunk = n_chunk
        assert lookback % n_chunk == 0, \
            f"lookback({lookback}) 必须能被 n_chunk({n_chunk}) 整除"
        self.chunk_len = lookback // n_chunk
        self.norm = norm
        self.revin = RevIN(n_channels) if norm == "revin" else None
        self.decomp = _make_decomp(decomp, season)
        # Correlation Mixing：chunk × chunk 的空间相关混合（极少参数）
        self.mix = nn.Parameter(torch.eye(n_chunk))
        # chunk → horizon 的线性映射
        self.out = nn.Parameter(torch.zeros(n_chunk, horizon))
        nn.init.normal_(self.out, std=0.02)
        # DLinear 式双分支（仅 trend_seasonal）：条件构造保持其余路径 RNG 序不变
        self.trend_head = nn.Linear(lookback, horizon) if decomp == "trend_seasonal" else None
        # Periodicity Injection（可选）
        self.periodicity = periodicity
        if periodicity > 0:
            self.pw = nn.Parameter(torch.zeros(horizon))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.revin is not None:
            x = self.revin(x, "norm")
        trend = None
        if self.decomp is not None:
            tr, se = self.decomp(x)
            if self.trend_head is not None:
                trend, x = tr, se
            else:
                x = tr
        B, L, C = x.shape
        xc = x.permute(0, 2, 1).reshape(B * C, self.n_chunk, self.chunk_len)
        # 每个 chunk 取均值 → (B*C, n_chunk)：chunk 级摘要
        z = xc.mean(dim=-1)
        z = z @ self.mix                       # chunk 间相关性混合 (B*C, n_chunk)
        y = z @ self.out                       # (B*C, H)
        if self.periodicity > 0:
            t = torch.arange(self.horizon, device=x.device, dtype=x.dtype)
            per = torch.sin(2 * math.pi * t / self.periodicity)
            y = y + self.pw * per[None, :]
        y = y.view(B, C, self.horizon).permute(0, 2, 1)   # (B, H, C)
        if self.trend_head is not None:
            y = y + self.trend_head(trend.transpose(1, 2)).transpose(1, 2)
        if self.revin is not None:
            y = self.revin(y, "denorm")
        return y


# --------------------------------------------------------------------------
# 4. TSMixer（Tien et al., 2023）—— MLP-Mixer 类，新增
# --------------------------------------------------------------------------
class TSMixer(nn.Module):
    """time-mixing + feature-mixing 交替的 MLP-Mixer。"""

    def __init__(self, lookback: int, horizon: int, n_channels: int,
                 d_model: int = 64, n_layers: int = 2, dropout: float = 0.1,
                 decomp: str = "none", norm: str = "global_std", season: int = 24):
        super().__init__()
        self.lookback, self.horizon = lookback, horizon
        self.norm = norm
        self.revin = RevIN(n_channels) if norm == "revin" else None
        self.decomp = _make_decomp(decomp, season)
        # DLinear 式双分支（仅 trend_seasonal）：条件构造保持其余路径 RNG 序不变
        self.trend_head = nn.Linear(lookback, horizon) if decomp == "trend_seasonal" else None

        self.time_mix = nn.ModuleList([
            nn.Sequential(nn.Linear(lookback, d_model), nn.ReLU(),
                          nn.Dropout(dropout), nn.Linear(d_model, lookback))
            for _ in range(n_layers)])
        self.feat_mix = nn.ModuleList([
            nn.Sequential(nn.Linear(n_channels, d_model), nn.ReLU(),
                          nn.Dropout(dropout), nn.Linear(d_model, n_channels))
            for _ in range(n_layers)])
        self.tn = nn.ModuleList([nn.LayerNorm(n_channels) for _ in range(n_layers)])
        self.fn = nn.ModuleList([nn.LayerNorm(n_channels) for _ in range(n_layers)])
        self.head = nn.Linear(lookback, horizon)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, L, C)
        if self.revin is not None:
            x = self.revin(x, "norm")
        trend = None
        if self.decomp is not None:
            tr, se = self.decomp(x)
            if self.trend_head is not None:
                trend, x = tr, se
            else:
                x = tr
        z = x
        for tm, fm, tn, fn in zip(self.time_mix, self.feat_mix, self.tn, self.fn):
            z = tn(z + tm(z.transpose(1, 2)).transpose(1, 2))   # time mixing
            z = fn(z + fm(z))                                    # feature mixing
        y = self.head(z.transpose(1, 2)).transpose(1, 2)         # (B, H, C)
        if self.trend_head is not None:
            y = y + self.trend_head(trend.transpose(1, 2)).transpose(1, 2)
        if self.revin is not None:
            y = self.revin(y, "denorm")
        return y


# --------------------------------------------------------------------------
# 工厂
# --------------------------------------------------------------------------
BACKBONES = {
    "DLinear": DLinear,
    "PatchTST": PatchTST,
    "TimeBase": TimeBase,
    "CMoS": CMoS,
    "TSMixer": TSMixer,
}

# 极简族（3.1 节的 pilot 门槛适用对象）
MINIMAL_BACKBONES = ("DLinear", "TimeBase", "CMoS")
DEEP_BACKBONES = ("PatchTST", "TSMixer")


def build_model(backbone: str, recipe, n_channels: int,
                season: int = 24) -> nn.Module:
    """按 backbone 名 + 配方构造模型（把 F1/F4 因子与架构超参接到模型内部）。

    ⚠️ 架构超参仅在 recipe 显式给出（非 None）时才传入，否则沿用该 backbone
    自身的默认值。这样 B0 与全部 OFAT 变体保持既有架构口径不变，
    只有 ANCHOR_* 配方会显式覆盖（如 ANCHOR_audit 对齐审计方 pt_heads=8）。
    注意 PatchTST 的层数参数名为 e_layers。

    season : 数据集周期，供 F4_trend_seasonal 的季节分量取相位（默认 24）。
    """
    if backbone not in BACKBONES:
        raise KeyError(f"未知 backbone: {backbone}；可选 {list(BACKBONES)}")
    cls = BACKBONES[backbone]
    kwargs = dict(lookback=recipe.lookback, horizon=24, n_channels=n_channels)
    import inspect
    params = inspect.signature(cls.__init__).parameters

    # norm / decomp 只对支持它们的模型传入
    if "norm" in params:
        kwargs["norm"] = recipe.norm if recipe.norm in ("revin",) else "global_std"
        # ISIL(nonstationary) / none 由损失侧或 Standardizer 处理，模型内走 global_std 分支
    if "decomp" in params:
        kwargs["decomp"] = recipe.decomp
    if "season" in params:
        kwargs["season"] = season

    # 架构超参：仅当 recipe 显式给出（非 None）且目标类接受该参数名时才覆盖
    for rname, pname in (("d_model", "d_model"), ("n_heads", "n_heads"),
                         ("patch_len", "patch_len"), ("stride", "stride"),
                         ("dropout", "dropout"), ("n_layers", "e_layers"),
                         # 架构开关（bool/str 恒非 None，故按「类是否接受该参数名」过滤，
                         # DLinear/TSMixer/TimeBase 无这些形参 → 自动跳过，不受影响）
                         ("patch_padding", "patch_padding"), ("pos_init", "pos_init"),
                         ("emb_dropout", "emb_dropout"), ("activation", "activation")):
        val = getattr(recipe, rname, None)
        if val is not None and pname in params:
            kwargs[pname] = val
    return cls(**kwargs)


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
