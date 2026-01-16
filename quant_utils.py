#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
量化工具模块 (Quantization Utilities)
====================================

🎯 功能概述:
    提供混合精度量化的核心工具函数和类。
    支持灵活的 W2/W3/W4 + A2-A8 位宽组合。

📋 核心功能:
    - quantize_tensor(): 模拟量化函数（量化→反量化）
    - MixedPrecisionLinear: 混合精度线性层
    - get_supported_weight_bits(): 获取支持的权重位宽
    - get_supported_activation_bits(): 获取支持的激活位宽
    - compute_compression_ratio(): 计算压缩比
    - get_quantization_config_summary(): 获取配置摘要

🔧 量化策略 (灵活混合精度):
    - 权重: W2/W3/W4 (2/3/4-bit 对称量化, group_size=128)
    - 激活: A2/A3/A4/A5/A6/A7/A8 (非对称量化, 按敏感度选择)

⚠️ 重要说明:
    这是【模拟量化】（Fake Quantization），用于：
      - 评估精度损失
      - 搜索最优配置
    不会实际加速推理。真实加速请使用 GGUF 格式 + llama.cpp。

📖 使用示例:
    >>> # 对权重进行 4-bit 对称量化
    >>> w_q = quantize_tensor(weight, n_bits=4, group_size=128, sym=True)
    
    >>> # 对激活进行 6-bit 非对称量化
    >>> x_q = quantize_tensor(activation, n_bits=6, group_size=-1, sym=False)
    
    >>> # 创建混合精度层
    >>> layer = MixedPrecisionLinear(original_linear, w_bits=3, a_bits=6)

作者: Jiangsheng Yu
版本: 2.1
"""

import torch
import torch.nn as nn
from typing import List, Tuple, Optional, Dict
import re


# ============================================================================
# 支持的量化位宽配置
# ============================================================================

SUPPORTED_WEIGHT_BITS = [2, 3, 4]           # W2, W3, W4
SUPPORTED_ACTIVATION_BITS = [2, 3, 4, 5, 6, 7, 8]  # A2 - A8


def get_supported_weight_bits() -> List[int]:
    """
    获取支持的权重量化位宽列表
    
    Returns:
        List[int]: [2, 3, 4] 对应 W2, W3, W4
    """
    return SUPPORTED_WEIGHT_BITS.copy()


def get_supported_activation_bits() -> List[int]:
    """
    获取支持的激活量化位宽列表
    
    Returns:
        List[int]: [2, 3, 4, 5, 6, 7, 8] 对应 A2 - A8
    """
    return SUPPORTED_ACTIVATION_BITS.copy()


def get_bit_options(mode: str = 'both') -> Dict[str, List[int]]:
    """
    获取位宽配置选项
    
    Args:
        mode: 模式选择
              - 'weight': 仅返回权重位宽选项
              - 'activation': 仅返回激活位宽选项
              - 'both': 返回两者
    
    Returns:
        Dict[str, List[int]]: 位宽配置字典
    
    示例:
        >>> get_bit_options('weight')
        {'weight': [2, 3, 4]}
        >>> get_bit_options('both')
        {'weight': [2, 3, 4], 'activation': [2, 3, 4, 5, 6, 7, 8]}
    """
    if mode == 'weight':
        return {'weight': SUPPORTED_WEIGHT_BITS.copy()}
    elif mode == 'activation':
        return {'activation': SUPPORTED_ACTIVATION_BITS.copy()}
    else:
        return {
            'weight': SUPPORTED_WEIGHT_BITS.copy(),
            'activation': SUPPORTED_ACTIVATION_BITS.copy()
        }


# ============================================================================
# 核心量化函数
# ============================================================================

def quantize_tensor(
    x: torch.Tensor, 
    n_bits: int, 
    group_size: int = 128, 
    sym: bool = True
) -> torch.Tensor:
    """
    模拟量化函数 (Fake Quantization)
    
    将张量量化到 n_bits 位后反量化回浮点数，模拟量化带来的精度损失。
    这是 PTQ (Post-Training Quantization) 的核心操作。
    
    支持两种量化模式：
      - 对称量化 (sym=True): 用于权重，量化范围对称于零点
      - 非对称量化 (sym=False): 用于激活值，支持非对称分布
    
    Args:
        x: 输入张量，任意 shape
        n_bits: 量化位数 (2/3/4/5/6/7/8)
        group_size: 分组大小
                    - >0: 分组量化，每 group_size 个元素共享 scale/zero_point
                    - <=0: Per-tensor 量化，整个张量共享 scale/zero_point
        sym: True=对称量化(权重), False=非对称量化(激活)
    
    Returns:
        torch.Tensor: 模拟量化后的张量（与输入同 shape 同 dtype）
    
    量化公式:
        对称量化:
            scale = max|x| / (2^(n-1) - 1)
            q = round(x / scale)
            x_deq = q * scale
        
        非对称量化:
            scale = (max - min) / (2^n - 1)
            zero_point = round(-min / scale)
            q = round(x / scale + zero_point)
            x_deq = (q - zero_point) * scale
    
    示例:
        >>> # 4-bit 对称量化（用于权重）
        >>> w_q = quantize_tensor(weight, n_bits=4, group_size=128, sym=True)
        
        >>> # 6-bit 非对称量化（用于激活）
        >>> x_q = quantize_tensor(activation, n_bits=6, group_size=-1, sym=False)
    """
    # 分组量化
    if group_size > 0:
        original_shape = x.shape
        x_flat = x.reshape(-1)
        
        # Padding 使其能被 group_size 整除
        remainder = x_flat.shape[0] % group_size
        if remainder != 0:
            x_flat = torch.nn.functional.pad(x_flat, (0, group_size - remainder))
        
        x_groups = x_flat.reshape(-1, group_size)
        
        if sym:  
            # 对称量化（适用于权重）
            xmax = x_groups.abs().amax(dim=1, keepdim=True).clamp(min=1e-5)
            q_max = 2**(n_bits - 1) - 1
            scale = xmax / q_max
            x_q = torch.clamp(torch.round(x_groups / scale), -q_max, q_max)
            x_deq = x_q * scale
        else:  
            # 非对称量化（适用于激活值）
            xmin = x_groups.amin(dim=1, keepdim=True)
            xmax = x_groups.amax(dim=1, keepdim=True)
            scale = ((xmax - xmin) / (2**n_bits - 1)).clamp(min=1e-5)
            zero_point = torch.round(-xmin / scale)
            x_q = torch.clamp(torch.round(x_groups / scale + zero_point), 0, 2**n_bits - 1)
            x_deq = (x_q - zero_point) * scale
        
        return x_deq.flatten()[:original_shape.numel()].reshape(original_shape)
    
    else:  
        # Per-tensor 量化（整个张量共享 scale）
        if sym:
            xmax = x.abs().max().clamp(min=1e-5)
            q_max = 2**(n_bits - 1) - 1
            scale = xmax / q_max
            x_q = torch.clamp(torch.round(x / scale), -q_max, q_max)
            return x_q * scale
        else:
            xmin, xmax = x.min(), x.max()
            scale = ((xmax - xmin) / (2**n_bits - 1)).clamp(min=1e-5)
            zero_point = torch.round(-xmin / scale)
            x_q = torch.clamp(torch.round(x / scale + zero_point), 0, 2**n_bits - 1)
            return (x_q - zero_point) * scale


# ============================================================================
# 混合精度线性层
# ============================================================================

class MixedPrecisionLinear(nn.Module):
    """
    混合精度线性层 (灵活的 W2/W3/W4 + A2-A8)
    
    将 nn.Linear 替换为支持混合精度量化的版本，实现：
      - 权重量化: W2/W3/W4 (2/3/4-bit 对称量化)
      - 激活量化: A2-A8 (根据层敏感度选择)
    
    🔧 技术特点:
      - SmoothQuant: 通过缩放平衡激活值和权重的量化难度
      - 权重裁剪: 减少 outlier 影响
      - 分组量化: 提高量化精度
    
    Args:
        original_linear: 原始 nn.Linear 层
        w_bits: 权重位数（2/3/4）
        a_bits: 激活位数（2-8）
        clip_ratio: 权重裁剪比例 (0.0~1.0)，用于减少异常值影响
        smooth_alpha: SmoothQuant α 参数 (0.0~1.0)
        group_size: 分组量化大小
    
    示例:
        >>> # 创建 W3A6 混合精度层
        >>> layer = MixedPrecisionLinear(original, w_bits=3, a_bits=6)
        >>> output = layer(input_tensor)
    """
    
    def __init__(
        self, 
        original_linear: nn.Linear, 
        w_bits: int = 4, 
        a_bits: int = 8,
        clip_ratio: float = 0.9, 
        smooth_alpha: float = 0.5,
        group_size: int = 128
    ):
        """初始化混合精度线性层"""
        super().__init__()
        
        # 验证位宽参数
        if w_bits not in SUPPORTED_WEIGHT_BITS:
            raise ValueError(f"w_bits 必须是 {SUPPORTED_WEIGHT_BITS} 之一, 收到 {w_bits}")
        if a_bits not in SUPPORTED_ACTIVATION_BITS:
            raise ValueError(f"a_bits 必须是 {SUPPORTED_ACTIVATION_BITS} 之一, 收到 {a_bits}")
        
        self.in_features = original_linear.in_features
        self.out_features = original_linear.out_features
        self.w_bits = w_bits
        self.a_bits = a_bits
        self.clip_ratio = clip_ratio
        self.smooth_alpha = smooth_alpha
        self.group_size = group_size
        
        # 复制权重和偏置
        self.weight = nn.Parameter(original_linear.weight.data.clone())
        if original_linear.bias is not None:
            self.bias = nn.Parameter(original_linear.bias.data.clone())
        else:
            self.register_parameter('bias', None)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        前向传播：应用混合精度量化 (W{w_bits} + A{a_bits})
        
        步骤:
          1. SmoothQuant 激活平滑
          2. 权重量化 (W2/W3/W4)
          3. 激活量化 (A2-A8)
          4. 线性变换
        
        Args:
            x: 输入张量 shape=[batch, seq_len, in_features]
        
        Returns:
            torch.Tensor: 输出张量 shape=[batch, seq_len, out_features]
        """
        # === Step 1: SmoothQuant 激活平滑 ===
        # 计算激活和权重的最大值
        act_max = x.abs().amax(dim=0, keepdim=True).amax(dim=1, keepdim=True).clamp(min=1e-5)
        weight_max = self.weight.abs().amax(dim=0).clamp(min=1e-5)
        
        # 缩放因子: s = (act_max^α) / (weight_max^(1-α))
        # α 控制难度分配：α=1 时全部难度给权重，α=0 时全部给激活
        scales = (act_max.pow(self.smooth_alpha) / weight_max.pow(1 - self.smooth_alpha)).clamp(min=1e-5)
        
        x_smooth = x / scales
        w_smooth = self.weight * scales.squeeze()
        
        # === Step 2: 权重量化 (W2/W3/W4) ===
        # 先裁剪极端值，减少 outlier 影响
        limit = w_smooth.abs().amax() * self.clip_ratio
        w_clipped = torch.clamp(w_smooth, -limit, limit)
        w_q = quantize_tensor(w_clipped, n_bits=self.w_bits, group_size=self.group_size, sym=True)
        
        # === Step 3: 激活量化 (A2-A8) ===
        x_q = quantize_tensor(x_smooth, n_bits=self.a_bits, group_size=-1, sym=False)
        
        # === Step 4: 线性变换 ===
        return torch.nn.functional.linear(x_q, w_q, self.bias)
    
    def extra_repr(self) -> str:
        """返回层的描述字符串"""
        return (f'in={self.in_features}, out={self.out_features}, '
                f'W{self.w_bits}A{self.a_bits}, clip={self.clip_ratio}, group={self.group_size}')


# ============================================================================
# 辅助函数
# ============================================================================

def compute_compression_ratio(
    w_bits: float = 4,
    a_bits: float = 8,
    baseline_w_bits: int = 16,
    baseline_a_bits: int = 16
) -> float:
    """
    计算压缩比
    
    压缩比表示量化后相对于 FP16 的大小比例。
    
    Args:
        w_bits: 权重量化位宽（可以是平均值）
        a_bits: 激活量化位宽（可以是平均值）
        baseline_w_bits: 基准权重位宽 (FP16 = 16)
        baseline_a_bits: 基准激活位宽 (FP16 = 16)
    
    Returns:
        float: 压缩比 (0-1 之间，越小压缩越激进)
    
    示例:
        >>> compute_compression_ratio(4, 8)  # W4A8
        0.375
        >>> compute_compression_ratio(3, 6)  # W3A6
        0.28125
    """
    return (w_bits + a_bits) / (baseline_w_bits + baseline_a_bits)


def estimate_model_size(
    num_params: int,
    avg_w_bits: float,
    include_overhead: bool = True
) -> float:
    """
    估算量化后模型大小
    
    Args:
        num_params: 模型参数数量
        avg_w_bits: 平均权重位宽
        include_overhead: 是否包含量化元数据开销（约 10%）
    
    Returns:
        float: 模型大小 (GB)
    
    示例:
        >>> # 7B 参数模型，平均 4-bit 量化
        >>> estimate_model_size(7e9, 4.0)
        3.85  # 约 3.85 GB
    """
    size_bytes = num_params * avg_w_bits / 8
    if include_overhead:
        size_bytes *= 1.1  # 10% 开销用于存储 scale/zero_point
    return size_bytes / (1024**3)


def get_quantization_config_summary(config: Dict[str, Dict]) -> Dict:
    """
    分析量化配置摘要
    
    统计配置中各位宽的分布情况和平均值。
    
    Args:
        config: 量化配置字典 
                {layer_name: {w_bits: int, a_bits: int, ...}, ...}
    
    Returns:
        Dict: 配置摘要统计，包含：
              - total_layers: 总层数
              - avg_w_bits: 平均权重位宽
              - avg_a_bits: 平均激活位宽
              - weight_distribution: 权重位宽分布
              - activation_distribution: 激活位宽分布
              - compression_ratio: 压缩比
    
    示例:
        >>> summary = get_quantization_config_summary(config)
        >>> print(f"平均位宽: W{summary['avg_w_bits']:.2f}A{summary['avg_a_bits']:.2f}")
    """
    import numpy as np
    
    w_bits_list = []
    a_bits_list = []
    
    for name, params in config.items():
        # 跳过元数据
        if name.startswith('_'):
            continue
        if isinstance(params, dict):
            w_bits_list.append(params.get('w_bits', 4))
            a_bits_list.append(params.get('a_bits', 8))
    
    if not w_bits_list:
        return {}
    
    # 统计各位宽的层数
    w_distribution = {}
    a_distribution = {}
    
    for w in SUPPORTED_WEIGHT_BITS:
        count = w_bits_list.count(w)
        if count > 0:
            w_distribution[f'W{w}'] = count
    
    for a in SUPPORTED_ACTIVATION_BITS:
        count = a_bits_list.count(a)
        if count > 0:
            a_distribution[f'A{a}'] = count
    
    avg_w = np.mean(w_bits_list)
    avg_a = np.mean(a_bits_list)
    
    return {
        'total_layers': len(w_bits_list),
        'avg_w_bits': float(avg_w),
        'avg_a_bits': float(avg_a),
        'weight_distribution': w_distribution,
        'activation_distribution': a_distribution,
        'compression_ratio': compute_compression_ratio(w_bits=avg_w, a_bits=avg_a)
    }


def format_bit_config(w_bits: int, a_bits: int) -> str:
    """
    格式化位宽配置字符串
    
    Args:
        w_bits: 权重位宽
        a_bits: 激活位宽
    
    Returns:
        str: 格式化字符串，如 "W4A8"
    """
    return f"W{w_bits}A{a_bits}"


def parse_bit_config(config_str: str) -> Tuple[int, int]:
    """
    解析位宽配置字符串
    
    Args:
        config_str: 配置字符串，如 "W4A8", "W3A6" 等
    
    Returns:
        Tuple[int, int]: (w_bits, a_bits)
    
    Raises:
        ValueError: 如果配置字符串格式无效
    
    示例:
        >>> parse_bit_config("W4A8")
        (4, 8)
        >>> parse_bit_config("W3A6")
        (3, 6)
    """
    match = re.match(r'W(\d)A(\d)', config_str.upper())
    if match:
        return int(match.group(1)), int(match.group(2))
    raise ValueError(f"无效的配置字符串: {config_str}，应为类似 'W4A8' 的格式")


def print_config_summary(config: Dict[str, Dict], title: str = "量化配置摘要"):
    """
    打印量化配置摘要
    
    Args:
        config: 量化配置字典
        title: 标题
    """
    summary = get_quantization_config_summary(config)
    if not summary:
        print("⚠️ 配置为空")
        return
    
    print(f"\n{'='*60}")
    print(f"📊 {title}")
    print('='*60)
    
    print(f"\n  总层数: {summary['total_layers']}")
    print(f"  平均权重位宽: {summary['avg_w_bits']:.2f} bit")
    print(f"  平均激活位宽: {summary['avg_a_bits']:.2f} bit")
    print(f"  压缩比: {summary['compression_ratio']:.1%}")
    
    print(f"\n  权重位宽分布:")
    for k, v in sorted(summary['weight_distribution'].items()):
        pct = v / summary['total_layers'] * 100
        bar = '█' * int(pct / 2)
        print(f"    {k}: {v:3d} 层 ({pct:5.1f}%) {bar}")
    
    print(f"\n  激活位宽分布:")
    for k, v in sorted(summary['activation_distribution'].items()):
        pct = v / summary['total_layers'] * 100
        bar = '█' * int(pct / 2)
        print(f"    {k}: {v:3d} 层 ({pct:5.1f}%) {bar}")
    
    print('='*60)
