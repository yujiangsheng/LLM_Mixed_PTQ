#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
混合精度 PTQ 主程序 (Mixed-Precision Post-Training Quantization)
================================================================

🎯 功能概述:
    支持任意 transformers 开源 LLM 的混合精度后训练量化！
    使用遗传算法为每一层自动搜索最优的权重和激活量化位宽。

📋 工作流程:
    1. 加载预训练模型（任意 transformers 兼容模型）
    2. 敏感度分析: 评估每层对不同位宽的敏感程度  
    3. 遗传算法优化: 全局搜索最优位宽配置
    4. 保存配置文件

🔧 量化策略 (灵活混合精度):
    - 权重: W2/W3/W4 (2/3/4-bit 对称量化)
    - 激活: A2/A3/A4/A5/A6/A7/A8 (按敏感度选择)

⚠️ 注意:
    这是【模拟量化】，用于搜索最优配置，不会实际加速推理。
    真实加速请使用 export_gguf_official.py 导出 GGUF 格式，配合 llama.cpp 使用。

📖 用法示例:
    # 基本使用（W4 固定 + 激活位宽搜索）
    python mixed_precision_ptq.py --model_id Qwen/Qwen2.5-7B-Instruct
    
    # 同时搜索权重和激活位宽 (推荐，获得最优配置)
    python mixed_precision_ptq.py --model_id Qwen/Qwen2.5-7B-Instruct --search_weight
    
    # 自定义权重位宽
    python mixed_precision_ptq.py --model_id meta-llama/Llama-2-7b-chat-hf --w_bits 3
    
    # 自定义激活位宽范围和目标压缩比
    python mixed_precision_ptq.py --a_bit_options 4 5 6 7 8 --target_compression 0.4

🤖 支持的模型:
    - Qwen/Qwen2 系列
    - LLaMA/LLaMA2/LLaMA3 系列  
    - Mistral 系列
    - ChatGLM 系列
    - Phi 系列
    - Gemma 系列
    - 以及任意 transformers 兼容模型

作者: Jiangsheng Yu
版本: 2.1
"""

import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM, AutoTokenizer, AutoConfig
import argparse
import os
import json
from datetime import datetime
from tqdm import tqdm
import numpy as np
from typing import List, Tuple, Dict, Optional
from itertools import product

# 本地模块导入
from data_utils import create_mock_input
from quant_utils import (
    quantize_tensor, 
    get_supported_weight_bits, 
    get_supported_activation_bits,
    get_quantization_config_summary
)
from genetic_optim import MixedPrecisionGA, LayerSensitivityAnalyzer, create_fitness_function


# ============================================================================
# 设备检测与模型加载
# ============================================================================

def get_device() -> str:
    """
    自动检测最佳可用设备
    
    优先级: CUDA > MPS (Apple Silicon) > CPU
    
    Returns:
        str: 设备名称 ('cuda', 'mps', 或 'cpu')
    """
    if torch.cuda.is_available():
        return "cuda"
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def load_model(model_id: str, device: str) -> Tuple:
    """
    加载预训练模型和分词器
    
    支持任意 transformers 兼容的 LLM 模型，自动处理不同设备的加载配置。
    
    Args:
        model_id: HuggingFace 模型 ID 或本地路径
        device: 目标设备 ('cuda', 'mps', 'cpu')
    
    Returns:
        Tuple[model, tokenizer]: 加载的模型和分词器
    
    示例:
        >>> model, tokenizer = load_model("Qwen/Qwen2.5-7B-Instruct", "mps")
        >>> model, tokenizer = load_model("meta-llama/Llama-2-7b-chat-hf", "cuda")
    """
    print(f"📦 加载模型: {model_id}")
    print(f"📍 设备: {device}")
    
    # 尝试获取模型配置信息
    try:
        config = AutoConfig.from_pretrained(model_id, trust_remote_code=True)
        arch = config.architectures[0] if hasattr(config, 'architectures') and config.architectures else 'Unknown'
        print(f"   架构: {arch}")
    except Exception as e:
        print(f"   ⚠️ 无法获取配置: {e}")
    
    # 根据设备类型加载模型
    if device == "cuda":
        # CUDA: 使用 FP16 和自动设备映射以节省显存
        model = AutoModelForCausalLM.from_pretrained(
            model_id, 
            torch_dtype=torch.float16, 
            device_map="auto",
            trust_remote_code=True
        )
    else:
        # MPS/CPU: 使用 FP32
        model = AutoModelForCausalLM.from_pretrained(
            model_id, 
            torch_dtype=torch.float32,
            trust_remote_code=True
        )
        if device == "mps":
            model = model.to("mps")
    
    # 加载分词器
    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    
    # 统计模型参数量
    total_params = sum(p.numel() for p in model.parameters())
    print(f"   参数量: {total_params/1e9:.2f}B")
    
    return model, tokenizer


# ============================================================================
# 层处理与分析
# ============================================================================

def get_linear_layers(model, include_patterns: List[str] = None) -> List[Tuple[str, nn.Module]]:
    """
    获取所有需要量化的线性层
    
    自动识别不同模型架构的层命名模式：
      - Qwen/LLaMA/Mistral: model.layers.X.xxx
      - ChatGLM: transformer.encoder.layers.X.xxx
      - GPT-2/GPT-J: h.X.xxx
      - T5/BLOOM: block.X.xxx
    
    会自动跳过：
      - Embedding 层 (embed_tokens, wte, wpe)
      - 输出层 (lm_head)
      - LayerNorm 层 (ln, norm, layernorm)
    
    Args:
        model: 待分析的模型
        include_patterns: 包含的层名模式列表，None 则使用自动检测
    
    Returns:
        List[Tuple[str, nn.Module]]: [(层名, 层模块), ...]
    
    示例:
        >>> layers = get_linear_layers(model)
        >>> print(f"找到 {len(layers)} 个可量化层")
    """
    layers = []
    
    # 层命名模式 - 覆盖主流模型架构
    layer_patterns = include_patterns or [
        "layers",           # Qwen, LLaMA, Mistral, etc.
        "encoder.layers",   # ChatGLM, T5 encoder
        "decoder.layers",   # T5 decoder
        "h.",               # GPT-2, GPT-J
        "block",            # BLOOM
    ]
    
    # 需要跳过的层（不适合量化）
    skip_patterns = [
        "embed", "lm_head", "wte", "wpe",   # Embedding 和输出层
        "ln", "norm", "layernorm",           # 归一化层
    ]
    
    for name, module in model.named_modules():
        if isinstance(module, nn.Linear):
            # 检查是否匹配层模式
            is_target = any(pattern in name.lower() for pattern in layer_patterns)
            # 检查是否需要跳过
            should_skip = any(pattern in name.lower() for pattern in skip_patterns)
            
            if is_target and not should_skip:
                layers.append((name, module))
    
    return layers


def analyze_layer_sensitivity(
    layer: nn.Module,
    calib_input: torch.Tensor,
    w_bit_options: List[int],
    a_bit_options: List[int],
    test_all: bool = True
) -> Dict[Tuple[int, int], float]:
    """
    分析单层对所有 W+A 位宽组合的敏感度
    
    通过计算量化前后输出的 MSE (均方误差) 来衡量敏感度。
    MSE 越大，说明该层对量化越敏感，需要更高的位宽。
    
    Args:
        layer: 待分析的线性层
        calib_input: 校准输入数据
        w_bit_options: 权重位宽选项列表 (如 [2, 3, 4])
        a_bit_options: 激活位宽选项列表 (如 [2, 3, 4, 5, 6, 8])
        test_all: True=测试所有组合, False=采样关键组合
    
    Returns:
        Dict[Tuple[int, int], float]: {(w_bits, a_bits): mse, ...}
    
    示例:
        >>> sens = analyze_layer_sensitivity(layer, input, [2,3,4], [4,5,6,8])
        >>> best = min(sens, key=sens.get)  # 获取最佳配置
    """
    # 获取原始输出作为基准
    with torch.no_grad():
        original_output = layer(calib_input)
    
    sensitivity = {}
    w = layer.weight
    
    # 确定要测试的位宽组合
    if test_all:
        combinations = list(product(w_bit_options, a_bit_options))
    else:
        # 采样关键组合以加速
        combinations = []
        for wb in w_bit_options:
            for ab in [min(a_bit_options), 4, 6, max(a_bit_options)]:
                if ab in a_bit_options:
                    combinations.append((wb, ab))
    
    for w_bits, a_bits in combinations:
        # 权重量化 (带裁剪，减少 outlier 影响)
        limit = w.abs().amax() * 0.9
        w_clipped = torch.clamp(w, -limit, limit)
        w_q = quantize_tensor(w_clipped, n_bits=w_bits, group_size=128, sym=True)
        
        # 激活量化
        x_q = quantize_tensor(calib_input, n_bits=a_bits, group_size=128, sym=False)
        
        # 计算量化后的输出
        with torch.no_grad():
            out_q = torch.nn.functional.linear(x_q, w_q, layer.bias)
        
        # 计算 MSE
        mse = torch.mean((out_q - original_output) ** 2).item()
        sensitivity[(w_bits, a_bits)] = mse
    
    return sensitivity


def evaluate_layer_sensitivity(
    layer: nn.Module, 
    calib_input: torch.Tensor, 
    w_bit_options: List[int],
    a_bit_options: List[int],
    fixed_w_bits: Optional[int] = None,
    test_all_combinations: bool = True
) -> Dict:
    """
    评估单层敏感度（封装函数）
    
    可以选择固定权重位宽只搜索激活，或同时搜索两者。
    
    Args:
        layer: 线性层
        calib_input: 校准输入
        w_bit_options: 权重位宽选项
        a_bit_options: 激活位宽选项
        fixed_w_bits: 固定权重位宽（None 则测试所有）
        test_all_combinations: 是否测试所有组合
    
    Returns:
        敏感度字典
    """
    if fixed_w_bits is not None:
        # 固定权重，只测试激活位宽
        return analyze_layer_sensitivity(
            layer, calib_input,
            [fixed_w_bits], a_bit_options,
            test_all=test_all_combinations
        )
    else:
        # 同时测试权重和激活位宽
        return analyze_layer_sensitivity(
            layer, calib_input,
            w_bit_options, a_bit_options,
            test_all=test_all_combinations
        )


# ============================================================================
# 遗传算法优化器（内置版本，用于同时搜索 W+A）
# ============================================================================

class FullMixedPrecisionGA:
    """
    完整混合精度遗传算法优化器
    
    同时搜索所有层的权重位宽（W2/W3/W4）和激活位宽（A2-A8），
    找到满足目标压缩比的最优配置。
    
    核心特点:
        - 🧬 全局优化: 避免贪心算法的局部最优陷阱
        - 🎯 多目标: 最小化量化误差 + 满足压缩约束
        - 🛡️ 关键层保护: 首尾层使用较高位宽
        - 📊 敏感度感知: 高敏感层降低变异率
    
    Args:
        n_layers: 待优化的层数
        w_bit_options: 权重位宽选项列表
        a_bit_options: 激活位宽选项列表
        population_size: 种群大小（推荐 30-50）
        n_generations: 迭代代数（推荐 30-50）
        mutation_rate: 初始变异率
        elite_ratio: 精英保留比例
        crossover_rate: 交叉率
    
    示例:
        >>> ga = FullMixedPrecisionGA(n_layers=196, w_bit_options=[2,3,4], a_bit_options=[2,3,4,5,6,8])
        >>> ga.set_sensitivities(sensitivities, layer_names)
        >>> w_config, a_config = ga.optimize(target_compression=0.35)
    """
    
    def __init__(
        self,
        n_layers: int,
        w_bit_options: List[int],
        a_bit_options: List[int],
        population_size: int = 50,
        n_generations: int = 50,
        mutation_rate: float = 0.15,
        elite_ratio: float = 0.1,
        crossover_rate: float = 0.8
    ):
        self.n_layers = n_layers
        self.w_bit_options = w_bit_options
        self.a_bit_options = a_bit_options
        self.pop_size = population_size
        self.n_generations = n_generations
        self.mutation_rate = mutation_rate
        self.initial_mutation_rate = mutation_rate
        self.elite_ratio = elite_ratio
        self.crossover_rate = crossover_rate
        
        # 层敏感度信息（由 set_sensitivities 设置）
        self.layer_sensitivities: Optional[Dict] = None
        self.layer_names: Optional[List[str]] = None
        self.layer_weights: Optional[np.ndarray] = None
        
        # 收敛追踪
        self.best_score_history = []
        self.stagnation_counter = 0
    
    def set_sensitivities(
        self,
        sensitivities: Dict[str, Dict[Tuple[int, int], float]],
        layer_names: List[str]
    ):
        """
        设置层敏感度信息
        
        根据敏感度计算每层的权重，用于：
          - 智能初始化种群
          - 调整变异率（高敏感层降低变异率）
          - 首尾关键层保护
        
        Args:
            sensitivities: {层名: {(w_bits, a_bits): mse, ...}, ...}
            layer_names: 按顺序排列的层名列表
        """
        self.layer_sensitivities = sensitivities
        self.layer_names = layer_names
        
        # 计算每层的权重（基于敏感度范围）
        self.layer_weights = np.ones(self.n_layers)
        
        for i, name in enumerate(layer_names):
            sens = sensitivities.get(name, {})
            if sens:
                values = list(sens.values())
                ratio = max(values) / max(min(values), 1e-8)
                
                # 首尾层额外加权保护（这些层通常更重要）
                if i < self.n_layers // 10 or i >= self.n_layers - self.n_layers // 10:
                    ratio *= 1.5
                
                self.layer_weights[i] = np.log1p(ratio)
        
        # 归一化到 [0.5, 2.0] 范围
        if self.layer_weights.max() > self.layer_weights.min():
            self.layer_weights = 0.5 + 1.5 * (
                self.layer_weights - self.layer_weights.min()
            ) / (self.layer_weights.max() - self.layer_weights.min())
        
        print(f"   层敏感度权重范围: [{self.layer_weights.min():.2f}, {self.layer_weights.max():.2f}]")
    
    def initialize_population(self) -> List[np.ndarray]:
        """
        智能初始化种群
        
        采用多策略初始化，确保种群多样性：
          - 20% 激进压缩策略（低位宽）
          - 20% 保守高质量策略（高位宽）
          - 20% 平衡策略（中等位宽）
          - 40% 完全随机
        
        所有策略都会对首尾关键层进行保护。
        
        Returns:
            List[np.ndarray]: 种群列表，每个个体 shape=[n_layers, 2]
        """
        population = []
        
        for i in range(self.pop_size):
            # 每个个体是 [n_layers, 2] 的数组
            # 第0列是权重位宽，第1列是激活位宽
            individual = np.zeros((self.n_layers, 2), dtype=int)
            
            if i < self.pop_size // 5:
                # 策略1: 激进压缩（低位宽）
                w_bits = np.random.choice(self.w_bit_options[:2], self.n_layers)
                a_bits = np.random.choice(self.a_bit_options[:3], self.n_layers)
            elif i < 2 * self.pop_size // 5:
                # 策略2: 保守高质量（高位宽）
                w_bits = np.random.choice(self.w_bit_options[-2:], self.n_layers)
                a_bits = np.random.choice(self.a_bit_options[-3:], self.n_layers)
            elif i < 3 * self.pop_size // 5:
                # 策略3: 平衡（中等位宽）
                w_bits = np.random.choice(self.w_bit_options, self.n_layers)
                a_bits = np.random.choice(self.a_bit_options[1:5], self.n_layers)
            else:
                # 策略4: 完全随机
                w_bits = np.random.choice(self.w_bit_options, self.n_layers)
                a_bits = np.random.choice(self.a_bit_options, self.n_layers)
            
            # 首尾关键层保护（使用较高位宽）
            n_edge = max(3, self.n_layers // 15)
            edge_indices = list(range(n_edge)) + list(range(self.n_layers - n_edge, self.n_layers))
            for j in edge_indices:
                w_bits[j] = np.random.choice(self.w_bit_options[-2:])   # W3 或 W4
                a_bits[j] = np.random.choice(self.a_bit_options[-3:])  # A5, A6, A8
            
            individual[:, 0] = w_bits
            individual[:, 1] = a_bits
            population.append(individual)
        
        return population
    
    def compute_fitness(self, individual: np.ndarray, target_compression: float) -> float:
        """
        计算个体适应度
        
        适应度 = -总量化误差 - 压缩比惩罚
        
        Args:
            individual: 个体配置 shape=[n_layers, 2]
            target_compression: 目标压缩比
        
        Returns:
            float: 适应度分数（越高越好）
        """
        w_config = individual[:, 0]
        a_config = individual[:, 1]
        
        # 1. 计算加权总量化误差
        total_mse = 0.0
        for i, name in enumerate(self.layer_names):
            sens = self.layer_sensitivities.get(name, {})
            w_bits = int(w_config[i])
            a_bits = int(a_config[i])
            
            if (w_bits, a_bits) in sens:
                mse = sens[(w_bits, a_bits)]
            else:
                # 插值估算：使用最近的已知配置
                known_mses = []
                for (w, a), m in sens.items():
                    dist = abs(w - w_bits) + abs(a - a_bits)
                    if dist <= 2:
                        known_mses.append(m)
                mse = np.mean(known_mses) if known_mses else 0.1
            
            # 使用层权重加权
            total_mse += mse * self.layer_weights[i]
        
        # 2. 计算压缩比（相对于 FP16+FP16）
        avg_w = np.mean(w_config)
        avg_a = np.mean(a_config)
        compression = (avg_w + avg_a) / 32
        
        # 3. 压缩比约束惩罚
        if compression > target_compression:
            # 超过目标压缩比，严重惩罚
            penalty = ((compression - target_compression) * 30) ** 1.5
        else:
            # 低于目标，轻微奖励（鼓励更激进的压缩）
            penalty = -((target_compression - compression) * 5)
        
        # 适应度 = 负误差 - 惩罚
        fitness = -total_mse - penalty
        
        return fitness
    
    def crossover(self, parent1: np.ndarray, parent2: np.ndarray) -> np.ndarray:
        """
        交叉操作
        
        随机选择两点交叉或均匀交叉。
        
        Args:
            parent1, parent2: 父代个体
        
        Returns:
            np.ndarray: 子代个体
        """
        if np.random.rand() > self.crossover_rate:
            return parent1.copy()
        
        if np.random.rand() < 0.6:
            # 两点交叉
            points = sorted(np.random.choice(range(1, self.n_layers), 2, replace=False))
            child = np.vstack([
                parent1[:points[0]],
                parent2[points[0]:points[1]],
                parent1[points[1]:]
            ])
        else:
            # 均匀交叉
            mask = np.random.rand(self.n_layers) < 0.5
            child = np.where(mask[:, None], parent1, parent2)
        
        return child
    
    def mutate(self, individual: np.ndarray) -> np.ndarray:
        """
        变异操作
        
        根据层敏感度调整变异率：高敏感层降低变异率。
        
        Args:
            individual: 待变异个体
        
        Returns:
            np.ndarray: 变异后个体
        """
        individual = individual.copy()
        
        for i in range(self.n_layers):
            # 根据层权重调整变异率（高敏感层降低变异率）
            mut_rate = self.mutation_rate
            if self.layer_weights is not None:
                mut_rate *= (2.0 - self.layer_weights[i]) / 1.5
            
            if np.random.rand() < mut_rate:
                # 权重位宽变异（40% 概率）
                if np.random.rand() < 0.4:
                    individual[i, 0] = np.random.choice(self.w_bit_options)
                
                # 激活位宽变异（60% 概率）
                if np.random.rand() < 0.6:
                    individual[i, 1] = np.random.choice(self.a_bit_options)
        
        return individual
    
    def update_mutation_rate(self, improved: bool):
        """
        自适应变异率更新
        
        如果持续改进，降低变异率（精细搜索）。
        如果停滞，提高变异率（跳出局部最优）。
        """
        if improved:
            self.stagnation_counter = 0
            self.mutation_rate = max(0.05, self.mutation_rate * 0.95)
        else:
            self.stagnation_counter += 1
            if self.stagnation_counter >= 4:
                self.mutation_rate = min(0.35, self.mutation_rate * 1.3)
                self.stagnation_counter = 0
    
    def optimize(self, target_compression: float = 0.35) -> Tuple[np.ndarray, np.ndarray]:
        """
        执行遗传算法优化
        
        Args:
            target_compression: 目标压缩比（相对于 FP16）
        
        Returns:
            Tuple[np.ndarray, np.ndarray]: (最优权重配置, 最优激活配置)
        """
        population = self.initialize_population()
        best_individual = None
        best_fitness = -float('inf')
        no_improve_count = 0
        n_elite = max(2, int(self.pop_size * self.elite_ratio))
        
        print(f"\n  🧬 遗传算法优化开始")
        print(f"     种群大小: {self.pop_size}")
        print(f"     迭代代数: {self.n_generations}")
        print(f"     目标压缩比: {target_compression:.1%}")
        print(f"     权重搜索空间: W{self.w_bit_options}")
        print(f"     激活搜索空间: A{self.a_bit_options}")
        print()
        
        for gen in range(self.n_generations):
            # 计算所有个体的适应度
            fitness_scores = np.array([
                self.compute_fitness(indiv, target_compression)
                for indiv in population
            ])
            sorted_idx = np.argsort(fitness_scores)[::-1]
            
            # 更新最优个体
            current_best_fitness = fitness_scores[sorted_idx[0]]
            improved = current_best_fitness > best_fitness
            
            if improved:
                best_fitness = current_best_fitness
                best_individual = population[sorted_idx[0]].copy()
                no_improve_count = 0
            else:
                no_improve_count += 1
            
            self.update_mutation_rate(improved)
            self.best_score_history.append(best_fitness)
            
            # 早停检测
            if no_improve_count >= 15:
                print(f"  ⏹️ 早停: 连续 {no_improve_count} 代无改进")
                break
            
            # 精英保留
            elite = [population[i].copy() for i in sorted_idx[:n_elite]]
            
            # 锦标赛选择
            def tournament_select(k=4):
                candidates = np.random.choice(len(population), k, replace=False)
                winner = candidates[np.argmax([fitness_scores[c] for c in candidates])]
                return population[winner]
            
            # 生成新种群
            new_pop = elite[:]
            while len(new_pop) < self.pop_size:
                p1, p2 = tournament_select(), tournament_select()
                child = self.crossover(p1, p2)
                child = self.mutate(child)
                new_pop.append(child)
            
            population = new_pop
            
            # 打印进度
            w_config = best_individual[:, 0]
            a_config = best_individual[:, 1]
            avg_w = np.mean(w_config)
            avg_a = np.mean(a_config)
            compression = (avg_w + avg_a) / 32
            
            # 位宽分布统计
            w_dist = {f'W{b}': int(np.sum(w_config == b)) for b in self.w_bit_options}
            a_dist = {f'A{b}': int(np.sum(a_config == b)) for b in self.a_bit_options}
            
            w_str = ' '.join([f"{k}:{v}" for k, v in w_dist.items() if v > 0])
            a_str = ' '.join([f"{k}:{v}" for k, v in a_dist.items() if v > 0])
            
            mut_dir = "↑" if self.mutation_rate > self.initial_mutation_rate else "↓"
            
            if gen % 5 == 0 or gen == self.n_generations - 1:
                print(f"  第{gen+1:3d}代: 适应度={best_fitness:8.4f}, "
                      f"压缩={compression:.1%}, avgW={avg_w:.2f}, avgA={avg_a:.2f}")
                print(f"          权重: {w_str}")
                print(f"          激活: {a_str}")
                print(f"          变异率={self.mutation_rate:.3f}{mut_dir}")
        
        print(f"\n  ✅ 优化完成!")
        print(f"     总代数: {len(self.best_score_history)}")
        print(f"     最终变异率: {self.mutation_rate:.3f}")
        
        return best_individual[:, 0], best_individual[:, 1]


# ============================================================================
# 配置保存
# ============================================================================

def save_config(
    layers_to_quantize: List[Tuple[str, nn.Module]], 
    w_config: np.ndarray,
    a_config: np.ndarray, 
    output_path: str,
    model_id: str = "",
    extra_meta: Dict = None
) -> dict:
    """
    保存混合精度配置到文件
    
    配置文件格式：
    {
        '_meta': {...},  # 元信息
        'layer_name': {'w_bits': 4, 'a_bits': 6, ...},
        ...
    }
    
    Args:
        layers_to_quantize: 量化层列表
        w_config: 权重位宽配置数组
        a_config: 激活位宽配置数组
        output_path: 输出文件路径
        model_id: 模型 ID
        extra_meta: 额外元信息
    
    Returns:
        dict: 保存的配置字典
    """
    # 确保输出目录存在
    output_dir = os.path.dirname(output_path)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
    
    mixed_config = {
        '_meta': {
            'model_id': model_id,
            'version': '2.0',
            'description': 'Mixed Precision PTQ Configuration',
            'timestamp': datetime.now().isoformat(),
            **(extra_meta or {})
        }
    }
    
    # 统计各位宽的层数
    w_dist = {}
    a_dist = {}
    
    for i, (name, _) in enumerate(layers_to_quantize):
        w_bits = int(w_config[i])
        a_bits = int(a_config[i])
        
        mixed_config[name] = {
            'w_bits': w_bits,
            'a_bits': a_bits,
            'clip_ratio': 0.9,
            'smooth_alpha': 0.5,
            'group_size': 128
        }
        
        w_key = f'W{w_bits}'
        a_key = f'A{a_bits}'
        w_dist[w_key] = w_dist.get(w_key, 0) + 1
        a_dist[a_key] = a_dist.get(a_key, 0) + 1
    
    # 打印配置摘要
    print(f"\n{'='*70}")
    print("📊 混合精度配置摘要")
    print('='*70)
    
    # 权重位宽分布
    print(f"\n  权重位宽分布:")
    for k, v in sorted(w_dist.items()):
        pct = v / len(layers_to_quantize) * 100
        bar = '█' * int(pct / 2)
        print(f"    {k}: {v:3d} 层 ({pct:5.1f}%) {bar}")
    
    # 激活位宽分布
    print(f"\n  激活位宽分布:")
    for k, v in sorted(a_dist.items()):
        pct = v / len(layers_to_quantize) * 100
        bar = '█' * int(pct / 2)
        print(f"    {k}: {v:3d} 层 ({pct:5.1f}%) {bar}")
    
    # 统计信息
    avg_w = np.mean(w_config)
    avg_a = np.mean(a_config)
    compression = (avg_w + avg_a) / 32  # 相对于 FP16 + FP16
    
    print(f"\n  统计:")
    print(f"    总层数: {len(layers_to_quantize)}")
    print(f"    平均权重位宽: {avg_w:.2f} bit")
    print(f"    平均激活位宽: {avg_a:.2f} bit")
    print(f"    预估压缩比: {compression:.1%} (相对于FP16)")
    print('='*70)
    
    # 保存配置
    torch.save(mixed_config, output_path)
    print(f"\n✅ 配置已保存: {output_path}")
    
    return mixed_config


def save_results_json(results: Dict, output_path: str):
    """
    保存结果到 JSON 文件
    
    Args:
        results: 结果字典
        output_path: 输出路径
    """
    output_dir = os.path.dirname(output_path)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"✅ 结果已保存: {output_path}")


# ============================================================================
# 主函数
# ============================================================================

def main():
    """主函数：解析参数并执行混合精度 PTQ"""
    
    parser = argparse.ArgumentParser(
        description="混合精度 PTQ - 支持任意 transformers LLM",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
示例:
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

  # Qwen 模型，同时搜索权重和激活位宽 (推荐)
  python mixed_precision_ptq.py --model_id Qwen/Qwen2.5-7B-Instruct --search_weight
  
  # Qwen 模型，W4 固定，搜索激活位宽
  python mixed_precision_ptq.py --model_id Qwen/Qwen2.5-7B-Instruct
  
  # LLaMA 模型，W3 固定
  python mixed_precision_ptq.py --model_id meta-llama/Llama-2-7b-chat-hf --w_bits 3
  
  # ChatGLM 模型，同时搜索权重和激活
  python mixed_precision_ptq.py --model_id THUDM/chatglm3-6b --search_weight
  
  # 自定义激活位宽范围和目标压缩比
  python mixed_precision_ptq.py --a_bit_options 4 5 6 7 8 --target_compression 0.4
  
  # 快速测试（仅优化前 30 层）
  python mixed_precision_ptq.py --n_layers 30 --ga_gen 15

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
        """
    )
    
    # ==================== 模型参数 ====================
    model_group = parser.add_argument_group('模型设置')
    model_group.add_argument(
        '--model_id', type=str, default="Qwen/Qwen2.5-7B-Instruct",
        help="HuggingFace 模型 ID 或本地路径 (默认: Qwen/Qwen2.5-7B-Instruct)"
    )
    model_group.add_argument(
        '--device', type=str, default=None,
        help="设备 (cuda/mps/cpu)，默认自动检测"
    )
    
    # ==================== 量化参数 ====================
    quant_group = parser.add_argument_group('量化设置')
    quant_group.add_argument(
        '--w_bits', type=int, default=4, choices=[2, 3, 4],
        help="固定权重位宽，当 --search_weight 关闭时使用 (默认: 4)"
    )
    quant_group.add_argument(
        '--search_weight', action='store_true',
        help="同时搜索权重位宽 (W2/W3/W4)，推荐开启以获得最优配置"
    )
    quant_group.add_argument(
        '--w_bit_options', type=int, nargs='+', default=[2, 3, 4],
        help="权重位宽选项，当 --search_weight 开启时使用 (默认: 2 3 4)"
    )
    quant_group.add_argument(
        '--a_bit_options', type=int, nargs='+', default=[2, 3, 4, 5, 6, 8],
        help="激活位宽选项 (默认: 2 3 4 5 6 8)"
    )
    
    # ==================== 敏感度分析参数 ====================
    sens_group = parser.add_argument_group('敏感度分析')
    sens_group.add_argument(
        '--n_layers', type=int, default=None,
        help="量化层数，默认全部层"
    )
    sens_group.add_argument(
        '--test_all_combinations', action='store_true', default=True,
        help="测试所有位宽组合（更准确但更慢）"
    )
    
    # ==================== 遗传算法参数 ====================
    ga_group = parser.add_argument_group('遗传算法设置')
    ga_group.add_argument(
        '--ga_pop', type=int, default=40,
        help="GA 种群大小 (默认: 40)"
    )
    ga_group.add_argument(
        '--ga_gen', type=int, default=40,
        help="GA 迭代代数 (默认: 40)"
    )
    ga_group.add_argument(
        '--target_compression', type=float, default=0.35,
        help="目标压缩比，相对于 FP16 (默认: 0.35)"
    )
    
    # ==================== 输出参数 ====================
    output_group = parser.add_argument_group('输出设置')
    output_group.add_argument(
        '--output', type=str, default="configs/mixed_precision_config.pt",
        help="配置输出路径 (默认: configs/mixed_precision_config.pt)"
    )
    output_group.add_argument(
        '--results_dir', type=str, default="results",
        help="结果输出目录 (默认: results)"
    )
    
    args = parser.parse_args()
    
    # 自动检测设备
    if args.device is None:
        args.device = get_device()
    
    # ==================== 打印配置 ====================
    print("\n" + "="*70)
    print("🚀 混合精度 PTQ (支持任意 transformers LLM)")
    print("="*70)
    print(f"  模型: {args.model_id}")
    print(f"  设备: {args.device}")
    print(f"  搜索权重: {'是 W' + str(args.w_bit_options) if args.search_weight else '否 (固定 W' + str(args.w_bits) + ')'}")
    print(f"  激活位宽选项: A{args.a_bit_options}")
    print(f"  目标压缩比: {args.target_compression:.0%}")
    print(f"  GA 种群/代数: {args.ga_pop}/{args.ga_gen}")
    print("="*70 + "\n")
    
    # ==================== 1. 加载模型 ====================
    model, tokenizer = load_model(args.model_id, args.device)
    
    # ==================== 2. 获取需要量化的层 ====================
    all_layers = get_linear_layers(model)
    
    if args.n_layers is not None:
        layers_to_quantize = all_layers[:args.n_layers]
    else:
        layers_to_quantize = all_layers
    
    n_layers = len(layers_to_quantize)
    print(f"\n📊 待量化层数: {n_layers}")
    
    if n_layers == 0:
        print("❌ 未找到需要量化的层！请检查模型架构。")
        return
    
    # 显示层名示例
    print("   示例层名:")
    for name, _ in layers_to_quantize[:3]:
        print(f"     - {name}")
    if n_layers > 3:
        print(f"     ... 还有 {n_layers - 3} 层")
    
    # ==================== 3. 敏感度分析 ====================
    print("\n" + "="*70)
    print("📈 Step 1: 敏感度分析")
    print("="*70)
    
    sensitivities = {}
    
    # 确定要测试的权重位宽
    if args.search_weight:
        w_options = args.w_bit_options
        print(f"   测试所有 W+A 组合: W{w_options} × A{args.a_bit_options}")
    else:
        w_options = [args.w_bits]
        print(f"   固定权重 W{args.w_bits}，测试激活: A{args.a_bit_options}")
    
    n_combinations = len(w_options) * len(args.a_bit_options)
    print(f"   每层测试 {n_combinations} 种组合\n")
    
    for idx, (name, layer) in enumerate(tqdm(layers_to_quantize, desc="敏感度分析")):
        # 创建校准输入
        mock_input = create_mock_input(
            layer, batch_size=2, seq_len=128,
            device=layer.weight.device, dtype=layer.weight.dtype
        )
        
        # 分析敏感度
        sens = analyze_layer_sensitivity(
            layer, mock_input,
            w_options, args.a_bit_options,
            test_all=args.test_all_combinations
        )
        sensitivities[name] = sens
        
        # 打印部分结果
        if idx < 2 or idx == n_layers - 1:
            best_key = min(sens, key=sens.get)
            worst_key = max(sens, key=sens.get)
            print(f"   {name[:50]:50s}")
            print(f"      最佳: W{best_key[0]}A{best_key[1]}={sens[best_key]:.6f}")
            print(f"      最差: W{worst_key[0]}A{worst_key[1]}={sens[worst_key]:.6f}")
    
    # ==================== 4. 遗传算法优化 ====================
    print("\n" + "="*70)
    print("🧬 Step 2: 遗传算法全局优化")
    print("="*70)
    
    if args.search_weight:
        # 同时搜索权重和激活位宽
        ga = FullMixedPrecisionGA(
            n_layers=n_layers,
            w_bit_options=args.w_bit_options,
            a_bit_options=args.a_bit_options,
            population_size=args.ga_pop,
            n_generations=args.ga_gen,
            mutation_rate=0.15,
            elite_ratio=0.1
        )
        layer_names = [name for name, _ in layers_to_quantize]
        ga.set_sensitivities(sensitivities, layer_names)
        best_w_config, best_a_config = ga.optimize(target_compression=args.target_compression)
    else:
        # 固定权重，只搜索激活位宽
        ga = MixedPrecisionGA(
            n_layers=n_layers,
            population_size=args.ga_pop,
            n_generations=args.ga_gen,
            mutation_rate=0.12,
            elite_ratio=0.15,
            adaptive_mutation=True,
            weight_bit_options=args.w_bit_options,
            activation_bit_options=args.a_bit_options,
            search_weight=False,
            fixed_w_bits=args.w_bits
        )
        
        layer_names = [name for name, _ in layers_to_quantize]
        
        # 转换敏感度格式（从 {(w, a): mse} 到 {a: mse}）
        simple_sens = {}
        for name, sens in sensitivities.items():
            simple_sens[name] = {a: mse for (w, a), mse in sens.items()}
        
        ga.set_simple_sensitivities(simple_sens, layer_names)
        
        # 创建适应度函数
        fitness_func = create_fitness_function(layers_to_quantize, simple_sens)
        
        # 优化
        best_w_config, best_a_config = ga.optimize(fitness_func, target_compression=args.target_compression)
    
    # ==================== 5. 保存配置 ====================
    print("\n" + "="*70)
    print("💾 Step 3: 保存配置")
    print("="*70)
    
    # 保存量化配置
    extra_meta = {
        'w_bit_options': w_options,
        'a_bit_options': args.a_bit_options,
        'target_compression': args.target_compression,
        'ga_population': args.ga_pop,
        'ga_generations': args.ga_gen,
        'search_weight': args.search_weight
    }
    
    save_config(
        layers_to_quantize, 
        best_w_config, 
        best_a_config, 
        args.output,
        model_id=args.model_id,
        extra_meta=extra_meta
    )
    
    # 保存详细结果到 JSON
    avg_w = np.mean(best_w_config)
    avg_a = np.mean(best_a_config)
    final_compression = (avg_w + avg_a) / 32
    
    w_dist = {f'W{b}': int(np.sum(best_w_config == b)) for b in args.w_bit_options}
    a_dist = {f'A{b}': int(np.sum(best_a_config == b)) for b in args.a_bit_options}
    
    results = {
        'model_id': args.model_id,
        'timestamp': datetime.now().isoformat(),
        'config': {
            'search_weight': args.search_weight,
            'w_bit_options': w_options,
            'a_bit_options': args.a_bit_options,
            'target_compression': args.target_compression,
            'population_size': args.ga_pop,
            'n_generations': args.ga_gen
        },
        'results': {
            'total_layers': n_layers,
            'avg_w_bits': float(avg_w),
            'avg_a_bits': float(avg_a),
            'final_compression': float(final_compression),
            'w_distribution': w_dist,
            'a_distribution': a_dist
        },
        'layer_configs': [
            {
                'name': name,
                'w_bits': int(best_w_config[i]),
                'a_bits': int(best_a_config[i])
            }
            for i, (name, _) in enumerate(layers_to_quantize)
        ]
    }
    
    os.makedirs(args.results_dir, exist_ok=True)
    results_path = os.path.join(args.results_dir, "ptq_results.json")
    save_results_json(results, results_path)
    
    # ==================== 完成提示 ====================
    print("\n" + "="*70)
    print("✅ 混合精度 PTQ 完成!")
    print("="*70)
    print("\n📋 下一步操作:")
    print(f"  1. 测试模拟量化: python test_mixed_precision.py --config {args.output}")
    print(f"  2. 导出 GGUF:    python export_gguf_official.py --config {args.output}")
    print(f"  3. 对比测试:     python compare_real_quant.py")
    print()


if __name__ == "__main__":
    main()
