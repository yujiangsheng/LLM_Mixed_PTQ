#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
遗传算法优化器 (Genetic Algorithm Optimizer)
==========================================

🎯 功能概述:
    用于搜索最优的混合精度量化配置。
    支持同时搜索权重位宽和激活位宽，或固定权重只搜索激活位宽。

🔧 支持的配置空间:
    - 权重: W2/W3/W4 (2/3/4-bit 对称量化)
    - 激活: A2/A3/A4/A5/A6/A7/A8 (非对称量化)

🧬 核心思想:
    - 将每层的位宽配置 (w_bits, a_bits) 视为基因
    - 通过进化选择找到最优配置
    - 目标: 最小化量化误差 + 满足压缩率约束

📋 主要类:
    - MixedPrecisionGA: 遗传算法主类（支持只搜索激活或同时搜索权重激活）
    - LayerSensitivityAnalyzer: 层敏感度分析器

📖 使用示例:
    >>> # 固定权重 W4，搜索激活位宽
    >>> ga = MixedPrecisionGA(n_layers=196, search_weight=False, fixed_w_bits=4)
    >>> best_w, best_a = ga.optimize(fitness_func, target_compression=0.5)
    
    >>> # 同时搜索权重和激活位宽
    >>> ga = MixedPrecisionGA(n_layers=196, search_weight=True)
    >>> best_w, best_a = ga.optimize(fitness_func, target_compression=0.35)

作者: Jiangsheng Yu
版本: 2.1
"""

import numpy as np
from typing import Callable, Dict, List, Optional, Tuple, Union
import torch


class MixedPrecisionGA:
    """
    混合精度遗传算法优化器
    
    搜索最优的逐层量化配置，支持灵活的权重和激活位宽组合。
    
    🔧 搜索空间:
        - 权重: W2/W3/W4
        - 激活: A2/A3/A4/A5/A6/A7/A8
    
    🧬 核心特点:
        - 智能初始化: 多策略种群初始化确保多样性
        - 关键层保护: 首尾层自动使用较高位宽
        - 敏感度感知: 高敏感层降低变异率
        - 自适应变异: 根据收敛情况动态调整变异率
        - 早停机制: 防止过拟合和无效计算
    
    Args:
        n_layers: 待优化的层数
        population_size: 种群大小（推荐 30-50）
        n_generations: 迭代代数（推荐 25-50）
        mutation_rate: 初始变异率 (默认 0.12)
        elite_ratio: 精英保留比例 (默认 0.15)
        adaptive_mutation: 是否启用自适应变异 (默认 True)
        weight_bit_options: 权重位宽选项列表 (默认 [2,3,4])
        activation_bit_options: 激活位宽选项列表 (默认 [2,3,4,5,6,7,8])
        search_weight: 是否同时搜索权重位宽 (默认 False)
        fixed_w_bits: 固定的权重位宽 (仅当 search_weight=False 时使用)
    
    示例:
        >>> # 搜索激活位宽（权重固定 W4）
        >>> ga = MixedPrecisionGA(n_layers=196, search_weight=False, fixed_w_bits=4)
        >>> best_config = ga.optimize(fitness_func, target_compression=0.5)
        
        >>> # 同时搜索权重和激活位宽
        >>> ga = MixedPrecisionGA(n_layers=196, search_weight=True)
        >>> best_config = ga.optimize(fitness_func, target_compression=0.3)
    """
    
    def __init__(
        self, 
        n_layers: int, 
        population_size: int = 30,
        n_generations: int = 25, 
        mutation_rate: float = 0.12,
        elite_ratio: float = 0.15, 
        adaptive_mutation: bool = True,
        weight_bit_options: List[int] = None,
        activation_bit_options: List[int] = None,
        search_weight: bool = False,
        fixed_w_bits: int = 4
    ):
        """初始化遗传算法优化器"""
        self.n_layers = n_layers
        self.pop_size = population_size
        self.n_generations = n_generations
        self.mutation_rate = mutation_rate
        self.initial_mutation_rate = mutation_rate
        self.elite_ratio = elite_ratio
        self.adaptive_mutation = adaptive_mutation
        
        # 位宽选项配置
        self.w_bit_options = weight_bit_options or [2, 3, 4]
        self.a_bit_options = activation_bit_options or [2, 3, 4, 5, 6, 7, 8]
        
        # 搜索模式
        self.search_weight = search_weight
        self.fixed_w_bits = fixed_w_bits
        
        # 层敏感度信息（由外部设置）
        self.layer_weights: Optional[np.ndarray] = None
        self.layer_sensitivity_matrix: Optional[np.ndarray] = None  # [n_layers, n_w_bits, n_a_bits]
        self.layer_names: Optional[List[str]] = None
        
        # 收敛追踪
        self.stagnation_counter = 0
        self.best_score_history = []
        
        # 基线配置（用于计算压缩比）
        self.baseline_w_bits = 16  # FP16
        self.baseline_a_bits = 16
    
    def set_layer_sensitivities(
        self, 
        sensitivities: Dict[str, Dict[Tuple[int, int], float]],
        layer_names: List[str]
    ):
        """
        设置层敏感度信息，用于智能初始化和加权变异
        
        根据敏感度计算每层的权重，用于：
          - 智能初始化种群
          - 调整变异率（高敏感层降低变异率）
          - 首尾关键层保护
        
        Args:
            sensitivities: {layer_name: {(w_bits, a_bits): mse, ...}}
            layer_names: 按顺序排列的层名列表
        """
        n = len(layer_names)
        self.layer_names = layer_names
        self.layer_weights = np.ones(n)
        
        # 构建敏感度矩阵 [n_layers, n_w_bits, n_a_bits]
        n_w = len(self.w_bit_options)
        n_a = len(self.a_bit_options)
        self.layer_sensitivity_matrix = np.zeros((n, n_w, n_a))
        
        # 填充敏感度矩阵
        for i, name in enumerate(layer_names):
            sens = sensitivities.get(name, {})
            for wi, w in enumerate(self.w_bit_options):
                for ai, a in enumerate(self.a_bit_options):
                    # 如果有精确的敏感度值，使用它
                    if (w, a) in sens:
                        self.layer_sensitivity_matrix[i, wi, ai] = sens[(w, a)]
                    else:
                        # 估算：假设敏感度与位宽成反比
                        # 找到最接近的已知配置
                        known_mse = 0.1
                        for (kw, ka), mse in sens.items():
                            if abs(kw - w) + abs(ka - a) < 2:
                                known_mse = mse
                                break
                        # 简单估算
                        factor = (8 / max(a, 2)) * (4 / max(w, 2))
                        self.layer_sensitivity_matrix[i, wi, ai] = known_mse * factor
        
        # 计算层权重（基于敏感度范围）
        ratios = []
        for i in range(n):
            min_sens = self.layer_sensitivity_matrix[i].min()
            max_sens = self.layer_sensitivity_matrix[i].max()
            ratio = max_sens / max(min_sens, 1e-8)
            ratios.append(ratio)
        
        ratios = np.array(ratios)
        log_ratios = np.log1p(ratios)
        
        # 归一化到 [0.5, 2.0] 范围
        if log_ratios.max() > log_ratios.min():
            normalized = (log_ratios - log_ratios.min()) / (log_ratios.max() - log_ratios.min())
            self.layer_weights = 0.5 + 1.5 * normalized
        
        print(f"  敏感度比例范围: {ratios.min():.2f} - {ratios.max():.2f}")
        print(f"  搜索空间: W{self.w_bit_options} x A{self.a_bit_options}")
    
    def set_simple_sensitivities(
        self,
        sensitivities: Dict[str, Dict[int, float]],
        layer_names: List[str]
    ):
        """
        设置简单敏感度信息（仅激活位宽，向后兼容旧格式）
        
        当 search_weight=False 时使用此方法。
        
        Args:
            sensitivities: {layer_name: {a_bits: mse, ...}}
            layer_names: 按顺序排列的层名列表
        """
        # 转换为新格式：{(fixed_w_bits, a_bits): mse}
        new_sens = {}
        for name, a_sens in sensitivities.items():
            new_sens[name] = {}
            for a_bits, mse in a_sens.items():
                new_sens[name][(self.fixed_w_bits, a_bits)] = mse
        
        self.set_layer_sensitivities(new_sens, layer_names)
    
    def _encode_individual(self, w_config: np.ndarray, a_config: np.ndarray) -> np.ndarray:
        """
        将 (w_bits, a_bits) 配置编码为个体
        
        Args:
            w_config: 权重位宽数组
            a_config: 激活位宽数组
        
        Returns:
            编码后的个体数组
        """
        if self.search_weight:
            return np.column_stack([w_config, a_config])
        else:
            return a_config
    
    def _decode_individual(self, individual: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        将个体解码为 (w_bits, a_bits) 配置
        
        Args:
            individual: 编码的个体数组
        
        Returns:
            Tuple[np.ndarray, np.ndarray]: (权重配置, 激活配置)
        """
        if self.search_weight:
            return individual[:, 0], individual[:, 1]
        else:
            return np.full(self.n_layers, self.fixed_w_bits), individual
    
    def initialize_population(self) -> List[np.ndarray]:
        """
        智能初始化种群
        
        采用多策略初始化，确保种群多样性：
          - 20% 激进压缩策略（低位宽）
          - 20% 保守高质量策略（高位宽）
          - 20% 中间平衡策略
          - 40% 完全随机
        
        所有策略都会对首尾关键层进行保护（使用较高位宽）。
        
        Returns:
            List[np.ndarray]: 种群列表
        """
        population = []
        
        for i in range(self.pop_size):
            if self.search_weight:
                # 同时搜索权重和激活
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
                    # 策略3: 中间平衡
                    w_bits = np.random.choice(self.w_bit_options, self.n_layers)
                    a_bits = np.random.choice(self.a_bit_options[2:5], self.n_layers)
                else:
                    # 策略4: 完全随机
                    w_bits = np.random.choice(self.w_bit_options, self.n_layers)
                    a_bits = np.random.choice(self.a_bit_options, self.n_layers)
                
                # 首尾关键层保护
                n_edge = min(7, max(3, self.n_layers // 10))
                edge_indices = list(range(n_edge)) + list(range(self.n_layers - n_edge, self.n_layers))
                for j in edge_indices:
                    w_bits[j] = np.random.choice(self.w_bit_options[-2:])
                    a_bits[j] = np.random.choice(self.a_bit_options[-3:])
                
                individual[:, 0] = w_bits
                individual[:, 1] = a_bits
            else:
                # 仅搜索激活位宽
                if i < self.pop_size // 4:
                    individual = np.random.choice(self.a_bit_options[:3], self.n_layers)
                elif i < self.pop_size // 2:
                    individual = np.random.choice(self.a_bit_options[-3:], self.n_layers)
                elif i < 3 * self.pop_size // 4:
                    individual = np.random.choice(self.a_bit_options[2:5], self.n_layers)
                else:
                    individual = np.random.choice(self.a_bit_options, self.n_layers)
                
                # 首尾关键层保护
                n_edge = min(7, max(3, self.n_layers // 10))
                edge_indices = list(range(n_edge)) + list(range(self.n_layers - n_edge, self.n_layers))
                for j in edge_indices:
                    individual[j] = np.random.choice(self.a_bit_options[-3:])
            
            population.append(individual)
        
        return population
    
    def compute_compression_ratio(self, individual: np.ndarray) -> float:
        """
        计算压缩比
        
        压缩比 = (平均权重位宽 + 平均激活位宽) / (基线权重 + 基线激活)
        
        Args:
            individual: 编码的个体
        
        Returns:
            float: 压缩比（0-1 之间，越小压缩越激进）
        """
        w_config, a_config = self._decode_individual(individual)
        avg_w = np.mean(w_config)
        avg_a = np.mean(a_config)
        return (avg_w + avg_a) / (self.baseline_w_bits + self.baseline_a_bits)
    
    def crossover(self, parent1: np.ndarray, parent2: np.ndarray) -> np.ndarray:
        """
        交叉操作
        
        随机选择两点交叉（60% 概率）或均匀交叉（40% 概率）。
        
        Args:
            parent1, parent2: 父代个体
        
        Returns:
            np.ndarray: 子代个体
        """
        if self.search_weight:
            # 2D 交叉（同时处理权重和激活）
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
        else:
            # 1D 交叉（仅激活位宽）
            if np.random.rand() < 0.6:
                points = sorted(np.random.choice(range(1, self.n_layers), 2, replace=False))
                child = np.concatenate([
                    parent1[:points[0]],
                    parent2[points[0]:points[1]],
                    parent1[points[1]:]
                ])
            else:
                mask = np.random.rand(self.n_layers) < 0.5
                child = np.where(mask, parent1, parent2)
        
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
                if self.search_weight:
                    # 变异权重（30% 概率）
                    if np.random.rand() < 0.3:
                        individual[i, 0] = np.random.choice(self.w_bit_options)
                    # 变异激活（70% 概率）
                    if np.random.rand() < 0.7:
                        individual[i, 1] = np.random.choice(self.a_bit_options)
                else:
                    individual[i] = np.random.choice(self.a_bit_options)
        
        return individual
    
    def update_mutation_rate(self, improved: bool):
        """
        自适应调整变异率
        
        如果持续改进，降低变异率（精细搜索）。
        如果停滞，提高变异率（跳出局部最优）。
        
        Args:
            improved: 本代是否有改进
        """
        if not self.adaptive_mutation:
            return
        
        if improved:
            self.stagnation_counter = 0
            self.mutation_rate = max(0.05, self.mutation_rate * 0.95)
        else:
            self.stagnation_counter += 1
            if self.stagnation_counter >= 3:
                self.mutation_rate = min(0.3, self.mutation_rate * 1.5)
                self.stagnation_counter = 0
    
    def optimize(
        self, 
        fitness_func: Callable[[np.ndarray, np.ndarray], float],
        target_compression: float = 0.5
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        执行遗传算法优化
        
        Args:
            fitness_func: 适应度函数 (w_config, a_config) -> score
                          分数越高越好（通常为 -MSE）
            target_compression: 目标压缩比（相对于 FP16）
        
        Returns:
            Tuple[np.ndarray, np.ndarray]: (最优权重配置, 最优激活配置)
        """
        population = self.initialize_population()
        best_individual = None
        best_score = -float('inf')
        no_improve_count = 0
        n_elite = max(2, int(self.pop_size * self.elite_ratio))
        
        print(f"\n  🧬 遗传算法开始")
        print(f"     种群大小: {self.pop_size}, 代数: {self.n_generations}")
        print(f"     目标压缩比: {target_compression:.1%}")
        if self.search_weight:
            print(f"     搜索权重: W{self.w_bit_options}")
        else:
            print(f"     固定权重: W{self.fixed_w_bits}")
        print(f"     搜索激活: A{self.a_bit_options}")
        print()
        
        for gen in range(self.n_generations):
            # 计算适应度
            scores = []
            for indiv in population:
                w_config, a_config = self._decode_individual(indiv)
                quality = fitness_func(w_config, a_config)
                compression = self.compute_compression_ratio(indiv)
                
                # 压缩比惩罚/奖励
                if compression > target_compression:
                    # 超过目标，严重惩罚
                    penalty = ((compression - target_compression) * 20) ** 1.5
                else:
                    # 低于目标，轻微奖励
                    penalty = -((target_compression - compression) * 3)
                
                scores.append(quality - penalty)
            
            scores = np.array(scores)
            sorted_idx = np.argsort(scores)[::-1]
            
            # 检查改进
            current_best = scores[sorted_idx[0]]
            improved = current_best > best_score
            
            if improved:
                best_score = current_best
                best_individual = population[sorted_idx[0]].copy()
                no_improve_count = 0
            else:
                no_improve_count += 1
            
            self.update_mutation_rate(improved)
            self.best_score_history.append(best_score)
            
            # 早停检测
            if no_improve_count >= 12:
                print(f"  ⏹️ 早停: 连续{no_improve_count}代无改进")
                break
            
            # 精英保留
            elite = [population[i].copy() for i in sorted_idx[:n_elite]]
            
            # 锦标赛选择
            def tournament_select(k=3):
                candidates = np.random.choice(len(population), k, replace=False)
                winner = candidates[np.argmax([scores[c] for c in candidates])]
                return population[winner]
            
            # 生成新种群
            new_pop = elite[:]
            while len(new_pop) < self.pop_size:
                child = self.crossover(tournament_select(), tournament_select())
                child = self.mutate(child)
                new_pop.append(child)
            
            population = new_pop
            
            # 打印进度
            w_config, a_config = self._decode_individual(best_individual)
            compression = self.compute_compression_ratio(best_individual)
            
            # 统计位宽分布
            if self.search_weight:
                w_dist = {f'W{b}': int(np.sum(w_config == b)) for b in self.w_bit_options}
                w_str = ' '.join([f"{k}:{v}" for k, v in w_dist.items() if v > 0])
            else:
                w_str = f"W{self.fixed_w_bits}"
            
            # 简化激活分布显示（低/中/高位宽）
            a_low = int(np.sum(a_config <= 3))
            a_mid = int(np.sum((a_config > 3) & (a_config < 6)))
            a_high = int(np.sum(a_config >= 6))
            
            mut_dir = "↑" if self.mutation_rate > self.initial_mutation_rate else "↓"
            print(f"  第{gen+1:2d}代: 分数={best_score:.4f}, 压缩={compression:.1%}, "
                  f"{w_str}, A(低/中/高)={a_low}/{a_mid}/{a_high}, "
                  f"变异={self.mutation_rate:.3f}{mut_dir}")
        
        # 返回最优配置
        best_w, best_a = self._decode_individual(best_individual)
        
        # 打印最终配置统计
        print(f"\n  ✅ 优化完成")
        print(f"     最终变异率: {self.mutation_rate:.3f}")
        print(f"     收敛代数: {len(self.best_score_history)}")
        
        return best_w, best_a


class LayerSensitivityAnalyzer:
    """
    层敏感度分析器
    
    评估每层对不同量化位宽的敏感程度。
    敏感度通过计算量化前后输出的 MSE（均方误差）来衡量。
    
    🔧 支持的配置:
        - 权重: W2/W3/W4 (灵活配置)
        - 激活: A2/A3/A4/A5/A6/A7/A8
    
    📊 敏感度定义:
        敏感度 = MSE(量化输出, 原始输出)
        MSE 越大说明该层对量化越敏感，需要更高的位宽。
    
    Args:
        weight_bit_options: 权重位宽选项列表
        activation_bit_options: 激活位宽选项列表
    
    示例:
        >>> analyzer = LayerSensitivityAnalyzer()
        >>> sens = analyzer.analyze(layer, calib_input, quantize_tensor)
        >>> best_config = min(sens, key=sens.get)
    """
    
    def __init__(
        self, 
        weight_bit_options: List[int] = None,
        activation_bit_options: List[int] = None
    ):
        """初始化敏感度分析器"""
        self.w_bit_options = weight_bit_options or [2, 3, 4]
        self.a_bit_options = activation_bit_options or [2, 3, 4, 5, 6, 7, 8]
    
    def analyze(
        self, 
        layer, 
        calib_input: torch.Tensor, 
        quantize_fn: Callable,
        test_all_combinations: bool = False
    ) -> Dict[Tuple[int, int], float]:
        """
        分析单层敏感度（测试多种 W+A 组合）
        
        Args:
            layer: 待分析的线性层
            calib_input: 校准输入数据
            quantize_fn: 量化函数 (tensor, n_bits, group_size, sym) -> quantized_tensor
            test_all_combinations: True=测试所有组合，False=只测试关键组合
        
        Returns:
            Dict[Tuple[int, int], float]: {(w_bits, a_bits): mse, ...}
        """
        with torch.no_grad():
            original_output = layer(calib_input)
        
        sensitivity = {}
        w = layer.weight
        
        # 确定要测试的组合
        if test_all_combinations:
            combinations = [(wb, ab) for wb in self.w_bit_options for ab in self.a_bit_options]
        else:
            # 只测试关键组合以节省时间
            combinations = []
            for wb in self.w_bit_options:
                # 对每个权重位宽，测试几个典型激活位宽
                for ab in [min(self.a_bit_options), 4, 6, max(self.a_bit_options)]:
                    if ab in self.a_bit_options:
                        combinations.append((wb, ab))
        
        for w_bits, a_bits in combinations:
            # 权重量化（带裁剪减少 outlier 影响）
            limit = w.abs().amax() * 0.9
            w_clipped = torch.clamp(w, -limit, limit)
            w_q = quantize_fn(w_clipped, n_bits=w_bits, group_size=128, sym=True)
            
            # 激活量化
            x_q = quantize_fn(calib_input, n_bits=a_bits, group_size=-1, sym=False)
            
            # 计算量化输出
            with torch.no_grad():
                out_q = torch.nn.functional.linear(x_q, w_q, layer.bias)
            
            mse = torch.mean((out_q - original_output) ** 2).item()
            sensitivity[(w_bits, a_bits)] = mse
        
        return sensitivity
    
    def analyze_activation_only(
        self,
        layer,
        calib_input: torch.Tensor,
        quantize_fn: Callable,
        fixed_w_bits: int = 4
    ) -> Dict[int, float]:
        """
        仅分析激活量化敏感度（权重位宽固定）
        
        当只需要搜索激活位宽时使用此方法，比 analyze() 更快。
        
        Args:
            layer: 待分析的线性层
            calib_input: 校准输入数据
            quantize_fn: 量化函数
            fixed_w_bits: 固定的权重位宽
        
        Returns:
            Dict[int, float]: {a_bits: mse, ...}
        """
        with torch.no_grad():
            original_output = layer(calib_input)
        
        sensitivity = {}
        w = layer.weight
        
        # 固定权重量化
        limit = w.abs().amax() * 0.9
        w_clipped = torch.clamp(w, -limit, limit)
        w_q = quantize_fn(w_clipped, n_bits=fixed_w_bits, group_size=128, sym=True)
        
        for a_bits in self.a_bit_options:
            x_q = quantize_fn(calib_input, n_bits=a_bits, group_size=-1, sym=False)
            with torch.no_grad():
                out_q = torch.nn.functional.linear(x_q, w_q, layer.bias)
            mse = torch.mean((out_q - original_output) ** 2).item()
            sensitivity[a_bits] = mse
        
        return sensitivity
    
    def classify_sensitivity(
        self, 
        sensitivity: Dict[Union[int, Tuple[int, int]], float],
        is_edge_layer: bool = False
    ) -> str:
        """
        根据敏感度对层进行分类
        
        根据不同配置的 MSE 比例来判断敏感度等级。
        
        Args:
            sensitivity: 敏感度字典
            is_edge_layer: 是否是首尾边缘层
        
        Returns:
            str: 敏感度分类描述
        """
        if not sensitivity:
            return "未知"
        
        values = list(sensitivity.values())
        min_mse = min(values)
        max_mse = max(values)
        ratio = max_mse / max(min_mse, 1e-8)
        
        # 边缘层阈值更严格
        threshold = 3.0 if is_edge_layer else 5.0
        
        if ratio > threshold:
            return f"高敏感度 [比例:{ratio:.1f}x]"
        elif ratio > threshold / 2:
            return f"中敏感度 [比例:{ratio:.1f}x]"
        else:
            return f"低敏感度 [比例:{ratio:.1f}x]"


def create_fitness_function(
    layers_to_quantize: List[Tuple[str, torch.nn.Module]],
    sensitivities: Dict[str, Dict],
    layer_weights: Optional[np.ndarray] = None
) -> Callable[[np.ndarray, np.ndarray], float]:
    """
    创建遗传算法适应度函数
    
    适应度函数基于每层的敏感度信息，计算给定配置的总量化误差。
    
    Args:
        layers_to_quantize: [(layer_name, layer_module), ...] 待量化的层列表
        sensitivities: {layer_name: {(w_bits, a_bits): mse} 或 {a_bits: mse}}
        layer_weights: 可选的层权重数组，用于加权不同层的重要性
    
    Returns:
        Callable[[np.ndarray, np.ndarray], float]: 适应度函数
            输入: (w_config, a_config) 权重和激活配置数组
            输出: float 适应度分数（越高越好，通常为 -MSE）
    
    示例:
        >>> fitness = create_fitness_function(layers, sensitivities)
        >>> score = fitness(w_config, a_config)
    """
    n_layers = len(layers_to_quantize)
    
    # 计算层权重（如果未提供）
    if layer_weights is None:
        layer_weights = np.ones(n_layers)
        for i, (name, _) in enumerate(layers_to_quantize):
            sens = sensitivities.get(name, {})
            if sens:
                values = list(sens.values())
                ratio = max(values) / max(min(values), 1e-8)
                # 首尾层加权（这些层通常更重要）
                if i < n_layers // 10 or i >= n_layers - n_layers // 10:
                    ratio *= 1.5
                layer_weights[i] = np.log1p(ratio)
        
        # 归一化到 [0.5, 2.0] 范围
        if layer_weights.max() > layer_weights.min():
            layer_weights = 0.5 + 1.5 * (layer_weights - layer_weights.min()) / (layer_weights.max() - layer_weights.min())
    
    def fitness_function(w_config: np.ndarray, a_config: np.ndarray) -> float:
        """
        计算给定配置的适应度
        
        Args:
            w_config: 权重位宽配置数组
            a_config: 激活位宽配置数组
        
        Returns:
            float: 负 MSE 作为适应度（越高越好）
        """
        total_mse = 0
        for i, (name, _) in enumerate(layers_to_quantize):
            sens = sensitivities.get(name, {})
            w_bits = int(w_config[i])
            a_bits = int(a_config[i])
            
            # 查找对应的 MSE
            if (w_bits, a_bits) in sens:
                mse = sens[(w_bits, a_bits)]
            elif a_bits in sens:
                mse = sens[a_bits]
            else:
                # 估算：使用已知值的平均
                known_values = list(sens.values())
                mse = np.mean(known_values) if known_values else 0.1
            
            total_mse += mse * layer_weights[i]
        
        return -total_mse  # 负 MSE 作为适应度
    
    return fitness_function
