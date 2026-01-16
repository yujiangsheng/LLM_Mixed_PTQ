#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
校准数据工具 (Calibration Data Utilities)
========================================

🎯 功能概述:
    提供 PTQ 量化所需的校准数据处理工具。
    支持任意 transformers 开源 LLM！

📋 核心功能:
    - get_calib_dataset(): 加载校准数据集（WikiText-2 或自定义）
    - create_mock_input(): 为指定层创建模拟输入
    - create_calibration_inputs(): 使用真实文本创建校准输入
    - get_batch(): 将数据集按 batch 分批

📖 用途:
    - 收集激活值分布统计
    - 评估量化误差和层敏感度
    - 搜索最优量化配置

🔧 支持的模型:
    - Qwen/Qwen2 系列
    - LLaMA/LLaMA2/LLaMA3 系列
    - Mistral 系列
    - ChatGLM 系列
    - 以及任意 transformers 兼容模型

作者: Jiangsheng Yu
版本: 2.1
"""

import torch
from datasets import load_dataset
from transformers import AutoTokenizer
import random
from typing import List, Optional, Generator, Union


def get_calib_dataset(
    data_path: Optional[str] = None,
    tokenizer: Union[str, 'AutoTokenizer'] = "Qwen/Qwen2.5-7B-Instruct",
    n_samples: int = 512,
    seq_len: int = 2048,
    seed: int = 42
) -> List[torch.Tensor]:
    """
    加载校准数据集
    
    支持任意 transformers 模型的 tokenizer。
    默认使用 WikiText-2 数据集，也支持自定义数据文件。
    
    Args:
        data_path: 本地数据文件路径 (.json/.jsonl/.txt)
                   None 则使用 WikiText-2
        tokenizer: 分词器路径或已加载的 tokenizer 对象
        n_samples: 样本数量（推荐 128-512）
        seq_len: 序列长度（推荐 1024-2048）
        seed: 随机种子
    
    Returns:
        List[torch.Tensor]: 校准数据列表，每个元素 shape=[1, seq_len]
    
    示例:
        >>> # 使用 Qwen tokenizer 和 WikiText-2
        >>> dataset = get_calib_dataset(tokenizer="Qwen/Qwen2.5-7B-Instruct", n_samples=128)
        
        >>> # 使用 LLaMA tokenizer
        >>> dataset = get_calib_dataset(tokenizer="meta-llama/Llama-2-7b-chat-hf")
        
        >>> # 使用自定义数据文件
        >>> dataset = get_calib_dataset(data_path="my_data.jsonl", tokenizer="...")
    """
    random.seed(seed)
    
    # 加载分词器
    if isinstance(tokenizer, str):
        print(f"📝 加载分词器: {tokenizer}")
        tokenizer = AutoTokenizer.from_pretrained(tokenizer, trust_remote_code=True)
    
    # 确保有 pad_token
    if tokenizer.pad_token is None:
        if tokenizer.eos_token is not None:
            tokenizer.pad_token = tokenizer.eos_token
        else:
            tokenizer.add_special_tokens({'pad_token': '[PAD]'})
    
    # 加载数据
    if data_path:
        print(f"📂 加载本地数据: {data_path}")
        if data_path.endswith(('.json', '.jsonl')):
            data = load_dataset('json', data_files=data_path, split='train')
        else:
            data = load_dataset('text', data_files=data_path, split='train')
    else:
        print("📂 加载 WikiText-2...")
        try:
            data = load_dataset('wikitext', 'wikitext-2-v1', split='train')
        except Exception as e:
            print(f"   ⚠️ 无法加载 WikiText-2: {e}")
            print("   使用随机数据替代...")
            # 生成随机数据作为回退
            dataset = []
            for _ in range(n_samples):
                random_ids = torch.randint(0, tokenizer.vocab_size, (1, seq_len))
                dataset.append(random_ids)
            return dataset
    
    # 确定文本列名
    text_column = 'text'
    if text_column not in data.column_names:
        # 尝试其他常见列名
        for col in ['content', 'sentence', 'document', 'input']:
            if col in data.column_names:
                text_column = col
                break
    
    # 过滤短样本
    data = data.filter(lambda x: len(x[text_column]) > 50)
    print(f"   过滤后: {len(data)} 条")
    
    # 随机采样
    if len(data) > n_samples:
        indices = random.sample(range(len(data)), n_samples)
        data = data.select(indices)
    
    # 分词
    dataset = []
    for example in data:
        try:
            encodings = tokenizer(
                example[text_column],
                return_tensors='pt',
                max_length=seq_len,
                truncation=True,
                padding='max_length'
            )
            if encodings.input_ids.shape[1] >= 32:
                dataset.append(encodings.input_ids)
        except Exception:
            continue
    
    print(f"✅ 准备了 {len(dataset)} 个校准样本")
    return dataset


def get_batch(dataset: List[torch.Tensor], batch_size: int = 1) -> Generator:
    """
    按 batch 分批返回数据
    
    Args:
        dataset: 校准数据列表
        batch_size: 批次大小
    
    Yields:
        torch.Tensor: shape=[batch_size, seq_len]
    
    示例:
        >>> for batch in get_batch(dataset, batch_size=4):
        ...     outputs = model(batch)
    """
    for i in range(0, len(dataset), batch_size):
        batch = dataset[i:i + batch_size]
        if batch:
            yield torch.cat(batch, dim=0)


def create_mock_input(
    layer, 
    batch_size: int = 1, 
    seq_len: int = 128,
    device: Optional[Union[str, torch.device]] = None, 
    dtype: Optional[torch.dtype] = None
) -> torch.Tensor:
    """
    为指定层创建模拟输入（用于敏感度分析）
    
    自动从层的权重推断输入维度、设备和数据类型。
    这是一种快速创建校准输入的方法，适用于敏感度分析。
    
    Args:
        layer: nn.Linear 层
        batch_size: 批次大小
        seq_len: 序列长度
        device: 设备，None 则从层权重推断
        dtype: 数据类型，None 则从层权重推断
    
    Returns:
        torch.Tensor: shape=[batch_size, seq_len, in_features]
    
    示例:
        >>> mock_input = create_mock_input(layer, batch_size=2, seq_len=128)
        >>> output = layer(mock_input)
    """
    # 从层权重推断设备和数据类型
    if hasattr(layer, 'weight'):
        if device is None:
            device = layer.weight.device
        if dtype is None:
            dtype = layer.weight.dtype
    else:
        if device is None:
            device = 'cpu'
        if dtype is None:
            dtype = torch.float32
    
    in_features = layer.in_features
    
    return torch.randn(
        batch_size, seq_len, in_features,
        device=device, dtype=dtype
    )


def create_calibration_inputs(
    model,
    tokenizer,
    prompts: List[str] = None,
    n_samples: int = 32,
    max_length: int = 512,
    device: Optional[str] = None
) -> List[torch.Tensor]:
    """
    使用真实文本创建校准输入
    
    与 create_mock_input 不同，此函数使用真实的文本数据，
    生成的校准输入更接近实际使用场景。
    
    Args:
        model: 模型（用于推断设备）
        tokenizer: 分词器
        prompts: 提示文本列表，None 则使用默认提示
        n_samples: 样本数量
        max_length: 最大序列长度
        device: 设备，None 则从模型推断
    
    Returns:
        List[torch.Tensor]: 校准输入列表
    
    示例:
        >>> inputs = create_calibration_inputs(model, tokenizer, n_samples=32)
        >>> for inp in inputs:
        ...     outputs = model(inp)
    """
    if prompts is None:
        # 默认校准提示（涵盖多种主题）
        prompts = [
            "The capital of France is",
            "In mathematics, a prime number is",
            "The theory of relativity states that",
            "Machine learning is a subset of",
            "The Python programming language was",
            "Climate change refers to",
            "Quantum computing uses the principles of",
            "The human brain contains approximately",
            "人工智能的发展历程可以追溯到",
            "在自然语言处理领域，",
            "深度学习模型的训练需要",
            "大型语言模型的特点是",
        ]
    
    # 确保有足够样本
    while len(prompts) < n_samples:
        prompts = prompts * 2
    prompts = prompts[:n_samples]
    
    # 推断设备
    if device is None:
        device = next(model.parameters()).device
    
    # 确保有 pad_token
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    inputs = []
    for prompt in prompts:
        encodings = tokenizer(
            prompt,
            return_tensors='pt',
            max_length=max_length,
            truncation=True,
            padding='max_length'
        )
        inputs.append(encodings.input_ids.to(device))
    
    return inputs


def estimate_memory_requirement(
    num_params: int,
    dtype_bits: int = 16,
    batch_size: int = 1,
    seq_len: int = 2048,
    hidden_size: int = 4096
) -> float:
    """
    估算内存需求
    
    根据模型参数和推理配置，估算所需的 GPU/内存大小。
    
    Args:
        num_params: 参数数量（如 7e9 表示 7B）
        dtype_bits: 数据类型位数（FP16=16, FP32=32）
        batch_size: 批次大小
        seq_len: 序列长度
        hidden_size: 隐藏层大小
    
    Returns:
        float: 预估内存需求 (GB)
    
    示例:
        >>> # 估算 7B 模型 FP16 推理内存
        >>> mem = estimate_memory_requirement(7e9, dtype_bits=16)
        >>> print(f"预估内存: {mem:.1f} GB")
    """
    # 模型权重内存
    model_mem = num_params * dtype_bits / 8 / 1e9
    
    # 激活值内存（粗略估计：隐藏状态 * 层数 * 2）
    activation_mem = batch_size * seq_len * hidden_size * dtype_bits / 8 / 1e9 * 10
    
    return model_mem + activation_mem


def get_model_info(model) -> dict:
    """
    获取模型信息
    
    Args:
        model: transformers 模型
    
    Returns:
        dict: 模型信息，包含参数量、层数等
    """
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    # 尝试获取层数
    n_layers = 0
    if hasattr(model, 'config'):
        if hasattr(model.config, 'num_hidden_layers'):
            n_layers = model.config.num_hidden_layers
        elif hasattr(model.config, 'n_layer'):
            n_layers = model.config.n_layer
    
    return {
        'total_params': total_params,
        'total_params_b': total_params / 1e9,
        'trainable_params': trainable_params,
        'n_layers': n_layers,
        'dtype': str(next(model.parameters()).dtype),
        'device': str(next(model.parameters()).device)
    }
