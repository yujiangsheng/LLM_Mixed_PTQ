# 📖 LLM Mixed PTQ 详细使用指南

**作者：Jiangsheng Yu**

本文档提供更详细的使用说明和示例。

---

## 目录

- [环境配置](#环境配置)
- [基础使用](#基础使用)
- [高级用法](#高级用法)
- [全层优化模式](#全层优化模式)
- [模型适配](#模型适配)
- [性能调优](#性能调优)
- [故障排除](#故障排除)
- [API 参考](#api-参考)

---

## 环境配置

### 1. Python 环境

推荐使用 Python 3.9+：

```bash
# 创建虚拟环境
python -m venv venv
source venv/bin/activate  # Linux/macOS
# venv\Scripts\activate   # Windows

# 安装依赖
pip install -r requirements.txt
```

### 2. 设备支持

| 设备 | 说明 | 推荐配置 |
|------|------|---------|
| **CUDA** | NVIDIA GPU | 16GB+ VRAM |
| **MPS** | Apple Silicon | M1/M2/M3 (16GB+ RAM) |
| **CPU** | 任意 x86/ARM | 32GB+ RAM |

### 3. llama.cpp 安装

```bash
# macOS (Metal 加速)
CMAKE_ARGS="-DLLAMA_METAL=on" pip install llama-cpp-python

# Linux (CUDA 加速)
CMAKE_ARGS="-DLLAMA_CUDA=on" pip install llama-cpp-python

# 仅 CPU
pip install llama-cpp-python
```

---

## 基础使用

### 最简单的使用方式

```bash
# 1. 运行混合精度 PTQ（自动检测设备）
python mixed_precision_ptq.py

# 2. 测试模拟量化效果
python test_mixed_precision.py

# 3. 导出 GGUF 格式
python export_gguf_official.py

# 4. 对比真实量化效果
python compare_real_quant.py
```

### 指定模型

```bash
# Qwen2.5 系列
python mixed_precision_ptq.py --model_id Qwen/Qwen2.5-7B-Instruct
python mixed_precision_ptq.py --model_id Qwen/Qwen2.5-14B-Instruct
python mixed_precision_ptq.py --model_id Qwen/Qwen2.5-0.5B

# LLaMA 系列
python mixed_precision_ptq.py --model_id meta-llama/Llama-2-7b-chat-hf
python mixed_precision_ptq.py --model_id meta-llama/Llama-3.1-8B-Instruct

# Mistral 系列
python mixed_precision_ptq.py --model_id mistralai/Mistral-7B-Instruct-v0.2

# ChatGLM 系列
python mixed_precision_ptq.py --model_id THUDM/chatglm3-6b

# 本地模型
python mixed_precision_ptq.py --model_id /path/to/local/model
```

---

## 高级用法

### 自定义量化配置

```bash
# 固定 W3，搜索 A4-A8
python mixed_precision_ptq.py \
    --model_id Qwen/Qwen2.5-7B-Instruct \
    --w_bits 3 \
    --a_bit_options 4 5 6 7 8 \
    --output my_config.pt

# 固定 W2，搜索 A3-A6（激进压缩）
python mixed_precision_ptq.py \
    --model_id Qwen/Qwen2.5-7B-Instruct \
    --w_bits 2 \
    --a_bit_options 3 4 5 6 \
    --target_compression 0.3

# 固定 W4，仅使用 A5-A8（保守压缩）
python mixed_precision_ptq.py \
    --model_id Qwen/Qwen2.5-7B-Instruct \
    --w_bits 4 \
    --a_bit_options 5 6 7 8 \
    --target_compression 0.6
```

### 遗传算法参数调优

```bash
# 小规模搜索（快速验证）
python mixed_precision_ptq.py \
    --ga_pop 20 \
    --ga_gen 15

# 中等规模搜索（推荐）
python mixed_precision_ptq.py \
    --ga_pop 30 \
    --ga_gen 25

# 大规模搜索（最优结果）
python mixed_precision_ptq.py \
    --ga_pop 50 \
    --ga_gen 50

# 超参数说明
# --ga_pop: 种群大小，越大搜索越全面
# --ga_gen: 迭代代数，越多收敛越好
# --mutation_rate: 变异率，默认 0.15
# --crossover_rate: 交叉率，默认 0.8
```

---

## 全层优化模式

本框架支持两种优化模式：

### 模式 1: 固定权重位宽（默认）

仅搜索激活位宽，权重使用固定位宽。

```bash
# W4 固定，搜索激活
python mixed_precision_ptq.py --w_bits 4
```

**适用场景**：
- 快速验证
- 内存受限环境
- 已知权重位宽需求

### 模式 2: 全层搜索（权重+激活）

同时搜索权重和激活位宽，获得最优配置。

```bash
# 同时搜索 W2/W3/W4 和 A2-A8
python mixed_precision_ptq.py --search_weight

# 自定义搜索空间
python mixed_precision_ptq.py \
    --search_weight \
    --w_bit_options 2 3 4 \
    --a_bit_options 4 5 6 7 8
```

**适用场景**：
- 追求最优压缩比
- 有充足计算资源
- 研究和实验

### 搜索空间对比

| 模式 | 权重 | 激活 | 搜索空间 | 典型耗时 |
|------|------|------|---------|---------|
| 固定 W4 | W4 | A4-A8 | 5^N | ~1h |
| 全搜索 | W2-W4 | A4-A8 | 15^N | ~3h |

其中 N 为可量化层数（如 Qwen2.5-7B 有 196 层）。

---

## 模型适配

### 自动适配

本框架自动检测并适配以下模型架构：

```python
# 自动检测列表
SUPPORTED_ARCHITECTURES = [
    'qwen', 'qwen2',      # Qwen/Qwen2 系列
    'llama',              # LLaMA/LLaMA2/LLaMA3
    'mistral',            # Mistral
    'chatglm',            # ChatGLM
    'phi',                # Phi-1/Phi-2
    'gemma',              # Gemma
    'falcon',             # Falcon
    'bloom',              # BLOOM
    'baichuan',           # Baichuan
    'gpt2',               # GPT-2
    'gptj',               # GPT-J
    'mpt',                # MPT
]
```

### 手动适配新模型

如果遇到不支持的模型，可以手动适配：

```python
# 在 mixed_precision_ptq.py 中添加

def get_linear_layers_custom(model):
    """自定义层检测函数"""
    layers = {}
    for name, module in model.named_modules():
        if isinstance(module, nn.Linear):
            # 跳过 embedding 和 lm_head
            if 'embed' not in name and 'lm_head' not in name:
                layers[name] = module
    return layers
```

---

## 性能调优

### 内存优化

```bash
# 减少校准样本
python mixed_precision_ptq.py \
    --n_calib 64  # 默认 128

# 减小序列长度
python mixed_precision_ptq.py \
    --seq_len 1024  # 默认 2048

# 使用 CPU 卸载
python mixed_precision_ptq.py \
    --device cpu \
    --load_in_8bit  # 8-bit 加载
```

### 速度优化

```bash
# 并行敏感度分析
python mixed_precision_ptq.py \
    --parallel_analysis

# 减少搜索空间
python mixed_precision_ptq.py \
    --a_bit_options 4 6 8  # 仅 3 个选项

# 早停策略
python mixed_precision_ptq.py \
    --early_stop 10  # 10 代无改进则停止
```

### 质量优化

```bash
# 增加校准样本
python mixed_precision_ptq.py \
    --n_calib 256

# 增加种群和代数
python mixed_precision_ptq.py \
    --ga_pop 50 \
    --ga_gen 50

# 使用自定义校准数据
python mixed_precision_ptq.py \
    --calib_data my_data.jsonl
```

---

## 故障排除

### 常见问题

#### 1. 内存不足 (OOM)

```bash
# 解决方案 1: 减少批次大小
python mixed_precision_ptq.py --batch_size 1

# 解决方案 2: 使用 CPU
python mixed_precision_ptq.py --device cpu

# 解决方案 3: 减少校准样本
python mixed_precision_ptq.py --n_calib 32
```

#### 2. MPS 设备问题

```bash
# 问题: MPS 不支持 float16
# 解决: 框架自动使用 float32

# 问题: MPS 内存不足
# 解决: 减少模型加载
python mixed_precision_ptq.py \
    --max_memory_mb 8000  # 限制内存使用
```

#### 3. GGUF 导出失败

```bash
# 问题: gguf 库未安装
pip install gguf

# 问题: 权重名称不匹配
# 解决: 检查 export_gguf_official.py 中的名称转换
```

#### 4. llama.cpp 推理失败

```bash
# 问题: 模型架构不支持
# 解决: 确保使用支持的架构

# 问题: token 不兼容
# 解决: 检查 tokenizer 配置
```

### 调试模式

```bash
# 启用详细日志
python mixed_precision_ptq.py --verbose

# 保存中间结果
python mixed_precision_ptq.py --save_intermediate

# 仅运行敏感度分析
python mixed_precision_ptq.py --only_analyze
```

---

## API 参考

### mixed_precision_ptq.py

主程序，执行混合精度 PTQ。

```python
# 核心函数
def analyze_layer_sensitivity(model, layer_name, layer, calib_data, a_bit_options)
    """分析单层敏感度，返回不同激活位宽下的 MSE"""

def run_genetic_algorithm(layers, sensitivity, ga_config)
    """运行遗传算法搜索最优配置"""

def apply_quantization(model, config)
    """应用量化配置到模型"""

def save_results_json(config, output_path)
    """保存结果为 JSON 格式"""
```

### genetic_optim.py

遗传算法优化器。

```python
class MixedPrecisionGA:
    """混合精度遗传算法优化器"""
    
    def __init__(self, layer_names, sensitivity, config):
        """初始化优化器"""
    
    def optimize(self, n_generations):
        """运行优化，返回最优配置"""

class LayerSensitivityAnalyzer:
    """层敏感度分析器"""
    
    def analyze(self, model, calib_data):
        """分析所有层的敏感度"""
```

### quant_utils.py

量化工具函数。

```python
def quantize_tensor(x, n_bits, symmetric=True, group_size=None):
    """量化张量（假量化）"""

class MixedPrecisionLinear(nn.Module):
    """混合精度线性层（带 SmoothQuant）"""
    
    def __init__(self, original, w_bits, a_bits, ...):
        """初始化混合精度层"""
    
    def forward(self, x):
        """前向传播（模拟量化）"""

def compute_compression_ratio(config):
    """计算压缩比"""
```

### data_utils.py

数据工具函数。

```python
def get_calib_dataset(data_path, tokenizer, n_samples, seq_len):
    """加载校准数据集"""

def create_mock_input(layer, batch_size, seq_len):
    """创建模拟输入"""

def create_calibration_inputs(model, tokenizer, prompts):
    """使用真实文本创建校准输入"""
```

---

## 示例：完整工作流

```bash
#!/bin/bash

# 1. 环境准备
pip install -r requirements.txt

# 2. 混合精度 PTQ
python mixed_precision_ptq.py \
    --model_id Qwen/Qwen2.5-7B-Instruct \
    --w_bits 4 \
    --a_bit_options 4 5 6 7 8 \
    --target_compression 0.5 \
    --ga_pop 30 \
    --ga_gen 25 \
    --output qwen_config.pt

# 3. 模拟量化测试
python test_mixed_precision.py \
    --model_id Qwen/Qwen2.5-7B-Instruct \
    --config qwen_config.pt

# 4. 导出 GGUF
python export_gguf_official.py \
    --model_id Qwen/Qwen2.5-7B-Instruct \
    --config qwen_config.pt \
    --output models/qwen2.5-7b-mixed.gguf

# 5. 真实量化对比
python compare_real_quant.py \
    --model_id Qwen/Qwen2.5-7B-Instruct \
    --mixed_path models/qwen2.5-7b-mixed.gguf

echo "✅ 完成！"
```

---

## 更新日志

### v2.1 (2026-01)

- ✅ 修复 GGUF 导出问题（使用支持的量化类型）
- ✅ 优化混合精度量化配置
- ✅ 实际测试压缩比达到 3.31x
- ✅ 完善中文文档和注释

### v2.0 (2024)

- ✅ 支持任意 transformers LLM
- ✅ 全层搜索模式（W+A 同时优化）
- ✅ 完善中文文档
- ✅ 优化代码架构

### v1.0

- 初始版本
- Qwen 模型支持
- 基础 PTQ 功能

---

## 👤 作者与维护者

**Jiangsheng Yu**

如有问题或建议，欢迎提交 Issue 或 Pull Request。
