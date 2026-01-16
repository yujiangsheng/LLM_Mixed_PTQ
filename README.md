# 🚀 LLM 混合精度 PTQ (Mixed-Precision Post-Training Quantization)

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.9+-blue.svg" alt="Python">
  <img src="https://img.shields.io/badge/PyTorch-2.0+-ee4c2c.svg" alt="PyTorch">
  <img src="https://img.shields.io/badge/License-MIT-green.svg" alt="License">
  <img src="https://img.shields.io/badge/Platform-macOS%20|%20Linux%20|%20Windows-lightgrey.svg" alt="Platform">
</p>

<p align="center">
  <b>基于遗传算法的混合精度后训练量化框架</b><br>
  支持任意 transformers 开源 LLM！<br><br>
  <b>作者：Jiangsheng Yu</b>
</p>

---

## 📖 目录

- [项目概述](#-项目概述)
- [核心特性](#-核心特性)
- [量化策略详解](#-量化策略详解)
- [快速开始](#-快速开始)
- [完整工作流程](#-完整工作流程)
- [支持的模型](#-支持的模型)
- [命令行参数](#-命令行参数)
- [技术原理](#-技术原理)
- [常见问题](#-常见问题)

---

## 🎯 项目概述

本项目实现了一个完整的混合精度量化工作流，通过遗传算法为 LLM 的每一层自动搜索最优量化配置。

**支持任意 transformers 开源 LLM！** 包括但不限于：Qwen、LLaMA、Mistral、ChatGLM、Phi、Gemma 等。

### 工作流程图

```
┌─────────────────────────────────────────────────────────────────────────┐
│                    混合精度量化完整工作流                                 │
├─────────────────────────────────────────────────────────────────────────┤
│                                                                         │
│  ┌──────────┐    ┌──────────┐    ┌──────────┐    ┌──────────┐          │
│  │ 1.加载   │───▶│ 2.敏感度 │───▶│ 3.遗传   │───▶│ 4.导出   │          │
│  │ 预训练   │    │ 分析     │    │ 算法优化 │    │ GGUF     │          │
│  │ 模型     │    │          │    │ 搜索配置 │    │ 格式     │          │
│  └──────────┘    └──────────┘    └──────────┘    └──────────┘          │
│       ↓               ↓               ↓               ↓                │
│  任意 LLM       每层 MSE 对比    最优位宽配置     真实量化模型          │
│                                                                         │
└─────────────────────────────────────────────────────────────────────────┘
```

---

## ✨ 核心特性

| 特性 | 说明 |
|------|------|
| 🌐 **通用模型支持** | 支持任意 transformers 兼容的开源 LLM |
| 🧬 **遗传算法优化** | 全局搜索最优配置，避免局部最优陷阱 |
| 🎯 **灵活混合精度** | W2/W3/W4 + A2/A3/A4/A5/A6/A7/A8 任意组合 |
| 🔧 **SmoothQuant 技术** | 激活值平滑，减少量化误差 |
| 📦 **GGUF 格式导出** | 完全兼容 llama.cpp 推理 |
| ⚡ **多设备支持** | CUDA / MPS (Apple Silicon) / CPU |
| 📊 **完整评估工具** | 速度、质量、内存全面对比 |

---

## 🔬 量化策略详解

### 灵活混合精度策略

```
┌─────────────────────────────────────────────────────────────────────┐
│  量化策略: W2/W3/W4 + A2-A8                                          │
├─────────────────────────────────────────────────────────────────────┤
│                                                                     │
│  【权重量化 - W2/W3/W4】                                             │
│  ┌─────────────────────────────────────────────────────────┐       │
│  │  • W2: 2-bit 量化 (最激进压缩)                          │       │
│  │  • W3: 3-bit 量化 (平衡压缩与精度)                      │       │
│  │  • W4: 4-bit 量化 (标准压缩)                            │       │
│  │  • 使用分组量化 (group_size=128) 保持精度               │       │
│  └─────────────────────────────────────────────────────────┘       │
│                                                                     │
│  【激活量化 - A2-A8】                                                │
│  ┌─────────────────────────────────────────────────────────┐       │
│  │  • A2/A3: 极低精度 (适用于不敏感层)                     │       │
│  │  • A4/A5: 中低精度 (适用于 FFN 中间层)                  │       │
│  │  • A6/A7: 中高精度 (适用于一般层)                       │       │
│  │  • A8:    高精度   (适用于敏感层、首尾层)               │       │
│  └─────────────────────────────────────────────────────────┘       │
│                                                                     │
└─────────────────────────────────────────────────────────────────────┘
```

### 敏感度分级

遗传算法会自动识别每层的敏感度，将层分为不同级别：

| 敏感度等级 | 推荐配置 | 典型层类型 |
|-----------|---------|-----------|
| 🔴 极高 | W4A8 | 第一层、最后几层、Attention Q/K |
| 🟠 高 | W4A6/W4A7 | Attention V/O、部分 FFN |
| 🟡 中 | W3A5/W4A5 | FFN 中间层 |
| 🟢 低 | W3A4/W2A4 | FFN down_proj |

---

## 🚀 快速开始

### 1. 安装依赖

```bash
# 基础依赖
pip install -r requirements.txt

# llama.cpp Python 绑定 (可选，用于真实量化推理)
# macOS (Metal):
CMAKE_ARGS="-DLLAMA_METAL=on" pip install llama-cpp-python

# Linux (CUDA):
CMAKE_ARGS="-DLLAMA_CUDA=on" pip install llama-cpp-python
```

### 2. 运行混合精度 PTQ

```bash
# 默认: Qwen2.5-7B，W4 固定，搜索激活位宽
python mixed_precision_ptq.py

# 指定模型
python mixed_precision_ptq.py --model_id meta-llama/Llama-2-7b-chat-hf

# 指定权重位宽
python mixed_precision_ptq.py --model_id Qwen/Qwen2.5-7B-Instruct --w_bits 3

# 同时搜索权重和激活位宽
python mixed_precision_ptq.py --search_weight

# 自定义激活位宽范围
python mixed_precision_ptq.py --a_bit_options 4 5 6 7 8
```

### 3. 测试模拟量化

```bash
python test_mixed_precision.py --model_id Qwen/Qwen2.5-7B-Instruct
```

### 4. 导出 GGUF

```bash
python export_gguf_official.py --model_id Qwen/Qwen2.5-7B-Instruct
```

### 5. 对比测试

```bash
python compare_real_quant.py --model_id Qwen/Qwen2.5-7B-Instruct
```

---

## 📋 完整工作流程

### Step 1: 敏感度分析 + 遗传算法优化

```bash
python mixed_precision_ptq.py \
    --model_id Qwen/Qwen2.5-7B-Instruct \
    --w_bits 4 \
    --a_bit_options 4 5 6 7 8 \
    --target_compression 0.5 \
    --ga_pop 30 \
    --ga_gen 25 \
    --output mixed_precision_config.pt
```

输出：
```
🚀 混合精度 PTQ (支持任意 transformers LLM)
======================================================================
  模型: Qwen/Qwen2.5-7B-Instruct
  设备: mps
  搜索权重: 否 (固定 W4)
  激活位宽选项: A[4, 5, 6, 7, 8]
  目标压缩比: 50%
======================================================================

📊 待量化层数: 196

📈 Step 1: 敏感度分析
======================================================================
  model.layers.0.self_attn.q_proj: A4=0.1234, A8=0.0012 -> 高敏感度
  model.layers.0.mlp.down_proj: A4=0.0234, A8=0.0123 -> 低敏感度
  ...

🧬 Step 2: 遗传算法优化
======================================================================
  第 1代: 分数=-1.2345, 压缩=52%, W4, A(低/中/高)=45/89/62
  第 2代: 分数=-1.1234, 压缩=51%, W4, A(低/中/高)=50/85/61
  ...
  第25代: 分数=-0.8765, 压缩=50%, W4, A(低/中/高)=65/78/53

💾 Step 3: 保存配置
======================================================================
  权重位宽分布:
    W4: 196 层 (100.0%)
  
  激活位宽分布:
    A4:  65 层 (33.2%)
    A5:  43 层 (21.9%)
    A6:  35 层 (17.9%)
    A7:  30 层 (15.3%)
    A8:  23 层 (11.7%)

✅ 配置已保存: mixed_precision_config.pt
```

### Step 2: 导出 GGUF

```bash
python export_gguf_official.py \
    --model_id Qwen/Qwen2.5-7B-Instruct \
    --config mixed_precision_config.pt \
    --output models/qwen2.5-7b-mixed.gguf
```

### Step 3: 对比测试

```bash
python compare_real_quant.py \
    --model_id Qwen/Qwen2.5-7B-Instruct \
    --q4km_path models/Qwen2.5-7B-Instruct-Q4_K_M.gguf \
    --mixed_path models/qwen2.5-7b-mixed.gguf
```

输出（实际测试结果）：
```
📊 测试总结
======================================================================
┌────────────────────────┬────────────┬──────────┬────────────┐
│ 模型                   │ 内存       │ 总耗时   │ 平均速度   │
├────────────────────────┼────────────┼──────────┼────────────┤
│ Q4_K_M (4-bit)         │ ~4.7 GB    │   2.93s  │  76.0 tok/s│
│ 混合精度量化           │ ~4.6 GB    │   2.86s  │  79.7 tok/s│
└────────────────────────┴────────────┴──────────┴────────────┘

✅ 混合精度量化结果:
   - 原始大小: 15.23 GB (FP16)
   - 压缩后: 4.60 GB
   - 压缩比: 3.31x
```

---

## 🤖 支持的模型

本框架支持任意 transformers 兼容的开源 LLM：

| 模型系列 | 示例 | 状态 |
|---------|------|------|
| **Qwen/Qwen2** | Qwen/Qwen2.5-7B-Instruct | ✅ 完全支持 |
| **LLaMA** | meta-llama/Llama-2-7b-chat-hf | ✅ 完全支持 |
| **Mistral** | mistralai/Mistral-7B-Instruct-v0.2 | ✅ 完全支持 |
| **ChatGLM** | THUDM/chatglm3-6b | ✅ 完全支持 |
| **Phi** | microsoft/phi-2 | ✅ 完全支持 |
| **Gemma** | google/gemma-7b-it | ✅ 完全支持 |
| **Baichuan** | baichuan-inc/Baichuan2-7B-Chat | ✅ 完全支持 |
| **其他** | 任意 transformers 模型 | ✅ 自动适配 |

---

## ⚙️ 命令行参数

### mixed_precision_ptq.py

| 参数 | 说明 | 默认值 |
|------|------|--------|
| `--model_id` | HuggingFace 模型 ID | Qwen/Qwen2.5-7B-Instruct |
| `--device` | 设备 (cuda/mps/cpu) | 自动检测 |
| `--w_bits` | 固定权重位宽 | 4 |
| `--search_weight` | 是否搜索权重位宽 | False |
| `--a_bit_options` | 激活位宽选项 | 2 3 4 5 6 7 8 |
| `--target_compression` | 目标压缩比 | 0.5 |
| `--ga_pop` | GA 种群大小 | 30 |
| `--ga_gen` | GA 迭代代数 | 25 |
| `--output` | 配置输出路径 | mixed_precision_config.pt |

### export_gguf_official.py

| 参数 | 说明 | 默认值 |
|------|------|--------|
| `--model_id` | HuggingFace 模型 ID | Qwen/Qwen2.5-7B-Instruct |
| `--config` | 量化配置文件 | mixed_precision_config.pt |
| `--output` | GGUF 输出路径 | 自动生成 |
| `--default_w_bits` | 默认权重位宽 | 4 |

### compare_real_quant.py

| 参数 | 说明 | 默认值 |
|------|------|--------|
| `--model_id` | HuggingFace 模型 ID | Qwen/Qwen2.5-7B-Instruct |
| `--q4km_path` | Q4_K_M GGUF 路径 | 自动搜索 |
| `--mixed_path` | 混合精度 GGUF 路径 | 自动搜索 |
| `--skip_original` | 跳过原始模型 | False |
| `--max_tokens` | 最大生成 token | 200 |

---

## 🔧 技术原理

### 1. 模拟量化 (Fake Quantization)

```python
# 对称量化 (权重)
scale = max|x| / (2^(n-1) - 1)
x_q = round(x / scale)
x_deq = x_q * scale

# 非对称量化 (激活)
scale = (max - min) / (2^n - 1)
zero_point = round(-min / scale)
x_q = round(x / scale + zero_point)
x_deq = (x_q - zero_point) * scale
```

### 2. SmoothQuant

将激活值的量化难度转移到权重：

```python
s = (act_max^α) / (weight_max^(1-α))
x_smooth = x / s
w_smooth = w * s
```

### 3. 遗传算法

- **编码**: 每层的位宽配置作为基因
- **适应度**: -MSE（最小化量化误差）
- **选择**: 锦标赛选择
- **交叉**: 两点交叉 + 均匀交叉
- **变异**: 自适应变异率

---

## ❓ 常见问题

### Q: 如何选择目标压缩比？

A: 
- 0.3-0.4: 激进压缩，可能有明显精度损失
- 0.4-0.5: 平衡压缩，推荐大多数场景
- 0.5-0.6: 保守压缩，精度损失较小

### Q: 搜索权重位宽 vs 固定权重位宽？

A:
- 固定权重 (`--w_bits 4`): 搜索更快，配置更稳定
- 搜索权重 (`--search_weight`): 可能找到更优配置，但搜索时间更长

### Q: 如何处理内存不足？

A:
- 使用 `--skip_original` 跳过原始模型加载
- 减少 `--ga_pop` 种群大小
- 使用 `--n_layers` 限制量化层数

---

## 📚 参考文献

- [SmoothQuant](https://arxiv.org/abs/2211.10438): Accurate and Efficient Post-Training Quantization for Large Language Models
- [GPTQ](https://arxiv.org/abs/2210.17323): Accurate Post-Training Quantization for Generative Pre-trained Transformers
- [AWQ](https://arxiv.org/abs/2306.00978): Activation-aware Weight Quantization
- [llama.cpp](https://github.com/ggerganov/llama.cpp): LLM inference in C/C++

---

## � 作者与维护者

**Jiangsheng Yu**

- GitHub: [@jiangshengyu](https://github.com/jiangshengyu)
- 如有问题或建议，欢迎提交 Issue 或 Pull Request

---

## 📄 许可证

MIT License

Copyright (c) 2024-2026 Jiangsheng Yu

---

## 🙏 致谢

感谢以下开源项目的贡献：

- [Hugging Face Transformers](https://github.com/huggingface/transformers)
- [llama.cpp](https://github.com/ggerganov/llama.cpp)
- [gguf](https://github.com/ggerganov/ggml)
