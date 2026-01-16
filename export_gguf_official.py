"""
GGUF 格式导出工具 (GGUF Export Tool)
===================================

支持任意 transformers 开源 LLM！

使用官方 gguf 库将混合精度配置导出为 GGUF 格式，兼容 llama.cpp。

量化类型支持:
  - Python gguf 库支持: Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, F16, F32
  - 根据位宽自动选择最佳量化类型

支持的模型架构:
  - Qwen/Qwen2
  - LLaMA/LLaMA2/LLaMA3
  - Mistral
  - ChatGLM
  - Phi
  - Gemma
  等等

用法:
  python export_gguf_official.py --model_id Qwen/Qwen2.5-7B-Instruct
  python export_gguf_official.py --model_id meta-llama/Llama-2-7b-chat-hf --output models/llama2-mixed.gguf

作者: Jiangsheng Yu
版本: 2.1
"""

import torch
import numpy as np
import os
import argparse
import gc
import re
from tqdm import tqdm
from typing import Dict, Optional, Tuple
from transformers import AutoModelForCausalLM, AutoConfig, AutoTokenizer

try:
    import gguf
    from gguf import quants as gguf_quants
    GGUF_AVAILABLE = True
except ImportError:
    GGUF_AVAILABLE = False
    print("⚠️ gguf 库未安装，请运行: pip install gguf")


def get_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def detect_architecture(model_id: str, config) -> str:
    """
    检测模型架构
    
    Returns:
        GGUF 架构名称
    """
    arch_map = {
        'qwen2': 'qwen2',
        'qwen': 'qwen',
        'llama': 'llama',
        'mistral': 'llama',  # Mistral 使用 llama 架构
        'gemma': 'gemma',
        'phi': 'phi',
        'chatglm': 'chatglm',
        'falcon': 'falcon',
        'bloom': 'bloom',
        'gpt2': 'gpt2',
        'gptj': 'gptj',
        'mpt': 'mpt',
        'baichuan': 'baichuan',
    }
    
    model_id_lower = model_id.lower()
    
    for key, arch in arch_map.items():
        if key in model_id_lower:
            return arch
    
    # 从 config 推断
    if hasattr(config, 'model_type'):
        model_type = config.model_type.lower()
        if model_type in arch_map:
            return arch_map[model_type]
    
    return 'llama'  # 默认使用 llama


def get_quantization_type(w_bits: int, layer_name: str = "") -> 'gguf.GGMLQuantizationType':
    """
    根据位宽获取 GGUF 量化类型
    
    注意：Python gguf 库只支持基础量化类型，不支持 K-quant。
    支持的类型: Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, F16, F32
    
    W2 -> Q4_0 (最低支持的量化)
    W3 -> Q4_0
    W4 -> Q4_0
    W5 -> Q5_0
    W6 -> Q8_0 (Q6 不支持，向上取整)
    W8 -> Q8_0
    
    对于 down_proj 等敏感层，使用更高精度。
    """
    if not GGUF_AVAILABLE:
        raise ImportError("gguf 库未安装")
    
    # down_proj 层对精度敏感，使用更高位宽
    is_down_proj = any(x in layer_name.lower() for x in ['down_proj', 'ffn_down', 'c_proj'])
    
    if w_bits <= 4:
        # down_proj 用 Q5_0，其他用 Q4_0
        return gguf.GGMLQuantizationType.Q5_0 if is_down_proj else gguf.GGMLQuantizationType.Q4_0
    elif w_bits == 5:
        return gguf.GGMLQuantizationType.Q5_0
    elif w_bits == 6:
        return gguf.GGMLQuantizationType.Q8_0
    else:
        return gguf.GGMLQuantizationType.Q8_0


def quantize_tensor_gguf(weight: np.ndarray, qtype: 'gguf.GGMLQuantizationType') -> np.ndarray:
    """使用 gguf 库量化张量"""
    return gguf_quants.quantize(weight.astype(np.float32), qtype)


def convert_name_to_gguf(name: str, architecture: str) -> str:
    """
    将 HuggingFace 权重名转换为 GGUF 格式
    
    支持多种模型架构的命名转换
    """
    # 通用转换
    name = name.replace("model.", "")
    name = name.replace("transformer.", "")
    
    # 层编号转换
    name = name.replace("layers.", "blk.")
    name = name.replace("encoder.layers.", "blk.")
    name = name.replace("decoder.layers.", "blk.")
    name = name.replace("h.", "blk.")
    
    # Embedding
    if "embed_tokens" in name or "wte" in name:
        return "token_embd.weight"
    if "wpe" in name:
        return "position_embd.weight"
    
    # 输出层
    if name == "lm_head.weight" or name == "output.weight":
        return "output.weight"
    
    # 最终 LayerNorm
    if name in ["norm.weight", "ln_f.weight", "final_layernorm.weight"]:
        return "output_norm.weight"
    
    # Attention
    name = name.replace(".input_layernorm.weight", ".attn_norm.weight")
    name = name.replace(".ln_1.weight", ".attn_norm.weight")
    name = name.replace(".post_attention_layernorm.weight", ".ffn_norm.weight")
    name = name.replace(".ln_2.weight", ".ffn_norm.weight")
    
    name = name.replace(".self_attn.q_proj.weight", ".attn_q.weight")
    name = name.replace(".self_attn.k_proj.weight", ".attn_k.weight")
    name = name.replace(".self_attn.v_proj.weight", ".attn_v.weight")
    name = name.replace(".self_attn.o_proj.weight", ".attn_output.weight")
    
    # Bias
    name = name.replace(".self_attn.q_proj.bias", ".attn_q.bias")
    name = name.replace(".self_attn.k_proj.bias", ".attn_k.bias")
    name = name.replace(".self_attn.v_proj.bias", ".attn_v.bias")
    
    # FFN
    name = name.replace(".mlp.gate_proj.weight", ".ffn_gate.weight")
    name = name.replace(".mlp.up_proj.weight", ".ffn_up.weight")
    name = name.replace(".mlp.down_proj.weight", ".ffn_down.weight")
    
    # GPT-2 style FFN
    name = name.replace(".mlp.c_fc.weight", ".ffn_up.weight")
    name = name.replace(".mlp.c_proj.weight", ".ffn_down.weight")
    
    return name


def add_tokenizer_to_writer(writer, tokenizer, config, model_id: str):
    """添加 tokenizer 信息到 GGUF writer"""
    model_vocab_size = config.vocab_size
    tokenizer_vocab = tokenizer.get_vocab()
    tokenizer_vocab_size = len(tokenizer_vocab)
    
    tokens = [""] * model_vocab_size
    scores = [0.0] * model_vocab_size
    token_types = [gguf.TokenType.NORMAL] * model_vocab_size
    
    for token, idx in tokenizer_vocab.items():
        if idx < model_vocab_size:
            tokens[idx] = token
            scores[idx] = -float(idx)
    
    for i in range(tokenizer_vocab_size, model_vocab_size):
        tokens[i] = f"[PAD_{i}]"
        token_types[i] = gguf.TokenType.UNUSED
    
    # 设置特殊 token 类型
    if tokenizer.bos_token_id is not None and tokenizer.bos_token_id < model_vocab_size:
        token_types[tokenizer.bos_token_id] = gguf.TokenType.CONTROL
    if tokenizer.eos_token_id is not None and tokenizer.eos_token_id < model_vocab_size:
        token_types[tokenizer.eos_token_id] = gguf.TokenType.CONTROL
    if tokenizer.pad_token_id is not None and tokenizer.pad_token_id < model_vocab_size:
        token_types[tokenizer.pad_token_id] = gguf.TokenType.CONTROL
    
    # 确定 tokenizer 类型
    tokenizer_model = "gpt2"  # 默认
    if 'qwen' in model_id.lower():
        tokenizer_model = "gpt2"
    elif 'llama' in model_id.lower():
        tokenizer_model = "llama"
    elif 'mistral' in model_id.lower():
        tokenizer_model = "llama"
    
    writer.add_tokenizer_model(tokenizer_model)
    writer.add_add_bos_token(False)
    writer.add_add_eos_token(False)
    
    # 尝试添加 tokenizer pre
    try:
        if 'qwen' in model_id.lower():
            writer.add_tokenizer_pre("qwen2")
    except Exception:
        pass
    
    writer.add_token_list(tokens)
    writer.add_token_scores(scores)
    writer.add_token_types(token_types)
    
    if tokenizer.bos_token_id is not None:
        writer.add_bos_token_id(tokenizer.bos_token_id)
    if tokenizer.eos_token_id is not None:
        writer.add_eos_token_id(tokenizer.eos_token_id)
    if tokenizer.pad_token_id is not None:
        writer.add_pad_token_id(tokenizer.pad_token_id)
    
    if hasattr(tokenizer, 'chat_template') and tokenizer.chat_template:
        writer.add_chat_template(tokenizer.chat_template)
    
    # 添加 merges
    try:
        from huggingface_hub import hf_hub_download
        import json
        tokenizer_json = hf_hub_download(model_id, 'tokenizer.json')
        with open(tokenizer_json, 'r') as f:
            tj = json.load(f)
        if 'model' in tj and 'merges' in tj['model']:
            writer.add_token_merges(tj['model']['merges'])
            print(f"   添加了 {len(tj['model']['merges'])} 个 merges")
    except Exception as e:
        print(f"   ⚠️ 无法添加 merges: {e}")


def export_mixed_precision_gguf(
    model_id: str, 
    config_path: str, 
    output_path: str,
    default_w_bits: int = 4
):
    """
    导出混合精度 GGUF 模型
    
    Args:
        model_id: HuggingFace 模型 ID
        config_path: 量化配置文件路径
        output_path: 输出 GGUF 文件路径
        default_w_bits: 默认权重位宽（配置中未指定时使用）
    """
    if not GGUF_AVAILABLE:
        print("❌ gguf 库未安装，请运行: pip install gguf")
        return
    
    print("\n" + "="*70)
    print("🔧 混合精度 GGUF 导出")
    print("="*70)
    
    # 加载量化配置
    print(f"\n📄 加载配置: {config_path}")
    quant_config = torch.load(config_path, weights_only=False)
    
    # 统计位宽分布
    w_dist = {}
    a_dist = {}
    for name, params in quant_config.items():
        if name.startswith('_'):  # 跳过元数据
            continue
        w = params.get('w_bits', default_w_bits)
        a = params.get('a_bits', 8)
        w_dist[f'W{w}'] = w_dist.get(f'W{w}', 0) + 1
        a_dist[f'A{a}'] = a_dist.get(f'A{a}', 0) + 1
    
    print(f"   权重分布: {w_dist}")
    print(f"   激活分布: {a_dist}")
    
    # 加载模型配置
    print(f"\n📦 加载模型: {model_id}")
    hf_config = AutoConfig.from_pretrained(model_id, trust_remote_code=True)
    architecture = detect_architecture(model_id, hf_config)
    print(f"   架构: {architecture}")
    
    # 加载模型权重
    print("⏳ 加载权重...")
    model = AutoModelForCausalLM.from_pretrained(
        model_id, 
        torch_dtype=torch.float16, 
        device_map="cpu",
        trust_remote_code=True
    )
    
    # 加载 tokenizer
    print("⏳ 加载 tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    
    # 创建 GGUF writer
    print(f"\n📝 创建 GGUF: {output_path}")
    writer = gguf.GGUFWriter(output_path, architecture)
    
    # 添加元数据
    model_name = model_id.split("/")[-1]
    writer.add_architecture()
    writer.add_name(f"{model_name}-mixed")
    
    # 模型配置
    if hasattr(hf_config, 'max_position_embeddings'):
        writer.add_context_length(hf_config.max_position_embeddings)
    if hasattr(hf_config, 'hidden_size'):
        writer.add_embedding_length(hf_config.hidden_size)
    if hasattr(hf_config, 'num_hidden_layers'):
        writer.add_block_count(hf_config.num_hidden_layers)
    if hasattr(hf_config, 'intermediate_size'):
        writer.add_feed_forward_length(hf_config.intermediate_size)
    if hasattr(hf_config, 'num_attention_heads'):
        writer.add_head_count(hf_config.num_attention_heads)
    if hasattr(hf_config, 'num_key_value_heads'):
        writer.add_head_count_kv(hf_config.num_key_value_heads)
    if hasattr(hf_config, 'rope_theta'):
        writer.add_rope_freq_base(hf_config.rope_theta)
    if hasattr(hf_config, 'rms_norm_eps'):
        writer.add_layer_norm_rms_eps(hf_config.rms_norm_eps)
    
    # 添加 tokenizer
    print("📝 添加 tokenizer...")
    add_tokenizer_to_writer(writer, tokenizer, hf_config, model_id)
    
    # 量化权重
    print("\n🔄 量化权重...")
    total_orig, total_quant = 0, 0
    quantized_layers = 0
    
    # 预处理配置键（去掉 .weight/.bias 后缀以匹配）
    config_keys = set()
    for key in quant_config.keys():
        if not key.startswith('_'):
            config_keys.add(key)
    
    for name, param in tqdm(model.named_parameters(), desc="处理权重"):
        weight = param.data.cpu().numpy()
        total_orig += weight.nbytes
        
        gguf_name = convert_name_to_gguf(name, architecture)
        
        # 查找配置 - 尝试多种匹配方式
        layer_name = name.replace(".weight", "").replace(".bias", "")
        
        # 检查是否在配置中
        matched_config = None
        if layer_name in quant_config:
            matched_config = quant_config[layer_name]
        
        if matched_config is not None and ".weight" in name:
            # 使用配置中的位宽
            w_bits = matched_config.get('w_bits', default_w_bits)
            qtype = get_quantization_type(w_bits, layer_name)
            
            try:
                quantized = quantize_tensor_gguf(weight, qtype)
                total_quant += quantized.nbytes
                writer.add_tensor(gguf_name, quantized, raw_dtype=qtype)
                quantized_layers += 1
            except Exception as e:
                # 量化失败，尝试使用 Q4_0 作为备选
                print(f"   ⚠️ {qtype} 量化失败 {name}: {e}, 尝试 Q4_0")
                try:
                    qtype_fallback = gguf.GGMLQuantizationType.Q4_0
                    quantized = quantize_tensor_gguf(weight, qtype_fallback)
                    total_quant += quantized.nbytes
                    writer.add_tensor(gguf_name, quantized, raw_dtype=qtype_fallback)
                    quantized_layers += 1
                except Exception as e2:
                    print(f"   ⚠️ Q4_0 也失败: {e2}, 使用 F16")
                    weight_f16 = weight.astype(np.float16)
                    total_quant += weight_f16.nbytes
                    writer.add_tensor(gguf_name, weight_f16, raw_dtype=gguf.GGMLQuantizationType.F16)
        else:
            # 非配置层处理
            if 'embed' in name.lower() and '.weight' in name:
                # embedding 层使用 Q4_0 量化
                try:
                    qtype = gguf.GGMLQuantizationType.Q4_0
                    quantized = quantize_tensor_gguf(weight, qtype)
                    total_quant += quantized.nbytes
                    writer.add_tensor(gguf_name, quantized, raw_dtype=qtype)
                except Exception:
                    weight_f16 = weight.astype(np.float16)
                    total_quant += weight_f16.nbytes
                    writer.add_tensor(gguf_name, weight_f16, raw_dtype=gguf.GGMLQuantizationType.F16)
            elif 'lm_head' in name.lower() or 'output.weight' in gguf_name:
                # 输出层使用 Q5_0（保持精度）
                try:
                    qtype = gguf.GGMLQuantizationType.Q5_0
                    quantized = quantize_tensor_gguf(weight, qtype)
                    total_quant += quantized.nbytes
                    writer.add_tensor(gguf_name, quantized, raw_dtype=qtype)
                except Exception:
                    weight_f16 = weight.astype(np.float16)
                    total_quant += weight_f16.nbytes
                    writer.add_tensor(gguf_name, weight_f16, raw_dtype=gguf.GGMLQuantizationType.F16)
            elif 'norm' in name.lower() or '.bias' in name:
                # 归一化层和 bias 保持 F32
                weight_out = weight.astype(np.float32)
                total_quant += weight_out.nbytes
                writer.add_tensor(gguf_name, weight_out, raw_dtype=gguf.GGMLQuantizationType.F32)
            else:
                # 其他未知层使用 F16
                weight_out = weight.astype(np.float16)
                total_quant += weight_out.nbytes
                writer.add_tensor(gguf_name, weight_out, raw_dtype=gguf.GGMLQuantizationType.F16)
        
        del weight
    
    del model
    gc.collect()
    
    # 写入文件
    print("\n💾 写入文件...")
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    
    file_size = os.path.getsize(output_path)
    compression = total_orig / file_size if file_size > 0 else 1
    
    print(f"\n{'='*70}")
    print(f"✅ 导出完成!")
    print(f"{'='*70}")
    print(f"   模型: {model_id}")
    print(f"   架构: {architecture}")
    print(f"   输出: {output_path}")
    print(f"   量化层数: {quantized_layers}")
    print(f"   原始大小: {total_orig/1e9:.2f} GB")
    print(f"   文件大小: {file_size/1e9:.2f} GB")
    print(f"   压缩比: {compression:.2f}x")
    print(f"\n   使用方式:")
    print(f"   llama-cli -m {output_path} -p \"你好\"")


def main():
    parser = argparse.ArgumentParser(
        description="混合精度 GGUF 导出工具 - 支持任意 transformers LLM",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  python export_gguf_official.py --model_id Qwen/Qwen2.5-7B-Instruct
  python export_gguf_official.py --model_id meta-llama/Llama-2-7b-chat-hf --output models/llama2-mixed.gguf
  python export_gguf_official.py --config my_config.pt --default_w_bits 3
        """
    )
    
    parser.add_argument('--model_id', type=str, default="Qwen/Qwen2.5-7B-Instruct",
                        help="HuggingFace 模型 ID 或本地路径")
    parser.add_argument('--config', type=str, default="mixed_precision_config.pt",
                        help="量化配置文件路径")
    parser.add_argument('--output', type=str, default=None,
                        help="输出 GGUF 文件路径，默认自动生成")
    parser.add_argument('--default_w_bits', type=int, default=4, choices=[2, 3, 4],
                        help="默认权重位宽")
    
    args = parser.parse_args()
    
    # 自动生成输出路径
    if args.output is None:
        model_name = args.model_id.split("/")[-1].lower()
        args.output = f"models/{model_name}-mixed.gguf"
    
    # 确保输出目录存在
    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    
    # 检查配置文件
    if not os.path.exists(args.config):
        print(f"❌ 配置文件不存在: {args.config}")
        print(f"   请先运行: python mixed_precision_ptq.py --model_id {args.model_id}")
        return
    
    export_mixed_precision_gguf(
        args.model_id, 
        args.config, 
        args.output,
        default_w_bits=args.default_w_bits
    )


if __name__ == "__main__":
    main()
