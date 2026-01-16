"""
模拟量化推理测试 (Simulated Quantization Test)
==============================================

支持任意 transformers 开源 LLM！

⚠️ 这是模拟量化测试，不会加速！真正加速请用 compare_real_quant.py。

功能:
  - 加载模型并应用混合精度配置
  - 执行推理测试验证量化精度
  - 支持灵活的 W2/W3/W4 + A2-A8 位宽配置

用法:
  python test_mixed_precision.py --model_id Qwen/Qwen2.5-7B-Instruct
  python test_mixed_precision.py --model_id meta-llama/Llama-2-7b-chat-hf --prompt "Hello"

作者: Jiangsheng Yu
版本: 2.1
"""

import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM, AutoTokenizer
import argparse
from typing import Dict, Tuple, List
import time

from quant_utils import MixedPrecisionLinear, get_quantization_config_summary


def get_device() -> str:
    """自动检测最佳设备"""
    if torch.cuda.is_available():
        return "cuda"
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def apply_mixed_precision(model, config: dict) -> Tuple[nn.Module, dict]:
    """
    应用混合精度配置到模型
    
    Args:
        model: 原始模型
        config: 量化配置字典
    
    Returns:
        (量化后模型, 统计信息)
    """
    stats = {}
    applied_count = 0
    skipped_count = 0
    
    for name, params in config.items():
        # 跳过元数据
        if name.startswith('_'):
            continue
        
        parts = name.split('.')
        parent = model
        
        try:
            # 导航到父模块
            for part in parts[:-1]:
                parent = getattr(parent, part)
            layer_name = parts[-1]
            original = getattr(parent, layer_name)
            
            if isinstance(original, nn.Linear):
                # 创建混合精度层
                w_bits = params.get('w_bits', 4)
                a_bits = params.get('a_bits', 8)
                
                new_layer = MixedPrecisionLinear(
                    original,
                    w_bits=w_bits,
                    a_bits=a_bits,
                    clip_ratio=params.get('clip_ratio', 0.9),
                    smooth_alpha=params.get('smooth_alpha', 0.5),
                    group_size=params.get('group_size', 128)
                )
                setattr(parent, layer_name, new_layer)
                
                # 统计
                key = f'W{w_bits}A{a_bits}'
                stats[key] = stats.get(key, 0) + 1
                applied_count += 1
        except Exception as e:
            skipped_count += 1
    
    print(f"   应用成功: {applied_count} 层")
    if skipped_count > 0:
        print(f"   跳过: {skipped_count} 层")
    
    return model, stats


def generate_response(
    model, 
    tokenizer, 
    prompt: str, 
    device: str, 
    max_tokens: int = 100
) -> Tuple[str, float, int]:
    """
    生成回复
    
    Returns:
        (响应文本, 耗时, token数)
    """
    # 尝试使用 chat_template
    try:
        messages = [{"role": "user", "content": prompt}]
        text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    except Exception:
        text = f"User: {prompt}\nAssistant:"
    
    inputs = tokenizer(text, return_tensors="pt")
    inputs = {k: v.to(device) for k, v in inputs.items()}
    
    # 确保有 pad_token
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    
    start = time.time()
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_tokens,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id
        )
    elapsed = time.time() - start
    
    new_tokens = outputs.shape[1] - inputs['input_ids'].shape[1]
    response = tokenizer.decode(outputs[0][inputs['input_ids'].shape[1]:], skip_special_tokens=True)
    
    return response, elapsed, new_tokens


def run_tests(
    model, 
    tokenizer, 
    device: str, 
    prompts: List[str] = None,
    max_tokens: int = 100
):
    """运行测试"""
    if prompts is None:
        prompts = [
            "1+1等于多少？",
            "用一句话解释什么是人工智能。",
            "写一个Python函数计算斐波那契数列。",
        ]
    
    print("\n" + "="*70)
    print("🧪 开始测试")
    print("="*70)
    
    total_tokens = 0
    total_time = 0
    
    for idx, prompt in enumerate(prompts, 1):
        print(f"\n{'─'*70}")
        print(f"📝 测试 {idx}: {prompt}")
        print('─'*70)
        
        try:
            response, elapsed, n_tokens = generate_response(
                model, tokenizer, prompt, device, max_tokens
            )
            
            # 显示结果
            print(response[:400] + "..." if len(response) > 400 else response)
            
            speed = n_tokens / elapsed if elapsed > 0 else 0
            print(f"\n   ⏱️ {elapsed:.2f}s | {n_tokens} tokens | {speed:.1f} tok/s")
            
            total_tokens += n_tokens
            total_time += elapsed
            
        except Exception as e:
            print(f"❌ 测试失败: {e}")
    
    # 总结
    if total_time > 0:
        avg_speed = total_tokens / total_time
        print(f"\n{'='*70}")
        print(f"📊 测试总结")
        print(f"{'='*70}")
        print(f"   总 token 数: {total_tokens}")
        print(f"   总耗时: {total_time:.2f}s")
        print(f"   平均速度: {avg_speed:.1f} tok/s")


def main():
    parser = argparse.ArgumentParser(
        description="模拟量化推理测试 - 支持任意 transformers LLM",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  python test_mixed_precision.py --model_id Qwen/Qwen2.5-7B-Instruct
  python test_mixed_precision.py --model_id meta-llama/Llama-2-7b-chat-hf --prompt "Hello"
  python test_mixed_precision.py --prompts "问题1" "问题2" --max_tokens 150
        """
    )
    
    parser.add_argument('--model_id', type=str, default="Qwen/Qwen2.5-7B-Instruct",
                        help="HuggingFace 模型 ID")
    parser.add_argument('--config', type=str, default="mixed_precision_config.pt",
                        help="量化配置文件路径")
    parser.add_argument('--prompt', type=str, default=None,
                        help="单个测试提示")
    parser.add_argument('--prompts', type=str, nargs='+', default=None,
                        help="多个测试提示")
    parser.add_argument('--max_tokens', type=int, default=200,
                        help="最大生成 token 数")
    
    args = parser.parse_args()
    device = get_device()
    
    print("\n" + "="*70)
    print("🧪 模拟量化推理测试")
    print("="*70)
    print(f"  设备: {device}")
    print(f"  模型: {args.model_id}")
    print(f"  配置: {args.config}")
    print("="*70)
    
    # 检查配置文件
    import os
    if not os.path.exists(args.config):
        print(f"\n❌ 配置文件不存在: {args.config}")
        print(f"   请先运行: python mixed_precision_ptq.py --model_id {args.model_id}")
        return
    
    # 加载模型
    print("\n📦 加载模型...")
    try:
        if device == "mps":
            model = AutoModelForCausalLM.from_pretrained(
                args.model_id, 
                torch_dtype=torch.float32,
                trust_remote_code=True
            )
            model = model.to("mps")
        else:
            model = AutoModelForCausalLM.from_pretrained(
                args.model_id, 
                torch_dtype=torch.float16, 
                device_map="auto",
                trust_remote_code=True
            )
        
        tokenizer = AutoTokenizer.from_pretrained(args.model_id, trust_remote_code=True)
        
        params = sum(p.numel() for p in model.parameters())
        print(f"✅ 模型加载成功 | {params/1e9:.2f}B 参数")
        
    except Exception as e:
        print(f"❌ 模型加载失败: {e}")
        return
    
    # 加载配置
    print("\n📄 加载量化配置...")
    quant_config = torch.load(args.config, weights_only=False)
    
    # 显示配置摘要
    summary = get_quantization_config_summary(quant_config)
    if summary:
        print(f"   总层数: {summary.get('total_layers', 0)}")
        print(f"   平均权重位宽: {summary.get('avg_w_bits', 0):.2f}")
        print(f"   平均激活位宽: {summary.get('avg_a_bits', 0):.2f}")
    
    # 应用量化
    print("\n🔧 应用混合精度量化...")
    model, quant_stats = apply_mixed_precision(model, quant_config)
    
    print("   位宽分布:")
    for config, count in sorted(quant_stats.items()):
        print(f"     {config}: {count} 层")
    
    model.eval()
    
    # 确定测试提示
    if args.prompt:
        test_prompts = [args.prompt]
    elif args.prompts:
        test_prompts = args.prompts
    else:
        test_prompts = None  # 使用默认
    
    # 运行测试
    run_tests(model, tokenizer, device, test_prompts, args.max_tokens)
    
    print("\n✅ 模拟量化测试完成!")
    print("\n⚠️ 注意: 这是模拟量化，不会加速推理。")
    print("   真实加速请使用:")
    print("   1. python export_gguf_official.py  # 导出 GGUF")
    print("   2. python compare_real_quant.py    # 对比测试")


if __name__ == "__main__":
    main()
