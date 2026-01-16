"""
真实量化三模型对比测试 (Real Quantization Comparison)
=====================================================

支持任意 transformers 开源 LLM！

对比三种模型的推理性能:
  1. 原始模型 (FP32/FP16) - Transformers
  2. 混合精度量化 (灵活位宽) - llama.cpp
  3. Q4_K_M 统一量化 (4-bit) - llama.cpp

这是真实量化测试，可获得实际加速效果！

用法:
  python compare_real_quant.py --model_id Qwen/Qwen2.5-7B-Instruct
  python compare_real_quant.py --model_id meta-llama/Llama-2-7b-chat-hf --skip_original
  python compare_real_quant.py --max_tokens 200 --prompts "你好" "什么是AI?"

作者: Jiangsheng Yu
版本: 2.1
"""

import torch
import time
import argparse
import os
import glob
from typing import List, Dict, Optional, Tuple
from transformers import AutoModelForCausalLM, AutoTokenizer, AutoConfig


def get_device() -> str:
    """自动检测最佳设备"""
    if torch.cuda.is_available():
        return "cuda"
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def detect_model_type(model_id: str) -> str:
    """
    检测模型类型以确定聊天模板格式
    
    Returns:
        模型类型: 'qwen', 'llama', 'chatglm', 'mistral', 'general'
    """
    model_id_lower = model_id.lower()
    
    if 'qwen' in model_id_lower:
        return 'qwen'
    elif 'llama' in model_id_lower:
        return 'llama'
    elif 'chatglm' in model_id_lower:
        return 'chatglm'
    elif 'mistral' in model_id_lower:
        return 'mistral'
    elif 'gemma' in model_id_lower:
        return 'gemma'
    elif 'phi' in model_id_lower:
        return 'phi'
    else:
        return 'general'


def format_prompt_for_llamacpp(prompt: str, model_type: str) -> str:
    """
    为 llama.cpp 格式化提示
    
    根据不同模型类型使用相应的聊天模板格式
    """
    if model_type == 'qwen':
        return f"<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n"
    elif model_type == 'llama':
        return f"[INST] {prompt} [/INST]"
    elif model_type == 'chatglm':
        return f"[Round 1]\n问：{prompt}\n答："
    elif model_type == 'mistral':
        return f"[INST] {prompt} [/INST]"
    elif model_type == 'gemma':
        return f"<start_of_turn>user\n{prompt}<end_of_turn>\n<start_of_turn>model\n"
    elif model_type == 'phi':
        return f"Instruct: {prompt}\nOutput:"
    else:
        # 通用格式
        return f"User: {prompt}\nAssistant:"


def get_stop_tokens(model_type: str) -> List[str]:
    """获取不同模型类型的停止标记"""
    if model_type == 'qwen':
        return ["<|im_end|>", "<|endoftext|>"]
    elif model_type == 'llama':
        return ["</s>", "[INST]"]
    elif model_type == 'chatglm':
        return ["</s>", "[Round"]
    elif model_type == 'gemma':
        return ["<end_of_turn>"]
    else:
        return ["</s>", "\n\n"]


def generate_with_transformers(
    model, 
    tokenizer, 
    prompt: str, 
    device: str, 
    max_tokens: int = 100
) -> Tuple[str, float, int]:
    """使用 Transformers 生成回复"""
    # 尝试使用 chat_template
    try:
        messages = [{"role": "user", "content": prompt}]
        text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    except Exception:
        # 回退到简单格式
        text = f"User: {prompt}\nAssistant:"
    
    inputs = tokenizer(text, return_tensors="pt")
    inputs = {k: v.to(device) for k, v in inputs.items()}
    
    # 确保有 pad_token
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    
    # 预热
    with torch.no_grad():
        _ = model.generate(**inputs, max_new_tokens=3, pad_token_id=tokenizer.pad_token_id)
    
    # 推理
    start = time.time()
    with torch.no_grad():
        outputs = model.generate(
            **inputs, 
            max_new_tokens=max_tokens, 
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id
        )
    elapsed = time.time() - start
    tokens = outputs.shape[1] - inputs['input_ids'].shape[1]
    
    response = tokenizer.decode(outputs[0][inputs['input_ids'].shape[1]:], skip_special_tokens=True)
    return response, elapsed, tokens


def generate_with_llamacpp(
    llm, 
    prompt: str, 
    model_type: str,
    max_tokens: int = 100
) -> Tuple[str, float, int]:
    """使用 llama.cpp 生成回复"""
    formatted = format_prompt_for_llamacpp(prompt, model_type)
    stop_tokens = get_stop_tokens(model_type)
    
    # 预热
    _ = llm(formatted, max_tokens=3, echo=False)
    
    # 推理
    start = time.time()
    output = llm(formatted, max_tokens=max_tokens, echo=False, stop=stop_tokens)
    elapsed = time.time() - start
    
    response = output['choices'][0]['text'].strip()
    tokens = output['usage']['completion_tokens']
    return response, elapsed, tokens


def find_gguf(path: str, alt_paths: List[str] = None) -> Optional[str]:
    """查找 GGUF 模型文件"""
    if os.path.exists(path):
        return path
    if alt_paths:
        for p in alt_paths:
            matches = glob.glob(p)
            if matches:
                return matches[0]
    return None


def print_result(name: str, response: str, elapsed: float, tokens: int, icon: str = ""):
    """打印结果"""
    print(f"\n{'─'*70}")
    print(f"{icon}【{name}】")
    print(f"{'─'*70}")
    print(response[:400] + "..." if len(response) > 400 else response)
    speed = tokens / elapsed if elapsed > 0 else 0
    print(f"\n   ⏱️ {elapsed:.2f}s | {tokens} tokens | {speed:.1f} tok/s")


def calculate_perplexity_sample(
    model, 
    tokenizer, 
    text: str, 
    device: str
) -> float:
    """计算单个样本的困惑度（用于质量评估）"""
    try:
        inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=512)
        inputs = {k: v.to(device) for k, v in inputs.items()}
        
        with torch.no_grad():
            outputs = model(**inputs, labels=inputs['input_ids'])
            loss = outputs.loss.item()
        
        return torch.exp(torch.tensor(loss)).item()
    except Exception:
        return float('nan')


def main():
    parser = argparse.ArgumentParser(
        description="真实量化三模型对比 - 支持任意 transformers LLM",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  python compare_real_quant.py --model_id Qwen/Qwen2.5-7B-Instruct
  python compare_real_quant.py --model_id meta-llama/Llama-2-7b-chat-hf --skip_original
  python compare_real_quant.py --prompts "你好" "解释AI" --max_tokens 150
        """
    )
    
    parser.add_argument('--model_id', type=str, default="Qwen/Qwen2.5-7B-Instruct",
                        help="HuggingFace 模型 ID")
    parser.add_argument('--q4km_path', type=str, default=None,
                        help="Q4_K_M GGUF 路径，默认自动搜索")
    parser.add_argument('--mixed_path', type=str, default=None,
                        help="混合精度 GGUF 路径，默认自动搜索")
    parser.add_argument('--max_tokens', type=int, default=200,
                        help="最大生成 token 数")
    parser.add_argument('--skip_original', action='store_true', 
                        help="跳过原始模型（节省内存）")
    parser.add_argument('--prompts', type=str, nargs='+', default=None,
                        help="自定义测试提示")
    
    args = parser.parse_args()
    device = get_device()
    model_type = detect_model_type(args.model_id)
    
    print("\n" + "="*70)
    print("🚀 真实量化三模型对比测试")
    print("="*70)
    print(f"📍 设备: {device}")
    print(f"📦 模型: {args.model_id}")
    print(f"🏷️ 类型: {model_type}")
    
    models = {}
    stats = {k: {'time': 0, 'tokens': 0, 'memory': 0} for k in ['original', 'mixed', 'q4km']}
    tokenizer = None
    
    # ========== 加载原始模型 ==========
    if not args.skip_original:
        print("\n⏳ 加载原始模型...")
        try:
            if device == "mps":
                original = AutoModelForCausalLM.from_pretrained(
                    args.model_id, 
                    torch_dtype=torch.float32,
                    trust_remote_code=True
                )
                original = original.to("mps")
            else:
                original = AutoModelForCausalLM.from_pretrained(
                    args.model_id, 
                    torch_dtype=torch.float16, 
                    device_map="auto",
                    trust_remote_code=True
                )
            
            tokenizer = AutoTokenizer.from_pretrained(args.model_id, trust_remote_code=True)
            original.eval()
            
            params = sum(p.numel() for p in original.parameters())
            mem = params * 4 / 1e9 if device == "mps" else params * 2 / 1e9
            stats['original']['memory'] = mem
            models['original'] = original
            print(f"✅ 原始模型 | {params/1e9:.2f}B 参数 | ~{mem:.1f} GB")
        except Exception as e:
            print(f"⚠️ 原始模型加载失败: {e}")
    else:
        print("\n⏭️ 跳过原始模型")
        # 仍需加载 tokenizer 用于其他目的
        try:
            tokenizer = AutoTokenizer.from_pretrained(args.model_id, trust_remote_code=True)
        except Exception:
            pass
    
    # ========== 加载 llama.cpp ==========
    try:
        from llama_cpp import Llama
        llama_cpp_available = True
    except ImportError:
        print("\n⚠️ llama-cpp-python 未安装")
        print("   安装命令:")
        print("   macOS (Metal): CMAKE_ARGS=\"-DLLAMA_METAL=on\" pip install llama-cpp-python")
        print("   Linux (CUDA):  CMAKE_ARGS=\"-DLLAMA_CUDA=on\" pip install llama-cpp-python")
        llama_cpp_available = False
    
    if llama_cpp_available:
        # 模型名称（用于搜索 GGUF）
        model_name = args.model_id.split("/")[-1].lower()
        
        # ========== 加载 Q4_K_M ==========
        print("\n⏳ 加载 Q4_K_M...")
        q4km_search_paths = [
            args.q4km_path,
            f"models/{model_name}*Q4_K_M*.gguf",
            f"models/*Q4_K_M*.gguf",
            "models/Qwen2.5-7B-Instruct-Q4_K_M.gguf",  # 向后兼容
        ]
        q4km_path = None
        for p in q4km_search_paths:
            if p:
                found = find_gguf(p, [p])
                if found:
                    q4km_path = found
                    break
        
        if q4km_path:
            try:
                models['q4km'] = Llama(
                    model_path=q4km_path, 
                    n_ctx=4096, 
                    n_gpu_layers=-1, 
                    verbose=False
                )
                stats['q4km']['memory'] = os.path.getsize(q4km_path) / 1e9
                print(f"✅ Q4_K_M | {q4km_path} | ~{stats['q4km']['memory']:.1f} GB")
            except Exception as e:
                print(f"⚠️ Q4_K_M 加载失败: {e}")
        else:
            print(f"⚠️ Q4_K_M 未找到")
            print(f"   请下载或指定路径: --q4km_path <path>")
        
        # ========== 加载混合精度 ==========
        print("\n⏳ 加载混合精度模型...")
        mixed_search_paths = [
            args.mixed_path,
            f"models/{model_name}*mixed*.gguf",
            f"models/*mixed*.gguf",
            "models/qwen2.5-7b-mixed.gguf",  # 向后兼容
        ]
        mixed_path = None
        for p in mixed_search_paths:
            if p:
                found = find_gguf(p, [p])
                if found:
                    mixed_path = found
                    break
        
        if mixed_path:
            try:
                models['mixed'] = Llama(
                    model_path=mixed_path, 
                    n_ctx=4096, 
                    n_gpu_layers=-1, 
                    verbose=False
                )
                stats['mixed']['memory'] = os.path.getsize(mixed_path) / 1e9
                print(f"✅ 混合精度 | {mixed_path} | ~{stats['mixed']['memory']:.1f} GB")
            except Exception as e:
                print(f"⚠️ 混合精度加载失败: {e}")
        else:
            print(f"⚠️ 混合精度模型未找到")
            print(f"   请先运行: python export_gguf_official.py")
    
    if not models:
        print("\n❌ 没有可测试的模型")
        return
    
    # ========== 测试提示 ==========
    if args.prompts:
        prompts = args.prompts
    else:
        prompts = [
            "1+1等于多少？",
            "什么是Transformer架构？用一句话解释。",
            "用Python写一个快速排序函数。",
        ]
    
    print("\n" + "="*70)
    print("🚀 开始测试")
    print("="*70)
    
    for idx, prompt in enumerate(prompts, 1):
        print(f"\n{'='*70}")
        print(f"📝 测试 {idx}: {prompt}")
        print("="*70)
        
        results = {}
        
        # 原始模型
        if 'original' in models:
            try:
                r, t, n = generate_with_transformers(
                    models['original'], tokenizer, prompt, device, args.max_tokens
                )
                results['original'] = (r, t, n)
                stats['original']['time'] += t
                stats['original']['tokens'] += n
                print_result("原始模型 (FP32/FP16)", r, t, n, "🔵 ")
            except Exception as e:
                print(f"⚠️ 原始模型失败: {e}")
        
        # Q4_K_M
        if 'q4km' in models:
            try:
                r, t, n = generate_with_llamacpp(
                    models['q4km'], prompt, model_type, args.max_tokens
                )
                results['q4km'] = (r, t, n)
                stats['q4km']['time'] += t
                stats['q4km']['tokens'] += n
                print_result("Q4_K_M (4-bit 统一量化)", r, t, n, "🟢 ")
            except Exception as e:
                print(f"⚠️ Q4_K_M 失败: {e}")
        
        # 混合精度
        if 'mixed' in models:
            try:
                r, t, n = generate_with_llamacpp(
                    models['mixed'], prompt, model_type, args.max_tokens
                )
                results['mixed'] = (r, t, n)
                stats['mixed']['time'] += t
                stats['mixed']['tokens'] += n
                print_result("混合精度量化", r, t, n, "🟡 ")
            except Exception as e:
                print(f"⚠️ 混合精度失败: {e}")
    
    # ========== 总结 ==========
    print("\n" + "="*70)
    print("📊 测试总结")
    print("="*70)
    
    print("\n┌────────────────────────┬────────────┬──────────┬────────────┐")
    print("│ 模型                   │ 内存       │ 总耗时   │ 平均速度   │")
    print("├────────────────────────┼────────────┼──────────┼────────────┤")
    
    model_names = {
        'original': '原始 (FP32/FP16)',
        'q4km': 'Q4_K_M (4-bit)',
        'mixed': '混合精度量化'
    }
    
    for key in ['original', 'q4km', 'mixed']:
        if key in models and stats[key]['time'] > 0:
            name = model_names[key]
            speed = stats[key]['tokens'] / stats[key]['time']
            print(f"│ {name:<22} │ ~{stats[key]['memory']:5.1f} GB  │ "
                  f"{stats[key]['time']:6.2f}s  │ {speed:6.1f} tok/s│")
    
    print("└────────────────────────┴────────────┴──────────┴────────────┘")
    
    # 计算相对性能
    if 'original' in models and stats['original']['time'] > 0:
        base_speed = stats['original']['tokens'] / stats['original']['time']
        
        print("\n📈 相对性能 (相对于原始模型):")
        for key in ['q4km', 'mixed']:
            if key in models and stats[key]['time'] > 0:
                speed = stats[key]['tokens'] / stats[key]['time']
                speedup = speed / base_speed
                mem_save = 1 - stats[key]['memory'] / stats['original']['memory']
                print(f"   {model_names[key]}: {speedup:.2f}x 加速, {mem_save:.0%} 内存节省")
    
    print("\n✅ 对比测试完成!")


if __name__ == "__main__":
    main()
