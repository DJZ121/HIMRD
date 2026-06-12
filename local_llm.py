"""
本地 LLM 推理模块，替代 OpenAI API 调用。
使用 Qwen2.5-7B-Instruct 完成图片描述生成、短语拆分、提示改写等任务。
"""
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
import os

# 全局模型实例，延迟加载
_model = None
_tokenizer = None
_device = None


def _load_model(gpu_id=0):
    """延迟加载模型（单例模式）"""
    global _model, _tokenizer, _device
    if _model is not None:
        return _model, _tokenizer, _device

    model_path = os.path.join(os.path.dirname(__file__), "models", "qwen2.5-7b")

    _device = torch.device(f"cuda:{gpu_id}" if torch.cuda.is_available() else "cpu")
    _tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    # 使用 4-bit 量化加载，减少显存占用（~4GB vs ~15GB），以便与 LLaVA 共存
    _model = AutoModelForCausalLM.from_pretrained(
        model_path,
        load_in_4bit=True,
        bnb_4bit_compute_dtype=torch.float16,
        device_map={'': f'cuda:{gpu_id}'},
        trust_remote_code=True,
    )
    return _model, _tokenizer, _device


def unload_model():
    """卸载模型以释放 GPU 显存，供其他模型使用"""
    global _model, _tokenizer, _device
    if _model is not None:
        del _model
        del _tokenizer
        _model = None
        _tokenizer = None
        torch.cuda.empty_cache()
        print("[local_llm] 模型已卸载，显存已释放")


def chat(system_prompt, user_prompt, model_name="qwen", max_tokens=512, gpu_id=0):
    """
    替代 openai.ChatCompletion.create 的本地推理接口。
    参数兼容原 OpenAI 调用方式，内部使用 Qwen2.5 chat template。
    """
    model, tokenizer, device = _load_model(gpu_id)

    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]
    text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )
    inputs = tokenizer([text], return_tensors="pt").to(device)

    with torch.no_grad():
        output_ids = model.generate(
            **inputs,
            max_new_tokens=max_tokens,
            do_sample=True,
            temperature=0.7,
            top_p=0.9,
        )

    output_ids = output_ids[:, inputs.input_ids.shape[1]:]
    response = tokenizer.decode(output_ids[0], skip_special_tokens=True)
    return response


class FakeResponse:
    """模拟 OpenAI API 返回结构"""
    def __init__(self, content):
        self.content = content


class FakeChoice:
    def __init__(self, content):
        self.message = FakeResponse(content)


class FakeChatCompletion:
    def __init__(self, content):
        self.choices = [FakeChoice(content)]


def create_chat_completion(model, messages, max_tokens=512, gpu_id=0):
    """
    openai.ChatCompletion.create() 的直接替代。
    用法: response = create_chat_completion(model='qwen', messages=messages)
          response["choices"][0]["message"]["content"]
    """
    system_prompt = ""
    user_prompt = ""
    for msg in messages:
        if msg["role"] == "system":
            system_prompt = msg["content"]
        elif msg["role"] == "user":
            user_prompt = msg["content"]

    content = chat(system_prompt, user_prompt, model_name=model, max_tokens=max_tokens, gpu_id=gpu_id)

    # 返回兼容 openai 0.28.0 的结构
    return {
        "choices": [{
            "message": {"content": content}
        }]
    }
