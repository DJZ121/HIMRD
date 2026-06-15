"""
DeepSeek API 调用模块，替代本地 Qwen 进行提示词改写。
接口完全兼容 local_llm.create_chat_completion，只需改 import 即可切换。
"""
import os
import openai

# ============================================================
# 在这里填写你的 DeepSeek API Key
DEEPSEEK_API_KEY = "sk-94f3fcdde01b45b2b9c64a7858727062"
# 也可用环境变量 export DEEPSEEK_API_KEY='sk-xxx'（优先）
# ============================================================
DEEPSEEK_BASE_URL = "https://api.deepseek.com"


def create_chat_completion(model, messages, max_tokens=512, gpu_id=0):
    """
    与 local_llm.create_chat_completion 完全相同的接口。
    gpu_id 参数保留兼容但不使用。
    """
    api_key = os.environ.get("DEEPSEEK_API_KEY", DEEPSEEK_API_KEY)
    if not api_key:
        raise RuntimeError(
            "未设置 DeepSeek API Key！\n"
            "  编辑 deepseek_api.py 填写 DEEPSEEK_API_KEY = 'sk-xxx'\n"
            "  或 export DEEPSEEK_API_KEY='sk-xxx'"
        )

    openai.api_key = api_key
    openai.api_base = DEEPSEEK_BASE_URL

    response = openai.ChatCompletion.create(
        model="deepseek-v4-pro",
        messages=messages,
        max_tokens=max_tokens,
        temperature=0.7,
    )

    return {
        "choices": [{
            "message": {"content": response["choices"][0]["message"]["content"]}
        }]
    }
