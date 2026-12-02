"""唯一的模型入口：读 Key、发请求、返回文本。"""
import os

from dotenv import load_dotenv
from openai import OpenAI

import config

load_dotenv(config.ROOT / ".env")

_client = None


def client() -> OpenAI:
    global _client
    if _client is None:
        _client = OpenAI(api_key=os.getenv("DEEPSEEK_API_KEY"),
                         base_url=config.BASE_URL, timeout=60)
    return _client


def chat(messages, temperature=0.3, max_tokens=600):
    """返回 (文本, usage)。"""
    r = client().chat.completions.create(
        model=config.CHAT_MODEL, messages=messages,
        temperature=temperature, max_tokens=max_tokens)
    return (r.choices[0].message.content or ""), r.usage
