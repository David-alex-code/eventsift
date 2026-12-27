"""模型接口。只依赖 OpenAI 兼容的 /chat/completions，llama.cpp、Ollama、vLLM 和云端 API 都能用。"""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass
from typing import Protocol

import httpx


@dataclass(frozen=True)
class Reply:
    text: str
    tokens_in: int
    tokens_out: int
    first_token_s: float  # 从开始推理到第一个字
    total_s: float
    tokens_estimated: bool = False  # 服务没返回用量时为 True


class Model(Protocol):
    name: str
    simulated: bool

    def chat(self, system: str, user: str, max_tokens: int) -> Reply: ...


def estimate_tokens(text: str) -> int:
    """粗略估算：中文约 1.5 字一个 Token，其他约 4 个字符一个。只在拿不到真实用量时使用。"""
    wide = sum(1 for c in text if ord(c) > 0x2E80)
    return max(1, round(wide / 1.5 + (len(text) - wide) / 4))


class OpenAICompatible:
    simulated = False

    def __init__(self, base_url: str, model: str, api_key: str = "", extra: dict | None = None, timeout: float = 120):
        self.name = model
        self._extra = extra or {}
        headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        self._http = httpx.Client(base_url=base_url.rstrip("/") + "/", headers=headers, timeout=timeout)

    def chat(self, system: str, user: str, max_tokens: int) -> Reply:
        body = {
            "model": self.name,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            "max_tokens": max_tokens,
            "temperature": 0,
            "stream": True,
            "stream_options": {"include_usage": True},
            **self._extra,
        }
        parts: list[str] = []
        usage = first = None
        t0 = time.perf_counter()
        with self._http.stream("POST", "chat/completions", json=body) as r:
            if r.status_code >= 400:
                r.read()
                raise RuntimeError(f"模型服务返回 {r.status_code}：{r.text[:300]}")
            for line in r.iter_lines():
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                chunk = json.loads(data)
                usage = chunk.get("usage") or usage
                for choice in chunk.get("choices", []):
                    delta = choice.get("delta", {})
                    # 思考内容也算“开始出字”，但不算回答
                    if first is None and (delta.get("content") or delta.get("reasoning_content")):
                        first = time.perf_counter() - t0
                    parts.append(delta.get("content") or "")
        total = time.perf_counter() - t0
        text = "".join(parts)
        if usage:
            return Reply(text, usage["prompt_tokens"], usage["completion_tokens"], first or total, total)
        return Reply(text, estimate_tokens(system + user), estimate_tokens(text), first or total, total, True)


class MockModel:
    """调试和单元测试用。判断靠关键词，耗时按固定速度折算，结果不能当作成绩。"""

    simulated = True
    _HOT = re.compile(r"挂了|医院|异地登录|漏水|闪退|喘不上气|发烧|门外有人|提前|签字|答辩|跳闸|楼下等|电梯")

    def __init__(self, name: str = "mock", read_speed: float = 800, write_speed: float = 30):
        self.name, self.read_speed, self.write_speed = name, read_speed, write_speed

    def chat(self, system: str, user: str, max_tokens: int) -> Reply:
        lines = re.findall(r"^(\d+)\. (.*)$", user, re.M)
        if lines:
            hot = [int(n) for n, text in lines if self._HOT.search(text)]
            text = json.dumps({"notify": hot, "digest": []})
        else:
            text = "好的。" * 10
        n_in, n_out = estimate_tokens(system + user), min(max_tokens, estimate_tokens(text))
        first = n_in / self.read_speed + 1 / self.write_speed
        return Reply(text, n_in, n_out, first, first + n_out / self.write_speed, True)
