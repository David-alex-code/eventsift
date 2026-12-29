"""模型接口。只依赖 OpenAI 兼容的 /chat/completions，llama.cpp、Ollama、vLLM 和云端 API 都能用。"""

from __future__ import annotations

import asyncio
import json
import re
import threading
import time
from collections.abc import Callable
from concurrent.futures import CancelledError
from dataclasses import dataclass
from typing import Protocol

import httpx

from .triage import SHAPE
from .triage import SYSTEM as TRIAGE
from .triage import parse


@dataclass(frozen=True)
class Reply:
    text: str
    tokens_in: int
    tokens_out: int
    first_token_s: float  # 从开始推理到第一个字
    total_s: float
    tokens_estimated: bool = False  # 服务没返回用量时为 True


class Interrupted(Exception):
    """用户说话了，后台这次调用主动停下。不是故障，稍后重问就行。"""


class Stop:
    """一次性的停止开关。works 为假表示对方停不下来，按了也没用。"""

    def __init__(self, works: bool = True):
        self.works, self.pressed = works, False
        self._lock = threading.Lock()
        self._todo: list[Callable[[], object]] = []

    def set(self) -> None:
        with self._lock:
            self.pressed, todo, self._todo = True, self._todo, []
        for f in todo:
            f()

    def then(self, f: Callable[[], object]) -> None:
        """按下时执行 f；已经按下就马上执行。"""
        with self._lock:
            if not self.pressed:
                self._todo.append(f)
                return
        f()


class Model(Protocol):
    """interactive 为真的模型，chat 还接受 stop（中途停下）和 on_text（边生成边给出文字）。没有这个属性就当作不支持。"""

    name: str
    simulated: bool

    def chat(self, system: str, user: str, max_tokens: int) -> Reply: ...


def estimate_tokens(text: str) -> int:
    """粗略估算：中文约 1.5 字一个 Token，其他约 4 个字符一个。只在拿不到真实用量时使用。"""
    wide = sum(1 for c in text if ord(c) > 0x2E80)
    return max(1, round(wide / 1.5 + (len(text) - wide) / 4))


class OpenAICompatible:
    """网络请求都在自己的线程里跑，所以别的线程随时能把它断开，不用等下一个字出来。"""

    simulated = False
    interactive = True

    def __init__(self, base_url: str, model: str, api_key: str = "", extra: dict | None = None, timeout: float = 120):
        self.name = model
        self._extra = extra or {}
        headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        self._http = httpx.AsyncClient(base_url=base_url.rstrip("/") + "/", headers=headers, timeout=timeout)
        self._slots, self._lanes, self._llama = 0, {}, False
        self._loop = asyncio.new_event_loop()
        threading.Thread(target=self._loop.run_forever, daemon=True).start()

    @property
    def local(self) -> bool:
        """服务是不是在这台电脑上。"""
        return self._http.base_url.host in ("127.0.0.1", "localhost", "::1")

    def tune(self) -> None:
        """对方是 llama.cpp 时用上它的三个本事，别的服务不受影响。

        槽位够多时，每段固定提示词各占一个槽位，来回切换也不用重读；读提示词时每读一块报一次进度，
        这样断开能马上被发现，否则要等整段读完。小模型把判断结果的括号写错时，限定格式再问一次；一开始就限定会改变模型的判断，所以不那样做。
        """

        async def look() -> list:
            r = await self._http.get(str(self._http.base_url).removesuffix("/").removesuffix("/v1") + "/slots", timeout=5)
            return r.json() if r.status_code == 200 else []

        try:
            slots = asyncio.run_coroutine_threadsafe(look(), self._loop).result()
        except (httpx.HTTPError, ValueError):
            return
        if isinstance(slots, list) and slots and isinstance(slots[0], dict) and "id" in slots[0]:
            self._llama, self._slots = True, len(slots)

    def _hints(self, system: str) -> dict:
        if not self._llama:
            return {}
        lane = self._lanes.setdefault(system, len(self._lanes))
        return {"return_progress": True} | ({"id_slot": lane} if 1 < self._slots and lane < self._slots else {})

    def chat(self, system: str, user: str, max_tokens: int, *, stop: Stop | None = None, on_text: Callable[[str], None] | None = None) -> Reply:
        """stop 按下后立刻断开并抛出 Interrupted。on_text 每次收到新的一小段文字，要尽快返回。"""
        job = asyncio.run_coroutine_threadsafe(self._chat(system, user, max_tokens, on_text), self._loop)
        if stop:
            stop.then(job.cancel)
        try:
            return job.result()
        except CancelledError:
            raise Interrupted from None

    async def _chat(self, system: str, user: str, max_tokens: int, on_text: Callable[[str], None] | None) -> Reply:
        a = await self._once(system, user, max_tokens, on_text)
        if not self._llama or system != TRIAGE or parse(a.text, 0) is not None:
            return a
        shape = {"response_format": {"type": "json_schema", "json_schema": {"name": "triage", "schema": SHAPE}}}
        b = await self._once(system, user, max_tokens, on_text, shape)
        return Reply(b.text, a.tokens_in + b.tokens_in, a.tokens_out + b.tokens_out, a.first_token_s, a.total_s + b.total_s, a.tokens_estimated or b.tokens_estimated)

    async def _once(self, system: str, user: str, max_tokens: int, on_text: Callable[[str], None] | None, shape: dict | None = None) -> Reply:
        body = {
            "model": self.name,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            "max_tokens": max_tokens,
            "temperature": 0,
            "stream": True,
            "stream_options": {"include_usage": True},
            **self._hints(system),
            **(shape or {}),
            **self._extra,
        }
        parts: list[str] = []
        usage = first = None
        t0 = time.perf_counter()
        async with self._http.stream("POST", "chat/completions", json=body) as r:
            if r.status_code >= 400:
                await r.aread()
                raise RuntimeError(f"模型服务返回 {r.status_code}：{r.text[:300]}")
            async for line in r.aiter_lines():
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
                    if delta.get("content"):
                        parts.append(delta["content"])
                        if on_text:
                            on_text(delta["content"])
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
