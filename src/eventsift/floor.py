"""谁先用大模型：用户的对话永远排在后台判断前面。

同一时刻只发一个请求。用户说话时，正在跑的后台判断立刻断开；对话答完之前，后台不再开始新的。
被断开的判断由调用方留着重问，这里只负责让路。
"""

from __future__ import annotations

import threading
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager

from .models import Interrupted, Model, Reply, Stop


class Floor:
    def __init__(self) -> None:
        self._cond = threading.Condition()
        self._one_talk = threading.Lock()  # 两个窗口同时说话时，一句一句来
        self._talks = 0
        self._job: Stop | None = None  # 正在跑的后台判断
        self.on_free: Callable[[], None] = lambda: None  # 对话答完、没人说话时叫一声

    @contextmanager
    def talk(self) -> Iterator[None]:
        """一整轮对话都占着，中间几次调用之间也不让后台插进来。"""
        with self._cond:
            self._talks += 1
            if self._job:
                self._job.set()
        try:
            with self._one_talk:
                with self._cond:  # 能停的很快就停；停不下来的不等，由模型服务自己排队
                    self._cond.wait_for(lambda: self._job is None or not self._job.works)
                yield
        finally:
            with self._cond:
                self._talks -= 1
                free = not self._talks
                self._cond.notify_all()
            if free:
                self.on_free()

    def quiet(self, timeout: float | None = None) -> bool:
        """等到没人说话。到时间还在说就返回 False。"""
        with self._cond:
            return self._cond.wait_for(lambda: not self._talks, timeout)

    def judge(self, model: Model, system: str, user: str, max_tokens: int, timeout: float | None = None) -> Reply:
        """后台判断。没人说话才开始；中途有人说话，或者等了 timeout 秒还没轮到，都抛出 Interrupted。"""
        job = Stop(works=getattr(model, "interactive", False))
        end = None if timeout is None else time.monotonic() + timeout
        with self._cond:
            left = None if end is None else end - time.monotonic()
            if not self._cond.wait_for(lambda: not self._talks and self._job is None, left):
                raise Interrupted
            self._job = job
        try:
            return model.chat(system, user, max_tokens, stop=job) if job.works else model.chat(system, user, max_tokens)
        finally:
            with self._cond:
                self._job = None
                self._cond.notify_all()
