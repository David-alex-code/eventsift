"""接真实信号时的调度台：信号源只管往里放，规则和分类器当场判断，要问大模型的另外排队。

分开排队是为了不互相挡：一条信号在等大模型时，后面来的急事照样马上提醒。
合并提问和单独复核的做法与 pipelines.Cascade 相同。
"""

from __future__ import annotations

import queue
import threading
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Protocol

from .classifier import Guess, Route
from .events import Action, Event
from .live import Live
from .triage import SYSTEM, parse, render


class Source(Protocol):
    """信号源。run 一直跑到 stop 被设置，每来一条信号调一次 emit。"""

    title: str

    def run(self, emit: Callable[[Event], None], stop: threading.Event) -> None: ...


@dataclass(frozen=True)
class Outcome:
    event: Event
    action: Action
    reason: str
    waited: float  # 从收到信号到有结论，单位秒


@dataclass(frozen=True)
class _Waiting:
    event: Event
    guess: Guess
    came: float
    due: float


class Desk:
    def __init__(
        self,
        live: Live,
        on_outcome: Callable[[Outcome], None],
        on_trouble: Callable[[str], None],
        *,
        urgent_wait: float = 7.0,
        max_wait: float = 30.0,
        max_batch: int = 20,
        agree: float = 0.5,
        model_coming: Callable[[], bool] = lambda: False,
        patience: float = 20.0,
    ):
        """model_coming 为真表示大模型正在启动：疑似急事先等它，最多等 patience 秒。有把握的急事不受影响。"""
        self.model_coming, self.patience = model_coming, patience
        self.live, self.on_outcome, self.on_trouble = live, on_outcome, on_trouble
        self.urgent_wait, self.max_wait, self.max_batch, self.agree = urgent_wait, max_wait, max_batch, agree
        self._inbox: queue.SimpleQueue[tuple[Event, float] | None] = queue.SimpleQueue()
        self._pending: list[_Waiting] = []
        self._wake = threading.Condition()
        self._closing = False
        self._reporting = threading.Lock()
        self._sources: list[tuple[threading.Thread, threading.Event]] = []
        self._workers = [threading.Thread(target=f, daemon=True) for f in (self._dispatch, self._consult)]
        for w in self._workers:
            w.start()

    def emit(self, e: Event) -> None:
        self._inbox.put((e, time.monotonic()))

    def attach(self, source: Source) -> Callable[[], None]:
        """接上一个信号源，返回的函数用来单独停掉它。"""
        stop = threading.Event()

        def work() -> None:
            try:
                source.run(self.emit, stop)
            except Exception as err:  # 一个信号源坏了，其他的照常工作，但必须让用户知道
                self.on_trouble(f"{source.title}停了，收不到它的信号了：{err}")

        t = threading.Thread(target=work, daemon=True)
        self._sources.append((t, stop))
        t.start()
        return stop.set

    def close(self) -> None:
        """停掉信号源，把手上的信号判断完再返回。"""
        for _, stop in self._sources:
            stop.set()
        for t, _ in self._sources:
            t.join(5)
        self._inbox.put(None)
        for w in self._workers:
            w.join()

    def _report(self, w: _Waiting, got: tuple[Action, str]) -> None:
        try:
            with self._reporting:  # 两个线程都会来报结论，一次只报一条
                self.on_outcome(Outcome(w.event, *got, time.monotonic() - w.came))
        except Exception as err:  # 比如硬盘满了写不了日志。线程不能死，否则后面的提醒全没了
            self.on_trouble(f"有一条结论没能送到你面前（{got[0]}）：{err}")

    def _dispatch(self) -> None:
        while (got := self._inbox.get()) is not None:
            e, came = got
            try:
                g = self.live.triage(e)
            except Exception as err:
                self.on_trouble(f"有一条信号没判断成，先提醒你：{err}")
                g = Action.NOTIFY, "判断出错"
            if not isinstance(g, Guess):
                self._report(_Waiting(e, None, came, 0), g)
                continue
            wait = self.urgent_wait if g.route is Route.SUSPECT else self.max_wait
            with self._wake:
                self._pending.append(_Waiting(e, g, came, came + wait))
                self._wake.notify()
        with self._wake:
            self._closing = True
            self._wake.notify()

    def _hold(self) -> bool:
        oldest = min((w.came for w in self._pending), default=time.monotonic())
        return self.model_coming() and time.monotonic() - oldest < self.patience

    def _consult(self) -> None:
        while True:
            with self._wake:
                while not self._closing and self._hold():
                    self._wake.wait(0.2)
                while not self._closing and len(self._pending) < self.max_batch:
                    left = min((w.due for w in self._pending), default=None)
                    if left is not None and (left := left - time.monotonic()) <= 0:
                        break
                    self._wake.wait(left)
                self._pending.sort(key=lambda w: w.due)  # 装不下时，快到时间的先问
                ready = self._pending
                if self.model_coming() and not self._closing:  # 等不及的先走，刚来的接着等
                    ready = [w for w in ready if time.monotonic() - w.came >= self.patience]
                batch = ready[: self.max_batch]
                self._pending = [w for w in self._pending if w not in batch]
                if not batch:
                    if self._closing:
                        return
                    continue
            self._ask(batch)

    def _ask(self, batch: Sequence[_Waiting]) -> None:
        try:
            if self.live.model is None:
                raise RuntimeError("没有接大模型")
            said = parse(self.live.model.chat(SYSTEM, render([w.event for w in batch]), 40 + 8 * len(batch)).text, len(batch))
            if said is None:
                raise ValueError("大模型的回答看不懂")
        except Exception as err:
            if self.live.model is not None:
                self.on_trouble(f"大模型这次没帮上忙，疑似急事先提醒你：{err}")
            for w in batch:  # 宁可多提醒一次，也不能让疑似急事悄悄进汇总
                action = Action.NOTIFY if w.guess.route is Route.SUSPECT else w.guess.action
                self._report(w, self.live.settle(w.event, action, "疑似急事，没有大模型复核"))
            return
        for w, action in zip(batch, said):
            if len(batch) > 1 and action is Action.NOTIFY and w.guess.urgent < self.agree:
                self._ask([w])
            elif len(batch) > 1 and action is Action.DIGEST and w.guess.action is not Action.DIGEST:
                self._report(w, self.live.settle(w.event, Action.RECORD, "不像正事，不进汇总"))
            else:
                self._report(w, self.live.settle(w.event, action, "大模型判断"))
