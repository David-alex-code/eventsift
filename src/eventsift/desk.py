"""接真实信号时的调度台：信号源只管往里放，规则和分类器当场判断，要问大模型的另外排队。

分开排队是为了不互相挡：一条信号在等大模型时，后面来的急事照样马上提醒。
用户说话时，正在问的这一批立刻中断，放回队里。一答完就趁空把攒着的都问掉，不等满时间，因为下一句随时会来。
用户一直说、等太久的疑似急事不再等，直接提醒。
要提醒的如果像是在重复刚提醒过的事，先问一下大模型；是重复就收进那一条，不再弹（见 merge.py）。
合并提问和单独复核的做法与 pipelines.Cascade 相同。
"""

from __future__ import annotations

import queue
import threading
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from typing import Protocol

from .classifier import Guess, Route
from .events import Action, Event
from .live import Live
from .merge import Merger, Shown
from .models import Interrupted
from .triage import parse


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
    into: str | None = None  # 和先前这条提醒说的是同一件事，收进去了，不用再弹


@dataclass(frozen=True)
class _Waiting:
    event: Event
    guess: Guess | None  # 只有等着比对的才没有
    came: float
    due: float
    alone: bool = False  # 要单独复核
    like: tuple[Shown, ...] = ()  # 已经定了要提醒，还要和这几条比一比是不是同一件事
    reason: str = ""
    first: tuple[Action, str] | None = None  # 要看第二眼：第一遍的结论，这一眼也说不急时照它办
    limit: float | None = None  # 收到后这么多秒还没比完，就照常提醒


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
        last_call: float = 8.5,
        merge: bool = True,
        compare_wait: float = 2.0,
    ):
        """model_coming 为真表示大模型正在启动：疑似急事先等它，最多等 patience 秒。有把握的急事不受影响。

        last_call 是疑似急事的期限：收到后这么多秒，用户还在说，或者还在排队等单独复核，就直接提醒。
        compare_wait 是为了看是不是重复，提醒最多多等几秒。
        """
        self.merger, self.compare_wait = Merger() if merge else None, compare_wait
        self.last_call = last_call
        self.model_coming, self.patience = model_coming, patience
        self.live, self.on_outcome, self.on_trouble = live, on_outcome, on_trouble
        self.urgent_wait, self.max_wait, self.max_batch, self.agree = urgent_wait, max_wait, max_batch, agree
        self._inbox: queue.SimpleQueue[tuple[Event, float] | None] = queue.SimpleQueue()
        self._pending: list[_Waiting] = []
        self._wake = threading.Condition()
        self._closing = False
        live.floor.on_free = self._hurry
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
        if got[0] is Action.NOTIFY and self.merger:
            waited = time.monotonic() - w.came
            ready = self.live.model is not None and not self.model_coming() and waited < self.last_call
            like = self.merger.offer(w.event, always=not ready or self.live.wanted(w.event))
            if like:
                with self._wake:
                    self._pending.append(_Waiting(w.event, None, w.came, time.monotonic(), like=tuple(like), reason=got[1], limit=min(waited + self.compare_wait, self.last_call + 0.5)))
                    self._wake.notify()
                return
        self._tell(w, got)

    def _tell(self, w: _Waiting, got: tuple[Action, str], into: str | None = None) -> None:
        try:
            with self._reporting:  # 两个线程都会来报结论，一次只报一条
                self.on_outcome(Outcome(w.event, *got, time.monotonic() - w.came, into))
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
            if g.check:
                w = _Waiting(e, g, came, came, alone=True, first=(g.action, "细看后认为不急"))
            else:
                w = _Waiting(e, g, came, came + (self.urgent_wait if g.route is Route.SUSPECT else self.max_wait))
            with self._wake:
                self._pending.append(w)
                self._wake.notify()
        with self._wake:
            self._closing = True
            self._wake.notify()

    def _hold(self) -> bool:
        oldest = min((w.came for w in self._pending), default=time.monotonic())
        return self.model_coming() and time.monotonic() - oldest < self.patience

    def _consult(self) -> None:
        while self._wait_until_due():
            free = self.live.floor.quiet(self._can_yield())
            self._give_up(talking=not free)
            if free and (batch := self._take()):
                self._ask(batch)

    def _hurry(self) -> None:
        with self._wake:
            self._pending = [replace(w, due=min(w.due, time.monotonic())) for w in self._pending]
            self._wake.notify()

    def _wait_until_due(self) -> bool:
        """等到该问大模型了。返回 False 表示全部判断完，可以收工。"""
        with self._wake:
            while not self._closing and self._hold():
                self._wake.wait(0.2)
            while not self._closing and len(self._pending) < self.max_batch:
                left = min((w.due for w in self._pending), default=None)
                if left is not None and (left := left - time.monotonic()) <= 0:
                    break
                self._wake.wait(left)
            return bool(self._pending) or not self._closing

    def _overdue(self, w: _Waiting) -> float:
        return time.monotonic() - w.came - (self.last_call if w.limit is None else w.limit)

    def _can_yield(self) -> float:
        """还能给对话让多久。每次最多半秒，好顾上刚来的疑似急事。"""
        with self._wake:
            return max(0.0, min([0.5, *(-self._overdue(w) for w in self._pending if w.like or w.guess.route is Route.SUSPECT)]))

    def _give_up(self, talking: bool) -> None:
        """到了期限就直接提醒。没人说话时，整批还是要问，但不再等一条条单独复核。"""
        with self._wake:
            late = [w for w in self._pending if self._overdue(w) >= 0 and (w.like or w.guess.route is Route.SUSPECT and (talking or w.alone))]
            self._pending = [w for w in self._pending if w not in late]
        for w in late:
            if w.like:
                self.merger.add(w.event)
                self._tell(w, (Action.NOTIFY, w.reason))
                continue
            if w.first and not w.guess.check:  # 第一遍已经说不急了，来不及看第二眼就照它办
                self._report(w, self.live.settle(w.event, *w.first))
                continue
            self._report(w, self.live.settle(w.event, Action.NOTIFY, "疑似急事，没来得及复核"))

    def _take(self) -> list[_Waiting]:
        with self._wake:
            self._pending.sort(key=lambda w: (not w.like, not w.alone, w.due))  # 比对的和复核的先问；装不下时，快到时间的先问
            ready = self._pending
            if self.model_coming() and not self._closing:  # 等不及的先走，刚来的接着等
                ready = [w for w in ready if time.monotonic() - w.came >= self.patience]
            batch = ready[: 1 if ready and (ready[0].alone or ready[0].like) else self.max_batch]
            self._pending = [w for w in self._pending if w not in batch]
            return batch

    def _put_back(self, waiting: Sequence[_Waiting]) -> None:
        with self._wake:
            self._pending[:0] = waiting

    def _compare(self, w: _Waiting) -> None:
        """看是不是在重复刚提醒过的事。任何一步不顺，都照常提醒。"""
        into = None
        try:
            for s in w.like:
                if self._overdue(w) >= 0:
                    break
                if self.live.compare(s, w.event, timeout=0.5) and self.merger.fold(s, w.event):
                    into = s.id
                    break
        except Interrupted:  # 用户说话了，放回去。到了期限会照常提醒
            self._put_back([w])
            return
        except Exception as err:
            self.on_trouble(f"没比出是不是同一件事，照常提醒：{err}")
        if into is None:
            self.merger.add(w.event)
        self._tell(w, (Action.NOTIFY, w.reason), into)

    def _second(self, w: _Waiting) -> None:
        """第一遍说不急，但分类器有疑心：换一种问法再看一眼。"""
        action, why = w.first
        try:
            if self.live.model is None:
                raise RuntimeError("没有接大模型")
            if self.live.second(w.guess.seen(w.event), w.guess.check, timeout=0.5):
                action, why = Action.NOTIFY, "细看后认为急"
        except Interrupted:
            self._put_back([w])
            return
        except Exception as err:
            if self.live.model is not None:
                self.on_trouble(f"大模型这次没帮上忙：{err}")
            if w.guess.check:
                action, why = Action.NOTIFY, "疑似急事，没有大模型复核"
        self._report(w, self.live.settle(w.event, action, why))

    def _ask(self, batch: Sequence[_Waiting]) -> None:
        if batch[0].like:
            self._compare(batch[0])
            return
        if batch[0].first:
            self._second(batch[0])
            return
        try:
            if self.live.model is None:
                raise RuntimeError("没有接大模型")
            said = parse(self.live.judge([w.guess.seen(w.event) for w in batch], timeout=0.5).text, len(batch))
            if said is None:
                raise ValueError("大模型的回答看不懂")
        except Interrupted:  # 用户说话了。一条都还没报，整批原样放回去，时间照旧从收到时算
            self._put_back(batch)
            return
        except Exception as err:
            if self.live.model is not None:
                self.on_trouble(f"大模型这次没帮上忙，疑似急事先提醒你：{err}")
            for w in batch:  # 宁可多提醒一次，也不能让疑似急事悄悄进汇总
                action = Action.NOTIFY if w.guess.route is Route.SUSPECT else w.guess.action
                self._report(w, self.live.settle(w.event, action, "疑似急事，没有大模型复核"))
            return
        for w, action in zip(batch, said):
            if len(batch) > 1 and action is Action.NOTIFY and w.guess.urgent < self.agree:
                self._put_back([replace(w, alone=True, due=w.came)])
                continue
            why = "大模型判断"
            if len(batch) > 1 and action is Action.DIGEST and w.guess.action is not Action.DIGEST:
                action, why = Action.RECORD, "不像正事，不进汇总"
            if action is not Action.NOTIFY and self.live.doubtful(w.event, w.guess):
                self._put_back([replace(w, alone=True, due=w.came, first=(action, why))])
            else:
                self._report(w, self.live.settle(w.event, action, why))
