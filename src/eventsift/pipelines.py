"""几条处理流水线，跑在同一个虚拟时钟上。

到达时间用信号流里的时间，推理耗时用模型真实花掉的时间，排队由虚拟时钟计算。
这样几小时的信号流不用真等几小时，排队和延迟仍然可信。

模型队列是先来先服务，各条流水线完全一样。所以现阶段测到的差距只来自“少问、合着问”，
不含对话优先和抢占，那是下一阶段的内容。
"""

from __future__ import annotations

import heapq
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from itertools import count

from .classifier import Classifier, Guess, Route
from .events import Action, Event
from .models import Model, Reply
from .rules import RuleEngine
from .scenarios import Chat, Stream
from .triage import SYSTEM, parse, render

CHAT_SYSTEM = "你是用户的个人助理，用中文简短回答。"


def warm_up(model: Model, max_batch: int = 20) -> None:
    """正式计时前把各种长度的请求都跑一遍。

    有些推理后端第一次遇到某种长度时要现编译，会慢几秒到十几秒，混进成绩里延迟就不可信了。
    """
    dummy = [
        Event(id=str(n), ts=0, source="im", kind="message", channel="预热", sender="预热", summary="这是一条用来预热的消息" + "啊" * n)
        for n in range(max_batch)
    ]
    for _ in range(2):
        for n in range(1, max_batch + 1):
            model.chat(SYSTEM, render(dummy[:n]), 8)
        model.chat(CHAT_SYSTEM, "你好", 8)


@dataclass
class Decision:
    action: Action
    at: float  # 得出结论的时刻
    by: str  # rule / classifier / model / fallback
    reason: str = ""


@dataclass
class Run:
    pipeline: str
    stream: str
    model: str
    simulated: bool
    concurrency: int
    decisions: dict[str, Decision] = field(default_factory=dict)
    calls: int = 0
    rechecks: int = 0  # 其中单独复核疑似急事的次数
    tokens_in: int = 0
    tokens_out: int = 0
    tokens_estimated: bool = False
    parse_failures: int = 0
    chat_waits: list[float] = field(default_factory=list)  # 用户说完到看见第一个字
    chat_idle: list[float] = field(default_factory=list)  # 其中纯推理的部分，相当于不排队时的延迟
    max_queue_wait: float = 0.0


class _Server:
    """最多同时处理 concurrency 个请求，先来先服务。"""

    def __init__(self, concurrency: int):
        if concurrency < 1:
            raise ValueError("并发数至少为 1")
        self._free = [0.0] * concurrency

    def submit(self, now: float, job: Callable[[], Reply]) -> tuple[float, float, Reply]:
        start = max(now, self._free[0])
        reply = job()
        heapq.heapreplace(self._free, start + reply.total_s)
        return start, start + reply.total_s, reply


class _Base:
    name = ""

    def __init__(self, model: Model, concurrency: int = 1):
        self.model, self.concurrency = model, concurrency

    def run(self, stream: Stream) -> Run:
        self.out = Run(self.name, stream.name, self.model.name, self.model.simulated, self.concurrency)
        self.server = _Server(self.concurrency)
        self._seq = count()
        self._heap: list[tuple[float, int, object]] = []
        for item in sorted([*stream.events, *stream.chats], key=lambda x: x.ts):
            self._push(item.ts, item)
        self.reset()
        while self._heap:
            now, _, item = heapq.heappop(self._heap)
            if isinstance(item, Event):
                self.on_event(now, item)
            elif isinstance(item, Chat):
                self._on_chat(now, item)
            else:
                self.on_timer(now, item)
        missing = {e.id for e in stream.events} - self.out.decisions.keys()
        if missing:
            raise RuntimeError(f"{len(missing)} 条信号没有结论")
        return self.out

    def _push(self, at: float, item: object) -> None:
        heapq.heappush(self._heap, (at, next(self._seq), item))

    def _on_chat(self, now: float, chat: Chat) -> None:
        start, _, reply = self.server.submit(now, lambda: self.model.chat(CHAT_SYSTEM, chat.text, 60))
        self.out.chat_waits.append(start - now + reply.first_token_s)
        self.out.chat_idle.append(reply.first_token_s)

    def ask(self, now: float, events: list[Event]) -> None:
        start, end, reply = self.server.submit(now, lambda: self.model.chat(SYSTEM, render(events), 40 + 8 * len(events)))
        o = self.out
        o.calls += 1
        o.tokens_in += reply.tokens_in
        o.tokens_out += reply.tokens_out
        o.tokens_estimated |= reply.tokens_estimated
        o.max_queue_wait = max(o.max_queue_wait, start - now)
        actions = parse(reply.text, len(events))
        if actions is None:
            # 看不懂模型的回答时放进汇总：不打扰，也不丢
            o.parse_failures += 1
            for e in events:
                o.decisions[e.id] = Decision(Action.DIGEST, end, "fallback", "模型输出无法解析")
            return
        for e, action in zip(events, actions, strict=True):
            self.settle(end, e, action, alone=len(events) == 1)

    def settle(self, at: float, e: Event, action: Action, alone: bool) -> None:
        """模型给出了一条结论。子类可以在这里决定要不要再问一遍。"""
        self.out.decisions[e.id] = Decision(action, at, "model")

    def reset(self) -> None: ...

    def on_event(self, now: float, e: Event) -> None:
        raise NotImplementedError

    def on_timer(self, now: float, item: object) -> None: ...


class Direct(_Base):
    """基线 A：来一条调一次。

    每次只发当前这一条，不带历史。实际产品往往还会塞进对话历史，Token 会更多，
    所以这是偏保守的基线。
    """

    name = "direct"

    def on_event(self, now: float, e: Event) -> None:
        self.ask(now, [e])


class Sift(_Base):
    """规则先筛，剩下的攒成一批再问。"""

    name = "sift"

    def __init__(
        self,
        model: Model,
        concurrency: int = 1,
        *,
        engine: Callable[[], RuleEngine],
        max_wait: float = 30.0,
        max_batch: int = 20,
    ):
        super().__init__(model, concurrency)
        self._make_engine, self.max_wait, self.max_batch = engine, max_wait, max_batch

    def reset(self) -> None:
        self.engine = self._make_engine()  # 每次运行从头开始，去重记录不能带到下一轮
        self.pending: list[Event] = []
        self._batch_no = 0

    def on_event(self, now: float, e: Event) -> None:
        verdict = self.engine.judge(e)
        if verdict.action is not None:
            self.out.decisions[e.id] = Decision(verdict.action, now, "rule", verdict.reason)
            return
        self.on_unsure(now, e)

    def on_unsure(self, now: float, e: Event) -> None:
        self.enqueue(now, e)

    def enqueue(self, now: float, e: Event, wait: float | None = None) -> None:
        """wait 是这一条最多等几秒。到时间后整批一起问，先到的也跟着走。"""
        self.pending.append(e)
        if wait is not None or len(self.pending) == 1:
            self._push(now + (self.max_wait if wait is None else wait), ("flush", self._batch_no))
        if len(self.pending) >= self.max_batch:
            self._flush(now)

    def on_timer(self, now: float, item: object) -> None:
        if item == ("flush", self._batch_no) and self.pending:
            self._flush(now)

    def _flush(self, now: float) -> None:
        batch, self.pending = self.pending, []
        self._batch_no += 1
        self.ask(now, batch)


class BatchOnly(Sift):
    """对照 B：只攒批，不用规则。用来看规则本身贡献了多少。"""

    name = "batch"

    def __init__(self, model: Model, concurrency: int = 1, **kw):
        super().__init__(model, concurrency, engine=lambda: RuleEngine([], dedup_window=0), **kw)


class Cascade(Sift):
    """规则 → 小分类器 → 大模型。

    疑似急事最多等 urgent_wait 秒，连同已经攒下的一起问。小模型一次看多条时很少漏掉急事，但容易误报：
    分类器也觉得像急事的，两边一致就提醒；分类器不觉得像的，再单独问一遍才提醒。
    """

    name = "cascade"

    def __init__(self, model: Model, concurrency: int = 1, *, classifier: Classifier, urgent_wait: float = 7.0, agree: float = 0.5, **kw):
        super().__init__(model, concurrency, **kw)
        self.classifier, self.urgent_wait, self.agree = classifier, urgent_wait, agree

    def reset(self) -> None:
        super().reset()
        self._guess: dict[str, Guess] = {}

    def on_unsure(self, now: float, e: Event) -> None:
        t0 = time.perf_counter()
        g = self._guess[e.id] = self.classifier.guess(e)
        now += time.perf_counter() - t0  # 分类器花的时间也算进延迟
        if g.route in (Route.ALERT, Route.SETTLED):
            self.out.decisions[e.id] = Decision(g.action, now, "classifier", f"急事概率 {g.urgent:.3f}")
        else:
            self._push(now, (g.route, e))

    def on_timer(self, now: float, item: object) -> None:
        what, arg = item
        if what == "recheck":
            self.out.rechecks += 1
            self.ask(now, [arg])
        elif what is Route.SUSPECT:
            self.enqueue(now, arg, self.urgent_wait)
        elif what is Route.SWEEP:
            self.enqueue(now, arg)
        else:
            super().on_timer(now, item)

    def settle(self, at: float, e: Event, action: Action, alone: bool) -> None:
        g = self._guess[e.id]
        if action is Action.NOTIFY and not alone and g.urgent < self.agree:
            self._push(at, ("recheck", e))
        elif action is Action.DIGEST and not alone and g.action is not Action.DIGEST:
            # 一次看多条时，大模型容易把闲聊也列进汇总。分类器也觉得不像正事的就只记录
            self.out.decisions[e.id] = Decision(Action.RECORD, at, "classifier", "不像正事，不进汇总")
        else:
            super().settle(at, e, action, alone)
