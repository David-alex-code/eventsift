"""几条处理流水线，跑在同一个虚拟时钟上。

到达时间用信号流里的时间，推理耗时用模型真实花掉的时间，排队由虚拟时钟计算。
这样几小时的信号流不用真等几小时，排队和延迟仍然可信。

模型队列是先来先服务，各条流水线完全一样，测到的差距只来自“少问、合着问”。
对话优先和打断在 floor.py 里，要靠真的断开连接才作数，所以不在这里模拟，用 tools/bench_talk.py 按真实时间测。
"""

from __future__ import annotations

import heapq
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from itertools import count

from . import look
from .classifier import Classifier, Guess, Route
from .events import Action, Event
from .merge import MAX_TOKENS, Merger, Shown, question, repeated
from .merge import SYSTEM as MERGE_SYSTEM
from .models import Model, Reply
from .rulechat import RuleChat
from .rules import RuleEngine
from .scenarios import Chat, Stream
from .triage import SYSTEM, parse, render

CHAT_SYSTEM = "你是用户的个人助理，用中文简短回答。"
# 能用聊天改规则时，走到闲聊这一步的话都没有改动任何设置，不能让模型说“已经帮你静音了”
CHAT_ONLY_SYSTEM = CHAT_SYSTEM + "你改不了提醒设置，也定不了闹钟，不要说已经设好；用户想改提醒时，请他说清楚哪些消息要提醒、哪些不要。"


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
    into: str | None = None  # 和先前这条提醒说的是同一件事，收进去了，没有再弹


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
    looks: int = 0  # 其中让大模型细看的次数
    compares: int = 0  # 其中看是不是同一件事的次数
    tokens_in: int = 0
    tokens_out: int = 0
    tokens_estimated: bool = False
    parse_failures: int = 0
    chat_waits: list[float] = field(default_factory=list)  # 用户说完到看见第一个字
    chat_idle: list[float] = field(default_factory=list)  # 其中纯推理的部分，相当于不排队时的延迟
    max_queue_wait: float = 0.0
    rule_changes: list[dict] = field(default_factory=list)  # 聊天改规则：原话、回话、生效时刻、花掉的 Token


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

    chat_system = CHAT_SYSTEM

    def _on_chat(self, now: float, chat: Chat) -> None:
        start, _, reply = self.server.submit(now, lambda: self.model.chat(self.chat_system, chat.text, 60))
        self.out.chat_waits.append(start - now + reply.first_token_s)
        self.out.chat_idle.append(reply.first_token_s)

    def ask(self, now: float, events: list[Event]) -> None:
        start, end, reply = self.server.submit(now, lambda: self.model.chat(SYSTEM, render([self.seen(e) for e in events]), 40 + 8 * len(events)))
        o = self.out
        o.calls += 1
        o.tokens_in += reply.tokens_in
        o.tokens_out += reply.tokens_out
        o.tokens_estimated |= reply.tokens_estimated
        o.max_queue_wait = max(o.max_queue_wait, start - now)
        actions = parse(reply.text, len(events))
        if actions is None:
            o.parse_failures += 1
            for e in events:
                self.decide(e, self.unreadable(e), end, "fallback", "模型输出无法解析")
            return
        for e, action in zip(events, actions, strict=True):
            self.settle(end, e, action, alone=len(events) == 1)

    def seen(self, e: Event) -> Event:
        """给模型看的样子。"""
        return e

    def unreadable(self, e: Event) -> Action:
        """看不懂模型的回答时放进汇总：不打扰，也不丢。"""
        return Action.DIGEST

    def settle(self, at: float, e: Event, action: Action, alone: bool) -> None:
        """模型给出了一条结论。子类可以在这里决定要不要再问一遍。"""
        self.decide(e, action, at, "model")

    def decide(self, e: Event, action: Action, at: float, by: str, reason: str = "") -> None:
        """所有结论都从这里出去。"""
        self.finish(e, Decision(action, at, by, reason))

    def finish(self, e: Event, d: Decision) -> None:
        self.out.decisions[e.id] = d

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
        rule_chat: bool = False,
    ):
        """rule_chat 打开后，用户说的话会先看是不是在改规则。"""
        super().__init__(model, concurrency)
        self._make_engine, self.max_wait, self.max_batch, self.rule_chat = engine, max_wait, max_batch, rule_chat

    def reset(self) -> None:
        self.engine = self._make_engine()  # 每次运行从头开始，去重记录不能带到下一轮
        self.history: deque[tuple[Event, Action]] = deque(maxlen=500)  # 最近的信号和套用户规则之前的结论，试算用
        self.rules = RuleChat(self.model, self.engine, self.history) if self.rule_chat else None
        self.chat_system = CHAT_ONLY_SYSTEM if self.rule_chat else CHAT_SYSTEM
        self.pending: list[Event] = []
        self._batch_no = 0

    def on_event(self, now: float, e: Event) -> None:
        verdict = self.engine.judge(e)
        if verdict.action is not None:
            super().decide(e, verdict.action, now, "rule", verdict.reason)
            if not verdict.duplicate_of:
                self.history.append((e, verdict.judged or verdict.action))
            return
        self.on_unsure(now, e)

    def decide(self, e: Event, action: Action, at: float, by: str, reason: str = "") -> None:
        # 在出口处套用户规则：改规则时已经在排队的信号，也按新规则走
        self.history.append((e, action))
        after, why = self.engine.limit(e, action)
        super().decide(e, after, at, "rule" if why else by, why or reason)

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
        if item[0] == "plan":
            self._apply_plan(now, *item[1])
        elif item == ("flush", self._batch_no) and self.pending:
            self._flush(now)

    def _on_chat(self, now: float, chat: Chat) -> None:
        if self.rules is None:
            super()._on_chat(now, chat)
            return
        plans = []

        def job() -> Reply:
            plan, reply = self.rules.parse(chat.text, now)
            plans.append(plan)
            return reply

        _, end, reply = self.server.submit(now, job)
        self._push(end, ("plan", (chat, plans[0], reply.tokens_in + reply.tokens_out)))

    def _apply_plan(self, now: float, chat: Chat, plan: object, tokens: int) -> None:
        answer = self.rules.apply(plan, chat.text, now)
        self.out.rule_changes.append({"at": now, "waited": now - chat.ts, "text": chat.text, "kind": answer.kind, "answer": answer.text, "tokens": tokens})
        if answer.kind == "chat":  # 不是改规则，照常回答；多等的时间算进首字延迟
            super()._on_chat(now, chat)
            self.out.chat_waits[-1] += now - chat.ts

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

    def __init__(self, model: Model, concurrency: int = 1, *, classifier: Classifier, urgent_wait: float = 7.0, agree: float = 0.5, merge: bool = False, look: bool = True, **kw):
        """merge 打开后，不同来源说的同一件急事只提醒一次。look 打开后，分类器有疑心的让大模型细看（见 look.py）。"""
        super().__init__(model, concurrency, **kw)
        self.classifier, self.urgent_wait, self.agree, self.merge, self.look = classifier, urgent_wait, agree, merge, look

    def reset(self) -> None:
        super().reset()
        self._guess: dict[str, Guess] = {}
        self.merger = Merger() if self.merge else None

    def finish(self, e: Event, d: Decision) -> None:
        if self.merger and d.action is Action.NOTIFY and (like := self.merger.offer(e, self.engine.wanted(e))):
            self._push(d.at, ("compare", (e, d, like)))
        else:
            super().finish(e, d)

    def _compare(self, now: float, e: Event, d: Decision, like: list[Shown]) -> None:
        o, into = self.out, None
        for s in like:
            _, now, reply = self.server.submit(now, lambda: self.model.chat(MERGE_SYSTEM, question(s, e), MAX_TOKENS))  # noqa: B023
            o.calls += 1
            o.compares += 1
            o.tokens_in += reply.tokens_in
            o.tokens_out += reply.tokens_out
            if repeated(reply.text) and self.merger.fold(s, e):
                into = s.id
                break
        else:
            self.merger.add(e)
        super().finish(e, replace(d, at=now, into=into))

    def on_unsure(self, now: float, e: Event) -> None:
        t0 = time.perf_counter()
        g = self._guess[e.id] = self.classifier.guess(e)
        now += time.perf_counter() - t0  # 分类器花的时间也算进延迟
        silent = self.engine.limit(e, Action.NOTIFY)[0] is not Action.NOTIFY
        if silent and g.route in (Route.SUSPECT, Route.SWEEP):
            self.decide(e, g.action, now, "classifier", "用户规则不让提醒，不必再问大模型")
        elif g.route in (Route.ALERT, Route.SETTLED):
            self.decide(e, g.action, now, "classifier", f"急事概率 {g.urgent:.3f}")
        elif g.check and self.look:
            self._push(now, ("look", e))
        else:
            self._push(now, (g.route, e))

    def seen(self, e: Event) -> Event:
        return self._guess[e.id].seen(e)

    def unreadable(self, e: Event) -> Action:
        """疑似急事直接提醒，其他听分类器的。和 desk.py 一致。"""
        g = self._guess[e.id]
        return Action.NOTIFY if g.route is Route.SUSPECT else g.action

    def on_timer(self, now: float, item: object) -> None:
        what, arg = item
        if what == "recheck":
            self.out.rechecks += 1
            self.ask(now, [arg])
        elif what == "compare":
            self._compare(now, *arg)
        elif what == "look":
            self._look(now, [arg])
        elif what is Route.SUSPECT:
            self.enqueue(now, arg, self.urgent_wait)
            if sum(map(self._doubtful, self.pending)) >= look.GROUP:  # 够看一次了，不用再等
                self._flush(now)
        elif what is Route.SWEEP:
            self.enqueue(now, arg)
        else:
            super().on_timer(now, item)

    def _flush(self, now: float) -> None:
        batch, self.pending = self.pending, []
        self._batch_no += 1
        doubtful = [e for e in batch if self._doubtful(e)]
        for i in range(0, len(doubtful), look.GROUP):
            self._look(now, doubtful[i : i + look.GROUP])
        if rest := [e for e in batch if e not in doubtful]:
            self.ask(now, rest)

    def _doubtful(self, e: Event) -> bool:
        return self.look and look.needed(self._guess[e.id]) and self.engine.limit(e, Action.NOTIFY)[0] is Action.NOTIFY

    def _look(self, now: float, events: list[Event]) -> None:
        start, end, reply = self.server.submit(now, lambda: self.model.chat(*look.prompt([self.seen(e) for e in events], self._guess[events[0].id].crisis)))
        o = self.out
        o.calls += 1
        o.looks += 1
        o.tokens_in += reply.tokens_in
        o.tokens_out += reply.tokens_out
        o.tokens_estimated |= reply.tokens_estimated
        o.max_queue_wait = max(o.max_queue_wait, start - now)
        for e, urgent in zip(events, look.read(reply.text, len(events)), strict=True):
            if urgent is None:
                o.parse_failures += 1
                self.decide(e, self.unreadable(e), end, "fallback", "模型输出无法解析")
            else:
                self.decide(e, Action.NOTIFY if urgent else self._guess[e.id].action, end, "model", "细看后认为急" if urgent else "细看后认为不急")

    def settle(self, at: float, e: Event, action: Action, alone: bool) -> None:
        g = self._guess[e.id]
        if action is Action.NOTIFY and not alone and g.urgent < self.agree and self.engine.limit(e, Action.NOTIFY)[0] is Action.NOTIFY:
            self._push(at, ("recheck", e))
        elif action is Action.DIGEST and not alone and g.action is not Action.DIGEST:
            # 一次看多条时，大模型容易把闲聊也列进汇总。分类器也觉得不像正事的就只记录
            self.decide(e, Action.RECORD, at, "classifier", "不像正事，不进汇总")
        else:
            super().settle(at, e, action, alone)
