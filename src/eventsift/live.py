"""按真实时间判断信号，用户随时能用一句话改规则。

run 是回放演示：疑似急事单独问大模型，不攒批。接真实信号用 desk.py。成绩以 bench 的虚拟时钟为准。
"""

from __future__ import annotations

import threading
import time
from collections import Counter, deque
from collections.abc import Callable, Iterable
from pathlib import Path

from .classifier import Classifier, Guess, Route
from .events import Action, Event
from .models import Model
from .pipelines import CHAT_ONLY_SYSTEM
from .rulechat import Answer, RuleChat
from .rules import Rule, RuleEngine
from .triage import SYSTEM, parse, render


# 没装分类器时用：一律交给大模型，它说急就是急
_NO_GUESS = Guess(Route.SUSPECT, Action.DIGEST, 1.0)


class Live:
    def __init__(self, model: Model | None, engine: RuleEngine, classifier: Classifier | None = None, rules_path: Path | None = None):
        self.model, self.engine, self.classifier = model, engine, classifier
        self.history: deque[tuple[Event, Action]] = deque(maxlen=500)
        self.rules = RuleChat(model, engine, self.history, rules_path)
        self.counts: Counter[Action] = Counter()
        self._lock = threading.Lock()  # 只护住规则和历史，调用模型时不占着

    def on_event(self, e: Event) -> tuple[Action, str]:
        """一条信号从头判断到底，要问大模型就原地等。"""
        got = self.triage(e)
        if not isinstance(got, Guess):
            return got
        said = parse(self.model.chat(SYSTEM, render([e]), 48).text, 1)
        return self.settle(e, said[0] if said else Action.DIGEST)

    def triage(self, e: Event) -> tuple[Action, str] | Guess:
        """只用规则和分类器，很快。能定就返回结论，要问大模型的返回分类器的看法。"""
        with self._lock:
            v = self.engine.judge(e)
            silent = self.engine.limit(e, Action.NOTIFY)[0] is not Action.NOTIFY
            if v.action is not None:
                if not v.duplicate_of:
                    self.history.append((e, v.judged or v.action))
                self.counts[v.action] += 1
                return v.action, v.reason
        if self.classifier is None:
            return _NO_GUESS
        g = self.classifier.guess(e)
        if silent or g.route in (Route.ALERT, Route.SETTLED):
            return self.settle(e, g.action, "分类器有把握" if g.route in (Route.ALERT, Route.SETTLED) else "你的规则不让提醒")
        return g

    def settle(self, e: Event, judged: Action, reason: str = "") -> tuple[Action, str]:
        with self._lock:  # 等模型的这会儿规则可能改了，用最新的
            action, why = self.engine.limit(e, judged)
            self.history.append((e, judged))
            self.counts[action] += 1
        return action, why or reason

    def say(self, text: str, now: float) -> str:
        return self.tell(text, now).text

    def tell(self, text: str, now: float) -> Answer:
        with self._lock:
            question = self.rules.prompt(text, now)
        plan, _ = self.rules.parse_prompt(question)
        with self._lock:
            answer = self.rules.apply(plan, text, now)
        if answer.kind == "chat":
            answer.text = self.model.chat(CHAT_ONLY_SYSTEM, text, 200).text.strip()
        return answer

    def undo(self, now: float) -> Answer:
        with self._lock:
            return self.rules.undo(now)

    def forget(self, group: str, now: float) -> bool:
        with self._lock:
            return self.rules.remove(group, now)

    def my_rules(self, now: float) -> list[list[Rule]]:
        with self._lock:
            return self.rules.groups(now)


def run(live: Live, events: Iterable[Event], speed: float, read: Callable[[], str], show: Callable[[str], None]) -> None:
    """后台放信号，前台读用户的话。信号的时间平移到现在，“今天”“两小时内”才说得通。"""
    from .replay import replay

    began, wall = time.monotonic(), time.time()
    now = lambda: wall + (time.monotonic() - began) * speed  # noqa: E731
    stop = threading.Event()

    def feed() -> None:
        first = None
        for e in replay(events, speed):
            if stop.is_set():
                return
            first = e.ts if first is None else first
            e = e.model_copy(update={"ts": wall + e.ts - first})
            action, reason = live.on_event(e)
            if action is Action.NOTIFY:
                show(f"【提醒】{e.sender or e.channel}：{e.summary}" + (f"（{reason}）" if reason.startswith("你的规则") else ""))
            elif reason.startswith("你的规则"):
                show(f"  （没打扰你）{e.sender or e.channel}：{e.summary}")

    thread = threading.Thread(target=feed, daemon=True)
    thread.start()
    try:
        while (text := read().strip()) not in ("退出", "exit", "quit"):
            if text:
                show(live.say(text, now()))
        stop.set()
    except EOFError:
        thread.join()  # 输入来自文件时，等信号放完
    except KeyboardInterrupt:
        stop.set()
    c = live.counts
    show(f"共 {sum(c.values())} 条信号：提醒 {c[Action.NOTIFY]}，汇总 {c[Action.DIGEST]}，记录 {c[Action.RECORD]}，忽略 {c[Action.IGNORE]}")
