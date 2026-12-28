"""用语料拼出带标准答案的信号流。答案和信号分开存放，被测系统只能拿到信号。"""

from __future__ import annotations

import json
import math
import random
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path

from .corpus import DEV, Bank, Item
from .corpus_seen import SEEN
from .corpus_seen3 import SEEN3
from .corpus_seen4 import SEEN4
from .corpus_seen5 import SEEN5
from .corpus_test import TEST
from .events import Action, Event, read_events, write_events


# 看过错误的测试语料不能再当测试，并入开发语料
BANKS = {
    "dev": Bank(**{f.name: sum((getattr(b, f.name) for b in (SEEN, SEEN3, SEEN4, SEEN5)), getattr(DEV, f.name)) for f in fields(Bank)}),
    "test": TEST,
}


@dataclass(frozen=True)
class Label:
    action: Action
    incident: str | None = None  # 同一件急事共用一个编号


@dataclass(frozen=True)
class Chat:
    ts: float
    text: str


@dataclass
class Stream:
    name: str
    events: list[Event]
    labels: dict[str, Label]
    chats: list[Chat] = field(default_factory=list)

    def compressed(self, times: float) -> Stream:
        """把时间压缩若干倍，用来加压：信号不变，来得更密。"""
        if times <= 0:
            raise ValueError("压缩倍数必须大于 0")
        events = [e.model_copy(update={"ts": e.ts / times}) for e in self.events]
        return Stream(self.name, events, self.labels, [Chat(c.ts / times, c.text) for c in self.chats])

    def save(self, folder: Path) -> None:
        folder.mkdir(parents=True, exist_ok=True)
        write_events(folder / f"{self.name}.events.jsonl", self.events)
        answer = {"labels": {k: asdict(v) for k, v in self.labels.items()}, "chats": [asdict(c) for c in self.chats]}
        (folder / f"{self.name}.answers.json").write_text(json.dumps(answer, ensure_ascii=False, indent=1), "utf-8")

    @classmethod
    def load(cls, folder: Path, name: str) -> Stream:
        raw = json.loads((folder / f"{name}.answers.json").read_text("utf-8"))
        labels = {k: Label(Action(v["action"]), v["incident"]) for k, v in raw["labels"].items()}
        events = list(read_events(folder / f"{name}.events.jsonl"))
        return cls(name, events, labels, [Chat(**c) for c in raw["chats"]])


@dataclass(frozen=True)
class Spec:
    title: str
    minutes: float
    background: int  # 背景信号条数
    mix: dict[str, float]  # 各类背景信号的比例
    urgent: int  # 急事件数
    repeat: tuple[int, int] = (1, 1)  # 每条背景信号重复几次
    burst: float = 2.8  # 间隔的对数标准差，越大越扎堆


SPECS = {
    "daily": Spec("日常低频", 120, 60, {"chatter": 4, "ignore": 1.5, "digest": 1.5, "false_urgent": 0.5, "telemetry": 2.5}, 3),
    "storm": Spec("消息风暴", 15, 220, {"chatter": 8, "ignore": 0.5, "digest": 0.5, "false_urgent": 0.7, "telemetry": 0.8}, 5),
    "repeat": Spec("重复通知", 60, 30, {"chatter": 1, "ignore": 3, "digest": 4, "false_urgent": 0.5, "telemetry": 1}, 5, (2, 7)),
    "urgent": Spec("急事插队", 30, 110, {"chatter": 5, "ignore": 1, "digest": 1, "false_urgent": 2, "telemetry": 1}, 12),
}

_ACTIONS = {
    "chatter": Action.RECORD,
    "ignore": Action.IGNORE,
    "digest": Action.DIGEST,
    "false_urgent": Action.RECORD,
    "telemetry": Action.RECORD,
}


def burstiness(times: list[float]) -> float:
    """B = (σ-μ)/(σ+μ)。0 是随机到达，越接近 1 越扎堆，-1 是等间隔。"""
    gaps = [b - a for a, b in zip(times, times[1:])]
    if len(gaps) < 2:
        return 0.0
    mu = sum(gaps) / len(gaps)
    sd = math.sqrt(sum((g - mu) ** 2 for g in gaps) / len(gaps))
    return (sd - mu) / (sd + mu) if sd + mu else 0.0


def _bursty_times(rng: random.Random, n: int, span: float, sigma: float) -> list[float]:
    gaps = [rng.lognormvariate(0, sigma) for _ in range(n + 1)]
    scale = span / sum(gaps)
    out, t = [], 0.0
    for g in gaps[:-1]:
        t += g * scale
        out.append(t)
    return out


def generate(name: str, split: str, seed: int) -> Stream:
    spec, bank = SPECS[name], BANKS[split]
    rng = random.Random(f"{name}/{split}/{seed}")
    span = spec.minutes * 60
    rows: list[tuple[float, Item, Label]] = []

    draw = _Drawer(rng, bank)
    kinds, weights = zip(*spec.mix.items())
    for t in _bursty_times(rng, spec.background, span, spec.burst):
        kind = rng.choices(kinds, weights)[0]
        item = draw(kind)
        label = Label(_ACTIONS[kind])
        times = rng.randint(*spec.repeat)
        for k in range(times):
            text = item.text if k == 0 else f"[{k + 1}条] {item.text}"
            rows.append((t + k * rng.uniform(5, 60), _with_text(item, text), label))

    # 急事均匀分段后随机落点，避免全挤在一起
    for i, item in enumerate(_urgent_items(name, split, seed)):
        t = span * (i + rng.uniform(0.15, 0.85)) / spec.urgent
        label = Label(Action.NOTIFY, f"{name}-{i}")
        for k in range(rng.randint(*spec.repeat)):
            text = item.text if k == 0 else f"[{k + 1}条] {item.text}"
            rows.append((t + k * rng.uniform(5, 60), _with_text(item, text), label))

    rows.sort(key=lambda r: r[0])
    events, labels = [], {}
    for n, (t, item, label) in enumerate(rows):
        e = Event(
            id=f"{name}-{seed}-{n:04d}", ts=round(t, 3), source=item.source, kind=item.kind,
            channel=item.channel, sender=item.sender, summary=item.text, urgency=item.urgency,
        )
        events.append(e)
        labels[e.id] = label
    chats = _chats(rng, bank, events, span)
    return Stream(name, events, labels, chats)


def _urgent_items(name: str, split: str, seed: int) -> list[Item]:
    """各场景、各种子轮流取，整套急事用完一遍才会重复，漏报率才不会被少数几句左右。"""
    bank = BANKS[split].urgent
    order = random.Random(f"urgent/{split}").sample(bank, len(bank))
    names = list(SPECS)
    start = (seed - 1) * sum(s.urgent for s in SPECS.values()) + sum(SPECS[n].urgent for n in names[: names.index(name)])
    return [order[(start + i) % len(order)] for i in range(SPECS[name].urgent)]


class _Drawer:
    """不放回地取背景信号，取完了再现编。

    语料句子有限，直接随机取会造出大量一模一样的消息，去重的效果会虚高。
    真正的重复只由 Spec.repeat 产生。
    """

    def __init__(self, rng: random.Random, bank: Bank):
        self.rng, self.bank = rng, bank
        self.pools = {k: rng.sample(v, len(v)) for k in _ACTIONS if (v := getattr(bank, k))}
        self.combos = [(a, b) for a in bank.topics for b in bank.remarks]
        rng.shuffle(self.combos)
        self.rooms = sorted({(i.channel, i.sender) for i in bank.chatter if i.source == "im"})

    def __call__(self, kind: str) -> Item:
        rng = self.rng
        if kind == "telemetry":
            item = rng.choice(self.bank.telemetry)
            if item.kind == "metric":
                return _with_text(item, f"CPU 占用 {rng.randint(5, 95)}%，内存占用 {rng.randint(30, 90)}%")
            return item
        if self.pools[kind]:
            return self.pools[kind].pop()
        if kind in ("ignore", "digest"):
            item = rng.choice(getattr(self.bank, kind))
            return _with_text(item, f"{item.text}（编号 {rng.randint(1000, 9999)}）")
        topic, remark = self.combos.pop()
        room, sender = rng.choice(self.rooms)
        return Item("im", "message", room, sender, f"{topic}{remark}")


def _with_text(item: Item, text: str) -> Item:
    return item if text == item.text else Item(item.source, item.kind, item.channel, item.sender, text, item.urgency)


def _chats(rng: random.Random, bank: Bank, events: list[Event], span: float, n: int = 8) -> list[Chat]:
    """一半随机时刻，一半紧跟在信号后面，专门看忙的时候对话会不会卡。"""
    times = [rng.uniform(0, span) for _ in range(n // 2)]
    times += [e.ts + 0.5 for e in rng.sample(events, min(n - n // 2, len(events)))]
    return [Chat(round(t, 3), rng.choice(bank.chats)) for t in sorted(times)]
