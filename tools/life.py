"""把 life_cases 里的句子排成四个工作日。答案和信号分开。排法和考题一起锁定。

人聊天是一阵一阵的：一天 10 小时分成十几阵，每阵里几件事交错着来，阵与阵之间隔很久。
"""

import random

from eventsift.events import Action, Event
from eventsift.scenarios import BANKS, Label, Stream

DAYS, HOURS = 4, 10
_ACTIONS = {"FALSE_URGENT": Action.RECORD, "DIGEST": Action.DIGEST, "IGNORE": Action.IGNORE, "CHATTER": Action.RECORD}


def rows(case: str | list[str]) -> list[tuple[bool, str, str, str, str]]:
    """拆成 (是不是急的那条, 来源, 会话, 发送人, 正文)。"""
    if isinstance(case, str):
        return [(False, *case.split("|", 3))]
    source, channel, *_ = case[0].split("|", 3)
    first = case[0].split("|", 3)
    out = [(False, source, channel, first[2], first[3])]
    for line in case[1:]:
        who, text = line.lstrip("!").split("|", 1)
        out.append((line.startswith("!"), source, channel, who, text))
    return out


def day(bank, n: int) -> Stream:
    """第 n 天（从 0 起）。每件事只出现在一天里；只有应用切换、资源读数和少量重复推送是凑出来的。"""
    rng = random.Random(f"life/{n}")
    units = []  # 每件事：[(发生前要等几秒, 来源, 会话, 发送人, 正文, 类型, 答案)]

    def put(case, label, sure: bool = False) -> None:
        unit = []
        for hot, source, channel, who, text in rows(case):
            mine = label if hot or sure or label.incident is None else Label(Action.RECORD)
            unit.append((rng.uniform(4, 40) if unit else 0.0, source, channel, who, text, mine))
        units.append(unit)

    urgent = random.Random("life/urgent").sample(bank.URGENT, len(bank.URGENT))[n::DAYS]
    for i, case in enumerate(urgent):
        put(case, Label(Action.NOTIFY, f"d{n}-{i}"), sure=isinstance(case, str))
    for kind, action in _ACTIONS.items():
        for case in random.Random(f"life/{kind}").sample(getattr(bank, kind), len(getattr(bank, kind)))[n::DAYS]:
            put(case, Label(action))
            if kind == "IGNORE" and rng.random() < 0.4:  # 同一条推送过一会儿又弹一次
                put(case, Label(action))
    apps = [i for i in BANKS["dev"].telemetry if i.kind == "window_changed"]
    for _ in range(40):
        i = rng.choice(apps)
        units.append([(0.0, i.source, i.channel, i.sender, i.text, Label(Action.RECORD))])
    rng.shuffle(units)

    out, t, left = [], 0.0, list(units)
    while left:
        t += rng.lognormvariate(0, 1.3) * 1800
        start = t
        for unit in [left.pop() for _ in range(min(len(left), rng.randint(4, 22)))]:
            start += rng.lognormvariate(1.0, 1.1)
            at = start
            for wait, source, channel, who, text, label in unit:
                at += wait
                kind = "window_changed" if source == "screen" else "transcript" if source == "voice" else "message" if source in ("im", "mail") else "notification"
                out.append((at, source, kind, channel, who, text, label))
            t = max(t, at)
    scale = HOURS * 3600 / max(x[0] for x in out)
    if scale < 1:  # 只压缩阵与阵之间的空当就够了；这里整体压，阵内也会略密一点
        out = [(x[0] * scale, *x[1:]) for x in out]
    out.sort(key=lambda x: x[0])
    events, labels = [], {}
    for k, (at, source, kind, channel, who, text, label) in enumerate(out):
        e = Event(id=f"life{n}-{k:04d}", ts=round(at, 3), source=source, kind=kind, channel=channel, sender=who, summary=text)
        events.append(e)
        labels[e.id] = label
    return Stream(f"day{n + 1}", events, labels)
