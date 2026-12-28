"""把一次运行和标准答案对比，算出成绩。"""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, fields

from .events import Action, strip_counter
from .pipelines import Run
from .scenarios import Stream


def percentile(values: Sequence[float], q: float) -> float | None:
    """最近秩法，返回的一定是真实出现过的值。样本少时不做插值，避免看起来比实际精确。"""
    if not values:
        return None
    return sorted(values)[max(0, math.ceil(q * len(values)) - 1)]


@dataclass
class Score:
    """只存计数和原始样本，方便跨场景合并后再算比例，避免“平均的平均”。"""

    events: int = 0
    calls: int = 0
    tokens: int = 0
    by_rule: int = 0
    by_classifier: int = 0
    incidents: int = 0
    missed: int = 0
    reminders: int = 0
    false_alarms: int = 0  # 提醒了，但不是急事
    repeats: int = 0  # 同一件急事重复提醒
    extra_digest: int = 0  # 闲聊、广告却进了汇总
    digests: int = 0  # 应该进汇总的正事，重复的不算
    lost_digest: int = 0  # 其中既没提醒也没进汇总的
    parse_failures: int = 0
    merged: int = 0  # 收进先前提醒里的
    wrong_merged: int = 0  # 其中其实是另一件事的
    urgent_delay: tuple[float, ...] = ()
    chat_wait: tuple[float, ...] = ()
    chat_idle: tuple[float, ...] = ()

    def __add__(self, other: Score) -> Score:
        return Score(**{f.name: getattr(self, f.name) + getattr(other, f.name) for f in fields(self)})


def score(run: Run, stream: Stream) -> Score:
    s = Score(events=len(stream.events), calls=run.calls, tokens=run.tokens_in + run.tokens_out)
    s.parse_failures = run.parse_failures
    s.chat_wait, s.chat_idle = tuple(run.chat_waits), tuple(run.chat_idle)
    began: dict[str, float] = {}
    alerts: dict[str, list[float]] = {}
    kept: dict[tuple[str, str], bool] = {}
    for e in stream.events:
        label, d = stream.labels[e.id], run.decisions[e.id]
        s.by_rule += d.by == "rule"
        s.by_classifier += d.by == "classifier"
        if label.incident:
            began.setdefault(label.incident, e.ts)
        s.extra_digest += d.action is Action.DIGEST and label.action in (Action.RECORD, Action.IGNORE)
        if label.action is Action.DIGEST:
            key = (e.sender, strip_counter(e.summary))
            kept[key] = kept.get(key, False) or d.action in (Action.DIGEST, Action.NOTIFY)
        if d.into:
            s.merged += 1
            s.wrong_merged += label.incident is None or label.incident != stream.labels[d.into].incident
        elif d.action is Action.NOTIFY:
            s.reminders += 1
            if label.incident:
                alerts.setdefault(label.incident, []).append(d.at)
            else:
                s.false_alarms += 1
    s.digests, s.lost_digest = len(kept), sum(not ok for ok in kept.values())
    s.incidents = len(began)
    s.missed = len(began.keys() - alerts.keys())
    s.repeats = sum(len(v) - 1 for v in alerts.values())
    s.urgent_delay = tuple(min(v) - began[k] for k, v in alerts.items())
    return s


def _num(v: float | None, unit: str = "") -> str:
    return "—" if v is None else f"{v:.1f}{unit}"


def table(rows: Iterable[tuple[str, str, Score]], baseline: str = "direct") -> str:
    """Markdown 表格。rows 是 (场景, 流水线, 成绩)。"""
    rows = list(rows)
    base = {scene: s.tokens for scene, name, s in rows if name == baseline}
    out = [
        "| 场景 | 流水线 | 信号 | 模型调用 | Token | 比基线少 | 急事漏报 | 误打扰 | 重复提醒 | 多进汇总 | 正事丢失 | 急事提醒 P95 | 对话首字 P50 / P95 |",
        "|---|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|",
    ]
    for scene, name, s in rows:
        b = base.get(scene)
        saved = "—" if name == baseline or not b else f"{1 - s.tokens / b:.1%}"
        out.append(
            f"| {scene} | {name} | {s.events} | {s.calls} | {s.tokens:,} | {saved} | {s.missed}/{s.incidents} "
            f"| {s.false_alarms} | {s.repeats} | {s.extra_digest} | {s.lost_digest}/{s.digests} | {_num(percentile(s.urgent_delay, 0.95), ' 秒')} "
            f"| {_num(percentile(s.chat_wait, 0.5))} / {_num(percentile(s.chat_wait, 0.95), ' 秒')} |"
        )
    return "\n".join(out)
