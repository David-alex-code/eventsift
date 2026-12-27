"""规则层：不花 Token 的第一级筛选。

规则是纯数据，可以存成 JSON。以后“用一句话改规则”时，模型只负责生成这种数据，
执行仍由这里的代码完成。
"""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Sequence
from dataclasses import dataclass

from pydantic import BaseModel, ConfigDict

from .events import Action, Event


class Rule(BaseModel):
    """各条件之间是“并且”，一个条件内的多个值是“或者”。没写的条件不检查。"""

    model_config = ConfigDict(frozen=True, extra="forbid")

    id: str
    action: Action
    sources: tuple[str, ...] = ()
    kinds: tuple[str, ...] = ()
    channels: tuple[str, ...] = ()
    senders: tuple[str, ...] = ()
    any_words: tuple[str, ...] = ()
    no_words: tuple[str, ...] = ()
    min_urgency: int = 0
    max_length: int | None = None
    expires_at: float | None = None

    def matches(self, e: Event) -> bool:
        if self.expires_at is not None and e.ts >= self.expires_at:
            return False
        if self.sources and e.source not in self.sources:
            return False
        if self.kinds and e.kind not in self.kinds:
            return False
        if self.channels and e.channel not in self.channels:
            return False
        if self.senders and e.sender not in self.senders:
            return False
        if e.urgency < self.min_urgency:
            return False
        if self.max_length is not None and len(e.summary) > self.max_length:
            return False
        text = e.summary.lower()
        if self.any_words and not any(w.lower() in text for w in self.any_words):
            return False
        return not any(w.lower() in text for w in self.no_words)


@dataclass(frozen=True)
class Verdict:
    """action 为 None 表示规则拿不准，要交给下一级。"""

    action: Action | None
    reason: str
    duplicate_of: str | None = None


class RuleEngine:
    def __init__(self, rules: Sequence[Rule], dedup_window: float = 600.0):
        ids = [r.id for r in rules]
        if len(ids) != len(set(ids)):
            raise ValueError("规则 id 不能重复")
        self.rules = tuple(rules)
        self.dedup_window = dedup_window
        self._seen: OrderedDict[str, tuple[float, str]] = OrderedDict()

    def judge(self, e: Event) -> Verdict:
        # 窗口从第一次出现算起：一直重复的告警，每过一个窗口会重新判断一次，不会永远静音
        while self._seen:
            key, (first, _) = next(iter(self._seen.items()))
            if e.ts - first < self.dedup_window:
                break
            del self._seen[key]
        if e.dedup_key in self._seen:
            return Verdict(Action.RECORD, "重复", self._seen[e.dedup_key][1])
        self._seen[e.dedup_key] = (e.ts, e.id)

        for r in self.rules:
            if r.matches(e):
                return Verdict(r.action, f"规则 {r.id}")
        return Verdict(None, "规则拿不准")


# 只收开发集里见过的词，不看测试集
PROMO = ("秒杀", "优惠券", "满减", "退订", "会员日", "折扣", "清仓")


def default_rules() -> list[Rule]:
    """通用默认规则，按顺序取第一条命中的。

    只处理一眼能定的情况，宁可少判也不误判：带“急”字的普通消息不在这里放行，
    因为“急！谁有充电宝”和“急！服务器挂了”要看意思才能分清。
    """
    return [
        Rule(id="source-critical", action=Action.NOTIFY, sources=("system", "calendar"), min_urgency=3),
        Rule(id="telemetry", action=Action.RECORD, kinds=("window_changed", "metric")),
        Rule(id="promo", action=Action.IGNORE, sources=("phone", "mail"), any_words=PROMO),
        Rule(
            id="filler",
            action=Action.RECORD,
            sources=("im",),
            max_length=6,
            any_words=("哈哈", "收到", "+1", "好的", "嗯", "[表情]"),
            no_words=("?", "？", "急", "快", "救"),
        ),
    ]
