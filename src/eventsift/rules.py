"""规则层：不花 Token 的第一级筛选。

规则是纯数据，可以存成 JSON。用一句话改规则时（见 rulechat.py），模型只负责生成这种数据，
执行仍由这里的代码完成。
"""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict

from .events import Action, Event


# 从最安静到最打扰
_RANK = (Action.IGNORE, Action.RECORD, Action.DIGEST, Action.NOTIFY)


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

    # 以下给用户规则用。用户说的名字往往不全，所以按“包含”匹配，不要求一字不差
    who: tuple[str, ...] = ()  # 出现在发送人或会话名里
    about: tuple[str, ...] = ()  # 出现在发送人、会话名或正文里
    exclude: tuple[str, ...] = ()  # 出现在这三处任何一处就不算
    starts_at: float | None = None
    daily: tuple[int, int] | None = None  # 每天的时段，用当天第几分钟表示，可以跨零点
    mode: Literal["set", "cap"] = "set"  # set 直接定去向；cap 照常判断，但结果不能超过 action
    urgent_ok: bool = False  # 判断下来是急事的仍然提醒
    said: str = ""  # 用户的原话

    def matches(self, e: Event) -> bool:
        if self.expires_at is not None and e.ts >= self.expires_at:
            return False
        if self.starts_at is not None and e.ts < self.starts_at:
            return False
        if self.daily is not None:
            now, (a, b) = datetime.fromtimestamp(e.ts), self.daily
            minute = now.hour * 60 + now.minute
            if not (a <= minute < b if a < b else minute >= a or minute < b):
                return False
        names = f"{e.sender}\n{e.channel}".lower()
        if self.who and not any(w.lower() in names for w in self.who):
            return False
        everything = f"{names}\n{e.summary.lower()}"
        if self.about and not any(w.lower() in everything for w in self.about):
            return False
        if any(w.lower() in everything for w in self.exclude):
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

    def limit(self, judged: Action) -> Action:
        """正常判断的结论是 judged 时，这条用户规则让它变成什么。"""
        if judged is Action.NOTIFY and self.urgent_ok:
            return judged
        if self.mode == "set":
            return self.action
        return min(judged, self.action, key=_RANK.index)


@dataclass(frozen=True)
class Verdict:
    """action 为 None 表示规则拿不准，要交给下一级。"""

    action: Action | None
    reason: str
    duplicate_of: str | None = None
    judged: Action | None = None  # 套用户规则之前的结论；没判断过就是 None


class RuleEngine:
    def __init__(self, rules: Sequence[Rule], dedup_window: float = 600.0):
        ids = [r.id for r in rules]
        if len(ids) != len(set(ids)):
            raise ValueError("规则 id 不能重复")
        self.rules = tuple(rules)
        self.dedup_window = dedup_window
        self._seen: OrderedDict[str, tuple[float, str, bool]] = OrderedDict()  # 第一次出现的时间、编号、当时是否被用户规则压下
        self.user_rules: tuple[Rule, ...] = ()  # 新的在前，先于默认规则；换规则时不影响去重记录
        self._changed_at = float("-inf")

    def set_user_rules(self, rules: Sequence[Rule], now: float) -> None:
        """换成新的一组用户规则，下一条信号起就生效。"""
        self.user_rules, self._changed_at = tuple(rules), now

    def user_rule(self, e: Event) -> Rule | None:
        return next((r for r in self.user_rules if r.matches(e)), None)

    def limit(self, e: Event, judged: Action) -> tuple[Action, str]:
        """把用户规则套到正常判断的结论上。没有命中的规则时原样返回，理由为空。"""
        r = self.user_rule(e)
        after = r.limit(judged) if r else judged
        return after, f"你的规则：{r.said or r.id}" if after is not judged else ""

    def wanted(self, e: Event) -> bool:
        """用户点名要提醒的，不能因为像重复就不弹。"""
        mine = self.user_rule(e)
        return mine is not None and mine.mode == "set" and mine.action is Action.NOTIFY

    def judge(self, e: Event) -> Verdict:
        mine = self.user_rule(e)
        wanted = self.wanted(e)
        # 窗口从第一次出现算起：一直重复的告警，每过一个窗口会重新判断一次，不会永远静音
        while self._seen:
            key, (first, *_) = next(iter(self._seen.items()))
            if e.ts - first < self.dedup_window:
                break
            del self._seen[key]
        if e.dedup_key in self._seen:
            first, origin, muted = self._seen[e.dedup_key]
            # 当时被规则压下、现在规则撤了的，也要重新判断
            if not (first < self._changed_at and (wanted or muted and mine is None)):
                return Verdict(Action.RECORD, "重复", origin)
        self._seen[e.dedup_key] = (e.ts, e.id, mine is not None and mine.action is not Action.NOTIFY)
        self._seen.move_to_end(e.dedup_key)

        if mine is not None and mine.mode == "set" and not mine.urgent_ok:
            return Verdict(mine.action, f"你的规则：{mine.said or mine.id}")
        for r in self.rules:
            if r.matches(e):
                action, reason = self.limit(e, r.action)
                return Verdict(action, reason or f"规则 {r.id}", judged=r.action)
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
        Rule(id="telemetry", action=Action.RECORD, kinds=("window_changed", "metric", "presence")),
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
