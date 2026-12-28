"""不同来源说的同一件事只提醒一次。

后来的不丢，收进先前那条提醒里，所以就算并错了，原文也还在用户眼前。只和真的提醒过的比；
进了汇总的、被规则静音的都不算提醒过，不能拿来挡后面的急事。
代码先拦下时间、数字对不上和意思相反的，剩下的才问大模型。大模型没空、答不清，都照常提醒。
"""

from __future__ import annotations

import re
import threading
from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta

from .events import Event

WINDOW = 1800.0  # 从第一次提醒算起。再久就当作新的提醒，免得把“快开始了”并进早上的通知
COMMON = 2  # 至少有两个共同的字才值得问大模型。急事扎堆时，比较次数少了八成多
CHOICES = 3  # 最多和几条先前的提醒比。一条约 0.4 秒

# 小模型直接选编号或只答“重复”，要么乱并，要么什么都不敢并；先让它写下各是谁的什么事，就准得多
SYSTEM = """比较两条急事提醒。先来的用户已经看过了，判断后来的是不是在重复它。
先用几个字写出先来的说的是谁的什么事，再写后来的，最后写“重复”或“不同”，用｜隔开，只输出一行。
是同一个对象、同一个情况，后来的没有新变化，才是“重复”。对象不同，情况更严重、恢复了、取消了，或要做的事不同，都是“不同”。说自己的事时，对象就是说话的人。拿不准写“不同”。

例子：
先：妈妈：我的钱包丢了 后：爸爸：我的钱包丢了 → 妈妈的钱包｜爸爸的钱包｜不同
先：监控：订单服务超时 后：小李：下单接口一直超时 → 订单服务｜订单服务｜重复
先：监控：订单服务超时 后：小李：库存服务超时 → 订单服务｜库存服务｜不同
先：老师：体检改到礼堂 后：校办：体检地点变更为礼堂 → 体检地点改礼堂｜体检地点改礼堂｜重复
先：邻居：楼道有烟味 后：保安：楼道起火，马上撤离 → 楼道有烟味｜楼道起火要撤离｜不同
先：客户甲：合同发我 后：客户乙：合同发我 → 客户甲要合同｜客户乙要合同｜不同"""
MAX_TOKENS = 60

_CN = {c: n for n, c in enumerate("零一二三四五六七八九十")} | {"两": 2}
_NUM = r"\d{1,2}|十[一二]?|[一二两三四五六七八九]"
_CLOCK = re.compile(rf"(?<![\d.])(\d{{1,2}})[:：](\d{{2}})(?!\d)|({_NUM})\s*(?:点钟|点)(?!半?[多])\s*(半|一刻|三刻|\d{{1,2}}(?=\s*分(?!钟)))?")
_BEFORE = re.compile(r"(?:(?:从|由)[^，,。；;]{0,12}?|(?:原定|原来|原计划)[^。；;]{0,14}?)(?=改|推|提前|调|变|换|挪|延)")  # “从三点改到四点”，要紧的是四点
_FIGURE = re.compile(r"(?<![A-Za-z\d.])(?:[A-Za-z]{1,4}-?)?\d+(?:\.\d+)?(?![\d.]*\s*[%％])")  # 百分比每次读数都不同，不算
_DAY = re.compile(r"今[天日晚早]|明[天日晚早]|后天|(?:周|星期|礼拜)[一二三四五六日天]")
_OVER = re.compile(r"取消|恢复|解除|作废|不用(?:来|去|管|交)|(?:已|已经)(?:解决|修好|修复|处理|找到|正常)|修好了|没事了|好了")
_SOON = re.compile(r"(?:分钟|秒)(?:后|内)|(?:马上|即将|就要)(?:自动)?(?:关机|重启|开始|开会|断电|停电|出发|起飞|关闭)")


def _small(s: str) -> int:
    if s.isdigit():
        return int(s)
    return 10 + _CN.get(s[1], 0) if len(s) == 2 else _CN[s]


def clocks(text: str) -> set[int]:
    """文中说到的钟点，按 12 小时制的分钟数。“下午三点”和“15:00”相同。"""
    out = set()
    for h, m, cn, tail in _CLOCK.findall(_BEFORE.sub("", text)):
        hour = _small(h or cn)
        minute = int(m) if m else {"": 0, "半": 30, "一刻": 15, "三刻": 45}.get(tail, int(tail) if tail.isdigit() else 0)
        if hour <= 24 and minute < 60:
            out.add(hour % 12 * 60 + minute)
    return out


def figures(text: str) -> set[str]:
    """钟点以外的数字和编号，例如金额、验证码、车次、教室。"""
    return {x.upper().replace("-", "") for x in _FIGURE.findall(_CLOCK.sub(" ", text))}


def days(e: Event) -> set[str]:
    now, out = datetime.fromtimestamp(e.ts), set()
    for w in _DAY.findall(e.summary):
        if w[0] in "今明后":
            out.add("一二三四五六日"[(now + timedelta(days="今明后".index(w[0]))).weekday()])
        else:
            out.add(w[-1].replace("天", "日"))
    return out


def differs(old: Sequence[Event], new: Event) -> bool:
    """不用问大模型就知道：新的这条带来了变化。old 是说同一件事的几条。

    先说“会议改时间了”，再说“改到四点”，后一条也是变化，所以旧的里没提到的时间和编号都算。
    """
    known = lambda read: set().union(*map(read, old))  # noqa: E731
    text = " ".join(e.summary for e in old)
    if clocks(new.summary) - known(lambda e: clocks(e.summary)) or figures(new.summary) - known(lambda e: figures(e.summary)):
        return True
    if (told := known(days)) and days(new) - told:
        return True
    return any(p.search(new.summary) and not p.search(text) for p in (_OVER, _SOON))


def _who(e: Event) -> tuple[str, str, str]:
    return e.source, e.channel, e.sender


_COMMON = set("的了我你您他她在是有不快来去到请要就都个一这那上下马吧啊把被已将")


def _shared(a: str, b: str) -> int:
    return len((set(a) & set(b) - _COMMON) - set(" ，。！？、,.!?：:0123456789"))


@dataclass(eq=False)
class Shown:
    """提醒过的一件事。events 的第一条是当时弹出来的，后面是收进来的。"""

    events: list[Event]

    @property
    def id(self) -> str:
        return self.events[0].id


class Merger:
    """记着最近提醒过什么。两个线程都会用，查和记在一把锁里完成。"""

    def __init__(self, window: float = WINDOW):
        self.window = window
        self._shown: deque[Shown] = deque(maxlen=50)
        self._lock = threading.Lock()

    def offer(self, e: Event, always: bool = False) -> list[Shown]:
        """要提醒 e 了。返回可能说同一件事的，最像的在前；一个都没有就记下 e，照常提醒。"""
        with self._lock:
            found = [] if always else [s for s in self._shown if self._maybe(s, e)]
            if not found:
                self._shown.append(Shown([e]))
            found.sort(key=lambda s: -max(_shared(x.summary, e.summary) for x in s.events))
            return found[:CHOICES]

    def _maybe(self, s: Shown, e: Event) -> bool:
        if not 0 <= e.ts - s.events[0].ts < self.window or any(_who(x) == _who(e) for x in s.events):
            return False  # 同一个人在同一处接着说的，多半是补充，不算换了来源重复
        return any(_shared(x.summary, e.summary) >= COMMON for x in s.events) and not differs(s.events, e)

    def add(self, e: Event) -> None:
        with self._lock:
            self._shown.append(Shown([e]))

    def fold(self, s: Shown, e: Event) -> bool:
        """收进 s。等大模型的这会儿 s 里可能多了别的，再核对一次。"""
        with self._lock:
            if differs(s.events, e):
                return False
            s.events.append(e)
            return True


def _line(e: Event) -> str:
    who = f"{e.channel}/{e.sender}" if e.sender and e.channel and e.channel != e.sender else e.sender or e.channel
    return re.sub(r"\s+", " ", f"{who}：{e.summary}")[:140]


def question(s: Shown, e: Event) -> str:
    return f"先：{_line(s.events[0])}\n后：{_line(e)}"


def repeated(answer: str) -> bool:
    """大模型说没说重复。格式不对一律当作没有。"""
    text = re.sub(r"<think>.*?</think>", "", answer, flags=re.S).strip()
    parts = text.splitlines()[0].split("｜") if text else []
    return len(parts) == 3 and parts[2].strip(" 。.") == "重复"
