"""从一句中文里算出规则什么时候有效。

小模型抄得对原话，却常常算错时间，所以这一步由代码做。只认常见说法；
认出话里在说期限、但算不出来时会报错，让用户换个说法，不会悄悄变成永久规则。
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import datetime, timedelta


class UnknownTime(ValueError):
    pass


@dataclass(frozen=True)
class Span:
    start: float | None = None  # None 表示马上开始
    end: float | None = None  # None 表示一直有效
    daily: tuple[int, int] | None = None  # 每天从第几分钟到第几分钟，可以跨零点


_DIGIT = {c: n for n, c in enumerate("零一二三四五六七八九")} | {"两": 2, "〇": 0}
_CN = "零〇一二两三四五六七八九十"
_PART = "凌晨|清晨|早上|早晨|上午|中午|午后|下午|傍晚|晚上|夜里|夜晚|半夜|深夜|晚|早"
_DAY = r"今天|今日|明天|明日|后天|大后天|今(?=晚|早|夜)|明(?=晚|早|夜)|第二天|次日|(?:下|这|本)?(?:个)?(?:周|星期|礼拜)[1-6日天]|(?:\d{1,2}月)?\d{1,2}[号日]|\d{1,2}月\d{1,2}"
_HOLIDAYS = {"元旦": (1, 1), "情人节": (2, 14), "劳动节": (5, 1), "儿童节": (6, 1), "国庆节": (10, 1), "平安夜": (12, 24), "圣诞节": (12, 25)}
_DAY += "|" + "|".join(_HOLIDAYS)  # 只收日期固定的；农历节日算不准，下面会报错
_CLOCK = r"\d{1,2}点(?:半|[13]刻|\d{1,2}分?)?|\d{1,2}[:：]\d{2}"


def _point(n: int) -> str:
    return rf"(?:(?P<day{n}>{_DAY})的?)?(?P<part{n}>{_PART})?(?P<clock{n}>{_CLOCK})?"


_BEFORE = r"(?:之前|以前|前|为止|结束)"
_PARTS = {  # 只说了时段、没说几点时的起止，按当天的小时算，可以超过 24
    "凌晨": (0, 6), "清晨": (5, 9), "早上": (6, 10), "早晨": (6, 10), "早": (6, 10), "上午": (6, 12), "中午": (11, 14), "午后": (12, 18), "下午": (12, 18),
    "傍晚": (17, 20), "晚上": (18, 30), "晚": (18, 30), "夜里": (22, 30), "夜晚": (18, 30), "半夜": (23, 30), "深夜": (22, 30),
}


def _digits(text: str) -> str:
    """把数量里的中文数字换成阿拉伯数字，只换后面跟着时间单位的。"""

    def number(m: re.Match) -> str:
        s = m[0]
        if "十" in s:
            a, b = s.split("十", 1)
            return str((_DIGIT[a] if a else 1) * 10 + (_DIGIT[b] if b else 0))
        return "".join(str(_DIGIT[c]) for c in s)

    unit = r"点|个|小时|钟头|分钟|分|刻|天|周|星期|礼拜|月|号|日|年"
    text = re.sub(r"(?<=周|拜|期)[一二三四五六](?!个|点|周)", number, text)
    text = re.sub(rf"(?<=点)[{_CN}]{{1,3}}(?=分|刻|到|之|以|前|后|[，,。]|$)", number, text)
    return re.sub(rf"(?<!第)(?:[{_CN[2:-1]}]?十[{_CN[2:-1]}]?|[{_CN[:-1]}])(?={unit})", number, text)


def _hour(clock: str, part: str) -> tuple[float, bool]:
    """钟点换成小时数，可以超过 24。第二个值表示上午下午是否已经说清。"""
    if m := re.fullmatch(r"(\d{1,2})[:：](\d{2})", clock):
        h, minute, sure = int(m[1]), int(m[2]), True
    else:
        m = re.fullmatch(r"(\d{1,2})点(?:(半)|(\d)刻|(\d{1,2})分?)?", clock)
        h, minute = int(m[1]), 30 if m[2] else int(m[3] or 0) * 15 or int(m[4] or 0)
        sure = h > 12 or h == 0
    if h > 24 or minute > 59:
        raise UnknownTime(clock)
    if part and h <= 12:
        sure = True
        if part in ("下午", "午后", "傍晚") and h < 12 or part == "中午" and h < 6:
            h += 12
        elif part in ("晚上", "晚", "夜里", "夜晚", "半夜", "深夜"):
            h = h + 24 if h < 5 else h + 12
        elif part == "凌晨" and h == 12:
            h = 0
    return h + minute / 60, sure


class _Reader:
    def __init__(self, now: float):
        self.now = datetime.fromtimestamp(now)
        self.midnight = self.now.replace(hour=0, minute=0, second=0, microsecond=0)

    def date(self, word: str, base: datetime | None = None) -> datetime:
        d = self.midnight
        if word in ("今天", "今日", "今"):
            return d
        if word in ("明天", "明日", "明"):
            return d + timedelta(days=1)
        if word == "后天":
            return d + timedelta(days=2)
        if word == "大后天":
            return d + timedelta(days=3)
        if word in _HOLIDAYS:
            word = "{}月{}日".format(*_HOLIDAYS[word])
        if word in ("第二天", "次日"):
            return (base or d) + timedelta(days=1)
        if m := re.fullmatch(r"(下|这|本)?个?(?:周|星期|礼拜)([1-6日天])", word):
            n = 6 if m[2] in "日天" else int(m[2]) - 1
            d += timedelta(days=n - d.weekday() + (7 if m[1] == "下" else 0))
            return d + timedelta(days=7) if d < self.midnight else d
        m = re.fullmatch(r"(?:(\d{1,2})月)?(\d{1,2})[号日]?", word)
        month, day = int(m[1]) if m[1] else d.month, int(m[2])
        for k in range(2):  # 已经过去的日子，算下一次
            year, mon = d.year, month
            if k:
                year, mon = (year + 1, month) if m[1] else (year + month // 12, month % 12 + 1)
            try:
                got = datetime(year, mon, day)
            except ValueError as err:
                raise UnknownTime(word) from err
            if got >= d:
                return got
        raise UnknownTime(word)

    def point(self, day: str, part: str, clock: str, after: datetime | None = None) -> datetime:
        """某天某时刻。没说上午下午的，取 after 之后最近的一次。"""
        h, sure = _hour(clock, part)
        base = self.date(day, after and after.replace(hour=0, minute=0)) if day else None
        if base:
            t = base + timedelta(hours=h)
            if not sure and after and t <= after:
                t += timedelta(hours=12)
            return t
        after = after or self.now
        base = after.replace(hour=0, minute=0, second=0, microsecond=0)
        for k in range(5):
            t = base + timedelta(hours=h + (24 if sure else 12) * k)
            if t > after:
                return t
        raise UnknownTime(clock)


def _minutes(part_a: str, a: str, part_b: str, b: str) -> tuple[int, int]:
    (x, sure_x), (y, sure_y) = _hour(a, part_a), _hour(b, part_b)
    if not sure_x and 9 <= x < 12 and y <= 9:
        x += 12  # “每天十一点到七点”说的是夜里
    if not sure_y and part_a not in ("凌晨", "早上", "上午") and y <= x < y + 12 and x < 18:
        y += 12  # “十二点半到一点半”
    lo, hi = round(x * 60) % 1440, round(y * 60) % 1440
    if lo == hi:
        raise UnknownTime(f"{a}到{b}")
    return lo, hi


def read(text: str, now: float) -> Span:
    """没提到期限时返回空的 Span。"""
    r = _Reader(now)
    s = _digits(re.sub(r"\s+", "", text))
    # “晚上一起看”“今晚再说”讲的是什么时候看汇总，不是规则的期限
    s = re.sub(rf"(?:今)?(?:{_PART}|晚点|晚些|回头|(?:待|等|过)?一?会儿?|等下)(?:时候)?(?:的?时候)?(?:再|一起|统一|一并|一块)+(?:看|说|给|处理|汇总|告诉|发)", "", s)
    ts = lambda d: d.timestamp()  # noqa: E731
    a, b = _point(1), _point(2)
    every = re.search(r"每[天日晚夜]|天天|平时每", s)

    # 从几点到几点
    m = re.search(rf"(?P<now>从?现在(?:开始|起)?)?{a}(?:以后|之后|开始|起)?(?:一直)?(?:到|至|-|~|～){b}", s)
    if m and m["clock2"] and (m["clock1"] or m["now"]):
        habit = not (m["day1"] or m["now"]) and m["part1"] in ("凌晨", "晚上", "夜里", "夜晚", "半夜", "深夜") and (not m["day2"] or m["day2"] in ("第二天", "次日"))
        if m["clock1"] and (every or habit):
            part_a = m["part1"] or ("晚" if re.search(r"每[晚夜]", s) else "")
            return Span(daily=_minutes(part_a, m["clock1"], m["part2"] or "", m["clock2"]))
        start = r.point(m["day1"] or "", m["part1"] or "", m["clock1"]) if m["clock1"] else None
        end = r.point(m["day2"] or "", m["part2"] or "", m["clock2"], start or r.now)
        return Span(ts(start) if start else None, ts(end))
    if every:
        m = re.search(rf"(?P<part>{_PART})", s) or re.search(r"每(?P<part>[晚夜])", s)
        if m and not re.search(_CLOCK, s):
            lo, hi = _PARTS["夜里" if m["part"] == "夜" else m["part"]]
            return Span(daily=(lo * 60 % 1440, hi * 60 % 1440))
        if re.search(_CLOCK, s):
            raise UnknownTime("每天的时段要说清从几点到几点")

    # 从现在起多久
    if m := re.search(r"(?:(\d+)个?(半)?|(半)个?)(小时|钟头|分钟|天|周|星期|礼拜|月)(?!\d)", s):
        if not re.match(r"\d+月", m[0]) and not (m[3] and m[4] in ("天", "月")) and not re.search(rf"周末{re.escape(m[0])}", s):
            n = 0.5 if m[3] else int(m[1]) + (0.5 if m[2] else 0)
            hours = {"小时": 1, "钟头": 1, "分钟": 1 / 60, "天": 24, "月": 720}.get(m[4], 168)
            return Span(None, now + n * hours * 3600)

    # 一段日子
    monday = r.midnight - timedelta(days=r.now.weekday())
    if re.search(r"周末|双休", s):
        sat = monday + timedelta(days=5 + (7 if "下周末" in s else 0))
        return Span(ts(sat) if sat > r.now else None, ts(sat + timedelta(days=2)))
    if re.search(r"(?:下)个?(?:周|星期|礼拜)(?![1-6日天])", s):
        return Span(ts(monday + timedelta(days=7)), ts(monday + timedelta(days=14)))
    if re.search(r"(?:这|本)个?(?:周|星期|礼拜)(?![1-6日天])", s):
        return Span(None, ts(monday + timedelta(days=7)))
    if re.search(r"(?:这|本)个?月", s):
        first = (r.midnight.replace(day=28) + timedelta(days=4)).replace(day=1)
        return Span(None, ts(first))

    # 某个时刻或某一天之前、之后、当天
    for m in re.finditer(_point(1), s):
        day, part, clock = m["day1"] or "", m["part1"] or "", m["clock1"] or ""
        if not (day or clock):
            if part == "中午" and re.match(_BEFORE, s[m.end():]):
                clock = "12点"
            else:
                continue
        rest, before = s[m.end():], s[: m.start()]
        if re.match(_BEFORE, rest) or re.search(r"(?:到|至|直到)$", before):
            if not clock and part:
                clock, part = {"中午": ("12点", "中午")}.get(part, (f"{_PARTS[part][0] % 24}:00", ""))
            if clock:
                end = r.point(day, part, clock)
            else:
                end = r.date(day) + timedelta(days=0 if re.match(r"(?:之前|以前|前)", rest) else 1)
            if ts(end) <= now:
                raise UnknownTime(m[0])
            return Span(None, ts(end))
        if clock:
            if re.match(r"(?:以后|之后|后|开始|起)", rest):
                return Span(ts(r.point(day, part, clock)), None)
            continue
        d = r.date(day)
        lo, hi = _PARTS[part] if part else (0, 24)
        start, end = d + timedelta(hours=lo), d + timedelta(hours=hi)
        if re.match(r"(?:以后|之后|开始|起)", rest):
            return Span(ts(start), None)
        if end <= r.now:
            raise UnknownTime(m[0])
        return Span(ts(start) if start > r.now else None, ts(end))

    # “一会儿”没有准数，按一小时算。界面会写出到几点，不合适可以撤销
    if re.search(r"(?<![待等过])(?:[一这]会(?!议)|会儿)", s) and not re.search(r"(?:待|等|过)一?会", s):
        return Span(None, now + 3600)
    if m := re.search(r"期间|(?:待|等|过)一?会|半天|假期|放假|过节|春节|过年|除夕|元宵|清明|端午|中秋|国庆|五一|\d点", s):
        raise UnknownTime(m[0])
    return Span()


# 整个词就是在说时间，不能当话题
TIME_ONLY = re.compile(rf"(?:{_DAY}|{_PART}|{_CLOCK}|周末|每天|每晚|[这本下]个?(?:周|月|星期)|休息|午休|勿扰|免打扰|静音|提醒)+")
# 话里有没有在说时间
TIMED = re.compile(rf"{_DAY}|(?:周|星期|礼拜)[一二三四五六日天]|{_PART}|[{_CN}\d](?:点|分钟|小时|个小时|天)|每[天日晚夜周]|周末|[这本下]个?(?:周|月|星期)|期间|当天|节|年")
