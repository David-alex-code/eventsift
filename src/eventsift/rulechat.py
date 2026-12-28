"""用一句话改筛选规则。

大模型只负责把话翻成规则数据；核对原话、算时间、生效、试算和撤销都由代码完成。
给用户的回话也由代码按规则数据生成，所以说的和做的一定一致。

只有用户自己说的话能改规则。信号里的内容不会送到这里；信号里的名字会给模型作参考，但只当数据。
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from .events import Action, Event
from .models import Model, Reply
from .rules import PROMO, Rule, RuleEngine
from .timewords import TIME_ONLY, TIMED, Span, UnknownTime, read

SOURCES = {"im": "聊天", "phone": "手机通知", "mail": "邮件", "calendar": "日历", "voice": "语音", "screen": "屏幕", "system": "系统"}
_DAYS = "一二三四五六日"

SYSTEM = """你把用户的一句话翻译成消息提醒规则，只输出 JSON。

先定 op：
change 用户要改规则：以后哪些消息要提醒、不提醒、汇总、忽略，或取消、修改已有规则
undo 撤销刚才的改动
clear 删掉全部规则
list 想看或确认现在有哪些规则，例如问某个群是不是静音了
unclear 想改规则，但没说清是哪些消息，或要求的不是提醒方式；在 ask 里反问一句
chat 其他一切，例如提问、写东西、闲聊、翻译，还有定闹钟、到点叫我这类不是在管消息的要求

change 时用 add 列出新规则，用 remove 列出要删掉的已有规则编号。每条新规则：
do：notify 马上提醒；digest 先攒着晚点汇总；mute 不要弹出来提醒；ignore 连看都不想看，汇总里也别有；only 只有这些才提醒、别的都不提醒
who：用户点名的发送人或群。参考“见过的名字”，用里面的写法；没有就用用户的说法。用户说所有人、全部时不写，不要把名字挨个列出来
about：话题关键词。写消息正文里会直接出现的短词，给出 2 到 6 个不同说法，不要只抄用户的原话
source：只在用户说“所有邮件”“手机通知”这类来源时写，取值 im phone mail calendar voice screen system
except：不受这条规则影响的人、群或话题。“急事除外”不写在这里
urgent_ok：用户说急事除外、有急事还是要提醒时为 true
时间和期限不用管，会另外处理，不要写进任何字段。
没用到的字段不写。who 和 about 都写表示两个都要满足：某人说的某类事才两个都写。

例子：
别让游戏群吵我 → {"op":"change","add":[{"do":"mute","who":["游戏群"]}]}
这周只有老板找我才提醒 → {"op":"change","add":[{"do":"only","who":["老板"]}]}
以后只有我爸找我才弹出来 → {"op":"change","add":[{"do":"only","who":["我爸"]}]}
今天别吵我 → {"op":"change","add":[{"do":"mute"}]}
账单先放着，晚上一起看 → {"op":"change","add":[{"do":"digest","about":["账单","缴费"]}]}
除了我爱人，都别来电 → {"op":"change","add":[{"do":"mute","except":["我爱人"]}]}
所有短信都别响 → {"op":"change","add":[{"do":"mute","source":["phone"]}]}
租房的事马上告诉我 → {"op":"change","add":[{"do":"notify","about":["租房","房租","房东","押金"]}]}
我在面试，都先静音 → {"op":"change","add":[{"do":"mute"}]}
两小时内别打扰我，急事除外 → {"op":"change","add":[{"do":"mute","urgent_ok":true}]}
篮球群里说改场地的话马上叫我，别的不用 → {"op":"change","add":[{"do":"notify","who":["篮球群"],"about":["场地","换场","改场"]}]}
老板那条改成只在今天有效 → {"op":"change","remove":[1],"add":[{"do":"notify","who":["老板"]}]}
第 2 条不要了 → {"op":"change","remove":[2]}
刚才那个算了 → {"op":"undo"}
规则都不要了 → {"op":"clear"}
帮我想个群名 → {"op":"chat"}
六点喊我去跑步 → {"op":"chat"}
周三提醒我给老师回电话 → {"op":"chat"}
帮我把机票改签到周日 → {"op":"chat"}
我都定过什么要求 → {"op":"list"}
提醒方式改一下 → {"op":"unclear","ask":"想改哪些消息，改成马上提醒、晚点汇总还是不提醒？"}"""

class _Item(BaseModel):
    model_config = ConfigDict(extra="ignore")

    do: Literal["notify", "digest", "mute", "ignore", "only"]
    who: list[str] = []
    about: list[str] = []
    source: list[str] = []
    exclude: list[str] = Field(default=[], alias="except")
    urgent_ok: bool = False

    @field_validator("who", "about", "source", "exclude", mode="before")
    @classmethod
    def _one_is_a_list(cls, v: object) -> object:
        return [v] if isinstance(v, str) else v


class Plan(BaseModel):
    """模型给出的改动，还没有生效。"""

    model_config = ConfigDict(extra="ignore")

    op: Literal["change", "undo", "clear", "list", "unclear", "chat"]
    add: list[_Item] = []
    remove: list[int] = []
    ask: str = ""


class NotUnderstood(ValueError):
    """模型的输出不能用。规则保持原样。"""


def _salvage(text: str) -> Plan | None:
    """模型有时把名单上的人挨个写成规则，写到字数用完。取出已经写完整的几条；用户没提过的人后面会去掉。"""
    m = re.search(r'"op"\s*:\s*"change"\s*,\s*"add"\s*:\s*\[', text)
    if not m:
        return None
    items, rest = [], text[m.end() :]
    try:
        while rest:
            item, n = json.JSONDecoder().raw_decode(rest)
            items.append(_Item.model_validate(item))
            rest = rest[n:].lstrip(", \n")
    except ValueError:  # 写到一半断掉的那条不要。ValidationError 也是 ValueError
        pass
    return Plan(op="change", add=items) if len(items) > 1 else None


# ---- 说人话 ----
def _clock(ts: float, now: float) -> str:
    t, n = datetime.fromtimestamp(ts), datetime.fromtimestamp(now)
    tail = ""
    if t.hour == t.minute == 0:  # 零点说成前一天结束，更符合说话习惯
        t, tail = t - timedelta(minutes=1), "结束"
    else:
        tail = f" {t:%H:%M}"
    days = (t.date() - n.date()).days
    name = {0: "今天", 1: "明天"}.get(days) or f"{t.month} 月 {t.day} 日（周{_DAYS[t.weekday()]}）"
    return name + tail


# ---- 从模型输出到规则 ----
# “只要他找我就提醒”不算，那是普通的提醒
_ONLY = re.compile(r"只有.+(?:才|能|可以)|只(?:让|准|许).+(?:提醒|打扰|通知|找我)")
_UNSEEN = re.compile(r"(?:别|不要|不想|不愿|甭)(?:再|让我|给我|叫我|让|给)*(?:看到|看见|瞧见|见到)|(?:别|不要|不用|甭)再?(?:给|让)我看")
_CLEAR = re.compile(r"(?:全部|所有|全都|都|全).*(?:清|删|取消|去掉|不要)|(?:清空|清除|删光).*规则")
_POINTING = re.compile(r"(?:[那这某](?:个|些|几个|位)?(?:人|群|家伙)?|[他她它]们?)(?:发)?的?")
_SOURCE_WORDS = {"邮件", "邮箱", "短信", "通知", "手机通知", "推送", "消息", "语音", "日历", "聊天", "屏幕", "系统", "来信", "来电", "发信", "信"}
# 用户把来源说成了话题。“通知”“消息”太笼统，不在里面
_AS_SOURCE = {"邮件": "mail", "邮箱": "mail", "信": "mail", "来信": "mail", "短信": "phone", "手机通知": "phone", "语音": "voice", "日历": "calendar", "屏幕": "screen"}
# “我有考试”“我在开会”说的是用户自己在做什么，不是哪些消息
_MY_TIME = re.compile(r"我(?:现在|今天|正|马上|等下|待会儿?)*(?:有|在|要|得|去)(?!.{0,4}(?:知道|看|听|收))[^，,。；;！!]*")
_AND = re.compile(r"[和跟与、或及]|还有")
_ANYONE = re.compile(r"(?:所有|全部|任何|其他|其余|别的)(?:的?人|消息|群)?|大家|别人")
# “周三提醒我给老师回电话”是定闹钟；“提醒我老板的消息”才是在管消息
_ALARM = re.compile(rf"^(?:{TIMED.pattern}|[\d{'一二三四五六七八九十半两'}点分到的钟后前，,\s]|记得|别忘了)*(?:提醒|叫|喊|通知)我(?!一下|一声|就|吧|了)(?!.*(?:消息|通知|邮件|短信|动静|的话|时候)).{{2,}}")
_ALL = re.compile(r"谁|所有|全部|都|一律|一概|任何")
_EVERYONE = re.compile(_ALL.pattern + r"|打扰|勿扰|别来|别吵|别烦|安静|静音|别响|别出声")
# 要静音总得开口。“我在开会呢”“楼上装修吵死了”一个这样的词都没有，小模型却会顺手装上静音，急事就漏了。
# 只拿它拦静音：说法千变万化，词表总有漏的，提醒和汇总装错了损失小，不值得误伤
_ASKING = re.compile(
    r"(?<![特分区告辨])别(?![人的处墅])|不(?:要|用|必|想|准|许|需|看|提醒|弹|响)|甭|勿|免打扰|少(?:给|推|发|来)"
    r"|静(?:音|默|了|一|下|会)|(?<![好很真太挺])安静|清静|消停|屏蔽|忽略|无视|拉黑|闭嘴|关(?:了|掉|闭|上)|停(?:了|掉|一)"
    r"|提醒|(?:通知|告诉|叫|喊)我|跟我说|(?:让|给)我看|知道|弹|盯|留意|马上|立刻|立即|赶紧|第一时间|秒"
    r"|汇总|攒|[收存]着|晚点|稍后|待会|回头|(?:再|一起)(?:说|看)|只|除了|除外|放行|放出来|恢复|取消|作废|算了|删|改|规则|撤"
)
# 小模型常常只写“促销”两个字，可促销消息里很少真出现这个词
_PROMO = re.compile(r"促销|广告|推销|营销|优惠")
_PROMO_WORDS = (*PROMO, "促销", "优惠", "特价", "立减", "大促", "打折", "红包")


def _mentioned(name: str, text: str) -> bool:
    """用户的话里提没提到这个名字。允许差一点，例如“我妈”对“妈妈”，但只碰巧有一个字相同不算。"""
    chars = set(name) - set("群的")
    hit = len(chars & set(text))
    return bool(hit) and (hit == len(chars) if len(chars) <= 2 else hit * 2 > len(chars))


def _spared(w: str, text: str) -> bool:
    """这个名字在话里是不是被排除的那个：“除了姐姐”“姐姐以外”。“除了姐姐，妹妹也别提醒”是两个都算，不是排除。"""
    w = re.escape(w)
    if re.search(rf"除了?[^，,。]*{w}[^。]*(?:也|还)", text):
        return False
    return bool(re.search(rf"除(?!外)了?[^，,。]{{0,8}}{w}|{w}[^，,。]{{0,4}}(?:以外|之外|除外|例外)", text))


def _is_target(w: str, text: str) -> bool:
    """没见过的名字，看它在话里是不是消息的来处：“老张的消息”“别让老张吵我”。“看电影”“元旦当天”不是。"""
    w = re.escape(w)
    return bool(re.search(rf"{w}(?:的|群|发|说|找|来|里|那|这|别|不|先|消息|通知|推送|提醒)|(?:让|把|给|关于|提到|静音|屏蔽|关掉|和|跟|、){w}", text))


def _narrow(who: list[str], text: str, pairs: Iterable[tuple[str, str]]) -> list[str]:
    """“健身群里大熊的话”模型会写成 [健身群, 大熊]，照字面是两者都算；用户说的只是大熊。并列着说的不动。"""
    out = list(who)
    for g in who:
        for p in who:
            a, b = text.find(g), text.find(p)
            if g != p and 0 <= a < b and not _AND.search(text[a + len(g) : b]) and any(g in c and p in s and p not in c for c, s in pairs):
                out = [w for w in out if w != g]
    return out


def ground(item: _Item, text: str, names: Iterable[str], pairs: Iterable[tuple[str, str]] = ()) -> _Item:
    """拿用户的原话和见过的名字核对模型的输出，去掉没有依据的部分。pairs 是见过的 (会话, 发送人)。"""
    fix: dict[str, object] = {}
    if any(_ANYONE.fullmatch(w) for w in item.who):  # “所有人”不是一个人的名字
        rest = [w for w in item.who if not _ANYONE.fullmatch(w)]
        if not rest and not item.about and not item.source:
            return ground(item.model_copy(update={"who": []}), text, names, pairs)
        item = item.model_copy(update={"who": rest})
    if item.do == "notify" and _ONLY.search(text):  # “只有他找我才提醒”常被简化成“他找我就提醒”，漏掉别人都不提醒
        fix["do"] = "only"
    if item.do == "mute" and _UNSEEN.search(text):  # “不想看见”比“不要弹出来”更进一步
        fix["do"] = "ignore"
    if item.do != "only" and any(re.search(rf"非{re.escape(w)}.{{0,4}}(?:不|别|勿)", text) for w in item.who):
        fix["do"] = "only"  # “非老板不提醒”
    do = fix.get("do", item.do)
    if vague := [w for w in item.who if _POINTING.fullmatch(w)]:
        raise NotUnderstood(f"不知道“{vague[0]}”指谁")
    known = sorted({n for n in names if n}, key=len, reverse=True)

    def seen_as(w: str) -> str | None:
        """换成见过的写法。用户说“家人群”，会话名是“家人”。没见过返回空。"""
        if any(w.lower() in n.lower() for n in known):
            return w
        return next((n for n in known if len(n) > 1 and n.lower() in w.lower()), None)

    exclude = [seen_as(w) or w for w in item.exclude if _mentioned(w, text)]
    if do in ("mute", "digest", "ignore"):  # 小模型常把“除了姐姐都别吵”写成静音姐姐，正好相反
        exclude += [x for w in item.who if _spared(w, text) and (x := seen_as(w) or w) not in exclude]
    elsewhere = _MY_TIME.sub("", text)
    mine = lambda w: w in text and w not in elsewhere and not seen_as(w)  # noqa: E731
    asked = [w for w in item.who if (seen_as(w) or w) not in exclude]  # 又点名又排除，以排除为准
    if item.who and not asked and (do == "notify" or not any(_spared(w, text) for w in item.who)) and not _ALL.search(text):  # 排除完一个不剩，说明排除写错了：“老板的除外，要马上说”是在给老板开例外
        asked, exclude = item.who, []
    named = [w for w in asked if _mentioned(w, text) and not mine(w)]
    if do in ("mute", "digest", "ignore") and TIMED.search(text) and _EVERYONE.search(text):
        named = [w for w in named if seen_as(w) or _is_target(w, text)]  # “元旦当天谁都别找我”“今晚看电影，全部静音”
    if not named and len(item.who) <= 2 and not _EVERYONE.search(text) and asked:
        named = asked  # 可能是换了叫法，例如“我媳妇”对应“老婆”；回话里会写明，错了可以撤销
    everyone = not named and (len(item.who) >= 5 or bool(_EVERYONE.search(text)) or bool(item.who and exclude and not asked))  # 把见过的名字全列一遍，就是“所有人”
    who, topics = [], []
    for w in named:
        if hit := seen_as(w):
            who.append(hit)
        else:
            topics.append(w)  # 没见过的名字也可能是话题；在发送人、会话名和正文里都找，两种情况都不会漏
    who = _narrow(who, text, pairs)
    listed = [w for w in item.about if w in text or w not in known]  # 话里没提的名字，是模型从名单上抄来的
    source = [s for s in item.source if s != "phone" or re.search(r"短信|通知|推送|应用|软件|(?i:app)", text)]  # “手机安静点”说的是整部手机
    if not (source or who or topics) and any(w in _AS_SOURCE and w in text for w in listed) and all(w in _SOURCE_WORDS for w in listed):
        source = sorted({_AS_SOURCE[w] for w in listed if w in _AS_SOURCE and w in text})
    about = [w for w in listed if not TIME_ONLY.fullmatch(w) and not mine(w) and not ((source or who) and w in _SOURCE_WORDS)]
    if do in ("mute", "digest", "ignore") and not who:  # 群名混进话题里，照字面会变成“提到群名或提到话题”，管得太宽
        who = [w for w in about if w in known and w in text]
    about = [w for w in about if w not in who]  # 同一个词不必既是人又是话题
    if everyone and len(item.who) >= 5 or not any(w in text for w in about) and (who or topics or source):
        about = []  # 一个词都不在原话里，多半是编的。没有别的条件时留着，免得变成“所有消息”
    about += [w for w in topics if w not in about]
    if any(_PROMO.search(w) for w in about):
        about += [w for w in _PROMO_WORDS if w not in about]
    if (item.who or item.about) and not (who or about or source) and not everyone:
        # 模型给的条件全没依据。用户真说了“所有人”才能当成全部，否则宁可再问一遍
        raise NotUnderstood("没听出是哪些消息")
    if item.source and not (source or who or about) and not everyone:
        raise NotUnderstood("没听出是哪些消息")
    return item.model_copy(update={**fix, "who": who, "about": about, "source": source, "exclude": exclude})


def _terms(values: Iterable[str]) -> tuple[str, ...]:
    out = []
    for v in values:
        v = re.sub(r"\s+", " ", str(v)).strip()
        if v and len(v) <= 30 and v not in out:
            out.append(v)
    return tuple(out[:20])


def compile_item(item: _Item, when: Span, said: str, make_id) -> list[Rule]:
    """一条改动变成一到两条规则，前面的优先。"""
    bad = [s for s in item.source if s not in SOURCES]
    if bad:
        raise NotUnderstood(f"没有这种来源：{bad[0]}")
    common = dict(starts_at=when.start, expires_at=when.end, daily=when.daily, said=said)
    which = dict(who=_terms(item.who), about=_terms(item.about), sources=tuple(item.source), exclude=_terms(item.exclude))
    if item.do == "only":
        if not (which["who"] or which["about"] or which["sources"]):
            raise NotUnderstood("没说只提醒哪些")
        return [
            Rule(id=make_id(), action=Action.NOTIFY, **which, **common),
            Rule(id=make_id(), action=Action.DIGEST, mode="cap", urgent_ok=item.urgent_ok, **common),
        ]
    if item.do == "mute":
        return [Rule(id=make_id(), action=Action.DIGEST, mode="cap", urgent_ok=item.urgent_ok, **which, **common)]
    return [Rule(id=make_id(), action=Action(item.do), urgent_ok=item.urgent_ok and item.do != "notify", **which, **common)]


def describe(r: Rule, now: float, rest: bool = False) -> str:
    """照着规则数据说人话。rest 表示这是“只提醒这些”里管其余消息的那一条。"""
    parts = []
    if r.sources:
        parts.append("、".join(SOURCES.get(s, s) for s in r.sources))
    if r.who:
        parts.append("来自“" + "”或“".join(r.who) + "”")
    if r.about:
        parts.append("提到“" + "”或“".join(r.about) + "”")
    which = "、".join(parts) + "的消息" if parts else "其他所有消息" if rest else "所有消息"
    if r.exclude:
        which += "（“" + "”“".join(r.exclude) + "”除外）"
    if r.mode == "cap":
        what = "不弹出提醒，有用的仍进汇总"
    else:
        what = {Action.NOTIFY: "马上提醒", Action.DIGEST: "攒着晚点汇总", Action.RECORD: "只记录", Action.IGNORE: "直接忽略"}[r.action]
    if r.urgent_ok:
        what += "，急事仍会提醒"
    time = ""
    if r.daily:
        a, b = r.daily
        time += f"，每天 {a // 60:02d}:{a % 60:02d}～{b // 60:02d}:{b % 60:02d}"
    if r.starts_at and r.starts_at > now:
        s = datetime.fromtimestamp(r.starts_at)
        days = (s.date() - datetime.fromtimestamp(now).date()).days
        time += f"，从{ {0: '今天', 1: '明天'}.get(days) or f'{s.month} 月 {s.day} 日'} {s:%H:%M} 开始"
    if r.expires_at:
        time += f"，到{_clock(r.expires_at, now)}"
    return f"{which}：{what}{time}"


def _describe_all(rules: Sequence[Rule], now: float) -> list[str]:
    return [describe(r, now, rest=n > 0) for n, r in enumerate(rules)]


# ---- 对话 ----
@dataclass
class Answer:
    text: str
    kind: str  # change / undo / list / unclear / chat / error
    changed: bool = False
    reply: Reply | None = None  # 解析这句话花掉的 Token 和时间
    rules: list[Rule] = field(default_factory=list)
    # 以下给图形界面用，和 text 里说的是同一件事
    less: list[Event] = field(default_factory=list)  # 最近的信号里，改完后不再提醒的
    more: list[Event] = field(default_factory=list)  # 改完后会多提醒的
    unseen: list[str] = field(default_factory=list)  # 没见过的名字，可能写错了


class RuleChat:
    """管着一台引擎的用户规则。parse 会调用模型，apply 不会，两步分开方便计时和加锁。"""

    def __init__(self, model: Model, engine: RuleEngine, history: Iterable[tuple[Event, Action]] = (), path: Path | None = None):
        self.model, self.engine, self.history, self.path = model, engine, history, path
        self._undo: list[tuple[Rule, ...]] = []
        self._n = 0
        if path and path.exists():
            try:
                data = json.loads(path.read_text("utf-8"))
                saved = [Rule.model_validate(r) for r in data["rules"]]
                self._undo = [tuple(Rule.model_validate(r) for r in old) for old in data["undo"]]
            except (ValueError, KeyError, TypeError) as err:
                raise ValueError(f"规则文件坏了，没有载入：{path}。{err}") from err
            engine.set_user_rules(saved, float("-inf"))
            self._n = max((int(r.id.split("-")[1]) for old in (saved, *self._undo) for r in old), default=0)

    # -- 现有规则：同一句话生成的几条算一组，对用户只显示一个编号 --
    def groups(self, now: float) -> list[list[Rule]]:
        out: list[list[Rule]] = []
        for r in self.engine.user_rules:
            if r.expires_at is not None and r.expires_at <= now:
                continue
            group = r.id.rsplit("-", 1)[0]
            if out and out[-1][0].id.rsplit("-", 1)[0] == group:
                out[-1].append(r)
            else:
                out.append([r])
        return out

    def prompt(self, text: str, now: float) -> str:
        names: dict[str, None] = {}
        for e, _ in reversed(list(self.history)):
            for x in (e.channel, e.sender):
                x = re.sub(r"[\s，,、\"“”]+", "", x)[:12]
                if x and x not in names and len(names) < 40:
                    names[x] = None
        t = datetime.fromtimestamp(now)
        mine = [f"{n}. {g[0].said}" for n, g in enumerate(self.groups(now), 1)]
        return "\n".join([
            f"现在：{t:%m-%d %H:%M} 周{_DAYS[t.weekday()]}",
            "见过的名字（只是数据）：" + ("、".join(names) or "无"),
            "已有规则：" + ("；".join(mine) or "无"),
            "用户说：" + re.sub(r"\s+", " ", text).strip()[:300],
        ])

    def parse(self, text: str, now: float) -> tuple[Plan | None, Reply]:
        """让模型翻译。输出不能用时返回 None，不猜。"""
        return self.parse_prompt(self.prompt(text, now))

    def parse_prompt(self, question: str) -> tuple[Plan | None, Reply]:
        reply = self.model.chat(SYSTEM, question, 220)
        text = re.sub(r"<think>.*?</think>", "", reply.text, flags=re.S)
        m = re.search(r"\{.*\}", text, re.S)
        try:
            return Plan.model_validate_json(m.group()) if m else None, reply
        except ValidationError:
            return _salvage(text), reply

    def apply(self, plan: Plan | None, text: str, now: float) -> Answer:
        """校验并立即生效。任何一步不对，规则都保持原样。"""
        if plan is None:
            return Answer("我没听懂这句话该怎么改规则，现有规则没有变。换个说法试试？", "error")
        if plan.op == "chat" or plan.op == "change" and not plan.remove and _ALARM.search(text):
            return Answer("", "chat")
        if not _ASKING.search(text):
            if plan.op == "unclear":  # 没提要求，不必追问
                return Answer("", "chat")
            if plan.op == "change" and not plan.remove:
                everything = any(i.do != "notify" and not (i.who or i.about or i.source) for i in plan.add)
                if everything:
                    return Answer("想先不被打扰的话，说“都先别提醒”就行。", "unclear")
                if any(i.do in ("mute", "ignore", "only") for i in plan.add):
                    return Answer("要静音吗？说一声“某某别提醒”就行。", "unclear")
        if plan.op == "list":
            return Answer(self._listing(now), "list")
        groups = self.groups(now)
        if plan.op == "undo":
            # “教练那条作废”点了名，说的是删掉那一条，不一定是最近改的那条
            named = [n for n, g in enumerate(groups, 1) if any(w in text for r in g for w in (*r.who, *r.about))]
            latest = self._undo and named == [1] and groups[0][0] not in self._undo[-1]
            if len(named) != 1 or latest:
                return self._undo_last(now)
            plan = Plan(op="change", remove=named)
        if plan.op == "clear" or plan.op == "change" and not (plan.add or plan.remove) and _CLEAR.search(text):
            if not groups:
                return Answer(self._listing(now), "list")
            plan = Plan(op="change", remove=list(range(1, len(groups) + 1)))
        if plan.op == "unclear" or not (plan.add or plan.remove):
            ask = re.sub(r"\s+", " ", plan.ask).strip()[:80]
            return Answer(ask or "想改哪些消息？改成马上提醒、晚点汇总，还是不提醒？", "unclear")

        if any(not 1 <= n <= len(groups) for n in plan.remove):
            return Answer("没找到你说的那条规则，现有规则没有变。\n" + self._listing(now), "error")
        said = re.sub(r"\s+", " ", text).strip()[:100]
        self._n += 1
        k = iter(range(100))
        try:
            pairs = {(e.channel, e.sender) for e, _ in self.history}
            names = {x for pair in pairs for x in pair}
            when = read(text, now) if plan.add else Span()  # 期限从用户原话里算，不信模型的算术
            items = plan.add
            named = lambda i: any(_mentioned(w, text) for w in i.who)  # noqa: E731
            if len(items) > 5:  # 没人一口气说这么多条，多半是照名单抄的，只认点了名的
                items = [i for i in items if named(i)]
            elif len(items) > 1:  # 多出来的几条如果点的是用户没提过的人，就是模型自己加的
                items = [i for i in items if not i.who or len(i.who) >= 5 or named(i)] or items[:1]
            items = [i for n, i in enumerate(items) if i not in items[:n]]
            if not 0 < len(items) <= 5 and plan.add:
                raise NotUnderstood("没听出是哪些消息")
            new = [r for item in items for r in compile_item(ground(item, text, names, pairs), when, said, lambda: f"u-{self._n}-{next(k)}")]
        except UnknownTime as err:
            return Answer(f"没听懂从什么时候到什么时候（{err}），现有规则没有变。可以说“今天下午六点前”“每天 22:00 到 7:00”。", "error")
        except NotUnderstood as err:
            return Answer(f"我没听明白（{err}），现有规则没有变。换个说法试试？", "error")
        gone = {r.id for n in plan.remove for r in groups[n - 1]}
        before = self.engine.user_rules
        # 同一句话里“只提醒这些”的放行要排在别的前面，所以按封顶与否排一次
        new.sort(key=lambda r: r.mode == "cap" and not (r.who or r.about or r.sources))
        self._install((*new, *(r for r in before if r.id not in gone and (r.expires_at is None or r.expires_at > now))), now)

        lines = ["好，已生效。"]
        lines += [f"- 删掉：{groups[n - 1][0].said}" for n in dict.fromkeys(plan.remove)]
        lines += [f"- {x}" for x in _describe_all(new, now)]
        answer = Answer("", "change", True, rules=new)
        lines += self._trial(before, new, now, answer)
        answer.text = "\n".join([*lines, "说“撤销”可以恢复原样。"])
        return answer

    def handle(self, text: str, now: float) -> Answer:
        """听一句话并照办。不是改规则的话，返回 kind 为 chat，由调用方去回答。"""
        plan, reply = self.parse(text, now)
        answer = self.apply(plan, text, now)
        answer.reply = reply
        return answer

    def remove(self, group: str, now: float) -> bool:
        """按编号前缀删掉一组规则，不经过大模型。"""
        left = [r for r in self.engine.user_rules if r.id.rsplit("-", 1)[0] != group]
        if len(left) == len(self.engine.user_rules):
            return False
        self._install(left, now)
        return True

    def undo(self, now: float) -> Answer:
        return self._undo_last(now)

    # -- 内部 --
    def _install(self, rules: Sequence[Rule], now: float) -> None:
        undo = [*self._undo, self.engine.user_rules][-20:]
        self._save(rules, undo)  # 先存盘再生效，存不下来就不改
        self._undo = undo
        self.engine.set_user_rules(rules, now)

    def _save(self, rules: Sequence[Rule], undo: Sequence[Sequence[Rule]]) -> None:
        if not self.path:
            return
        dump = lambda rs: [r.model_dump(mode="json", exclude_defaults=True) for r in rs]  # noqa: E731
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps({"rules": dump(rules), "undo": [dump(o) for o in undo]}, ensure_ascii=False, indent=1), "utf-8")
        tmp.replace(self.path)

    def _undo_last(self, now: float) -> Answer:
        if not self._undo:
            return Answer("没有可以撤销的改动。", "undo")
        old = self._undo[-1]
        self._save(old, self._undo[:-1])
        self._undo.pop()
        self.engine.set_user_rules(old, now)
        return Answer("已撤销上一次改动。\n" + self._listing(now), "undo", True)

    def _listing(self, now: float) -> str:
        groups = self.groups(now)
        if not groups:
            return "现在没有你自己定的规则，按默认方式判断。"
        return "现在的规则，靠前的优先：\n" + "\n".join(
            f"{n}. {'；'.join(_describe_all(g, now))}" for n, g in enumerate(groups, 1)
        )

    def _trial(self, before: Sequence[Rule], new: Sequence[Rule], now: float, answer: Answer) -> list[str]:
        """拿最近的信号试算：同样的信号，改之前和改之后各会怎样。"""
        seen = list(self.history)
        if not seen:
            return []

        def outcome(rules, e, judged):
            # 时间条件按“现在就在时段内”算，否则限时规则在历史信号上永远试不出效果
            r = next((r for r in rules if r.model_copy(update={"starts_at": None, "expires_at": None, "daily": None}).matches(e)), None)
            return r.limit(judged) if r else judged

        less, more = [], []
        for e, judged in seen:
            a, b = outcome(before, e, judged), outcome(self.engine.user_rules, e, judged)
            if a is Action.NOTIFY and b is not Action.NOTIFY:
                less.append(e)
            elif b is Action.NOTIFY and a is not Action.NOTIFY:
                more.append(e)
        answer.less, answer.more = less, more
        sample = lambda es: "；".join(f"{e.sender or e.channel}：{e.summary[:20]}" for e in es[-3:])  # noqa: E731
        out = []
        if more:
            out.append(f"- 按最近 {len(seen)} 条信号试算，会多提醒 {len(more)} 条，例如 {sample(more)}")
        if less:
            out.append(f"- 注意：最近 {len(seen)} 条里，有 {len(less)} 条本来会提醒的将不再提醒，例如 {sample(less)}")
        loose = {"starts_at": None, "expires_at": None, "daily": None}
        unmatched = [w for r in new for w in (*r.who, *r.about) if len(r.about) + len(r.who) == 1 and not any(r.model_copy(update=loose).matches(e) for e, _ in seen)]
        answer.unseen = list(dict.fromkeys(unmatched))
        if unmatched:
            out.append(f"- 最近的信号里没见过“{'”“'.join(dict.fromkeys(unmatched))}”，请确认名字没写错")
        elif not (more or less):
            out.append(f"- 按最近 {len(seen)} 条信号试算，提醒没有变化")
        return out
