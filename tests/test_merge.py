import threading
import time
from datetime import datetime

import pytest

from eventsift.classifier import Guess, Route
from eventsift.desk import Desk, _Waiting
from eventsift.events import Action, Event
from eventsift.live import Live
from eventsift.merge import SYSTEM, Merger, clocks, figures, repeated
from eventsift.metrics import score
from eventsift.models import Reply
from eventsift.pipelines import Cascade
from eventsift.rules import Rule, RuleEngine
from eventsift.scenarios import Label, Stream

NOW = datetime(2026, 12, 28, 9, 0).timestamp()


def ev(id, text, sender="阿文", source="im", channel="项目组", at=0.0):
    return Event(id=id, ts=NOW + at, source=source, kind="message", channel=channel, sender=sender, summary=text)


CHAT = ev("a", "周会改到下午三点")
MAIL = ev("b", "周会调整至 15:00", "行政", "mail", "收件箱", 60)


class Sure:
    def guess(self, e):
        return Guess(Route.ALERT, Action.NOTIFY, 0.99)


class Says:
    name, simulated = "says", True

    def __init__(self, answer, wait=0.0):
        self.answer, self.wait, self.asked = answer, wait, []

    def chat(self, system, user, max_tokens, **kw):
        assert system == SYSTEM
        self.asked.append(user)
        time.sleep(self.wait)
        if isinstance(self.answer, Exception):
            raise self.answer
        return Reply(self.answer, 10, 5, 0.1, 0.4)


SAME, OTHER = "周会改三点｜周会改三点｜重复", "周会改三点｜别的事｜不同"


# ---- 代码先拦 ----
@pytest.mark.parametrize("text, want", [("下午三点", {180}), ("15:00", {180}), ("三点半", {210}), ("十二点", {0}), ("从三点改到四点", {240}), ("原定 2 点，改到 3 点", {180}), ("8 点 05 分", {485}), ("一点多", set()), ("没有时间", set())])
def test_reads_clock_times(text, want):
    assert clocks(text) == want


def test_reads_codes_but_not_clock_times_or_percentages():
    assert figures("G123 晚点 40 分钟，登机口 B-12，3点到，错误率 98%") == {"G123", "40", "B12"}


@pytest.mark.parametrize(
    "old, new",
    [
        ("周会改到三点", "周会改到四点"),
        ("周会改到三点", "周会从三点再推到四点"),
        ("周会改时间了", "周会改到四点"),
        ("周会今天开", "周会明天开"),
        ("支付服务挂了", "支付服务已恢复"),
        ("周会改到三点", "周会取消了"),
        ("验证码 482913", "验证码 771204"),
        ("周会改到三点", "周会十分钟后开始"),
        ("楼里停水", "电梯坏了"),
        ("电量不足 5%", "电量剩余 4%，即将自动关机"),
    ],
)
def test_new_information_never_reaches_the_model(old, new):
    m = Merger()
    m.add(ev("a", old))
    assert m.offer(ev("b", new, "行政", "mail", "收件箱", 60)) == []


def test_only_recent_alerts_from_elsewhere_are_compared():
    m = Merger()
    m.add(CHAT)
    assert m.offer(ev("c", "周会改到三点，别忘了", at=60)) == []  # 同一个人接着说
    m = Merger()
    m.add(CHAT)
    assert m.offer(MAIL.model_copy(update={"ts": NOW + 1801})) == []
    assert len(m.offer(ev("d", "周会三点开", "老板", at=1802))) == 1  # 上一条已经记成新的提醒


def test_a_change_folded_in_counts_as_known_afterwards():
    m = Merger()
    m.add(ev("a", "支付服务挂了"))
    b = ev("b", "支付服务挂了，订单 1001 失败", "监控", "system", "监控", 10)
    assert m.offer(b) == []  # 带来了新的编号
    c = ev("c", "支付挂了", "小赵", at=20)
    [s] = [s for s in m.offer(c) if s.id == "a"]
    assert m.fold(s, c)
    assert not m.fold(s, ev("d", "支付挂了，订单 2002 失败", "老板", at=30))


@pytest.mark.parametrize("answer, want", [(SAME, True), (OTHER, False), ("重复", False), ("", False), ("a｜b｜不重复", False), ("a｜b｜重复。\n多余", True), ("<think>重复</think>a｜b｜不同", False)])
def test_anything_unclear_means_not_repeated(answer, want):
    assert repeated(answer) is want


# ---- 流水线 ----
def cascade(model, *events, merge=True, rules=(), labels=("x", "x")):
    s = Stream("t", list(events), {e.id: Label(Action.NOTIFY, i) for e, i in zip(events, labels)})
    r = Cascade(model, classifier=Sure(), engine=lambda: RuleEngine(list(rules)), merge=merge).run(s)
    return r, score(r, s)


def test_second_source_is_folded_into_the_first_alert():
    r, s = cascade(Says(SAME), CHAT, MAIL)
    assert r.decisions["b"].into == "a" and r.decisions["b"].action is Action.NOTIFY
    assert (s.reminders, s.repeats, s.merged, s.wrong_merged, s.missed) == (1, 0, 1, 0, 0) and r.compares == 1
    r, s = cascade(Says(OTHER), CHAT, MAIL)
    assert r.decisions["b"].into is None and s.repeats == 1
    r, s = cascade(Says(SAME), CHAT, MAIL, merge=False)
    assert s.repeats == 1 and r.calls == 0


def test_folding_a_different_incident_is_scored_as_missed():
    _, s = cascade(Says(SAME), CHAT, MAIL, labels=("x", "y"))
    assert s.wrong_merged == 1 and s.missed == 1


def test_what_the_user_asked_to_be_told_is_never_folded():
    mine = Rule(id="u-1-0", action=Action.NOTIFY, who=("行政",))
    r, _ = cascade(Says(SAME), CHAT, MAIL, rules=[])
    assert r.decisions["b"].into
    s = Stream("t", [CHAT, MAIL], {e.id: Label(Action.NOTIFY, "x") for e in (CHAT, MAIL)})

    def engine():
        e = RuleEngine([])
        e.set_user_rules([mine], NOW - 1)
        return e

    assert Cascade(Says(SAME), classifier=Sure(), engine=engine, merge=True).run(s).decisions["b"].into is None


# ---- 调度台 ----
def desk(model, *events, during=None, **kw):
    got, trouble = [], []
    live = Live(model, RuleEngine([]), Sure())
    d = Desk(live, got.append, trouble.append, **kw)
    if during:
        during(live)
    for e in events:
        d.emit(e)
    d.close()
    return {o.event.id: o for o in got}, trouble, live


def test_desk_folds_repeats_and_reports_everything_once():
    got, trouble, live = desk(Says(SAME), CHAT, MAIL)
    assert got["a"].into is None and got["b"].into == "a" and not trouble
    assert len(live.history) == 2  # 改规则时的试算要看得到原来的判断


@pytest.mark.parametrize("model", [None, Says(RuntimeError("断了")), Says("看不懂"), Says(OTHER)])
def test_desk_alerts_as_usual_when_it_cannot_tell(model):
    got, *_ = desk(model, CHAT, MAIL)
    assert got["b"].action is Action.NOTIFY and got["b"].into is None


def test_a_long_talk_never_holds_an_alert_back():
    stop, talking = threading.Event(), threading.Event()

    def chatter(live):
        def go():
            with live.floor.talk():
                talking.set()
                stop.wait(3)

        threading.Thread(target=go, daemon=True).start()
        talking.wait(1)

    got = []
    live = Live(Says(SAME), RuleEngine([]), Sure())
    chatter(live)
    d = Desk(live, got.append, print, compare_wait=0.3)
    d.emit(CHAT)
    d.emit(MAIL)
    end = time.monotonic() + 2
    while len(got) < 2 and time.monotonic() < end:
        time.sleep(0.01)
    assert len(got) == 2 and got[1].into is None and got[1].waited < 1.5
    stop.set()
    d.close()


def test_comparing_never_pushes_an_alert_far_past_the_last_call():
    d = Desk(Live(Says(SAME), RuleEngine([]), Sure()), lambda o: None, print, last_call=0.5, compare_wait=60)
    d._wait_until_due = lambda: time.sleep(0.01) or not d._closing  # 不让它开始问，只看期限
    d.merger.add(CHAT)
    d._report(_Waiting(MAIL, None, time.monotonic() - 0.4, 0), (Action.NOTIFY, ""))
    assert d._pending[0].limit == pytest.approx(1.0)
    d._pending.clear()
    d.close()


def test_merging_can_be_turned_off():
    model = Says(SAME)
    got, *_ = desk(model, CHAT, MAIL, merge=False)
    assert got["b"].into is None and not model.asked
