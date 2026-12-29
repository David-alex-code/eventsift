"""第二眼、反馈学习、演示时遮住内容。"""

import threading

import numpy as np
import pytest

from eventsift import second, taste
from eventsift.classifier import Classifier, Guess, Route, Thresholds
from eventsift.desk import Desk
from eventsift.events import Action, Event
from eventsift.live import Live
from eventsift.models import Reply
from eventsift.pipelines import Cascade
from eventsift.rules import RuleEngine, default_rules
from eventsift.scenarios import Label, Stream
from eventsift.sources.system import State, Watcher
from eventsift.taste import Taste


def ev(text, n="a", who="甲", **kw):
    return Event(id=n, ts=0, source="im", kind="message", channel="群", sender=who, summary=text, **kw)


class Model:
    name, simulated = "m", True

    def __init__(self, first='{"notify":[],"digest":[]}', look="某事｜正在发生｜有损失｜打断"):
        self.first, self.look, self.asked = first, look, []

    def chat(self, system, user, max_tokens, **_):
        self.asked.append("second" if system == second.SYSTEM else "first")
        return Reply(self.look if system == second.SYSTEM else self.first, 10, 1, 0.01, 0.01)


class Fixed:
    def __init__(self, **kw):
        self.g = Guess(Route.SUSPECT, Action.RECORD, **{"urgent": 0.05, "doubt": 0.5} | kw)

    def guess(self, e):
        return self.g


def both(model, classifier, e):
    """流水线和真实调度台要得出一样的结论。"""
    run = Cascade(model, classifier=classifier, engine=lambda: RuleEngine([])).run(Stream("s", [e], {e.id: Label(Action.NOTIFY)}))
    got, done = [], threading.Event()
    desk = Desk(Live(model, RuleEngine([]), classifier), lambda o: (got.append(o), done.set()), print, urgent_wait=0.01)
    desk.emit(e)
    assert done.wait(5)
    desk.close()
    live = Live(model, RuleEngine([]), classifier).on_event(e)[0]
    assert run.decisions[e.id].action is got[0].action is live
    return got[0].action


@pytest.mark.parametrize(("text", "want"), [("水管爆了｜正在发生｜家里淹了｜打断", True), ("昨晚发烧｜已经过去｜没影响｜不打断。", False), ("不知道", None), ("", None)])
def test_reading_the_second_answer(text, want):
    assert second.urgent(text) is want


def test_a_doubtful_no_gets_a_second_look():
    m = Model()
    assert both(m, Fixed(), ev("合同传到公开网站上了")) is Action.NOTIFY
    assert m.asked == ["first", "second"] * 3


def test_a_confident_no_does_not():
    m = Model()
    assert both(m, Fixed(doubt=0.05), ev("耳机没电了")) is Action.RECORD
    assert "second" not in m.asked


def test_what_is_already_over_goes_straight_to_the_second_look():
    m = Model(look="起火｜已经过去｜没影响｜不打断")
    assert both(m, Fixed(check=True, urgent=0.8), ev("着火了。已经扑灭了")) is Action.RECORD
    assert m.asked == ["second"] * 3


def test_an_unreadable_second_answer_keeps_the_safe_side():
    assert both(Model(look="？"), Fixed(check=True), ev("x")) is Action.NOTIFY
    assert both(Model(look="？"), Fixed(), ev("x")) is Action.RECORD


def probs(texts):
    u = [0.9 if "着火" in t and "闲话" not in t else 0.03 if "闲话" in t else 0.0 for t in texts]
    return np.array([[x, 0, 0, 1 - x, 0] for x in u])


@pytest.mark.parametrize(
    ("text", "route", "check"),
    [
        ("锅里着火了", Route.ALERT, False),
        ("锅里着火了。已经扑灭了，没事", Route.SUSPECT, True),
        ("锅里着火了，人没事", Route.ALERT, False),  # 一句话里说的，不拆
        ("说点闲话吧。锅里着火了", Route.SUSPECT, False),  # 被前一句盖住
        ("谢谢你，我不想活了", Route.SUSPECT, True),
        ("晚饭吃什么呢", Route.SETTLED, False),
    ],
)
def test_several_sentences(text, route, check):
    g = Classifier(probs, Thresholds(0.7, 0.02, 0.02)).guess(ev(text))
    assert (g.route, g.check) == (route, check)


# ---- 反馈 ----
def trait(text):
    v = np.array([text.count("团课"), text.count("异地"), 0.1], np.float32)
    return v / np.linalg.norm(v)


def test_feedback_only_reaches_the_same_kind_from_the_same_sender(tmp_path):
    t = Taste(tmp_path / "t.json")
    t.vote(ev("团课要开始了"), Action.DIGEST, trait)
    assert t.opinion(ev("团课还有五分钟"), trait) is Action.DIGEST
    assert t.opinion(ev("账号在异地登录"), trait) is None
    assert t.opinion(ev("团课还有五分钟", who="乙"), trait) is None
    again = Taste(tmp_path / "t.json")
    assert again.opinion(ev("团课还有五分钟"), trait) is Action.DIGEST
    again.vote(ev("团课取消了"), Action.NOTIFY, trait)
    assert again.opinion(ev("团课"), trait) is Action.NOTIFY  # 一样像时听最近的
    again.undo()
    assert again.opinion(ev("团课"), trait) is Action.DIGEST


def test_nothing_readable_is_written(tmp_path):
    p = tmp_path / "t.json"
    Taste(p).vote(ev("团课要开始了", who="教练老王"), Action.DIGEST, trait)
    assert not any(w in p.read_text("utf-8") for w in ("团课", "老王", "群", "\\u"))


def test_a_broken_file_is_reported(tmp_path):
    (tmp_path / "t.json").write_text("{", "utf-8")
    with pytest.raises(ValueError, match="反馈记录坏了"):
        Taste(tmp_path / "t.json")


def test_live_follows_feedback_before_asking_anyone():
    c = Classifier(probs, Thresholds(0.7, 0.02, 0.02), trait=trait)
    live = Live(None, RuleEngine([]), c)
    live.taste.vote(ev("团课着火一样地催"), Action.DIGEST, trait)
    assert live.on_event(ev("团课又着火一样地催", "b"))[0] is Action.DIGEST
    assert live.on_event(ev("锅里着火了", "c"))[0] is Action.NOTIFY


def test_shipped_numbers_tell_alike_from_different():
    try:
        c = Classifier.load()
    except FileNotFoundError:
        pytest.skip("没有下载分类器")
    a, b, x = (c.trait(t) for t in ("您预约的团课将在 15 分钟后开始", "您预约的团课 10 分钟后开始", "您的账号在异地登录，正在修改密码"))
    assert a @ b > taste.ALIKE > a @ x


# ---- 演示和全屏 ----
def test_presenting_is_told_once_it_lasts():
    w, rules = Watcher(), RuleEngine(default_rules())
    s = lambda busy: State("ppt", 1, 1, None, True, 50, busy)  # noqa: E731
    seen = [e for n, b in enumerate(["", "全屏", "", "演示", "演示", "演示", "", ""]) for e in w.step(s(b), n) if e.kind == "presence"]
    assert [(e.summary, e.attrs["busy"]) for e in seen] == [("开始演示", "演示"), ("演示结束", "")]
    assert all(rules.judge(e).action is Action.RECORD for e in seen)
