"""细看、反馈学习、演示时遮住内容。"""

import threading

import numpy as np
import pytest

from eventsift import look, taste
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

    def __init__(self, first='{"notify":[],"digest":[]}', close="1｜某事｜正在发生｜打断"):
        self.first, self.close, self.asked = first, close, []

    def chat(self, system, user, max_tokens, **_):
        kind = {look.SYSTEM: "look", look.CAREFUL: "careful"}.get(system, "first")
        self.asked.append(kind)
        return Reply(self.first if kind == "first" else self.close, 10, 1, 0.01, 0.01)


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


@pytest.mark.parametrize(
    ("text", "count", "want"),
    [
        ("1｜水管爆了｜正在发生｜打断\n2｜昨晚发烧｜已经好了｜不打断。", 2, [True, False]),
        ("2｜水管爆了｜正在发生｜打断", 2, [None, True]),  # 漏了一条
        ("水管爆了｜正在发生｜家里淹了｜打断", 1, [True]),  # 只有一条时不必有编号
        ("3｜水管爆了｜正在发生｜打断", 2, [None, None]),
        ("不知道", 1, [None]),
        ("", 2, [None, None]),
    ],
)
def test_reading_the_close_look(text, count, want):
    assert look.read(text, count) == want


def test_the_doubtful_are_looked_at_closely_and_only_once():
    m = Model()
    assert both(m, Fixed(), ev("合同传到公开网站上了")) is Action.NOTIFY
    assert m.asked == ["look"] * 3
    m = Model(close="1｜耳机没电｜小麻烦｜不打断")
    assert both(m, Fixed(), ev("耳机没电了")) is Action.RECORD
    assert m.asked == ["look"] * 3


def test_the_rest_are_not():
    m = Model()
    assert both(m, Fixed(doubt=0.05), ev("耳机没电了")) is Action.RECORD
    assert m.asked == ["first"] * 3


def test_what_is_already_over_is_looked_at_right_away():
    m = Model(close="1｜起火｜已经过去｜不打断")
    assert both(m, Fixed(check=True, urgent=0.8), ev("着火了。已经扑灭了")) is Action.RECORD
    assert m.asked == ["look"] * 3


def test_signs_of_self_harm_get_the_careful_question():
    m = Model(close="像在告别｜正在发生｜人可能没了｜打断")
    assert both(m, Fixed(check=True, crisis=True), ev("我不想活了")) is Action.NOTIFY
    assert m.asked == ["careful"] * 3


def test_an_unreadable_look_keeps_the_safe_side():
    assert both(Model(close="？"), Fixed(check=True), ev("x")) is Action.NOTIFY
    assert both(Model(close="？"), Fixed(), ev("x")) is Action.NOTIFY


def test_a_few_doubtful_ones_share_one_question_without_waiting():
    """凑够一组就问，不等满 7 秒；一组里每条各有各的结论。"""
    m = Model(close="1｜甲｜急｜打断\n2｜乙｜不急｜不打断\n3｜丙｜不急｜不打断\n4｜丁｜急｜打断")
    es = [ev(f"第 {i} 件", str(i), f"人{i}").model_copy(update={"ts": i / 10}) for i in range(look.GROUP)]  # 错开一点，先后才固定
    run = Cascade(m, classifier=Fixed(), engine=lambda: RuleEngine([])).run(Stream("s", es, {e.id: Label(Action.RECORD) for e in es}))
    want = [Action.NOTIFY, Action.RECORD, Action.RECORD, Action.NOTIFY]
    assert m.asked == ["look"]
    assert [run.decisions[e.id].action for e in es] == want
    assert max(d.at for d in run.decisions.values()) < 1
    got, done = {}, threading.Event()
    desk = Desk(Live(m, RuleEngine([]), Fixed()), lambda o: (got.update({o.event.id: o.action}), len(got) == 4 and done.set()), print)
    for e in es:
        desk.emit(e)
    assert done.wait(5)
    desk.close()
    assert [got[e.id] for e in es] == want
    assert m.asked == ["look"] * 2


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
