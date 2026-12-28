import json
import threading
import time
from datetime import datetime

import httpx
import pytest

from eventsift.app import App, serve, span
from eventsift.classifier import Guess, Route
from eventsift.events import Action, Event
from eventsift.models import Reply
from eventsift.rules import Rule
from eventsift.sources.demo import Demo

NOW = datetime(2026, 12, 28, 15, 0).timestamp()


class Sure:
    def guess(self, e):
        return Guess(Route.ALERT, Action.NOTIFY, 0.99) if "急" in e.summary else Guess(Route.SETTLED, Action.DIGEST, 0.0)


class Feed:
    title = "假的"

    def __init__(self, *texts, error=None):
        self.texts, self.error = texts, error

    def run(self, emit, stop):
        for t in self.texts:
            emit(Event(id=t, ts=time.time(), source="im", kind="message", channel="群", sender="小明", summary=t))
        if self.error:
            raise self.error
        stop.wait()


class Llm:
    name = "假模型"

    def __init__(self, answer):
        self.answer = answer

    def chat(self, system, user, max_tokens):
        if isinstance(self.answer, Exception):
            raise self.answer
        return Reply(self.answer, 1, 1, 0, 0)


def until(check):
    end = time.monotonic() + 3
    while not check():
        assert time.monotonic() < end, "等太久了"
        time.sleep(0.01)


@pytest.fixture
def make(tmp_path):
    apps = []

    def go(feed=None, model=None, on=("notifications",)):
        app = App(lambda name, a: feed or Feed(), Sure, tmp_path / "rules.json", list(on))
        app.start(lambda: model)
        until(lambda: app.desk and app.model_state != "loading")
        apps.append(app)
        return app

    yield go
    for a in apps:
        a.close()


def test_only_the_window_we_opened_can_read_or_change_anything(make):
    server, url = serve(make())
    base = url.split("/?")[0]
    with httpx.Client(base_url=base) as stranger:
        for path in ("/", "/app.js", "/events", "/?k=wrong"):
            assert stranger.get(path).status_code == 403
        assert stranger.post("/say", json={"text": "都别提醒"}, headers={"Origin": base}).status_code == 403
    with httpx.Client(base_url=base, follow_redirects=True) as mine:
        page = mine.get(url)
        assert page.status_code == 200 and "eventsift" in page.text and "k=" not in str(page.url)
        assert mine.get("/app.js").status_code == mine.get("/app.css").status_code == mine.get("/icon.svg").status_code == 200
        assert mine.post("/undo", json={}, headers={"Origin": base}).status_code == 200
        assert mine.post("/undo", json={}, headers={"Origin": "http://evil.example"}).status_code == 403  # 别的网页借用登录状态
        assert mine.post("/undo", json={}).status_code == 403
        assert mine.get("/", headers={"Host": "evil.example"}).status_code == 403  # 域名解析到本机
    server.shutdown()


def test_page_gets_the_present_state_then_changes(make):
    app = make(Feed("急事", "正事"))
    until(lambda: app.alerts and app.digest)
    q = app.join()
    hello = json.loads(q.get(timeout=1)[6:])
    assert [x["text"] for x in hello["alerts"]] == ["急事"] and [x["text"] for x in hello["digest"]] == ["正事"]
    app.act("/done", {"list": "alerts", "ids": ["急事"]})
    assert not app.alerts and app.digest
    app.toggle("notifications", False)
    assert json.loads(q.get(timeout=1)[6:])["state"] == "off"


def test_a_page_that_stops_reading_never_holds_up_alerts(make):
    app = make()
    app.join()
    t = threading.Thread(target=lambda: [app.send("level", value=0) for _ in range(3000)], daemon=True)
    t.start()
    t.join(3)
    assert not t.is_alive() and not app._clients


def test_dead_source_and_dead_model_are_visible(make):
    app = make(Feed(error=OSError("拔掉了")), Llm(RuntimeError("连不上")))
    until(lambda: app.sources["notifications"]["state"] == "error")
    assert "拔掉了" in app.sources["notifications"]["note"]
    assert app.say("别吵我")["kind"] == "error" and app.model_state == "error"


def test_nothing_is_connected_when_nobody_can_judge(tmp_path):
    def missing():
        raise FileNotFoundError("没找到分类器")

    app = App(lambda name, a: Feed("随便一条"), missing, None, ["notifications"])
    app.start(lambda: None)
    until(lambda: app.sources["notifications"]["state"] == "error")
    assert not app.alerts and app.desk is None


def test_rule_shows_what_it_silences_and_can_be_undone_or_deleted(make):
    app = make(Feed("急事"), Llm('{"op":"change","add":[{"do":"mute","who":["小明"]}]}'))
    until(lambda: app.alerts)
    a = app.say("小明别吵我")
    assert (a["less"]["count"], a["less"]["last"][0]["text"]) == (1, "急事")
    [c] = app.rules()
    assert (c["id"], c["kind"], c["label"]) == (a["new"], "mute", "小明")
    app.act("/undo", {})
    assert app.rules() == []
    app.act("/forget", {"id": app.say("小明别吵我")["new"]})
    assert app.rules() == []
    app.act("/undo", {})
    assert len(app.rules()) == 1  # 删错了也能撤销


@pytest.mark.parametrize(
    "rule, want",
    [
        ({}, ""),
        ({"expires_at": NOW + 3600}, "至 16:00"),
        ({"starts_at": NOW + 3 * 3600, "expires_at": NOW + 15 * 3600}, "18:00–明天 06:00"),
        ({"daily": (1320, 420)}, "每天 22:00–07:00"),
        ({"starts_at": NOW - 60}, ""),
    ],
)
def test_short_time_text(rule, want):
    assert span(Rule(id="u-1-0", action=Action.DIGEST, **rule), NOW) == want


def test_demo_can_be_stopped_midway():
    got, stop = [], threading.Event()
    t = threading.Thread(target=Demo("storm", 1e6).run, args=(got.append, stop), daemon=True)
    t.start()
    until(lambda: len(got) > 20)
    stop.set()
    t.join(1)
    assert not t.is_alive() and abs(got[0].ts - time.time()) < 5


def told(id, text, sender, into=None, action=Action.NOTIFY):
    from eventsift.desk import Outcome

    return Outcome(Event(id=id, ts=time.time(), source="im", kind="message", channel="群", sender=sender, summary=text), action, "", 0.1, into)


def test_repeats_go_into_the_first_card_without_another_popup():
    app, flashed = App(lambda n, a: Feed(), Sure, None, []), []
    app.flash = lambda: flashed.append(1)
    app._outcome(told("a", "支付挂了", "小赵"))
    app._outcome(told("b", "支付服务不可用", "监控", into="a"))
    assert [x["id"] for x in app.alerts] == ["a"] and [x["id"] for x in app.alerts[0]["more"]] == ["b"]
    assert len(flashed) == 1 and not app.digest


def test_a_repeat_of_a_card_already_dismissed_goes_to_the_digest():
    app = App(lambda n, a: Feed(), Sure, None, [])
    app._outcome(told("a", "支付挂了", "小赵"))
    app.alerts.clear()
    app._outcome(told("b", "支付服务不可用", "监控", into="a"))
    assert not app.alerts and [x["id"] for x in app.digest] == ["b"]
