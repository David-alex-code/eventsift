"""桌面界面里的手机开关：点开就能配对，不用命令行。"""

import json
import threading
import time

import pytest

pytest.importorskip("cryptography")
from test_app import Feed, Sure, until
from test_phone import Handset, note

from eventsift.app import App
from eventsift.events import Event
from eventsift.sources import phone
from eventsift.sources.phone import NO_CODE, Phone


@pytest.fixture
def app(tmp_path, monkeypatch):
    monkeypatch.setattr(phone, "ROUNDS", 10)
    monkeypatch.setattr(phone, "addresses", lambda: ["192.168.1.5"])
    made = []

    def make(name, a):
        made.append(Phone(tmp_path / "phone.json", port=0, host="127.0.0.1") if name == "phone" else Feed())
        return made[-1]

    a = App(make, Sure, None, [])
    a.phones = made
    a.start(lambda: None)
    until(lambda: a.desk and a.model_state != "loading")
    yield a
    a.close()


def state(app):
    return app.sources["phone"]["state"]


def turn_on(app):
    n = len(app.phones)
    app.toggle("phone", True)
    until(lambda: len(app.phones) > n and app.phones[-1].port)
    return app.phones[-1].port


def said(q):
    out = []
    while not q.empty():
        out.append(json.loads(q.get()[6:]))
    return out


def test_first_click_shows_a_code_and_pairing_turns_it_on(app):
    port = turn_on(app)
    until(lambda: app.pairing)
    card = app.pairing
    assert card["at"] == ["192.168.1.5"] and state(app) == "starting"
    q = app.join()  # 这时刷新页面，配对码还在
    assert json.loads(q.get()[6:])["pair"] == card
    h = Handset(port)
    assert "name" in h.pair(card["code"])
    until(lambda: state(app) == "on")
    assert app.pairing is None and {"type": "paired", "name": "小米"} in said(q)
    h.send(note(1, "急事"))
    until(lambda: app.alerts)
    assert {"type": "in", "id": app.alerts[0]["id"], "family": "phone"} in said(q)


def test_turning_it_off_kills_the_code_and_a_paired_phone_needs_none(app):
    port = turn_on(app)
    until(lambda: app.pairing)
    code = app.pairing["code"]
    app.toggle("phone", False)
    assert app.pairing is None and state(app) == "off"
    with pytest.raises((OSError, TypeError)):  # 连不上，或者连上了也不回答
        Handset(port).pair(code)
    assert not app.phones[-1].names()
    port = turn_on(app)  # 关了马上再开
    until(lambda: app.pairing)
    h = Handset(port)
    h.pair(app.pairing["code"])
    until(lambda: state(app) == "on")
    app.toggle("phone", False)
    q = app.join()
    port = turn_on(app)
    until(lambda: state(app) == "on")
    assert app.pairing is None
    assert {"type": "phone", "names": ["小米"], "at": ["192.168.1.5"]} in said(q)
    other = Handset(port)
    assert other.pair("AAAA-AAAA-AAAA") == NO_CODE
    app.act("/pair", {})  # 再加一台
    assert "name" in other.pair(app.pairing["code"]) and state(app) == "on"


def test_unused_code_expires_and_closes_the_port(app, monkeypatch):
    monkeypatch.setattr(phone, "CODE_SECONDS", 0.3)
    turn_on(app)
    until(lambda: app.pairing)
    until(lambda: state(app) == "off")
    assert app.pairing is None


def test_off_and_on_again_does_not_trip_over_its_own_port(tmp_path):
    first, second = (Phone(tmp_path / "p.json", port=0, host="127.0.0.1") for _ in range(2))
    a, b = threading.Event(), threading.Event()
    first.new_code(), second.new_code()
    threading.Thread(target=first.run, args=(None, a), daemon=True).start()
    until(lambda: first.port)
    second.port = first.port
    failed = []

    def again():
        try:
            second.run(None, b)
        except OSError as err:
            failed.append(err)

    t = threading.Thread(target=again, daemon=True)
    a.set()
    t.start()
    time.sleep(0.6)
    assert not failed and t.is_alive()
    b.set()
    t.join(2)


def test_port_in_use_is_shown_and_the_code_goes_away(app, monkeypatch):
    monkeypatch.setattr(Phone, "run", lambda *a: (_ for _ in ()).throw(OSError("端口用不了")))
    app.toggle("phone", True)
    until(lambda: state(app) == "error")
    until(lambda: app.pairing is None)
    assert "端口" in app.sources["phone"]["note"]


def test_phone_stays_closed_until_asked(app):
    time.sleep(0.05)
    assert state(app) == "off" and not app.phones
    app.act("/pair", {})  # 没打开时不能要配对码
    assert app.pairing is None
    assert Event(id="x", ts=0, source="im", kind="message", channel="", sender="", summary="").attrs.get("device") is None
