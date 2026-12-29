"""对话优先：后台判断被打断、恢复，不丢不重，急事不误点。"""

import json
import threading
import time
from collections import Counter
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from eventsift.app import App, _Watched
from eventsift.classifier import Guess, Route
from eventsift.desk import Desk
from eventsift.events import Action, Event
from eventsift.floor import Floor
from eventsift.live import Live
from eventsift.models import Interrupted, OpenAICompatible, Reply, Stop
from eventsift.rules import RuleEngine, default_rules
from eventsift.triage import SYSTEM

N, D, R = Action.NOTIFY, Action.DIGEST, Action.RECORD


def ev(text):
    return Event(id=text, ts=time.time(), source="im", kind="message", sender="某人", summary=text)


class ByWord:
    def guess(self, e):
        if "急" in e.summary:
            return Guess(Route.ALERT, N, 0.99)
        return Guess(Route.SUSPECT, R, 0.2 if "弱" in e.summary else 0.8)


class Llm:
    """能中途停下的假模型。judging、talking 是每次调用要花的秒数。"""

    name, simulated, interactive = "fake", True, True

    def __init__(self, judging=0.0, talking=0.0, answer='{"notify":[1],"digest":[]}'):
        self.judging, self.talking, self.answer = judging, talking, answer
        self.asked, self.cut, self.running, self.most, self.order = [], 0, 0, 0, []
        self._lock = threading.Lock()

    def chat(self, system, user, max_tokens, *, stop=None, on_text=None):
        judge = system == SYSTEM
        with self._lock:
            self.running += 1
            self.most = max(self.most, self.running)
            self.order.append("判断" if judge else "对话")
            if judge:
                self.asked.append(user)
        try:
            pressed = threading.Event()
            if stop:
                stop.then(pressed.set)
            if pressed.wait(self.judging if judge else self.talking):
                self.cut += 1
                raise Interrupted
            if judge:
                return Reply(self.answer(user) if callable(self.answer) else self.answer, 1, 1, 0, 0)
            if "规则" in system or "只输出 JSON" in system:
                return Reply('{"op":"chat"}', 1, 1, 0, 0)
            for piece in ("你", "好"):
                if on_text:
                    on_text(piece)
            return Reply("你好", 1, 1, 0, 0)
        finally:
            with self._lock:
                self.running -= 1


def desk(model, **kw):
    got, trouble = [], []
    live = Live(model, RuleEngine(default_rules()), ByWord())
    return Desk(live, got.append, trouble.append, **{"urgent_wait": 0.02, **kw}), got, trouble


def until(check, seconds=3):
    end = time.monotonic() + seconds
    while not check():
        assert time.monotonic() < end, "等太久了"
        time.sleep(0.005)


def test_talking_cuts_the_running_judgement_which_then_finishes_by_itself():
    m = Llm(judging=1)
    d, got, trouble = desk(m)
    d.emit(ev("疑似"))
    until(lambda: m.asked)
    t0 = time.monotonic()
    assert d.live.say("你好", time.time()) == "你好"
    assert time.monotonic() - t0 < 0.5 and not got and m.cut == 1
    m.judging = 0
    until(lambda: got)
    d.close()
    assert [o.action for o in got] == [N] and got[0].waited > 0 and m.asked[0] == m.asked[1] and not trouble


def test_no_background_call_slips_in_between_the_two_calls_of_one_talk():
    m = Llm(judging=0.02, talking=0.1)
    d, got, _ = desk(m)
    for i in range(5):
        d.emit(ev(f"疑 {i}"))
    until(lambda: m.asked)
    m.order.clear()
    d.live.say("你好", time.time())
    assert m.order[:2] == ["对话", "对话"] and m.most == 1
    d.close()
    assert len(got) == 5


def test_nothing_is_lost_or_doubled_through_many_talks():
    # 后一半要单独复核，打断会落在整批和复核的各个时刻
    m = Llm(judging=0.03, talking=0.01, answer=lambda u: json.dumps({"notify": list(range(1, u.count("\n") + 2)), "digest": []}))
    d, got, trouble = desk(m, max_batch=6)
    want = [f"{'弱' if i % 2 else '疑'} {i}" for i in range(60)]

    def feed():
        for text in want:
            d.emit(ev(text))
            time.sleep(0.01)

    t = threading.Thread(target=feed)
    t.start()
    for k in range(25):
        d.live.say("你好", time.time())
        time.sleep(0.013 * (k % 5))
    t.join()
    d.close()
    assert Counter(o.event.id for o in got) == Counter(want) and {o.action for o in got} == {N}
    assert m.cut > 3 and m.most == 1 and not trouble
    assert len(d.live.history) == 60 and sum(d.live.counts.values()) == 60  # 试算用的历史也没有重复


def test_sure_alert_comes_out_while_the_user_is_talking():
    m = Llm(judging=2, talking=0.8)
    d, got, _ = desk(m)
    d.emit(ev("疑似"))
    until(lambda: m.asked)
    t = threading.Thread(target=d.live.say, args=("你好", time.time()))
    t.start()
    until(lambda: m.cut)
    d.emit(ev("急事"))
    until(lambda: got)
    assert t.is_alive() and got[0].event.id == "急事" and got[0].waited < 0.4
    m.judging = 0
    t.join()
    d.close()
    assert sorted(o.event.id for o in got) == sorted(["急事", "疑似"])


def test_suspect_that_arrives_during_endless_talk_alerts_before_its_time_is_up():
    m = Llm(talking=1)
    d, got, trouble = desk(m, last_call=0.3)
    t = threading.Thread(target=d.live.say, args=("你好", time.time()))
    t.start()
    until(lambda: m.order)
    d.emit(ev("疑似"))
    until(lambda: got)
    assert t.is_alive() and 0.3 <= got[0].waited < 0.6 and got[0].action is N and "没来得及" in got[0].reason and not m.asked
    t.join()
    d.close()
    assert len(got) == 1 and not trouble


def test_what_piled_up_is_asked_as_soon_as_the_talk_ends():
    m = Llm(talking=0.1)
    d, got, _ = desk(m, urgent_wait=30, last_call=60)
    d.emit(ev("疑似"))
    d.live.say("你好", time.time())
    until(lambda: got, 1)
    d.close()
    assert len(got) == len(m.asked) == 1


def test_being_late_without_any_talk_still_gets_a_review():
    m = Llm(answer='{"notify":[],"digest":[]}')
    d, got, _ = desk(m, urgent_wait=0.1, last_call=0.05)
    d.emit(ev("疑似闲聊"))
    until(lambda: got)
    d.close()
    assert got[0].action is R and len(m.asked) == 1


def test_a_long_queue_of_single_reviews_does_not_run_past_the_deadline():
    m = Llm(judging=0.2, answer=lambda u: json.dumps({"notify": list(range(1, u.count("\n") + 2)), "digest": []}))
    d, got, _ = desk(m, urgent_wait=0.1, last_call=0.5)
    for i in range(12):
        d.emit(ev(f"弱 {i}"))
    until(lambda: len(got) == 12)
    d.close()
    assert max(o.waited for o in got) < 1 and {o.action for o in got} == {N} and 1 < len(m.asked) < 6


def test_interrupted_batch_keeps_its_order_and_new_ones_follow():
    m = Llm(judging=1, answer='{"notify":[],"digest":[]}')
    d, got, _ = desk(m, urgent_wait=0.05)
    d.emit(ev("疑 一"))
    d.emit(ev("疑 二"))
    until(lambda: m.asked)
    m.talking = 0.05
    talk = d.live.floor.talk()
    talk.__enter__()
    d.emit(ev("疑 三"))
    until(lambda: m.cut)
    m.judging = 0
    talk.__exit__(None, None, None)
    d.close()
    assert m.asked[1].startswith(m.asked[0]) and "疑 三" in "".join(m.asked[1:]) and len(got) == 3


def test_closing_in_the_middle_of_a_talk_still_judges_everything():
    m = Llm(judging=0.2, talking=0.2)
    d, got, _ = desk(m)
    d.emit(ev("疑似"))
    until(lambda: m.asked)
    t = threading.Thread(target=d.live.say, args=("你好", time.time()))
    t.start()
    until(lambda: m.cut)
    d.close()
    t.join()
    assert len(got) == 1


def test_replay_mode_asks_again_after_being_cut():
    m = Llm(judging=0.3)
    live, out = Live(m, RuleEngine(default_rules()), ByWord()), []
    t = threading.Thread(target=lambda: out.append(live.on_event(ev("疑似"))))
    t.start()
    until(lambda: m.asked)
    live.say("你好", time.time())
    t.join(3)
    assert out[0][0] is N and len(m.asked) == 2


def test_a_model_that_cannot_stop_is_not_waited_for():
    class Old:
        name, simulated, go, talks = "old", True, threading.Event(), 0

        def chat(self, system, user, max_tokens):
            if system == SYSTEM:
                self.go.wait(3)
                return Reply('{"notify":[],"digest":[]}', 1, 1, 0, 0)
            return Reply('{"op":"chat"}', 1, 1, 0, 0)

    m = Old()
    d, got, _ = desk(m)
    d.emit(ev("疑似"))
    until(lambda: d.live.floor._job)
    d.live.say("你好", time.time())
    assert not got
    m.go.set()
    d.close()
    assert len(got) == 1


def test_talk_that_fails_gives_the_floor_back():
    f = Floor()
    with pytest.raises(OSError), f.talk():
        assert not f.quiet(0)
        raise OSError
    assert f.quiet(0)


def test_stop_pressed_before_the_call_starts_still_counts():
    s, hit = Stop(), []
    s.set()
    s.then(lambda: hit.append(1))
    s.set()
    assert hit == [1]


def test_being_cut_is_not_shown_as_a_broken_model():
    told = []
    with pytest.raises(Interrupted):
        s = Stop()
        s.set()
        _Watched(Llm(judging=1), told.append).chat(SYSTEM, "x", 1, stop=s)
    assert told == []


def test_page_sees_the_answer_grow(tmp_path):
    app = App(lambda name, a: None, ByWord, tmp_path / "r.json", [])
    app.start(lambda: Llm())
    until(lambda: app.desk and app.model_state == "ready")
    q = app.join()
    assert app.act("/say", {"text": "你好", "turn": "t1"})["text"] == "你好"
    seen = [json.loads(q.get(timeout=1)[6:]) for _ in range(q.qsize())]
    assert [x["text"] for x in seen if x["type"] == "say" and x["turn"] == "t1"] == ["你", "你好"]
    app.close()


# ---- 真的走一遍网络 ----
@pytest.fixture
def server():
    """假的 llama.cpp：一个字一个字慢慢吐，记下对方是不是断开了。"""
    seen = {"bodies": [], "gone": 0, "slots": 3}

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *a): ...

        def do_GET(self):
            body = json.dumps([{"id": i} for i in range(seen["slots"])]).encode() if self.path == "/slots" and seen["slots"] else b"no"
            self.send_response(200 if seen["slots"] else 404)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            seen["bodies"].append(body)
            self.send_response(200)
            self.end_headers()
            try:
                for _ in range(3 if "快" in body["messages"][1]["content"] else 300):
                    self.wfile.write(b'data: {"choices":[{"delta":{"content":"x"}}]}\n\n')
                    self.wfile.flush()
                    time.sleep(0.01)
                self.wfile.write(b"data: [DONE]\n\n")
            except OSError:
                seen["gone"] += 1

    s = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    s.daemon_threads = True
    threading.Thread(target=s.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{s.server_port}/v1", seen
    s.shutdown()


def test_stop_really_closes_the_connection(server):
    url, seen = server
    m, stop, out = OpenAICompatible(url, "q"), Stop(), []

    def ask():
        try:
            m.chat("s", "慢", 9, stop=stop)
        except Interrupted:
            out.append(time.monotonic())

    t = threading.Thread(target=ask)
    t.start()
    until(lambda: seen["bodies"])
    time.sleep(0.05)
    t0 = time.monotonic()
    stop.set()
    t.join(2)
    until(lambda: seen["gone"])
    assert out and out[0] - t0 < 0.5 and time.monotonic() - t0 < 1.5
    pieces = []
    assert m.chat("s", "快", 9, on_text=pieces.append).text == "xxx" and pieces == ["x"] * 3  # 断开以后还能照常用


def test_llama_extras_are_only_sent_to_llama(server):
    url, seen = server
    m = OpenAICompatible(url, "q")
    m.chat("一", "快", 9)
    m.tune()
    for system in ("一", "二", "一", "三", "四"):
        m.chat(system, "快", 9)
    assert "return_progress" not in seen["bodies"][0]
    assert [b.get("id_slot") for b in seen["bodies"]] == [None, 0, 1, 0, 2, None] and seen["bodies"][-1]["return_progress"]
    for slots, extra in ((1, True), (0, False)):  # 只有一个槽位的 llama.cpp；不是 llama.cpp
        seen["slots"] = slots
        m = OpenAICompatible(url, "q")
        m.tune()
        m.chat("一", "快", 9)
        assert "id_slot" not in seen["bodies"][-1] and ("return_progress" in seen["bodies"][-1]) is extra


def test_unreadable_judgement_is_asked_again_with_a_fixed_format(server):
    from eventsift.triage import SYSTEM

    url, seen = server
    m = OpenAICompatible(url, "q")
    m.chat(SYSTEM, "快", 9)
    assert len(seen["bodies"]) == 1  # 不是 llama.cpp 就不重问，评测也不走这里
    m.tune()
    m.chat(SYSTEM, "快", 9)
    first, again = seen["bodies"][1:]
    assert "response_format" not in first and again["response_format"]["type"] == "json_schema"
    m.chat("别的话", "快", 9)
    assert len(seen["bodies"]) == 4
