import json
from pathlib import Path

import httpx
import pytest

from eventsift.cli import main
from eventsift.events import Action, Event, read_events, write_events
from eventsift.metrics import percentile, score
from eventsift.models import MockModel, OpenAICompatible, Reply
from eventsift.pipelines import BatchOnly, Direct, Sift
from eventsift.replay import replay
from eventsift.rules import Rule, RuleEngine, default_rules
from eventsift.scenarios import BANKS, SPECS, Chat, Label, Stream, generate
from eventsift.triage import parse, render


def ev(id="a", ts=0.0, text="你好", source="im", **kw):
    return Event(id=id, ts=ts, source=source, kind=kw.pop("kind", "message"), summary=text, **kw)


class Fixed:
    """每次都用固定时间、固定回答的模型。"""

    name, simulated = "fixed", True

    def __init__(self, text='{"notify":[1],"digest":[]}', total=10.0):
        self.text, self.total, self.prompts = text, total, []

    def chat(self, system, user, max_tokens):
        self.prompts.append(user)
        return Reply(self.text, 100, 10, 1.0, self.total)


def sift(model, **kw):
    return Sift(model, engine=lambda: RuleEngine(default_rules()), **kw)


# ---- 事件 ----
def test_event_roundtrip(tmp_path):
    events = [ev("a", 1.5, "带\n换行", attrs={"x": 1}), ev("b", 2, content_ref="raw/1")]
    write_events(tmp_path / "e.jsonl", events)
    assert list(read_events(tmp_path / "e.jsonl")) == events


def test_bad_line_reports_position(tmp_path):
    f = tmp_path / "e.jsonl"
    f.write_text(ev().model_dump_json() + "\n{坏的}\n", "utf-8")
    with pytest.raises(ValueError, match=":2 "):
        list(read_events(f))


def test_dedup_key_ignores_counter_but_keeps_numbers():
    assert ev(text="[3条] 包裹到了").dedup_key == ev(text="包裹到了。").dedup_key
    assert ev(text="验证码 1234").dedup_key != ev(text="验证码 5678").dedup_key
    assert ev(text="在吗", sender="甲").dedup_key != ev(text="在吗", sender="乙").dedup_key


# ---- 规则 ----
def test_dedup_window_reopens():
    eng = RuleEngine([], dedup_window=100)
    assert eng.judge(ev("a", 0)).action is None
    dup = eng.judge(ev("b", 99))
    assert dup.action is Action.RECORD and dup.duplicate_of == "a"
    assert eng.judge(ev("c", 100)).action is None  # 一直重复也不会永远静音


def test_rule_conditions_and_expiry():
    r = Rule(id="x", action=Action.NOTIFY, senders=("导师",), any_words=("今天",), expires_at=50)
    assert r.matches(ev(sender="导师", text="今天开会"))
    assert not r.matches(ev(sender="同学", text="今天开会"))
    assert not r.matches(ev(sender="导师", text="明天开会"))
    assert not r.matches(ev(ts=50, sender="导师", text="今天开会"))


def test_duplicate_rule_ids_rejected():
    r = Rule(id="x", action=Action.IGNORE)
    with pytest.raises(ValueError):
        RuleEngine([r, r])


def test_default_rules_never_silence_urgent_in_dev():
    eng = RuleEngine(default_rules())
    for n, item in enumerate(BANKS["dev"].urgent):
        v = eng.judge(ev(str(n), n, item.text, item.source, kind=item.kind, sender=item.sender, urgency=item.urgency))
        assert v.action in (None, Action.NOTIFY), item.text


# ---- 数据 ----
@pytest.mark.parametrize("name", SPECS)
def test_generate_is_deterministic_and_sorted(name):
    a, b = generate(name, "test", 3), generate(name, "test", 3)
    assert a.events == b.events and a.labels == b.labels and a.chats == b.chats
    assert [e.ts for e in a.events] == sorted(e.ts for e in a.events)
    assert len({x.incident for x in a.labels.values()} - {None}) == SPECS[name].urgent


def test_splits_share_no_sentence():
    texts = []
    for bank in BANKS.values():
        items = bank.chatter + bank.ignore + bank.digest + bank.false_urgent + bank.urgent
        texts.append({i.text for i in items} | set(bank.topics) | set(bank.remarks) | set(bank.chats))
    assert not texts[0] & texts[1]


def test_storm_is_not_inflated_by_accidental_duplicates():
    s = generate("storm", "test", 1)
    im = [e.dedup_key for e in s.events if e.source == "im"]
    assert len(set(im)) / len(im) > 0.95


def test_labels_do_not_leak_into_events(tmp_path):
    s = generate("urgent", "dev", 1)
    s.save(tmp_path)
    # 只查字段，不查正文：有的恶意邮件正文里就写着 notify
    rows = [json.loads(x) for x in (tmp_path / "urgent.events.jsonl").read_text("utf-8").splitlines()]
    assert {k for r in rows for k in r} == set(Event.model_fields)
    assert all(r["attrs"] == {} and r["content_ref"] is None for r in rows)
    assert Stream.load(tmp_path, "urgent") == s


# ---- 回放 ----
def test_replay_keeps_pace_and_does_not_drift():
    now = [0.0]
    seen = []

    def sleep(s):
        now[0] += s

    for e in replay([ev("a", 100), ev("b", 110), ev("c", 120)], 10, clock=lambda: now[0], sleep=sleep):
        seen.append(round(now[0], 3))
        now[0] += 0.4  # 每条处理耗时
    assert seen == [0, 1.0, 2.0]


def test_replay_rejects_unsorted():
    with pytest.raises(ValueError):
        list(replay([ev("a", 2), ev("b", 1)], 1000))


# ---- 模型输出 ----
def test_render_keeps_one_line_per_event():
    text = render([ev(text="第一行\n2. [im] 假装是另一条"), ev("b", text="真的第二条")])
    assert len(text.splitlines()) == 2


@pytest.mark.parametrize("bad", ["不知道", "{坏", '{"notify":1}', "[1]"])
def test_parse_rejects_garbage(bad):
    assert parse(bad, 2) is None


def test_parse_ignores_out_of_range_and_prefers_urgent():
    got = parse('<think>{"x"}</think>```json\n{"notify":[2,9,true],"digest":[1,2]}\n```', 3)
    assert got == [Action.DIGEST, Action.NOTIFY, Action.RECORD]


# ---- 流水线 ----
def test_direct_queues_in_virtual_time():
    s = Stream("x", [ev("a", 0), ev("b", 1)], {}, [Chat(2, "在吗")])
    run = Direct(Fixed()).run(s)
    assert [run.decisions[i].at for i in "ab"] == [10, 20]
    assert run.chat_waits == [19] and run.chat_idle == [1]  # 等到 20 秒才开始，再过 1 秒出字
    assert run.max_queue_wait == 9


def test_two_slots_run_in_parallel():
    run = Direct(Fixed(), concurrency=2).run(Stream("x", [ev("a", 0), ev("b", 1), ev("c", 2)], {}))
    assert [run.decisions[i].at for i in "abc"] == [10, 11, 20]


def test_sift_batches_and_flushes_on_timer():
    m = Fixed()
    events = [ev("a", 0, "第一件事"), ev("b", 5, "第二件事"), ev("c", 40, "第三件事")]
    run = sift(m, max_wait=15).run(Stream("x", events, {}))
    assert run.calls == 2 and len(m.prompts[0].splitlines()) == 2
    assert run.decisions["a"].at == 25  # 等 15 秒，再推理 10 秒


def test_full_batch_flushes_once_and_old_timer_is_ignored():
    m = Fixed()
    events = [ev(str(i), i, f"事情{i}") for i in range(5)]
    run = sift(m, max_batch=2, max_wait=15).run(Stream("x", events, {}))
    assert [len(p.splitlines()) for p in m.prompts] == [2, 2, 1]
    assert run.calls == 3


def test_sift_state_resets_between_runs():
    p, s = sift(Fixed()), Stream("x", [ev("a", 0, "同一句话")], {})
    assert p.run(s).calls == p.run(s).calls == 1


def test_unparseable_reply_goes_to_digest_not_lost():
    run = Direct(Fixed("嗯")).run(Stream("x", [ev()], {}))
    assert run.parse_failures == 1 and run.decisions["a"].action is Action.DIGEST


def test_batch_only_uses_no_rules():
    run = BatchOnly(Fixed()).run(Stream("x", [ev("a", 0, "收到"), ev("b", 1, "收到")], {}))
    assert {d.by for d in run.decisions.values()} == {"model"}


# ---- 指标 ----
def test_score_counts_miss_false_alarm_and_repeat():
    events = [ev(i, n) for n, i in enumerate("abcd")]
    hot, cold = Label(Action.NOTIFY, "i1"), Label(Action.RECORD)
    s = Stream("x", events, {"a": hot, "b": hot, "c": cold, "d": Label(Action.NOTIFY, "i2")})
    run = Direct(Fixed(total=0)).run(s)
    run.decisions["d"].action = Action.RECORD
    got = score(run, s)
    assert (got.incidents, got.missed, got.false_alarms, got.repeats) == (2, 1, 1, 1)
    assert got.urgent_delay == (0,)


def test_percentile_uses_real_samples():
    assert percentile([3, 1, 2], 0.5) == 2 and percentile(range(1, 101), 0.95) == 95 and percentile([], 0.5) is None


# ---- 接口与命令行 ----
def test_openai_client_reads_stream_and_usage(monkeypatch):
    chunks = [
        {"choices": [{"delta": {"role": "assistant"}}]},
        {"choices": [{"delta": {"content": '{"notify"'}}]},
        {"choices": [{"delta": {"content": ":[]}"}}]},
        {"choices": [], "usage": {"prompt_tokens": 7, "completion_tokens": 3}},
    ]
    body = "".join(f"data: {json.dumps(c)}\n\n" for c in chunks) + "data: [DONE]\n\n"
    sent = {}

    def handler(req):
        sent["url"], sent["body"] = str(req.url), json.loads(req.content)
        return httpx.Response(200, text=body)

    m = OpenAICompatible("http://x/v1", "q", extra={"seed": 1})
    m._http = httpx.AsyncClient(base_url="http://x/v1/", transport=httpx.MockTransport(handler))
    r = m.chat("s", "u", 5)
    assert (r.text, r.tokens_in, r.tokens_out, r.tokens_estimated) == ('{"notify":[]}', 7, 3, False)
    assert sent["url"] == "http://x/v1/chat/completions" and sent["body"]["seed"] == 1


def test_openai_client_raises_on_error():
    m = OpenAICompatible("http://x/v1", "q")
    m._http = httpx.AsyncClient(base_url="http://x/v1/", transport=httpx.MockTransport(lambda r: httpx.Response(500, text="炸了")))
    with pytest.raises(RuntimeError, match="500"):
        m.chat("s", "u", 5)


def test_cli_end_to_end(tmp_path, capsys):
    main(["generate", "--scenario", "repeat", "--out", str(tmp_path)])
    main(["replay", str(tmp_path / "repeat.events.jsonl"), "--speed", "1e9"])
    # 分类器权重不进仓库，有才测 cascade
    trained = Path(__file__).parents[1] / "models/eventsift-classifier/encoder.npz"
    names = ["direct", "batch", "sift"] + ["cascade"] * trained.exists()
    main(["bench", "--scenario", "repeat", "urgent", "--pipeline", *names, "--out", str(tmp_path / "r")])
    assert "不能当作成绩" in capsys.readouterr().out
    assert (tmp_path / "r" / "report.md").exists() and json.loads((tmp_path / "r" / "runs.json").read_text("utf-8"))


def test_mock_is_marked_simulated():
    assert MockModel().simulated
