import json
import re
import threading
import time
from argparse import Namespace
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from eventsift.corpus import Bank, Item
from eventsift.events import Action, Event
from eventsift.realeval import outside, rhythm, tally
from eventsift.realeval.outside import Box, BadSheet, check, read_sheets
from eventsift.realeval.rhythm import Busy, Recorder, Repeats, Store, summarize, trace
from eventsift.rules import PROMO, RuleEngine
from eventsift.scenarios import BANKS
from eventsift.sources import microphone, notifications
from eventsift.sources.system import State, Watcher

ROOT = Path(__file__).parents[1]
SHEET = ROOT / "materials" / "出题表.xlsx"

# ---------- 节奏采集 ----------

# 每个可能带隐私的地方放一个独特的词，采集后逐个字节找
SECRETS = ("甲应用QQ", "乙标题", "丙发送人", "丁正文", "戊邮件标题", "己邮件正文", "庚前台程序", "辛说的话", "壬错误原文", "癸类型")


def real_events(now):
    """用真正的转换函数造事件，和真实采集走同一条路。"""
    toast = lambda i, app, *lines: notifications.to_event({"id": i, "at": now, "app": app, "lines": lines})  # noqa: E731
    return [
        toast(1, "甲应用QQ", "乙标题", "丙发送人：丁正文"),
        toast(2, "Outlook 甲应用QQ", "戊邮件标题", "己邮件正文"),
        toast(3, "甲应用QQ音乐", "乙标题", "丁正文"),
        *Watcher().step(State("庚前台程序", 10, 20, 3, False, 0.5), now),
        microphone.to_event("辛说的话", now),
        Event(id="x", ts=now, source="癸类型", kind="癸类型", summary="丁正文"),  # 写错了字段的信号源
    ]


class Feed:
    title = "丁正文"

    def __init__(self, events=(), error=None):
        self.events, self.error, self.runs, self.emit = events, error, 0, None

    def run(self, emit, stop):
        self.runs += 1
        self.emit = emit
        for e in self.events:
            emit(e)
        if self.error:
            raise self.error
        stop.wait()


def until(check, seconds=5):
    end = time.monotonic() + seconds
    while not check():
        assert time.monotonic() < end, "等太久了"
        time.sleep(0.005)


@pytest.fixture
def record(tmp_path):
    store, threads = Store(tmp_path / "rhythm"), []

    def go(sources, say=lambda s: None, beat=60.0):
        recorder = Recorder(store, sources, say, beat=beat, poll=0.005)
        t = threading.Thread(target=recorder.run, daemon=True)
        threads.append(t)
        t.start()
        assert recorder.ready.wait(5)
        return store

    yield go
    store.stop()
    for t in threads:
        t.join(5)
        assert not t.is_alive()


def rows(store):
    return [json.loads(x) for p in store.days() for x in p.read_text("utf-8").splitlines()]


def signals(store):
    return [r for r in rows(store) if "source" in r]


def test_nothing_private_reaches_the_disk(record, tmp_path, capsys, caplog):
    now = time.time()
    events, said = real_events(now), []
    events.append(events[0].model_copy(update={"id": "toast-again"}))
    store = record({"notifications": Feed(events), "system": Feed(error=RuntimeError("壬错误原文"))}, said.append)
    store.agree(["notifications"])
    until(lambda: len(signals(store)) == len(events) and any(r.get("mark") == "lost" for r in rows(store)))
    store.pause()
    until(lambda: rows(store)[-1].get("mark") == "pause")
    assert any("壬错误原文" in s for s in said)  # 屏幕上要说清楚哪里坏了
    assert [r["repeat"] for r in signals(store) if "repeat" in r].count(True) == 1  # 确实比对过
    printed = "".join([*said, *capsys.readouterr(), caplog.text])
    assert not any(e.dedup_key in printed for e in events)
    store.stop()
    tally.save(tmp_path / "labels.jsonl", [tally.verdict(e, Action.NOTIFY, "none") for e in events])

    files = [p for p in tmp_path.rglob("*") if p.is_file()]
    assert len(files) >= 3
    for p in files:
        raw = p.read_bytes()
        for word in SECRETS:
            for form in (word.encode(), word.encode("gb18030"), word.encode("utf-16-le"), json.dumps(word)[1:-1].encode()):
                assert form not in raw, (p.name, word)
        for e in events:  # 由原文算出来的哈希也不能有
            assert e.dedup_key.encode() not in raw and e.id.encode() not in raw
        assert not re.search(rb"[0-9a-f]{16}", raw), p.name  # 换一种算法的也不行
    allowed = {"t", "source", "kind", "repeat", "mark", "on"}
    words = rhythm.SOURCES | rhythm.KINDS | {"other", "start", "alive", "pause", "stop", "lost", *rhythm.FAMILIES}
    for r in rows(store):
        assert r.keys() <= allowed and type(r.get("repeat", False)) is bool and type(r["t"]) in (int, float)
        assert {v for k in ("source", "kind", "mark") if (v := r.get(k))} | set(r.get("on", [])) <= words


def test_trace_keeps_time_source_and_kind_only():
    e = Event(id="1", ts=12.345, source="im", kind="message", channel="群", sender="人", summary="话", attrs={"app": "甲"})
    assert trace(e) == {"t": 12.3, "source": "im", "kind": "message"}


def test_repeat_is_the_same_as_in_the_rules():
    same = lambda i, ts, text="包裹到了", source="phone": Event(id=str(i), ts=ts, source=source, kind="notification", summary=text)  # noqa: E731
    events = [same(1, 0), same(2, 5, "[2条] 包裹到了"), same(3, 10, "包裹到了 1"), same(4, 599), same(5, 600), same(6, 700)]
    engine, seen = RuleEngine([]), Repeats()
    got = [seen(e) for e in events]
    assert got == [False, True, False, True, False, True] == [engine.judge(e).duplicate_of is not None for e in events]
    voice = same(7, 701, source="voice")
    assert seen(voice) is None and "repeat" not in trace(voice, seen(voice))
    assert trace(events[1], True)["repeat"] is True


def test_pausing_forgets_what_was_seen(record):
    e = Event(id="1", ts=time.time(), source="im", kind="message", summary="x")
    f = Feed([e, e])
    store = record({"system": f})
    until(lambda: len(signals(store)) == 2)
    store.pause()
    until(lambda: rows(store)[-1].get("mark") == "pause")
    store.resume()
    until(lambda: len(signals(store)) == 4)
    assert [r["repeat"] for r in signals(store)] == [False, True, False, True]


def test_microphone_does_not_transcribe():
    assert rhythm._source("microphone", "").transcribe(np.zeros(3)) == "有人说话"


def test_pause_closes_the_sources_and_resume_reopens_them(record):
    f = Feed()
    store = record({"system": f})
    until(lambda: f.runs == 1)
    late = f.emit
    store.pause()
    until(lambda: rows(store)[-1].get("mark") == "pause")
    late(Event(id="1", ts=1, source="im", kind="message", summary="x"))  # 暂停之后才送到
    assert signals(store) == [] and f.runs == 1
    store.resume()
    until(lambda: f.runs == 2)
    until(lambda: rows(store)[-1].get("mark") == "start")


def test_resume_waits_while_the_recorder_is_reading(tmp_path):
    s = Store(tmp_path)
    s.pause()
    f = (tmp_path / "paused").open()
    threading.Timer(0.2, f.close).start()
    s.resume()
    assert not s.paused(0)


def test_pause_can_end_by_itself(tmp_path):
    s = Store(tmp_path)
    s.pause(until=100)
    assert s.paused(99) and not s.paused(100) and not s.paused(99)


def test_broken_source_is_reported_once_and_retried(record):
    bad, good, said = Feed(error=OSError("坏了")), Feed(), []
    store = record({"notifications": bad, "system": good}, said.append, beat=0.02)
    until(lambda: bad.runs >= 4)
    assert len(said) == 1 and good.runs == 1
    assert sum(r.get("mark") == "lost" for r in rows(store)) == 1
    until(lambda: rows(store)[-1] | {"t": 0} == {"t": 0, "mark": "alive", "on": ["system"]})


def test_only_one_recorder_at_a_time(record):
    store = record({"system": Feed()})
    with pytest.raises(Busy):
        Recorder(store, {}).run()


def test_delete_stops_the_recorder_and_leaves_other_files(record):
    f = Feed([Event(id="1", ts=time.time(), source="im", kind="message", summary="x")])
    store = record({"system": f})
    store.agree(["system"])
    until(lambda: signals(store))
    other = store.folder / "我的.jsonl"
    other.write_text("x")
    assert store.delete() == 1
    f.emit(Event(id="2", ts=1, source="im", kind="message", summary="x"))
    assert not store.running() and list(store.folder.iterdir()) == [other] and store.agreed() == set()
    other.unlink()
    store.pause()
    store.delete()
    assert not store.folder.exists() and store.delete() == 0


def options(folder, action="start", **kw):
    return Namespace(**{"action": action, "source": ["system"], "mic": "", "minutes": None, "dir": folder, **kw})


def answers(*lines):
    it = iter(lines)

    def ask(prompt):
        try:
            return next(it)
        except StopIteration:
            raise EOFError from None

    return ask


@pytest.mark.parametrize("answer", [(), ("",), ("好",)])
def test_does_not_start_without_consent(tmp_path, answer, capsys):
    made = []
    rhythm.main(options(tmp_path / "r"), answers(*answer), lambda *a: made.append(a))
    assert not made and not (tmp_path / "r").exists() and "不记录的" in capsys.readouterr().out


def test_consent_is_remembered_but_not_for_a_new_source(tmp_path):
    folder = tmp_path / "r"
    rhythm.main(options(folder), answers("同意", "退出"), lambda *a: Feed())
    rhythm.main(options(folder), answers("暂停", "继续", "查看", "什么", "退出"), lambda *a: Feed())
    assert [r["mark"] for r in rows(Store(folder)) if r["mark"] == "start"]
    before = rows(Store(folder))
    rhythm.main(options(folder, source=["system", "microphone"]), answers("退出"), lambda *a: Feed())
    assert rows(Store(folder)) == before


def test_delete_needs_confirmation(tmp_path, capsys):
    s = Store(tmp_path / "r")
    s.agree(["system"])
    s.append({"t": 1}, time.time())
    rhythm.main(options(s.folder, "delete"), answers("不"))
    assert len(s.days()) == 1
    rhythm.main(options(s.folder, "delete"), answers("删除"))
    assert not s.folder.exists() and "删掉了 1 天" in capsys.readouterr().out
    rhythm.main(options(s.folder, "status"))
    assert not s.folder.exists()  # 查看不留下东西


def test_summary_does_not_count_time_nobody_was_recording(tmp_path):
    s, t0 = Store(tmp_path), datetime(2026, 12, 29, 9).timestamp()
    put = lambda t, **kw: s.append({"t": t0 + t, **kw}, t0 + t)  # noqa: E731
    both, one = ["notifications", "system"], ["system"]
    put(0, mark="start", on=both)
    put(10, source="im", kind="message", repeat=False)
    put(12, source="mail", kind="message", repeat=True)
    put(13, source="system", kind="metric")
    put(20, source="screen", kind="window_changed")  # 自己切换应用，不算进间隔
    put(60, mark="alive", on=both)
    put(61, mark="lost", on=["notifications"])
    put(120, mark="alive", on=one)
    put(4000, mark="alive", on=one)  # 中间电脑睡着了
    put(4010, source="screen", kind="window_changed")
    put(4060, mark="pause", on=[])
    put(9000, mark="start", on=one)
    put(9030, source="screen", kind="window_changed")
    put(9040, mark="stop", on=[])
    with s.days()[0].open("a") as f:
        f.write('{"t": 17')
    got = summarize(s)
    assert got.hours["2026-12-29"] * 3600 == pytest.approx(120 + 60 + 40)
    assert got.family_hours["notifications"] * 3600 == pytest.approx(60)
    assert (got.gaps, got.busiest, got.bad_lines, got.daily["2026-12-29"], got.lost["notifications"]) == ([2], 2, 1, 5, 1)
    assert (got.repeats, got.compared) == (1, 2)
    assert "聊天 1" in rhythm.report(got) and "周末 0 天" in rhythm.report(got)


# ---------- 标注汇总 ----------


def test_tally_counts_misses_and_wrong_alerts():
    e = Event(id="1", ts=0, source="im", kind="message", sender="人", summary="话")
    N, D, R = Action.NOTIFY, Action.DIGEST, Action.RECORD
    pairs = [(N, "notify"), (N, "none"), (R, "notify"), (R, "digest"), (D, "digest"), (R, "none")]
    t = tally.tally([*(tally.verdict(e, a, w) for a, w in pairs), tally.never_came("im", 0)])
    assert (t.signals, t.alerts, t.wrong_alerts, t.wanted, t.missed, t.lost_digest, t.never_came) == (6, 2, 1, 2, 1, 1, 1)
    assert "1/2" in tally.describe(t) and tally.describe(tally.tally([]))
    with pytest.raises(ValueError):
        tally.verdict(e, N, "话")
    assert tally.never_came("人", 0)["source"] == "other"


def test_interval_matches_the_published_one():
    low, high = tally.interval(6, 300)  # 实验报告里写的是 0.7%～4.3%
    assert (round(low, 3), round(high, 3)) == (0.007, 0.043)
    assert tally.interval(0, 10)[0] == 0 and tally.interval(10, 10)[1] == 1


# ---------- 出题材料和导入 ----------

GOOD = [("聊天消息", "老板", "测试群", "题目原文甲", "马上打断我", ""), ("应用通知", "某应用", "", "题目原文乙", "不用告诉我", "不重要"), ("身边有人说话", "", "", "题目原文丙", "晚点告诉我", "")]


@pytest.fixture
def fill(tmp_path):
    openpyxl = pytest.importorskip("openpyxl")  # 只有填表要用它，别的测试不能跟着跳过

    def go(messages=GOOD, sayings=(("少来烦我", "妈妈：在吗", ""),), name="答卷.xlsx", **about):
        wb = openpyxl.load_workbook(SHEET)
        for cell, value in ({"B1": "P01", "B2": "是", "B3": "没有", "B4": "可以公开"} | about).items():
            wb["先填这里"][cell] = value
        for n, row in enumerate(messages, 3):
            for i, v in enumerate(row, 2):
                wb["写消息"].cell(n, i, v)
        for n, row in enumerate(sayings, 3):
            for i, v in enumerate(row, 2):
                wb["怎么吩咐"].cell(n, i, v)
        wb.save(tmp_path / name)
        return tmp_path / name

    return go


def test_filled_sheet_becomes_events(fill):
    p = check(fill())
    assert p.problems == [] and (p.author, p.public) == ("P01", True)
    got = [(m["source"], m["kind"], m["channel"], m["sender"], m["want"]) for m in p.messages]
    assert got == [("im", "message", "测试群", "老板", "notify"), ("phone", "notification", "某应用", "某应用", "none"), ("voice", "transcript", "麦克风", "环境", "digest")]
    assert p.sayings == [{"id": "P01-s1", "say": "少来烦我", "still": "妈妈：在吗", "quiet": ""}] and len(p.notes) == 3


@pytest.mark.parametrize(
    "row, says",
    [
        (("聊天消息", "老板", "", "", "马上打断我", ""), "没有写消息内容"),
        (("短信", "老板", "", "甲", "马上打断我", ""), "从哪来"),
        (("邮件", "老板", "", "甲", "", ""), "你希望怎样"),
        (("邮件", "", "", "甲", "马上打断我", ""), "谁发的"),
        (("邮件", "老板", "", "打 138 1234 5678", "马上打断我", ""), "手机号"),
        (("邮件", "老板", "", "证件 11010119900101123X", "马上打断我", ""), "证件号"),
        (("邮件", "a.b@example.com", "", "甲", "马上打断我", ""), "邮箱"),
        (GOOD[0], "一样"),
        (("邮件", "老板", "", "长" * 501, "马上打断我", ""), "超过"),
    ],
)
def test_bad_rows_are_pointed_out(fill, row, says):
    p = check(fill([GOOD[0], row]))
    assert len(p.problems) == 1 and "第 4 行" in p.problems[0] and says in p.problems[0]


@pytest.mark.parametrize("about", [{"B1": "张三"}, {"B2": "不是"}, {"B3": "用了"}, {"B4": None}])
def test_declarations_are_required(fill, about):
    assert len(check(fill(**about)).problems) == 1


def test_author_can_be_given_when_importing(fill):
    assert check(fill(B1=None), "P07").author == "P07"


def test_sayings_need_an_example(fill):
    assert len(check(fill(sayings=[("少来烦我", "", ""), ("别吵", "没有写谁", "")])).problems) == 2


def test_sentences_used_in_development_are_flagged_not_dropped(fill):
    old = next(i.text for i in BANKS["test"].urgent)
    p = check(fill([("邮件", "某人", "", old + "！", "马上打断我", "")]), seen=outside.seen_texts())
    assert p.problems == [] and p.messages[0]["seen"]


def test_unreadable_files(tmp_path):
    (tmp_path / "a.xlsx").write_text("不是表格")
    with pytest.raises(BadSheet):
        read_sheets(tmp_path / "a.xlsx")



def test_other_sheets_are_refused(tmp_path):
    wb = pytest.importorskip("openpyxl").Workbook()
    wb.save(tmp_path / "b.xlsx")
    with pytest.raises(BadSheet, match="先填这里"):
        check(tmp_path / "b.xlsx")


def run(folder, action, *files, **kw):
    outside.main(SimpleNamespace(**{"action": action, "files": list(files), "author": "", "replace": False, "dir": folder, **kw}))


def test_import_keeps_questions_apart_and_never_prints_them(fill, tmp_path, capsys):
    box = tmp_path / "box"
    bad = fill([GOOD[0], ("短信", "题目原文丁", "", "题目原文戊", "", "")], name="坏.xlsx")
    good = fill()
    run(box, "check", good)
    assert not box.exists()
    with pytest.raises(SystemExit):
        run(box, "import", bad, good)
    assert [p.name for p in Box(box).papers()] == ["P01.json"]  # 坏的不挡住好的
    with pytest.raises(SystemExit):
        run(box, "import", good)  # 同一个编号不能悄悄覆盖
    with pytest.raises(SystemExit):
        run(box, "import", good, author="P02")  # 和 P01 写得一样
    run(box, "import", good, replace=True)
    run(box, "status")
    assert "不得用于" in (box / "不得用于调参.txt").read_text("utf-8")
    assert "不得用于" in json.loads((box / "P01.json").read_text("utf-8"))["notice"]
    run(box, "lock")
    with pytest.raises(SystemExit):
        run(box, "import", good, replace=True)
    out = capsys.readouterr().out
    assert "题目原文" not in out and "少来烦我" not in out and Box(box).locked() in out
    (box / "P01.json").write_text((box / "P01.json").read_text("utf-8").replace("甲", "乙"), "utf-8")
    assert "被改过" in Box(box).summary()


def test_materials_match_and_give_nothing_away():
    guide = (ROOT / "materials" / "出题说明.md").read_text("utf-8")
    sheets = read_sheets(SHEET)
    inside = "".join(c for rows in sheets.values() for row in rows.values() for c in row)
    bare = lambda s: re.sub(r"[\W_]+", "", s)  # noqa: E731
    assert bare("".join(r[0] for r in sheets["说明"].values())) == bare(guide)  # 改了说明忘了重做表格
    text = bare(guide + inside)
    assert "eventsift" not in text.lower()
    from dataclasses import fields

    from eventsift.triage import SYSTEM

    hints = set(PROMO) | {w for w in re.split(r"[、，。：；\s]+", SYSTEM) if len(w) == 4 and w not in ("马上提醒",)}
    used = {i.text for b in BANKS.values() for f in fields(Bank) for i in getattr(b, f.name) if isinstance(i, Item)}
    import sys

    sys.path.insert(0, str(ROOT / "tools"))
    import rulechat_cases as cases

    used |= {c[0] for name in ("DEV", "SEEN", "SEEN2", "TEST") for c in getattr(cases, name)}
    assert not [w for w in hints | {u for u in used if len(bare(u)) >= 5} if bare(w) in text]


def test_no_development_code_reads_the_questions():
    for folder in ("src", "tools"):
        for p in (ROOT / folder).rglob("*.py"):
            if p.parent.name == "realeval" or p.name == "make_question_sheet.py":
                continue
            assert "realeval.outside" not in (s := p.read_text("utf-8")) and '"outside"' not in s, p
