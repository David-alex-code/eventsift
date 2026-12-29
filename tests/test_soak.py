"""长跑的统计：段与段不能串，断了也要如实说。"""

import importlib.util
import json
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location("soak", Path(__file__).parents[1] / "tools" / "soak.py")
soak = importlib.util.module_from_spec(spec)
spec.loader.exec_module(soak)


def beat(t):
    return {"k": "beat", "t": t, "waiting": 0, "me": {"mb": 100, "threads": 9, "handles": 200}, "server": {"mb": 900}, "gpu": [4000, 5], "guests": 0, "plugged": True}


def came(t, i, incident=None):
    return {"k": "in", "t": t, "id": i, "want": "notify" if incident else "record", "incident": incident}


def out(t, i, action="notify", waited=1.0, into=None):
    return {"k": "out", "t": t, "id": i, "action": action, "waited": waited, "into": into, "reason": ""}


START = {"k": "start", "t": 0, "hours": 1, "times": 1, "beat": 60, "commit": "abc", "dirty": False, "model": "m"}


def test_same_incident_name_in_two_segments_counts_twice():
    """第二轮提醒了，不能盖住第一轮的漏报。"""
    rows = [START, came(1, "000/a", "000/daily-0"), out(2, "000/a", "record"), came(9, "004/a", "004/daily-0"), out(10, "004/a"), {"k": "end", "t": 20}]
    assert "| 1 | 2 | 1/2 | 0 |" in soak.report(rows)


def test_reports_silence_and_lost_outcomes_when_cut_short():
    rows = [START, beat(0), beat(60), came(61, "x"), beat(1200), beat(1260), came(1259, "y")]
    text = soak.report(rows)
    assert "中途断了" in text and "心跳断档 1 次" in text and "19 分钟" in text
    assert "没有结论 1" in text  # y 刚到，还不能算丢


def test_repeated_outcome_is_counted():
    rows = [START, came(1, "x"), out(2, "x", "record"), out(3, "x", "record"), {"k": "end", "t": 9}]
    assert "结论重复 1" in soak.report(rows)


def test_half_written_last_line_is_skipped_but_not_a_broken_middle(tmp_path):
    good = json.dumps(START)
    p = tmp_path / "soak.jsonl"
    p.write_text(good + '\n{"k": "be', "utf-8")
    assert len(soak.read(p)) == 1
    p.write_text(good + "\n{坏\n" + good, "utf-8")
    with pytest.raises(ValueError):
        soak.read(p)
