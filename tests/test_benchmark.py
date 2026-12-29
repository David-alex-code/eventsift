"""公开基准：数据和语料一致，独立评分脚本和内部评分一致，答卷不合格时要说清楚。"""

import importlib.util
import json
import sys
from pathlib import Path

import pytest

from eventsift.classifier import Guess, Route
from eventsift.events import Action
from eventsift.metrics import score
from eventsift.models import MockModel
from eventsift.pipelines import Cascade, Direct
from eventsift.rules import RuleEngine, default_rules
from eventsift.scenarios import SPECS, generate

ROOT = Path(__file__).parents[1]


def load(path):
    spec = importlib.util.spec_from_file_location(path.stem, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


bench = load(ROOT / "benchmark/score.py")


class Rough:
    def guess(self, e):
        n = sum(map(ord, e.summary)) % 10
        return Guess(Route.ALERT, Action.NOTIFY, 0.9) if n < 2 else Guess(Route.SETTLED, Action.DIGEST if n < 5 else Action.RECORD, 0.0)


def test_published_data_matches_the_corpora(tmp_path):
    build = load(ROOT / "tools/build_benchmark.py")
    build.main(tmp_path)
    made = sorted(p.relative_to(tmp_path) for p in tmp_path.rglob("*.jsonl"))
    assert made == sorted(p.relative_to(ROOT / "benchmark/data") for p in (ROOT / "benchmark/data").rglob("*.jsonl")) and len(made) == 12
    for p in made:
        assert (tmp_path / p).read_bytes() == (ROOT / "benchmark/data" / p).read_bytes(), p


def test_signals_do_not_leak_answers():
    for p in (ROOT / "benchmark/data").rglob("filter.signals.jsonl"):
        assert set(json.loads(p.read_text("utf-8").splitlines()[0])) == {"id", "ts", "source", "kind", "channel", "sender", "text", "urgency"}


@pytest.mark.parametrize("make", [lambda: Direct(MockModel()), lambda: Cascade(MockModel(), engine=lambda: RuleEngine(default_rules()), classifier=Rough(), merge=True)])
def test_standalone_scorer_agrees_with_the_internal_one(make):
    signals, labels, answers, total = [], [], {}, None
    for name in SPECS:
        for seed in (1, 2):
            s = generate(name, "dev", seed)
            run = make().run(s)
            got = score(run, s)
            total = got if total is None else total + got
            for e in s.events:
                d, x = run.decisions[e.id], s.labels[e.id]
                signals.append({"id": e.id, "ts": e.ts, "sender": e.sender, "text": e.summary})
                labels.append({"id": e.id, "action": x.action.value} | ({"incident": x.incident} if x.incident else {}))
                answers[e.id] = {"action": d.action.value, "delay": d.at - e.ts, "into": d.into}
    r = bench.score_filter(signals, labels, answers)
    assert (r["urgent"], r["missed"], r["false_alarms"], r["repeats"], r["digests"], r["lost_digest"], r["extra_digest"], r["wrong_merged"]) == (
        total.incidents, total.missed, total.false_alarms, total.repeats, total.digests, total.lost_digest, total.extra_digest, total.wrong_merged,
    )  # fmt: skip
    assert r["slowest"] == pytest.approx(max(total.urgent_delay))


def test_perfect_and_broken_answers(tmp_path):
    data = ROOT / "benchmark/data/dev"
    rules = [json.loads(x) for x in (data / "rules.answers.jsonl").read_text("utf-8").splitlines()]
    good = [{"id": r["id"], "kind": r["kind"], "actions": [p["want"][0] for p in r["probes"]]} for r in rules]
    (tmp_path / "rules.jsonl").write_text("\n".join(map(json.dumps, good)), "utf-8")
    (tmp_path / "merge.jsonl").write_text((data / "merge.answers.jsonl").read_text("utf-8"), "utf-8")
    r = bench.evaluate(tmp_path, data)
    assert r["rules"]["right"] == r["rules"]["total"] == 48 and r["merge"]["same_ok"] == r["merge"]["same"] and r["merge"]["new_ok"] == r["merge"]["new"]
    (tmp_path / "rules.jsonl").write_text("\n".join(map(json.dumps, good[1:])), "utf-8")
    with pytest.raises(SystemExit, match="缺 1 条"):
        bench.evaluate(tmp_path, data)


def test_leaderboard_is_what_the_answer_files_score():
    readme = (ROOT / "benchmark/README.md").read_text("utf-8")
    board = load(ROOT / "tools/leaderboard.py")
    assert board.table() in readme
