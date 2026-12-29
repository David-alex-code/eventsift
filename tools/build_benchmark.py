"""从语料生成公开基准的数据文件。语料没变，生成的文件就逐字节相同。

用法：build_benchmark.py [输出文件夹，默认 benchmark/data]
"""

import json
import random
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "tools")]
import merge_cases as M  # noqa: E402
import rulechat_cases as C  # noqa: E402
from eventsift.scenarios import SPECS, generate  # noqa: E402

SEEDS = {"dev": (1, 2, 3), "test": (1, 2, 3, 4, 5, 6)}
FULL = {"N": "notify", "D": "digest", "R": "record", "I": "ignore"}
NOW = datetime(2026, 12, 28, 10, 0)


def write(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), "utf-8", newline="\n")


def filtering(split: str) -> tuple[list[dict], list[dict]]:
    signals, answers = [], []
    for name in SPECS:
        for seed in SEEDS[split]:
            s = generate(name, split, seed)
            for e in s.events:
                signals.append({"id": e.id, "ts": e.ts, "source": e.source, "kind": e.kind, "channel": e.channel, "sender": e.sender, "text": e.summary, "urgency": e.urgency})
                label = s.labels[e.id]
                answers.append({"id": e.id, "action": label.action.value} | ({"incident": label.incident} if label.incident else {}))
    return signals, answers


def message(row: str) -> dict:
    return dict(zip(("source", "channel", "sender", "text"), row.split("|", 3)))


def merging(cases) -> tuple[list[dict], list[dict]]:
    """每题先有三条提醒过的，再来一条。混法和 eval_merge.py 相同。"""
    rng, ask, answers = random.Random(1), [], []
    for n, (old, new, same) in enumerate(cases):
        earlier = [old, *(c[0] for c in rng.sample([c for i, c in enumerate(cases) if i != n], 2))]
        rng.shuffle(earlier)
        ask.append({"id": f"m{n + 1:02d}", "earlier": [{"id": k} | message(r) for k, r in zip("abc", earlier)], "later": message(new)})
        answers.append({"id": f"m{n + 1:02d}", "into": "abc"[earlier.index(old)] if same else None})
    return ask, answers


def ruling(cases, names) -> tuple[list[dict], list[dict]]:
    ask, answers = [], []
    for n, (text, old, probes, kind) in enumerate(cases):
        show, want = [], []
        for spec in probes:
            body, _, when = spec.partition("@")
            head, _, verdict = body.rpartition("|")
            before, after = verdict.split(">")
            t = datetime.strptime(f"2026-{when}" if when.startswith("12") else f"2027-{when}", "%Y-%m-%d %H:%M") if when else NOW.replace(minute=1)
            show.append(message(head) | {"time": t.isoformat(timespec="minutes"), "before": FULL[before]})
            want.append({"before": FULL[before], "want": ["digest", "record", "ignore"] if after == "q" else [FULL[after]]})
        existing = [{"said": said, "rule": rule} for said, rule in (C.B[k] if isinstance(k, str) else k for k in old)]
        ask.append({"id": f"r{n + 1:02d}", "now": NOW.isoformat(timespec="minutes"), "text": text, "existing": existing, "known": [dict(zip(("source", "channel", "sender"), x)) for x in names], "probes": show})
        answers.append({"id": f"r{n + 1:02d}", "kind": {"keep": "none"}.get(kind, kind), "probes": want})
    return ask, answers


def main(out: Path) -> None:
    for split in SEEDS:
        up = split.upper()
        for task, (ask, answers) in {
            "filter": filtering(split),
            "merge": merging(getattr(M, up)),
            "rules": ruling(getattr(C, up), getattr(C, f"{up}_NAMES")),
        }.items():
            write(out / split / f"{task}.signals.jsonl", ask)
            write(out / split / f"{task}.answers.jsonl", answers)
            print(split, task, len(ask))


if __name__ == "__main__":
    main(Path(sys.argv[1]) if sys.argv[1:] else ROOT / "benchmark/data")
