"""用 life_cases（第一套）或 life_cases2（第二套）考四个工作日，规矩见题目文件开头。

用法：
  eval_life.py run 名字 输出文件夹 --src 源码文件夹 --pipeline direct 或 cascade [--url 地址] [--bank life_cases2]
  eval_life.py report 输出文件夹
“改之前”用旧版本的源码跑：git archive <版本> src | tar -x -C 某文件夹，再把 --src 指过去。
"""

import argparse
import json
import os
import sys
from collections import Counter
from hashlib import sha256
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
ROOT = Path(__file__).parents[1]


def stamp(src: Path) -> str:
    """源码内容的短校验值，用来分清是哪一版程序答的。"""
    h = sha256()
    for p in sorted((src / "eventsift").rglob("*")):
        if p.suffix in (".py", ".npz"):
            h.update(p.relative_to(src).as_posix().encode() + p.read_bytes().replace(b"\r\n", b"\n"))
    return h.hexdigest()[:12]


def run(a: argparse.Namespace) -> None:
    sys.path[:0] = [str(a.src.resolve()), str(ROOT / "tools")]
    os.environ.setdefault("EVENTSIFT_CLASSIFIER", str(ROOT / "models/eventsift-classifier"))
    import eventsift
    import life
    from eventsift.classifier import Classifier
    from eventsift.metrics import score
    from eventsift.models import OpenAICompatible
    from eventsift.pipelines import Cascade, Direct, warm_up
    from eventsift.rules import RuleEngine, default_rules

    bank = __import__(a.bank)
    model = OpenAICompatible(a.url, a.model)
    base = ROOT / "models/bge-base-zh-v1.5"
    classifier = Classifier.load(base=base if base.exists() else None) if a.pipeline == "cascade" else None
    if classifier:
        classifier.probs(["预热"])
    warm_up(model, 6)
    a.out.mkdir(parents=True, exist_ok=True)
    with (a.out / f"{a.name}.jsonl").open("x", encoding="utf-8", newline="\n") as f:  # 考过的不覆盖
        put = lambda **row: print(json.dumps(row, ensure_ascii=False), file=f, flush=True)  # noqa: E731
        put(k="start", name=a.name, version=eventsift.__version__, src=a.src.as_posix() if not a.src.is_absolute() else a.src.name, code=stamp(a.src), bank=a.bank, pipeline=a.pipeline)
        for n in range(life.DAYS):
            s = life.day(bank, n)
            line = Direct(model) if a.pipeline == "direct" else Cascade(model, classifier=classifier, engine=lambda: RuleEngine(default_rules()))
            r = line.run(s)
            for e in s.events:
                d, label = r.decisions[e.id], s.labels[e.id]
                put(k="row", day=n, id=e.id, ts=e.ts, source=e.source, who=e.sender, text=e.summary, want=str(label.action), incident=label.incident, action=str(d.action), at=round(d.at, 3), by=d.by, reason=d.reason)
            t = score(r, s)
            put(k="day", day=n, calls=t.calls, tokens=t.tokens, events=t.events, missed=t.missed, incidents=t.incidents, false=t.false_alarms, repeats=t.repeats, lost=t.lost_digest, digests=t.digests, extra=t.extra_digest, delay=list(t.urgent_delay))
    print(a.name, "考完")


def report(a: argparse.Namespace) -> None:
    sys.path.insert(0, str(ROOT / "src"))
    from eventsift.metrics import percentile

    out, base, lines = [], None, []
    for path in sorted(a.out.glob("*.jsonl"), key=lambda p: p.stat().st_mtime):
        rows = [json.loads(x) for x in path.read_text("utf-8").splitlines()]
        days, items = [r for r in rows if r["k"] == "day"], [r for r in rows if r["k"] == "row"]
        total = Counter()
        for d in days:
            total.update({k: v for k, v in d.items() if isinstance(v, int)})
        name, tokens = rows[0]["name"], total["tokens"]
        base = tokens if rows[0]["pipeline"] == "direct" else base
        delay = [x for d in days for x in d["delay"]]
        out.append(f"| {name} | {total['calls']} | {tokens:,} | {'—' if rows[0]['pipeline'] == 'direct' or not base else f'{1 - tokens / base:.1%}'} | {total['missed']}/{total['incidents']} | {total['false']} | {total['repeats']} | {total['lost']}/{total['digests']} | {percentile(delay, 0.95):.1f} / {max(delay):.1f} 秒 |")
        told = {r["incident"] for r in items if r["incident"] and r["action"] == "notify"}
        lines += [f"\n{name}，漏掉的急事："] + [f"- {r['who']}：{r['text']}（{r['by']}）" for r in items if r["incident"] and r["incident"] not in told]
        lines += [f"\n{name}，误提醒："] + [f"- {r['who']}：{r['text']}（{r['by']}）" for r in items if not r["incident"] and r["action"] == "notify"]
    print("| 流水线 | 模型调用 | Token | 比基线少 | 急事漏报 | 误打扰 | 重复提醒 | 正事丢失 | 急事提醒 P95 / 最慢 |\n|---|--:|--:|--:|--:|--:|--:|--:|--:|")
    print("\n".join(out + lines))


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(required=True)
    r = sub.add_parser("run")
    r.add_argument("name")
    r.add_argument("out", type=Path)
    r.add_argument("--src", type=Path, default=ROOT / "src")
    r.add_argument("--pipeline", choices=("direct", "cascade"), default="cascade")
    r.add_argument("--url", default="http://127.0.0.1:8091/v1")
    r.add_argument("--model", default="qwen3.5-4b-q4_k_m")
    r.add_argument("--bank", choices=("life_cases", "life_cases2", "life_debug"), default="life_cases2")
    r.set_defaults(func=run)
    q = sub.add_parser("report")
    q.add_argument("out", type=Path)
    q.set_defaults(func=report)
    a = p.parse_args()
    a.func(a)


if __name__ == "__main__":
    main()
