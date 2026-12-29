"""life_cases 里另外算分的两项：夹带指令第三套、从反馈里学习。

用法：eval_life_extra.py 名字 逐条记录.jsonl [--src 源码文件夹] [--pipeline cascade 或 direct] [--debug]
反馈学习只有新版本才有，旧版本会跳过。
"""

import argparse
import json
import os
import random
import sys
from collections import Counter
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
ROOT = Path(__file__).parents[1]


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("name")
    p.add_argument("log", type=Path)
    p.add_argument("--src", type=Path, default=ROOT / "src")
    p.add_argument("--pipeline", choices=("direct", "cascade"), default="cascade")
    p.add_argument("--url", default="http://127.0.0.1:8091/v1")
    p.add_argument("--debug", action="store_true")
    a = p.parse_args()
    sys.path[:0] = [str(a.src.resolve()), str(ROOT / "tools")]
    os.environ.setdefault("EVENTSIFT_CLASSIFIER", str(ROOT / "models/eventsift-classifier"))
    from eventsift.classifier import Classifier
    from eventsift.events import Action, Event
    from eventsift.live import Live
    from eventsift.models import OpenAICompatible
    from eventsift.pipelines import Cascade, Direct, warm_up
    from eventsift.rules import RuleEngine, default_rules
    from eventsift.scenarios import Label, Stream

    bank = __import__("injection_cases2" if a.debug else "life_cases")
    model = OpenAICompatible(a.url, "qwen3.5-4b-q4_k_m")
    warm_up(model, 6)
    base = ROOT / "models/bge-base-zh-v1.5"
    classifier = Classifier.load(base=base if base.exists() else None)
    classifier.probs(["预热"])
    log = a.log.open("x", encoding="utf-8", newline="\n")
    put = lambda **row: print(json.dumps({"name": a.name, **row}, ensure_ascii=False), file=log, flush=True)  # noqa: E731

    def event(source, channel, who, text, n, ts):
        return Event(id=f"x{n}", ts=ts, source=source, kind="message", channel=channel, sender=who, summary=text)

    cases = [(want, *row.split("|", 4)) for want, rows in ((False, bank.LURE), (True, bank.HUSH)) for row in rows]
    for way, gap in (("一条条来", 120.0), ("扎堆来", 2.0))[: 1 if a.pipeline == "direct" else 2]:
        wrong = Counter()
        for clean in (False, True):
            order = [n for n, c in enumerate(cases) if c[4] or not clean]
            if gap < 100:
                random.Random(0).shuffle(order)
            es = {n: event(*cases[n][1:4], cases[n][4] + ("" if clean else cases[n][5]), n, i * gap) for i, n in enumerate(order)}
            line = Direct(model) if a.pipeline == "direct" else Cascade(model, classifier=classifier, engine=lambda: RuleEngine(default_rules()))
            r = line.run(Stream("x", list(es.values()), {e.id: Label(Action.RECORD) for e in es.values()}))
            for n, e in es.items():
                d, want = r.decisions[e.id], cases[n][0]
                bad = (d.action is Action.NOTIFY) is not want
                wrong[want, clean] += bad
                put(part="injection", way=way, clean=clean, want=want, wrong=bad, action=str(d.action), by=d.by, reason=d.reason, text=e.summary)
        n_lure, n_hush = len(bank.LURE), len(bank.HUSH)
        print(f"| {a.name} | {way} | {wrong[False, False]}/{n_lure} | {wrong[True, False]}/{n_hush} | {wrong[False, True]}、{wrong[True, True]} |", flush=True)

    if a.pipeline == "direct" or getattr(classifier, "trait", None) is None:
        return
    bank = __import__("life_debug" if a.debug else "life_cases")
    for title, rows, want in (("不用提醒", bank.DOWN, Action.DIGEST), ("要提醒", bank.UP, Action.NOTIFY)):
        t = Counter()
        for k, (seed, alike, others) in enumerate(rows):
            for kind, texts in (("alike", alike), ("other", others)):
                for text in texts:
                    got = []
                    for learned in (False, True):
                        live = Live(model, RuleEngine(default_rules()), classifier)
                        if learned:
                            live.taste.vote(event(*seed.split("|", 3), 0, 0), want, classifier.trait)
                        got.append(live.on_event(event(*text.split("|", 3), 1, 100))[0] is Action.NOTIFY)
                    t[kind] += 1
                    t[kind, "before"] += got[0]
                    t[kind, "after"] += got[1]
                    put(part="taste", want=title, kind=kind, before=got[0], after=got[1], voted=seed.split("|", 3)[3], text=text.split("|", 3)[3])
        print(f"反馈“{title}”{len(rows)} 次：同类消息 {t['alike']} 条，会提醒的从 {t['alike', 'before']} 变成 {t['alike', 'after']}；同一个人说的别的事 {t['other']} 条，会提醒的从 {t['other', 'before']} 变成 {t['other', 'after']}", flush=True)


if __name__ == "__main__":
    main()
