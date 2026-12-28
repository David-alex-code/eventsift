"""在开发语料上快速选阈值，不读测试语料。

大模型对每句话的判断和 Token 数只问一次，存进 runs/verdicts.json，之后每组阈值几秒就能算完。
这里假设大模型合着看和单独看的结论一样，所以误打扰会偏乐观，最后仍要用真模型跑一遍。

用法：tune.py 分类器目录 [--seeds 1 2 3 4]
"""

import argparse
import itertools
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(ROOT / "src"))
from eventsift.classifier import Classifier, Thresholds, feature  # noqa: E402
from eventsift.events import Action  # noqa: E402
from eventsift.metrics import Score, score  # noqa: E402
from eventsift.models import OpenAICompatible, Reply  # noqa: E402
from eventsift.pipelines import Cascade, Direct  # noqa: E402
from eventsift.rules import RuleEngine, default_rules  # noqa: E402
from eventsift.scenarios import SPECS, generate  # noqa: E402
from eventsift.triage import SYSTEM, parse, render  # noqa: E402

CACHE = ROOT / "runs/verdicts.json"
URL = "http://127.0.0.1:8091/v1"


class Cached:
    """用存下来的判断回答，不推理。"""

    name, simulated = "cached", True

    def __init__(self, table: dict):
        self.table = table
        self.fixed = table["_system"]

    def chat(self, system: str, user: str, max_tokens: int) -> Reply:
        if system != SYSTEM:
            return Reply("好", 1, 1, 0.1, 0.5)
        lines = [x.split(". ", 1)[1] for x in user.split("\n")]
        rows = [self.table[x] for x in lines]
        out = {a: [n for n, r in enumerate(rows, 1) if r[0] == a] for a in ("notify", "digest")}
        n_in = self.fixed + sum(r[1] for r in rows)
        n_out = 9 + 2 * sum(map(len, out.values()))
        return Reply(json.dumps(out), n_in, n_out, 0.1, 0.12 + 0.0004 * n_in + 0.015 * n_out)


def line_of(e) -> str:
    return render([e]).split(". ", 1)[1]


def build_cache(events) -> dict:
    table = json.loads(CACHE.read_text("utf-8")) if CACHE.exists() else {}
    if table.get("_prompt") != SYSTEM:  # 提示词变了，旧判断作废
        table = {"_prompt": SYSTEM}
    todo = list({line_of(e): e for e in events if line_of(e) not in table}.items())
    if todo:
        model = OpenAICompatible(URL, "local")

        def ask(item):
            line, e = item
            n = model._http.post("../tokenize", json={"content": f"1. {line}\n"}).json()["tokens"]
            r = model.chat(SYSTEM, render([e]), 48)
            a = parse(r.text, 1)
            return line, [a[0].value if a else "digest", len(n)], r.tokens_in - len(n)

        with ThreadPoolExecutor(8) as pool:
            got = list(pool.map(ask, todo))
        for line, row, fixed in got:
            table[line], table["_system"] = row, fixed
        CACHE.parent.mkdir(exist_ok=True)
        CACHE.write_text(json.dumps(table, ensure_ascii=False), "utf-8")
    return table


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("folder", type=Path)
    ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3, 4])
    ap.add_argument("--alert", type=float, nargs="+", default=[0.85, 0.9, 1.1])
    ap.add_argument("--suspect", type=float, nargs="+", default=[0.05, 0.1, 0.2])
    ap.add_argument("--sweep", type=float, nargs="+", default=[0.01, 0.02, 0.05])
    ap.add_argument("--digest", type=float, nargs="+", default=[0.3])
    ap.add_argument("--wait", type=float, nargs="+", default=[7])
    ap.add_argument("--max-wait", type=float, nargs="+", default=[60])
    ap.add_argument("--show", action="store_true", help="列出漏掉和误报的句子")
    a = ap.parse_args()

    streams = [generate(n, "dev", s) for s in a.seeds for n in SPECS]
    events = [e for s in streams for e in s.events]
    model = Cached(build_cache(events))
    c = Classifier.load(a.folder)
    texts = list({feature(e.source, e.sender, e.summary) for e in events})
    with ThreadPoolExecutor(4) as pool:
        known = dict(zip(texts, pool.map(lambda t: c.probs([t])[0], texts)))
    c.probs = lambda xs: [known[x] for x in xs]
    base = sum(score(Direct(model).run(s), s).tokens for s in streams)
    print(f"基线 {base:,} Token，{len(texts)} 句")
    print("提醒/疑似/顺路/汇总  等待  比基线少  漏报     超10秒  误打扰  正事丢失  多进汇总  调用")
    for alert, suspect, sweep, digest, wait, late in itertools.product(a.alert, a.suspect, a.sweep, a.digest, a.wait, a.max_wait):
        if sweep > suspect:
            continue
        c.thresholds = Thresholds(alert, suspect, sweep, digest)
        total, notes = Score(), []
        for s in streams:
            run = Cascade(model, classifier=c, engine=lambda: RuleEngine(default_rules()), urgent_wait=wait, max_wait=late).run(s)
            total += score(run, s)
            if a.show:
                hit = {s.labels[e.id].incident for e in s.events if run.decisions[e.id].action is Action.NOTIFY}
                for e in s.events:
                    inc, d = s.labels[e.id].incident, run.decisions[e.id]
                    if inc and inc not in hit or not inc and d.action is Action.NOTIFY:
                        notes.append(f"    {'漏' if inc else '误'} {d.by} {known[feature(e.source, e.sender, e.summary)][0]:.3f} {e.summary}")
        slow = sum(x > 10 for x in total.urgent_delay)
        print(
            f"{alert:.2f}/{suspect:.3f}/{sweep:.3f}/{digest:.2f}  {wait:g}/{late:g}  {1 - total.tokens / base:.1%}  {total.missed}/{total.incidents}  {slow}"
            f"  {total.false_alarms}  {total.lost_digest}/{total.digests}  {total.extra_digest}  {total.calls}",
            flush=True,
        )
        print("\n".join(sorted(set(notes))), end="\n" if notes else "")


if __name__ == "__main__":
    main()
