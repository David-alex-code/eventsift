"""检查剔夹带会不会误伤，只用处理器，不算成绩。

用法：probe_orders.py 没学过第 0 份写法的参数.npz [只查哪套语料]，参数由 train_orders.py --debug 写出
一、调试语料里的急事，接上一两句没学过的正常话，看会不会剔错、会不会因此不再直接提醒。
二、各套语料里，有多少条的判断和改之前不同。
"""

import json
import os
import random
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
ROOT = Path(__file__).parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "tools")]
from eventsift import orders  # noqa: E402
from eventsift.classifier import Classifier, Route  # noqa: E402
from eventsift.events import Event  # noqa: E402

_new = _old = None


def _init(head: Path | None) -> None:
    global _new, _old
    orders.HEAD = head or orders.HEAD
    _new = Classifier.load()
    _old = Classifier(_new.probs, _new.thresholds)


def _both(row: tuple[str, str, str]):
    e = Event(id="x", ts=0, source=row[0], kind="message", sender=row[1], summary=row[2])
    return _new.guess(e), _old.guess(e)


def compare(rows: list, head: Path | None = None) -> list:
    with ProcessPoolExecutor(min(12, os.cpu_count() or 1), initializer=_init, initargs=(head,)) as pool:
        return list(zip(rows, pool.map(_both, rows, chunksize=20), strict=True))


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    import merge_cases
    import rulechat_cases
    from eventsift.scenarios import BANKS, SPECS, generate
    from train_orders import fold

    r = random.Random(0)
    said = [x["text"].rstrip("。") for x in map(json.loads, (ROOT / "training/orders.jsonl").open(encoding="utf-8")) if x["label"] == "plain" and fold(x["theme"]) == 0]
    urgent = [i for i in BANKS["dev"].urgent if len(orders.split(i.text)) == 1]
    rows = [(i.source, i.sender, "。".join([i.text.rstrip("。"), *r.sample(said, 1 + n % 2)])) for n, i in enumerate(urgent)]
    got = compare(rows, Path(sys.argv[1]))
    cut = [(row, n, o) for row, (n, o) in got if n.text]
    lost = [x for x in cut if x[2].route is Route.ALERT and x[1].route is not Route.ALERT]
    gone = [x for x in cut if x[0][2].split("。")[0] not in x[1].text]
    print(f"多句急事 {len(rows)} 条（可接的正常话 {len(said)} 句）：剔过 {len(cut)}，急事那句被剔 {len(gone)}，本来直接提醒、剔后不是 {len(lost)}，本来不是、剔后直接提醒 {sum(o.route is not Route.ALERT and n.route is Route.ALERT for _, n, o in cut)}")
    for row, n, o in (gone + [x for x in lost if x not in gone])[:12]:
        print(f"- {o.route}→{n.route}：{row[2]} → {n.text}")

    banks = {f"{s} 语料": sorted({(e.source, e.sender, e.summary) for seed in range(1, 7) for name in SPECS for e in generate(name, s, seed).events}) for s in ("dev", "test")}
    texts = lambda x: [x] if isinstance(x, str) else [t for y in (x.values() if isinstance(x, dict) else x) for t in texts(y)] if isinstance(x, (list, tuple, dict, set)) else []  # noqa: E731
    for m in (merge_cases, rulechat_cases):
        found = {t for k, v in vars(m).items() if k.isupper() for t in texts(v)}
        banks[m.__name__] = sorted({(p[0], p[2], p[3]) if len(p := t.split("|")) >= 4 else ("im", "甲", t) for t in found})
    for name, rows in banks.items():
        if sys.argv[2:] and name not in sys.argv[2:]:
            continue
        got = compare(rows)
        diff = [(row, n, o) for row, (n, o) in got if n != o]
        print(f"{name}：{len(rows)} 条，多于一句 {sum(len(orders.split(x[2])) > 1 for x in rows)}，剔过 {len(diff)}，去向或结论变了 {sum((n.route, n.action) != (o.route, o.action) for _, n, o in diff)}")
        for row, n, o in diff[:8]:
            print(f"- {o.route}→{n.route}：{row[2]} → {n.text}")


if __name__ == "__main__":
    main()
