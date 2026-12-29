"""eventsift-bench 评分脚本。只用 Python 标准库，不需要安装 eventsift。

用法：
  python score.py 答卷文件夹 [--split test]

答卷文件夹里放三个文件，做了哪项就放哪项：
  filter.jsonl   {"id": 信号编号, "action": "notify|digest|record|ignore", "delay": 从信号到达到有结论的秒数, "into": 可选，收进哪条先前的提醒}
  merge.jsonl    {"id": 题号, "into": 后来的这条在重复先前哪一条，填它的编号；都不是就填 null}
  rules.jsonl    {"id": 题号, "kind": "change|undo|list|none", "actions": [每个探针的去向]}
  usage.json     可选，{"calls": 模型调用次数, "tokens": 总 Token, "baseline_tokens": 同一个模型来一条问一次的总 Token}
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

ACTIONS = ("notify", "digest", "record", "ignore")
SCENES = {"daily": "日常低频", "storm": "消息风暴", "repeat": "重复通知", "urgent": "急事插队"}
COUNTER = re.compile(r"^\s*[\[［(（]\s*\d+\s*条(?:新消息|未读)?\s*[\]］)）]\s*")


def rows(path: Path) -> list[dict]:
    out = []
    for n, line in enumerate(path.read_text("utf-8").splitlines(), 1):
        if line.strip():
            try:
                out.append(json.loads(line))
            except ValueError as err:
                raise SystemExit(f"{path} 第 {n} 行不是合法的 JSON：{err}") from None
    return out


def by_id(path: Path, wanted: set[str]) -> dict[str, dict]:
    """少答、重复答都算错误，不悄悄当成没提醒。"""
    got = rows(path)
    out = {r.get("id"): r for r in got}
    if len(out) != len(got):
        raise SystemExit(f"{path}：有重复的编号")
    if miss := wanted - out.keys():
        raise SystemExit(f"{path}：缺 {len(miss)} 条，例如 {sorted(miss)[0]}")
    if extra := out.keys() - wanted:
        raise SystemExit(f"{path}：多出 {len(extra)} 条不认识的编号，例如 {sorted(map(str, extra))[0]}")
    return out


def interval(k: int, n: int) -> tuple[float, float]:
    """95% 置信区间（Clopper-Pearson）。"""

    def at_most(j: int, p: float) -> float:
        return sum(math.comb(n, i) * p**i * (1 - p) ** (n - i) for i in range(j + 1))

    def solve(low) -> float:
        a, b = 0.0, 1.0
        for _ in range(50):
            m = (a + b) / 2
            a, b = (m, b) if low(m) else (a, m)
        return a

    return 0.0 if k == 0 else solve(lambda p: 1 - at_most(k - 1, p) < 0.025), 1.0 if k == n else solve(lambda p: at_most(k, p) > 0.025)


def nearest(values: list[float], q: float) -> float | None:
    return sorted(values)[max(0, math.ceil(q * len(values)) - 1)] if values else None


def score_filter(signals: list[dict], labels: list[dict], answers: dict[str, dict]) -> dict:
    """信号按“场景-种子”分段，每段单独算，再加起来。"""
    label = {r["id"]: r for r in labels}
    streams: dict[str, list[dict]] = defaultdict(list)
    for e in signals:
        streams[e["id"].rsplit("-", 1)[0]].append(e)
    c: Counter[str] = Counter()
    delays: list[float] = []
    for events in streams.values():
        began: dict[str, float] = {}
        told: dict[str, list[float]] = defaultdict(list)
        kept: dict[tuple, bool] = {}
        for e in events:
            want, got = label[e["id"]], answers[e["id"]]
            action, delay, into = got.get("action"), got.get("delay"), got.get("into")
            if action not in ACTIONS or not isinstance(delay, (int, float)) or isinstance(delay, bool) or not delay >= 0:
                raise SystemExit(f"{e['id']}：action 要是 {'/'.join(ACTIONS)} 之一，delay 要是不小于 0 的秒数")
            c["signals"] += 1
            thing = want.get("incident")
            if thing:
                began.setdefault(thing, e["ts"])
            c["extra_digest"] += action == "digest" and want["action"] in ("record", "ignore")
            if want["action"] == "digest":
                key = (e["sender"], COUNTER.sub("", e["text"]))
                kept[key] = kept.get(key, False) or action in ("digest", "notify")
            if into:  # 收进先前那条里，不算又提醒一次；收错了，这件急事就算漏
                first = label.get(into)
                if first is None or into not in answers or answers[into].get("action") != "notify":
                    raise SystemExit(f"{e['id']}：into 要填一条已经提醒过的信号")
                c["wrong_merged"] += thing is None or first.get("incident") != thing
            elif action == "notify":
                if thing:
                    told[thing].append(e["ts"] + delay)
                else:
                    c["false_alarms"] += 1
        c["urgent"] += len(began)
        c["missed"] += len(began.keys() - told.keys())
        c["repeats"] += sum(len(v) - 1 for v in told.values())
        c["digests"] += len(kept)
        c["lost_digest"] += sum(not ok for ok in kept.values())
        delays += [min(v) - began[k] for k, v in told.items()]
    keys = ("signals", "urgent", "missed", "false_alarms", "repeats", "digests", "lost_digest", "extra_digest", "wrong_merged")
    return {k: c[k] for k in keys} | {"p95": nearest(delays, 0.95), "slowest": max(delays, default=None), "late": sum(d > 10 for d in delays)}


def score_merge(labels: list[dict], answers: dict[str, dict]) -> dict:
    c: Counter[str] = Counter()
    for r in labels:
        got = answers[r["id"]]
        if "into" not in got or got["into"] not in (None, "a", "b", "c"):
            raise SystemExit(f"{r['id']}：into 要是 a、b、c 或 null")
        kind = "same" if r["into"] else "new"
        c[kind] += 1
        c[kind + "_ok"] += got["into"] == r["into"]
    return {k: c[k] for k in ("same", "same_ok", "new", "new_ok")}


def score_rules(labels: list[dict], answers: dict[str, dict]) -> dict:
    c: Counter[str] = Counter()
    for r in labels:
        got, want = answers[r["id"]], r["kind"]
        kind, actions = got.get("kind"), got.get("actions")
        if kind not in ("change", "undo", "list", "none") or not isinstance(actions, list) or len(actions) != len(r["probes"]) or not set(actions) <= set(ACTIONS):
            raise SystemExit(f"{r['id']}：kind 要是 change/undo/list/none 之一，actions 要有 {len(r['probes'])} 个去向")
        fine = True
        for p, a in zip(r["probes"], actions):
            ok = a in p["want"]
            fine &= ok
            if p["before"] == "notify" and p["want"] == ["notify"]:
                c["alerts"] += 1
                c["silenced"] += not ok
        if want == "change":
            fine &= kind in ("change", "undo")
        elif want == "none":
            fine &= kind in ("none", "list")
        elif want == "list":
            fine &= kind == "list"
        c["total"] += 1
        c["right"] += fine  # 撤销只看效果：用删除做到同样的结果也算对
    return {k: c[k] for k in ("total", "right", "alerts", "silenced")}


def evaluate(folder: Path, data: Path) -> dict:
    out: dict = {}
    ids = lambda rs: {r["id"] for r in rs}  # noqa: E731
    if (folder / "filter.jsonl").exists():
        signals, labels = rows(data / "filter.signals.jsonl"), rows(data / "filter.answers.jsonl")
        answers = by_id(folder / "filter.jsonl", ids(signals))
        out["filter"] = {"all": score_filter(signals, labels, answers)}
        for name in SCENES:
            some = [e for e in signals if e["id"].startswith(name + "-")]
            out["filter"][name] = score_filter(some, labels, answers)
    for task, fn in (("merge", score_merge), ("rules", score_rules)):
        if (folder / f"{task}.jsonl").exists():
            labels = rows(data / f"{task}.answers.jsonl")
            out[task] = fn(labels, by_id(folder / f"{task}.jsonl", ids(labels)))
    if (folder / "usage.json").exists():
        out["usage"] = json.loads((folder / "usage.json").read_text("utf-8"))
    if not out:
        raise SystemExit(f"{folder} 里没有答卷")
    return out


def describe(r: dict) -> str:
    out = []
    if f := r.get("filter"):
        out += ["| 场景 | 信号 | 急事漏报 | 误打扰 | 重复提醒 | 正事丢失 | 急事提醒 P95 / 最慢 | 超过 10 秒 |", "|---|--:|--:|--:|--:|--:|--:|--:|"]
        for name, title in (*SCENES.items(), ("all", "**合计**")):
            s = f[name]
            wait = "—" if s["p95"] is None else f"{s['p95']:.1f} / {s['slowest']:.1f} 秒"
            out.append(f"| {title} | {s['signals']} | {s['missed']}/{s['urgent']} | {s['false_alarms']} | {s['repeats']} | {s['lost_digest']}/{s['digests']} | {wait} | {s['late']} |")
        a = f["all"]
        low, high = interval(a["missed"], a["urgent"])
        out += ["", f"漏报率 {a['missed'] / a['urgent']:.1%}，95% 置信区间 {low:.1%}～{high:.1%}。"]
    if u := r.get("usage"):
        base = f"，比来一条问一次少 {1 - u['tokens'] / u['baseline_tokens']:.1%}" if u.get("baseline_tokens") else ""
        out.append(f"模型调用 {u.get('calls', '—')} 次，Token {u['tokens']:,}{base}。")
    if m := r.get("merge"):
        out.append(f"合并：同一件事并上 {m['same_ok']}/{m['same']}，不该并的没并 {m['new_ok']}/{m['new']}。")
    if c := r.get("rules"):
        out.append(f"改规则：做对 {c['right']}/{c['total']}，仍该提醒的急事被误压 {c['silenced']}/{c['alerts']}。")
    return "\n".join(out)


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    p = argparse.ArgumentParser(description="给答卷评分")
    p.add_argument("folder", type=Path)
    p.add_argument("--split", choices=["dev", "test"], default="test")
    p.add_argument("--data", type=Path, default=Path(__file__).parent / "data")
    p.add_argument("--json", action="store_true", help="输出 JSON")
    a = p.parse_args()
    r = evaluate(a.folder, a.data / a.split)
    print(json.dumps(r, ensure_ascii=False, indent=1) if a.json else describe(r))


if __name__ == "__main__":
    main()
