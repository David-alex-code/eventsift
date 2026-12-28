"""跨来源合并的评测：每题把先前那条混在另外两条提醒里，看后来的那条并对了没有。

用法：eval_merge.py dev|test 模型名 服务地址 [stream|desk]
加 stream：把题混进调试语料的信号流，用正式的流水线走完整个判断，合并关和开各跑一遍。
加 desk：换成真实时间的调度台，跑一分多钟，看多等了多久。
"""

import os
import random
import sys
from datetime import datetime
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
ROOT = Path(__file__).parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "tools")]
import merge_cases as C  # noqa: E402
from bench_desk import realtime  # noqa: E402
from eventsift.classifier import Classifier  # noqa: E402
from eventsift.events import Action, Event  # noqa: E402
from eventsift.merge import MAX_TOKENS, SYSTEM, Merger, question, repeated  # noqa: E402
from eventsift.metrics import percentile, score  # noqa: E402
from eventsift.models import OpenAICompatible  # noqa: E402
from eventsift.pipelines import Cascade, warm_up  # noqa: E402
from eventsift.rules import RuleEngine, default_rules  # noqa: E402
from eventsift.scenarios import Label, Stream, generate  # noqa: E402

NOW = datetime(2026, 12, 28, 9, 0).timestamp()


def event(row: str, n: int, ts: float) -> Event:
    source, channel, sender, text = row.split("|", 3)
    return Event(id=str(n), ts=ts, source=source, kind="message", channel=channel, sender=sender, summary=text)


def mixed(cases, scene: str, seed: int = 1) -> Stream:
    """两条隔 20 秒到 5 分钟，各题的先后和位置随机。"""
    base, rng = generate(scene, "dev", seed), random.Random(f"merge/{scene}/{seed}")
    events, labels, end = list(base.events), dict(base.labels), base.events[-1].ts
    for n, (old, new, same) in enumerate(cases):
        t = rng.uniform(0, end - 300)
        for k, row, ts in ((0, old, t), (1, new, t + rng.uniform(20, 300))):
            e = event(row, 0, ts).model_copy(update={"id": f"m{n}-{k}"})
            events.append(e)
            labels[e.id] = Label(Action.NOTIFY, f"m{n}" if same else f"m{n}-{k}")
    return Stream(scene, sorted(events, key=lambda e: e.ts), labels)


def report(name: str, run, stream: Stream) -> None:
    s = score(run, stream)
    told = lambda n, k: run.decisions[f"m{n}-{k}"].action is Action.NOTIFY  # noqa: E731
    pairs = [int(i[1:-2]) for i in stream.labels if i.startswith("m") and i.endswith("-0")]
    both = sum(stream.labels[f"m{n}-0"].incident == stream.labels[f"m{n}-1"].incident and told(n, 0) and told(n, 1) for n in pairs)
    print(f"| {stream.name} | {name} | {s.events} | {s.missed}/{s.incidents} | {both} | {s.repeats} | {s.merged} | {s.wrong_merged} "
          f"| {percentile(s.urgent_delay, 0.95):.1f} / {max(s.urgent_delay):.1f} 秒 | {s.calls} | {s.tokens} |", flush=True)
    texts = {e.id: f"{e.sender}：{e.summary}" for e in stream.events}
    for i, d in run.decisions.items():
        if d.into and stream.labels[i].incident != stream.labels[d.into].incident:
            print(f"  误合并：{texts[d.into]} ／ {texts[i]}")


def streams(cases, model, desk: bool) -> None:
    classifier = Classifier.load()
    classifier.probs(["预热"])
    warm_up(model, 6)
    print("| 场景 | 流水线 | 信号 | 急事漏报 | 两条都判成要提醒 | 重复提醒 | 合并 | 误合并 | 急事提醒 P95 / 最慢 | 模型调用 | Token |\n|---|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|")
    if desk:
        s = mixed(cases[::3], "urgent").compressed(25)
        for on in (False, True):
            run, trouble = realtime(model, classifier, s, merge=on)
            report(f"调度台，合并{'开' if on else '关'}", run, s)
            if trouble:
                print(f"  出错提示：{trouble}")
        return
    # 分两条流，免得“车次晚点”和“车次停运”两道题里的头一条碰巧是同一件事
    for scene, same in (("daily", True), ("urgent", False)):
        s = mixed([c for c in cases if c[2] is same], scene)
        for on in (False, True):
            run = Cascade(model, classifier=classifier, engine=lambda: RuleEngine(default_rules()), merge=on).run(s)
            report(f"合并{'开' if on else '关'}", run, s)


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    if sys.argv[4:]:
        model = OpenAICompatible(sys.argv[3], sys.argv[2], timeout=15)
        model.tune()
        return streams(getattr(C, sys.argv[1].upper()), model, sys.argv[4] == "desk")
    cases, model = getattr(C, sys.argv[1].upper()), OpenAICompatible(sys.argv[3], sys.argv[2])
    rng, good, blocked, tokens, waits, slow, spent, bad = random.Random(1), {True: 0, False: 0}, 0, 0, [], [], 0.0, []
    for n, (old, new, same) in enumerate(cases):
        others = [c[0] for c in rng.sample([c for i, c in enumerate(cases) if i != n], 2)]
        rows = [old, *others]
        rng.shuffle(rows)
        e, m = event(new, 9, NOW + 300), Merger()
        for i, r in enumerate(rows):
            m.add(event(r, i, NOW + i))
        shown, pick = m.offer(e), None
        for x in shown:
            r = model.chat(SYSTEM, question(x, e), MAX_TOKENS)
            tokens += r.tokens_in + r.tokens_out
            waits.append(r.total_s)
            if repeated(r.text) and m.fold(x, e):
                pick = x
                break
        slow.append(sum(waits) - spent)
        spent = sum(waits)
        right = pick is not None and rows[int(pick.id)] == old if same else pick is None
        good[same] += right
        if not same:
            blocked += not any(rows[int(s.id)] == old for s in shown)
        if not right:
            gate = "" if any(rows[int(s.id)] == old for s in shown) else "（代码拦下的）"
            bad.append(f"- {'该并没并' if same else '不该并却并了'}{gate}：{old} ／ {new}" + (f" → 并给了 {rows[int(pick.id)]}" if pick else ""))
    total = {k: sum(c[2] is k for c in cases) for k in good}
    print(f"同一件事，合并成功 {good[True]}/{total[True]}；不是一件事或有新变化，没有误合并 {good[False]}/{total[False]}（其中代码先拦下 {blocked}）")
    print(f"问大模型 {len(waits)} 次，平均 {tokens / max(1, len(waits)):.0f} Token；每条最多多等 {max(slow, default=0):.2f} 秒\n" + "\n".join(bad))


if __name__ == "__main__":
    main()
