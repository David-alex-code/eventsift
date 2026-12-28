"""跨来源合并的评测：每题把先前那条混在另外两条提醒里，看后来的那条并对了没有。

用法：eval_merge.py dev|test 模型名 服务地址
"""

import random
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "tools")]
import merge_cases as C  # noqa: E402
from eventsift.events import Event  # noqa: E402
from eventsift.merge import MAX_TOKENS, SYSTEM, Merger, question, repeated  # noqa: E402
from eventsift.models import OpenAICompatible  # noqa: E402

NOW = datetime(2026, 12, 28, 9, 0).timestamp()


def event(row: str, n: int, ts: float) -> Event:
    source, channel, sender, text = row.split("|", 3)
    return Event(id=str(n), ts=ts, source=source, kind="message", channel=channel, sender=sender, summary=text)


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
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
