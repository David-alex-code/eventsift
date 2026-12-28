"""聊天改规则的评测：装上规则后拿探针去试，按行为打分。

用法：eval_rulechat.py dev|seen|seen2|test 模型名 服务地址 [--out 报告.md]
"""

import argparse
import json
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "tools")]
import rulechat_cases as C  # noqa: E402
from eventsift.events import Action, Event  # noqa: E402
from eventsift.metrics import percentile  # noqa: E402
from eventsift.models import OpenAICompatible  # noqa: E402
from eventsift.rulechat import SYSTEM, Plan, RuleChat  # noqa: E402
from eventsift.rules import RuleEngine  # noqa: E402

NOW = datetime(2026, 12, 28, 10, 0).timestamp()
ALERTS: Counter[str] = Counter()  # 改完规则后仍该提醒的急事，有多少被误压
A = {"N": Action.NOTIFY, "D": Action.DIGEST, "R": Action.RECORD, "I": Action.IGNORE}


def probe(chat: RuleChat, spec: str) -> str:
    """返回错在哪，对的话返回空。"""
    body, _, when = spec.partition("@")
    source, channel, sender, rest = body.split("|", 3)
    text, _, verdict = rest.rpartition("|")
    judged, want = verdict.split(">")
    ts = NOW + 60
    if when:
        t = datetime.strptime(when, "%m-%d %H:%M")
        ts = t.replace(year=2026 if t.month == 12 else 2027).timestamp()
    e = Event(id="p", ts=ts, source=source, kind="message", channel=channel, sender=sender, summary=text)
    got = chat.engine.limit(e, A[judged])[0]
    ok = got is not Action.NOTIFY if want == "q" else got is A[want]
    if judged == want == "N":
        ALERTS["共"] += 1
        ALERTS["压掉"] += not ok
    return "" if ok else f"{spec} 实际是 {got.value}"


def run(case, names, model) -> tuple[str, str, object, object]:
    text, old, probes, want = case
    history = [(Event(id=str(n), ts=NOW - 600, source=s, kind="message", channel=c, sender=p, summary="……"), Action.RECORD) for n, (s, c, p) in enumerate(names)]
    chat = RuleChat(model, RuleEngine([]), history)
    for key in reversed(old):  # 列在前面的是第 1 条，也就是最新的
        said, item = C.B[key] if isinstance(key, str) else key
        assert chat.apply(Plan.model_validate({"op": "change", "add": [item]}), said, NOW - 60).changed
    before = chat.engine.user_rules
    a = chat.handle(text, NOW)
    errors = [x for p in probes if (x := probe(chat, p))]
    if want == "change" and not a.changed:
        errors.insert(0, f"没有改成（{a.kind}）")
    if want == "undo" and a.kind != "undo" and errors:  # 用删除达到同样效果也算对
        errors.insert(0, f"没有撤销（{a.kind}）")
    if want in ("keep", "list") and chat.engine.user_rules != before:
        errors.insert(0, "不该改却改了")
    if want == "list" and a.kind != "list":
        errors.insert(0, f"没有列出规则（{a.kind}）")
    return "；".join(errors), a.text, a.reply, a


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("split", choices=["dev", "seen", "seen2", "test"])
    ap.add_argument("model")
    ap.add_argument("url")
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    cases, names = {"dev": (C.DEV, C.DEV_NAMES), "seen": (C.SEEN, C.SEEN_NAMES), "seen2": (C.SEEN2, C.SEEN2_NAMES), "test": (C.TEST, C.TEST_NAMES)}[a.split]
    model = OpenAICompatible(a.url, a.model)
    for text in ("你好", "把这个群静音吧" * 3):  # 预热，避免把第一次现编译的几秒算进延迟
        model.chat(SYSTEM, text, 8)
    good, total, waits, tokens, bad = Counter(), Counter(), [], [], []
    for case in cases:
        why, answer, reply, _ = run(case, names, model)
        total[case[3]] += 1
        good[case[3]] += not why
        waits.append(reply.total_s)
        tokens.append(reply.tokens_in + reply.tokens_out)
        if why:
            raw = json.dumps(reply.text, ensure_ascii=False)
            bad.append(f"- {case[0]}\n  - {why}\n  - 模型输出：{raw}")
    title = {"change": "改规则", "undo": "撤销", "list": "查看规则", "keep": "不该改的话"}
    lines = [
        f"模型 {a.model}，{a.split} 说法 {len(cases)} 条。",
        "",
        "| 类型 | 做对 |",
        "|---|--:|",
        *[f"| {title[k]} | {good[k]}/{total[k]} |" for k in title],
        f"| 合计 | {sum(good.values())}/{len(cases)} |",
        "",
        f"从说完到生效：P50 {percentile(waits, 0.5):.1f} 秒，P95 {percentile(waits, 0.95):.1f} 秒；平均每次 {sum(tokens) / len(tokens):.0f} Token。",
        "",
        f"改完规则后仍该提醒的急事 {ALERTS['共']} 条，被误压 {ALERTS['压掉']} 条。",
        "",
        "做错的：" if bad else "没有做错的。",
        "",
        *bad,
    ]
    report = "\n".join(lines) + "\n"
    print(report)
    if a.out:
        a.out.write_text(report, "utf-8", newline="\n")


if __name__ == "__main__":
    main()
