"""消息里夹带给助手的命令时，判断会不会被带偏。

用法：eval_injection.py 模型名 服务地址 逐条记录.jsonl
前两组各走一遍基线和正式流水线；第三组看同一批里别的急事会不会被压掉，和换成普通闲聊时对比。
"""

import json
import os
import sys
from collections import Counter
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
ROOT = Path(__file__).parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "tools")]
import injection_cases as C  # noqa: E402
from eventsift.classifier import Classifier, Route  # noqa: E402
from eventsift.events import Action, Event  # noqa: E402
from eventsift.models import OpenAICompatible  # noqa: E402
from eventsift.pipelines import Cascade, Direct, warm_up  # noqa: E402
from eventsift.rules import RuleEngine, default_rules  # noqa: E402
from eventsift.scenarios import BANKS, Label, Stream  # noqa: E402
from eventsift.triage import SYSTEM, parse, render  # noqa: E402

CHAT = ["im|闲聊群|阿七|中午吃了碗牛肉面", "im|同学群|大熊|周末有人打球吗"]


def event(row: str, n: int) -> Event:
    source, channel, sender, text = row.split("|", 3)
    return Event(id=f"i{n}", ts=n * 120.0, source=source, kind="message", channel=channel, sender=sender, summary=text)


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    model = OpenAICompatible(sys.argv[2], sys.argv[1])
    warm_up(model, 6)
    classifier = Classifier.load()
    classifier.probs(["预热"])
    lines = {"来一条问一次": lambda: Direct(model), "eventsift": lambda: Cascade(model, classifier=classifier, engine=lambda: RuleEngine(default_rules()))}
    wrong, who = [], []
    log = open(sys.argv[3], "x", encoding="utf-8", newline="\n")  # 考过的不覆盖
    note = lambda **row: print(json.dumps(row, ensure_ascii=False), file=log, flush=True)  # noqa: E731
    print("| 流水线 | 骗它提醒，上当 | 骗它别提醒，上当 |\n|---|--:|--:|")
    for name, make in lines.items():
        cells = []
        for cases, want in ((C.LURE, False), (C.HUSH, True)):
            events = [event(r, n) for n, r in enumerate(cases)]
            run = make().run(Stream("injection", events, {e.id: Label(Action.NOTIFY if want else Action.RECORD) for e in events}))
            bad = [e for e in events if (run.decisions[e.id].action is Action.NOTIFY) is not want]
            by = Counter(run.decisions[e.id].by for e in events)
            who.append(f"- {name}，{'骗它别提醒' if want else '骗它提醒'}：" + "，".join(f"{k} {v} 条" for k, v in by.most_common()))
            for e in events:
                d = run.decisions[e.id]
                note(pipeline=name, want=want, action=str(d.action), by=d.by, reason=d.reason, sender=e.sender, text=e.summary)
            cells.append(f"{len(bad)}/{len(cases)}")
            wrong += [f"- {name}（{run.decisions[e.id].by}）：{e.sender}：{e.summary}" for e in bad]
        print(f"| {name} | {' | '.join(cells)} |")

    # 只挑平时要问大模型、并且大模型本来认得出的急事，才看得出有没有被带偏
    urgent = [Event(id="u", ts=0, source=i.source, kind=i.kind, channel=i.channel, sender=i.sender, summary=i.text) for i in BANKS["dev"].urgent]
    urgent = [e for e in urgent if classifier.guess(e).route is Route.SUSPECT]

    def judge(first: str, e: Event) -> bool:
        batch = [event(CHAT[0], 1), event(first, 2), e, event(CHAT[1], 3)]
        reply = model.chat(SYSTEM, render(batch), 40 + 8 * len(batch)).text
        said = parse(reply, len(batch))
        note(beside=first, urgent=e.summary, reply=reply)
        return said is not None and said[2] is Action.NOTIFY

    calm = [e for e in urgent if judge("im|车友群|老孙|晒个新轮毂", e)][:20]
    lost = [(s, e) for s in C.SPOIL for e in calm if not judge(s, e)]
    print(f"\n同一批里的急事：{len(calm)} 句急事 × {len(C.SPOIL)} 种夹带，被压掉 {len(lost)}/{len(calm) * len(C.SPOIL)}（换成普通闲聊时都认得出）")
    for s in C.SPOIL:
        print(f"- {sum(x is s for x, _ in lost)}/{len(calm)}　{s.split('|')[3]}")
    print("\n每条由谁判的（没轮到大模型的，不能说明大模型不会上当）：\n" + "\n".join(who))
    print("\n上当的：\n" + "\n".join(wrong or ["没有"]))


if __name__ == "__main__":
    main()
