"""打开聊天改规则后，急事提醒会不会变慢，平常聊天会不会被误当成改规则。

用法：bench_rulechat.py 模型名 服务地址 [种子…]。用调试说法，不碰正式试题；测延迟时不要同时跑别的重活。
"""

import random
import sys
from pathlib import Path

ROOT = Path(__file__).parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "tools")]
from eventsift.classifier import Classifier  # noqa: E402
from eventsift.metrics import percentile, score  # noqa: E402
from eventsift.models import OpenAICompatible  # noqa: E402
from eventsift.pipelines import Cascade, warm_up  # noqa: E402
from eventsift.rules import RuleEngine, default_rules  # noqa: E402
from eventsift.scenarios import BANKS, SPECS, Chat, generate  # noqa: E402


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    model = OpenAICompatible(sys.argv[2], sys.argv[1])
    seeds = [int(s) for s in sys.argv[3:]] or [1]
    classifier = Classifier.load()
    warm_up(model)
    print("| 每段聊天句数 | 聊天改规则 | 急事漏报 | 最慢提醒 | 聊天首字 P95 | 误改规则 | 解析 Token |\n|--:|---|--:|--:|--:|--:|--:|")
    for extra in (0, 40):
        for on in (False, True):
            missed = urgent = wrong = tokens = said = 0
            slow, waits = [], []
            for seed in seeds:
                for name in SPECS:
                    s = generate(name, "dev", seed)
                    rng, end = random.Random(seed), s.events[-1].ts
                    first = s.events[0].ts
                    s.chats = [*s.chats, *(Chat(rng.uniform(first, end), rng.choice(BANKS["dev"].chats)) for _ in range(extra))]
                    r = Cascade(model, classifier=classifier, engine=lambda: RuleEngine(default_rules()), rule_chat=on).run(s)
                    k = score(r, s)
                    missed, urgent = missed + k.missed, urgent + k.incidents
                    slow.append(max(k.urgent_delay, default=0))
                    waits += r.chat_waits
                    said += len(s.chats)
                    wrong += sum(c["kind"] != "chat" for c in r.rule_changes)
                    tokens += sum(c["tokens"] for c in r.rule_changes)
            print(f"| {said // len(slow)} | {'开' if on else '关'} | {missed}/{urgent} | {max(slow):.1f} 秒 | {percentile(waits, 0.95):.1f} 秒 | {wrong if on else '—'} | {tokens} |", flush=True)


if __name__ == "__main__":
    main()
