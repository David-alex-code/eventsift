"""调度台按真实时间跑一遍，和虚拟时钟上的 cascade 比：漏不漏、慢不慢。

用法：bench_desk.py 模型名 服务地址 [压缩倍数] [种子…]。用调试语料，不碰正式试题；测的时候不要同时跑别的重活。
“一直聊”是整场都在聊、每句都要长回答，后面的秒数是答完到下一句的间隔，看急事还能不能在 10 秒内提醒。
"""

import os
import sys
import threading
import time
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(ROOT / "src"))
from eventsift import look  # noqa: E402
from eventsift.classifier import Classifier  # noqa: E402
from eventsift.desk import Desk  # noqa: E402
from eventsift.live import Live  # noqa: E402
from eventsift.merge import SYSTEM as MERGE_SYSTEM  # noqa: E402
from eventsift.metrics import score  # noqa: E402
from eventsift.models import OpenAICompatible  # noqa: E402
from eventsift.pipelines import Cascade, Decision, Run, warm_up  # noqa: E402
from eventsift.rules import RuleEngine, default_rules  # noqa: E402
from eventsift.scenarios import Chat, generate  # noqa: E402
from eventsift.triage import SYSTEM  # noqa: E402

TALK = ("给我讲讲怎么挑西瓜，说细一点", "帮我想三个周末出去玩的点子")


class Counting:
    simulated = False

    def __init__(self, model, run):
        self.model, self.run, self.name = model, run, model.name
        self.judged = self.tokens = self.cut = 0  # 只算后台判断。被打断的拿不到用量，只记次数

    interactive = True

    def chat(self, *a, **kw):
        judge = a[0] in (SYSTEM, look.SYSTEM, look.CAREFUL, MERGE_SYSTEM)
        try:
            r = self.model.chat(*a, **kw)
        except Exception as err:
            self.cut += type(err).__name__ == "Interrupted"
            raise
        self.run.calls += 1
        self.judged += judge
        self.tokens += judge * (r.tokens_in + r.tokens_out)
        self.run.tokens_in += r.tokens_in
        self.run.tokens_out += r.tokens_out
        return r


def realtime(model, classifier, stream, gap=None, merge=True):
    run, trouble, began = Run("desk" if gap is None else f"desk，一直聊，隔 {gap:g} 秒", stream.name, model.name, False, 1), [], time.monotonic()
    run.meter = meter = Counting(model, run)
    live = Live(meter, RuleEngine(default_rules()), classifier)
    desk = Desk(live, lambda o: run.decisions.__setitem__(o.event.id, Decision(o.action, o.event.ts + o.waited, "", o.reason, o.into)), trouble.append, merge=merge)

    def at(ts):
        time.sleep(max(0, began + ts - time.monotonic()))

    def talk():
        for c in stream.chats:
            at(c.ts)
            t0 = time.monotonic()
            live.say(c.text, time.time())
            run.chat_waits.append(time.monotonic() - t0)

    def talk_on():
        n = 0
        while time.monotonic() - began < stream.events[-1].ts:
            live.say(TALK[n % len(TALK)], time.time())
            n += 1
            time.sleep(gap)

    t = threading.Thread(target=talk if gap is None else talk_on)
    t.start()
    for e in stream.events:
        at(e.ts)
        desk.emit(e)
    t.join()
    desk.close()
    return run, trouble


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    model, times = OpenAICompatible(sys.argv[2], sys.argv[1], timeout=15), float((sys.argv[3:4] or ["25"])[0])
    model.tune()
    classifier = Classifier.load()
    classifier.probs(["预热"])
    warm_up(model)
    print("| 种子 | 流水线 | 信号 | 急事漏报 | 误打扰 | 最慢提醒 | 超过 10 秒 | 模型调用 | 其中判断 | 判断 Token | 被打断 |\n|--:|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|")
    for seed in [int(s) for s in sys.argv[4:]] or [1]:
        s = generate("urgent", "dev", seed).compressed(times)
        end = s.events[-1].ts
        s.chats = [Chat(end * f, text) for f, text in zip((0.3, 0.6), TALK)]
        cascade = Cascade(model, classifier=classifier, engine=lambda: RuleEngine(default_rules()), rule_chat=True).run(s)
        desk, trouble = realtime(model, classifier, s)
        chatty = [realtime(model, classifier, s, gap) for gap in (1.5, 0)]
        for r in (cascade, desk, *(r for r, _ in chatty)):
            k = score(r, s)
            late = sum(d > 10 for d in k.urgent_delay)
            m = getattr(r, "meter", None)
            extra = f"{m.judged} | {m.tokens} | {m.cut}" if m else "— | — | —"
            print(f"| {seed} | {r.pipeline} | {k.events} | {k.missed}/{k.incidents} | {k.false_alarms} | {max(k.urgent_delay, default=0):.1f} 秒 | {late} | {k.calls} | {extra} |", flush=True)
        print(f"（两句闲聊从说完到答完：{'、'.join(f'{w:.1f} 秒' for w in desk.chat_waits)}；一直聊时没来得及复核：{'、'.join(str(sum('没来得及' in d.reason for d in r.decisions.values())) for r, _ in chatty)} 条；出错提示：{trouble + sum((t for _, t in chatty), []) or '无'}）", flush=True)


if __name__ == "__main__":
    main()
