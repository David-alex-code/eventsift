"""后台判断正忙时，用户说一句话要等多久才看到第一个字。

用法：bench_talk.py 模型名 服务地址 [句数] [种子]。用调试语料，不碰正式试题；测的时候不要同时跑别的重活。
满载：疑似急事一直排着队，每批 20 条，再加单独复核，大模型没有空闲。实际用起来不会这么忙，这是最坏情况。
首字从说完算起，包含先听是不是在改规则的那次调用。
"""

import os
import random
import sys
import threading
import time
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(ROOT / "src"))
from eventsift.classifier import Guess, Route  # noqa: E402
from eventsift.desk import Desk  # noqa: E402
from eventsift.events import Action, Event  # noqa: E402
from eventsift.live import Live  # noqa: E402
from eventsift.metrics import percentile  # noqa: E402
from eventsift.models import OpenAICompatible  # noqa: E402
from eventsift.pipelines import CHAT_ONLY_SYSTEM  # noqa: E402
from eventsift.rules import RuleEngine  # noqa: E402
from eventsift.scenarios import generate  # noqa: E402
from eventsift.triage import SYSTEM, render  # noqa: E402

TALK = ("你好呀", "谢谢你", "你是谁", "今天天气不错", "晚安", "讲个很短的笑话", "一加一等于几", "用一句话夸夸我")


class AllSuspect:
    def guess(self, e):
        return Guess(Route.SUSPECT, Action.RECORD, 0.3)


class Probe:
    """记下每次调用：什么时候开始、多久出首字、同时有几个在跑。"""

    def __init__(self, model):
        self.model, self.first, self.judged, self.cut, self.running, self.most = model, 0.0, 0, 0, 0, 0
        self._lock = threading.Lock()

    def __getattr__(self, name):
        return getattr(self.model, name)

    def chat(self, system, *a, **kw):
        t0 = time.monotonic()
        with self._lock:
            self.running += 1
            self.most = max(self.most, self.running)
        try:
            r = self.model.chat(system, *a, **kw)
        except Exception as err:
            self.cut += type(err).__name__ == "Interrupted"
            raise
        finally:
            with self._lock:
                self.running -= 1
        self.judged += system == SYSTEM
        if system == CHAT_ONLY_SYSTEM:
            self.first = t0 + r.first_token_s
        return r


def measure(model, turns: int, seed: int, busy: bool, gap: tuple[float, float]) -> dict:
    rng, probe, got, trouble, stop, sent = random.Random(seed), Probe(model), [], [], threading.Event(), []
    lines = [e for s in range(1, 9) for e in generate("storm", "dev", s).events]
    live = Live(probe, RuleEngine([], dedup_window=0), AllSuspect())
    desk = Desk(live, got.append, trouble.append, urgent_wait=1.0)

    def feed() -> None:
        while not stop.is_set():
            while busy and len(sent) - len(got) < 40:
                e = rng.choice(lines)
                e = e.model_copy(update={"id": f"e{len(sent)}", "ts": time.time(), "summary": f"{e.summary}（{len(sent)}）"})  # 不重样，否则会被去重
                sent.append(e.id)
                desk.emit(e)
            time.sleep(0.01)

    t = threading.Thread(target=feed)
    t.start()
    time.sleep(1.5)
    waits, ends, skipped = [], [], []
    for n in range(turns):
        time.sleep(rng.uniform(*gap))
        t0, probe.first = time.monotonic(), 0.0
        answer = live.tell(TALK[n % len(TALK)], time.time())
        if answer.kind != "chat" or not probe.first:
            skipped.append(f"{TALK[n % len(TALK)]}→{answer.kind}")
            if answer.changed:
                live.undo(time.time())  # 不撤销的话，后面的信号可能全被静音，后台就不忙了
            continue
        waits.append(probe.first - t0)
        ends.append(time.monotonic() - t0)
    stop.set()
    t.join()
    desk.close()
    ids = [o.event.id for o in got]
    assert sorted(ids) == sorted(sent), "有信号丢了或者重复了"
    slow = [o.waited for o in got]
    return {
        "waits": waits, "ends": ends, "skipped": skipped, "signals": len(sent), "slow": max(slow, default=0), "calls": probe.judged, "cut": probe.cut,
        "most": probe.most, "unreviewed": sum("没来得及" in o.reason for o in got), "trouble": trouble,
    }  # fmt: skip


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    model, turns, seed = OpenAICompatible(sys.argv[2], sys.argv[1], timeout=15), int((sys.argv[3:4] or ["24"])[0]), int((sys.argv[4:5] or ["1"])[0])
    if hasattr(model, "tune"):  # 旧版本没有
        model.tune()
        Live(model, RuleEngine([])).warm_up()  # 和界面一样，三段提示词各占一个槽位
    rows = generate("storm", "dev", 1).events
    for n in (1, 2, 5, 10, 20, 20):  # 有些后端第一次遇到某种长度要现编译
        model.chat(SYSTEM, render(rows[:n]), 8)
    measure(model, 2, seed, False, (0, 0))
    print("| 情形 | 句数 | 首字 P50 / P95 / 最慢 | 说完到答完 P50 | 信号 | 判断调用 | 被打断 | 没来得及复核 | 信号最久等了 | 同时在跑 |\n|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|")
    for title, busy, n, gap in (("后台空闲", False, 8, (0, 0.2)), ("后台满载", True, turns, (0.3, 1.5)), ("满载，说个不停", True, turns // 2, (0, 0))):
        r = measure(model, n, seed, busy, gap)
        w = r["waits"]
        print(f"| {title} | {len(w)} | {percentile(w, 0.5):.2f} / {percentile(w, 0.95):.2f} / {max(w):.2f} 秒 | {percentile(r['ends'], 0.5):.2f} 秒 | {r['signals']} | {r['calls']} | {r['cut']} | {r['unreviewed']} | {r['slow']:.1f} 秒 | {r['most']} |", flush=True)
        if r["skipped"] or r["trouble"]:
            print(f"（被当成改规则、没算的：{r['skipped'] or '无'}；出错提示：{r['trouble'] or '无'}）")


if __name__ == "__main__":
    main()
