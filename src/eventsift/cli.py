from __future__ import annotations

import argparse
import json
import os
import sys
import time
from dataclasses import asdict
from functools import cache
from pathlib import Path

# 句子很短，多线程的调度开销比计算还大，单线程反而快约 3 倍。要在导入 numpy 之前设置
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

from . import __version__
from .classifier import Classifier
from .events import read_events
from .metrics import Score, score, table
from .models import MockModel, OpenAICompatible
from .pipelines import BatchOnly, Cascade, Direct, Sift, warm_up
from .replay import replay
from .rules import RuleEngine, default_rules
from .scenarios import SPECS, burstiness, generate


def _engine() -> RuleEngine:
    return RuleEngine(default_rules())


PIPELINES = {
    "direct": lambda model, a: Direct(model, a.concurrency),
    "batch": lambda model, a: BatchOnly(model, a.concurrency, max_wait=a.max_wait, max_batch=a.max_batch),
    "sift": lambda model, a: Sift(model, a.concurrency, engine=_engine, max_wait=a.max_wait, max_batch=a.max_batch),
    "cascade": lambda model, a: Cascade(
        model, a.concurrency, engine=_engine, classifier=_classifier(), max_wait=a.max_wait, max_batch=a.max_batch
    ),
}


@cache
def _classifier() -> Classifier:
    c = Classifier.load()
    c.probs(["预热"])
    return c


def cmd_generate(a: argparse.Namespace) -> None:
    for name in a.scenario:
        s = generate(name, a.split, a.seed)
        s.save(a.out)
        b = burstiness([e.ts for e in s.events])
        print(f"{SPECS[name].title}：{len(s.events)} 条信号，扎堆程度 B={b:.2f} → {a.out / (name + '.events.jsonl')}")


def cmd_replay(a: argparse.Namespace) -> None:
    engine = _engine()
    shown = {"notify": "提醒", "digest": "汇总", "record": "记录", "ignore": "忽略"}
    for e in replay(read_events(a.file), a.speed):
        v = engine.judge(e)
        mark = shown[v.action] if v.action else "问模型"
        print(f"{e.ts:8.1f}s  {mark}  {e.source}/{e.sender}：{e.summary}  （{v.reason}）", flush=True)


def cmd_chat(a: argparse.Namespace) -> None:
    from .live import Live, run

    model = OpenAICompatible(a.base_url, a.model, os.environ.get(a.key_env, ""), json.loads(a.extra) if a.extra else None)
    try:
        classifier = _classifier()
    except FileNotFoundError as err:
        print(f"{err}\n先不用分类器，拿不准的都问大模型，会慢一些。\n")
        classifier = None
    events = list(read_events(a.events)) if a.events else generate(a.scenario, "dev", a.seed).events
    live = Live(model, _engine(), classifier, a.rules)
    print("信号开始进来了。直接说话就行，例如“球友群别吵我”“只有导师找我才提醒”“现在有哪些规则”“撤销”。输入“退出”结束。\n")
    run(live, events, a.speed, lambda: input(), lambda s: print(s, flush=True))


def cmd_bench(a: argparse.Namespace) -> None:
    if a.model == "mock":
        model = MockModel()
    else:
        extra = json.loads(a.extra) if a.extra else None
        model = OpenAICompatible(a.base_url, a.model, os.environ.get(a.key_env, ""), extra)
        warm_up(model, a.max_batch)

    rows: list[tuple[str, str, Score]] = []
    detail = []
    for name in a.scenario:
        for pname in a.pipeline:
            total = Score()
            for seed in a.seeds:
                stream = generate(name, a.split, seed).compressed(a.compress)
                t0 = time.perf_counter()
                run = PIPELINES[pname](model, a).run(stream)
                total += score(run, stream)
                print(f"  {name}/{pname}/seed{seed}：{run.calls} 次调用，用时 {time.perf_counter() - t0:.0f} 秒", file=sys.stderr)
                detail.append({"seed": seed, **asdict(run)})
            rows.append((SPECS[name].title, pname, total))
    if len(a.scenario) > 1:
        for pname in a.pipeline:
            rows.append(("合计", pname, sum((s for _, p, s in rows if p == pname), Score())))

    estimated = any(d["tokens_estimated"] for d in detail)
    notes = [f"模型 {model.name}，并发 {a.concurrency}，最多攒 {a.max_wait:g} 秒或 {a.max_batch} 条，时间压缩 {a.compress:g} 倍，{a.split} 语料，种子 {a.seeds}，eventsift {__version__}。"]
    if model.simulated:
        notes.append("**模拟模型：只用来检查程序，数字不能当作成绩。**")
    if estimated:
        notes.append("Token 为估算值。")
    report = "\n\n".join([" ".join(notes), table(rows)]) + "\n"
    print(report)
    if a.out:
        a.out.mkdir(parents=True, exist_ok=True)
        (a.out / "report.md").write_text(report, "utf-8")
        (a.out / "runs.json").write_text(json.dumps(detail, ensure_ascii=False, indent=1), "utf-8")


def main(argv: list[str] | None = None) -> None:
    for stream in (sys.stdout, sys.stderr):  # Windows 终端默认不是 UTF-8
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    p = argparse.ArgumentParser(prog="eventsift", description="先筛选信号，再决定要不要问模型")
    p.add_argument("--version", action="version", version=__version__)
    sub = p.add_subparsers(required=True)

    def common(q: argparse.ArgumentParser) -> None:
        q.add_argument("--scenario", nargs="+", choices=list(SPECS), default=list(SPECS))
        q.add_argument("--split", choices=["dev", "test"], default="dev", help="调试用 dev，出最终成绩才用 test")

    g = sub.add_parser("generate", help="生成合成信号流和标准答案")
    common(g)
    g.add_argument("--seed", type=int, default=1)
    g.add_argument("--out", type=Path, default=Path("data"))
    g.set_defaults(func=cmd_generate)

    r = sub.add_parser("replay", help="按原节奏回放信号，显示规则层的判断")
    r.add_argument("file", type=Path)
    r.add_argument("--speed", type=float, default=60)
    r.set_defaults(func=cmd_replay)

    c = sub.add_parser("chat", help="一边放信号，一边用一句话改规则（需要真模型）")
    c.add_argument("--events", type=Path, help="要回放的事件文件，不给就现造一段")
    c.add_argument("--scenario", choices=list(SPECS), default="storm")
    c.add_argument("--seed", type=int, default=1)
    c.add_argument("--speed", type=float, default=10)
    c.add_argument("--rules", type=Path, default=Path("eventsift-rules.json"), help="规则存在哪个文件，下次启动还在")
    c.add_argument("--model", required=True)
    c.add_argument("--base-url", default="http://127.0.0.1:8080/v1")
    c.add_argument("--key-env", default="EVENTSIFT_API_KEY", help="从哪个环境变量读取 API Key")
    c.add_argument("--extra", help="附加到请求里的 JSON，例如关闭思考模式")
    c.set_defaults(func=cmd_chat)

    b = sub.add_parser("bench", help="对比几条流水线")
    common(b)
    b.add_argument("--pipeline", nargs="+", choices=list(PIPELINES), default=list(PIPELINES))
    b.add_argument("--seeds", type=int, nargs="+", default=[1])
    b.add_argument("--concurrency", type=int, default=1)
    b.add_argument("--compress", type=float, default=1, help="时间压缩倍数，用来加压")
    b.add_argument("--max-wait", type=float, default=30, help="最多攒几秒")
    b.add_argument("--max-batch", type=int, default=20, help="最多攒几条")
    b.add_argument("--model", default="mock", help="模型名；mock 表示模拟模型")
    b.add_argument("--base-url", default="http://127.0.0.1:8080/v1")
    b.add_argument("--key-env", default="EVENTSIFT_API_KEY", help="从哪个环境变量读取 API Key")
    b.add_argument("--extra", help="附加到请求里的 JSON，例如关闭思考模式")
    b.add_argument("--out", type=Path)
    b.set_defaults(func=cmd_bench)

    a = p.parse_args(argv)
    a.func(a)


if __name__ == "__main__":
    main()
