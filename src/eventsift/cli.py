from __future__ import annotations

import argparse
import json
import os
import sys
import threading
import time
from dataclasses import asdict
from functools import cache
from pathlib import Path

# 句子很短，多线程的调度开销比计算还大，单线程反而快约 3 倍。要在导入 numpy 之前设置
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

from . import __version__
from .classifier import Classifier
from .events import Action, read_events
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
    model.tune()
    try:
        classifier = _classifier()
    except FileNotFoundError as err:
        print(f"{err}\n先不用分类器，拿不准的都问大模型，会慢一些。\n")
        classifier = None
    events = list(read_events(a.events)) if a.events else generate(a.scenario, "dev", a.seed).events
    live = Live(model, _engine(), classifier, a.rules)
    print("信号开始进来了。直接说话就行，例如“球友群别吵我”“只有导师找我才提醒”“现在有哪些规则”“撤销”。输入“退出”结束。\n")
    run(live, events, a.speed, lambda: input(), lambda s: print(s, flush=True))


def _source(name: str, a: argparse.Namespace):
    if name == "notifications":
        from .sources.notifications import Notifications

        return Notifications()
    if name == "system":
        from .sources.system import System

        return System()
    if name == "phone":
        from .sources.phone import Phone

        return Phone()
    from .sources.microphone import Microphone, SenseVoice

    return Microphone(SenseVoice(a.speech), a.mic)


def cmd_live(a: argparse.Namespace) -> None:
    from .desk import Desk, Outcome
    from .live import Live

    if a.list_mics:
        from .sources.microphone import microphones

        print("\n".join(microphones()) or "没有麦克风")
        return
    say = lambda s: print(s, flush=True)  # noqa: E731
    model = None
    if a.model:
        model = OpenAICompatible(a.base_url, a.model, os.environ.get(a.key_env, ""), json.loads(a.extra) if a.extra else None, timeout=15)  # 卡住时早点放弃，好让疑似急事直接提醒
        model.tune()
    else:
        say("没有接大模型（--model）：疑似急事会直接提醒，也不能用聊天改规则。")
    try:
        classifier = _classifier()
    except FileNotFoundError as err:
        say(f"{err}")
        classifier = None
    if model is None and classifier is None:
        raise SystemExit("分类器和大模型至少要有一个，否则拿不准的信号没有谁能判断。")
    sources = [_source(n, a) for n in dict.fromkeys(a.source)]

    log = None
    if a.log:
        a.log.parent.mkdir(parents=True, exist_ok=True)
        log = a.log.open("a", encoding="utf-8", newline="\n")
    digest: list[Outcome] = []
    names = {"notify": "提醒", "digest": "汇总", "record": "记录", "ignore": "忽略"}

    def show(o: Outcome) -> None:
        e, line = o.event, f"{o.event.sender or o.event.channel}：{o.event.summary}"
        if o.action is Action.DIGEST:
            digest.append(o)
        if o.into:
            say(f"  ↳ 同一件事：{line}")
        elif o.action is Action.NOTIFY:
            say(f"\a【提醒】{line}（{o.reason}，{o.waited:.1f} 秒）")
        elif a.verbose:
            say(f"  [{names[o.action]}] {line}（{o.reason}）")
        if log:  # 默认只记时间和类别，不留内容和人名
            row = {"ts": round(e.ts, 1), "source": e.source, "kind": e.kind, "action": o.action, "length": len(e.summary), "waited": round(o.waited, 2), "merged": bool(o.into)}
            log.write(json.dumps(row | ({"event": e.model_dump()} if a.log_text else {}), ensure_ascii=False) + "\n")
            log.flush()

    live = Live(model, _engine(), classifier, a.rules)
    desk = Desk(live, show, lambda s: say(f"！{s}"))
    for s in sources:
        desk.attach(s)
    say(f"正在接收：{'、'.join(s.title for s in sources)}。在这里打字可以改规则（麦克风听到的不算），输入“汇总”看攒下的正事，“退出”结束。")
    try:
        if a.seconds:
            time.sleep(a.seconds)
        else:
            while (text := input().strip()) not in ("退出", "exit", "quit"):
                if text == "汇总":
                    say("\n".join(f"- {o.event.sender or o.event.channel}：{o.event.summary}" for o in digest) or "还没有。")
                    digest.clear()
                elif text and model is None:
                    say("没有接大模型，听不懂这句话。")
                elif text:
                    try:
                        say(live.say(text, time.time()))
                    except Exception as err:  # 模型服务断了也不能让信号跟着停
                        say(f"！大模型没有回应，规则没有变：{err}")
    except (EOFError, KeyboardInterrupt):
        pass
    desk.close()
    c = live.counts
    say(f"共 {sum(c.values())} 条信号：" + "，".join(f"{names[k]} {c[k]}" for k in Action))
    if log:
        log.close()


def cmd_phone(a: argparse.Namespace) -> None:
    """配对手机。收通知要另外运行 live --source phone，两者用同一个端口，不能同时开。"""
    from .sources.phone import CODE_SECONDS, Phone, addresses, book_path, load, save

    devices = load(book_path())
    if a.list:
        print("\n".join(d.name for d in devices.values()) or "没有配对过手机")
        return
    if a.remove:
        kept = {k: d for k, d in devices.items() if d.name != a.remove}
        if len(kept) == len(devices):
            raise SystemExit(f"没有叫“{a.remove}”的手机")
        save(book_path(), kept)
        print(f"已取消配对：{a.remove}")
        return
    stop, paired = threading.Event(), []
    phone = Phone(on_paired=lambda name: (paired.append(name), stop.set()))
    code = phone.new_code()
    timer = threading.Timer(CODE_SECONDS, stop.set)
    timer.daemon = True
    timer.start()
    print(f"电脑地址  {' 或 '.join(addresses()) or '没找到，这台电脑连上局域网了吗？'}\n配对码    {code}\n\n在手机上填这两项，5 分钟内有效。按 Ctrl+C 取消。", flush=True)
    try:
        phone.run(lambda e: None, stop)
        time.sleep(0.5)  # 等回答送到手机
    except (OSError, RuntimeError, ValueError) as err:
        raise SystemExit(str(err)) from None
    except KeyboardInterrupt:
        return
    print(f"已配对：{paired[0]}。接收通知：eventsift live --source phone" if paired else "没有配对上，配对码已过期。")


def cmd_app(a: argparse.Namespace) -> None:
    from .app import App, LocalModel, flasher, open_window, serve

    def make(name: str, app: App):
        s = _source(name, a)
        if name == "microphone":
            s.on_level = app.level
        return s

    demo = None
    if a.demo:
        from .sources.demo import Demo

        demo = Demo(a.demo, a.speed)
    model = LocalModel(a.base_url, a.model or "", os.environ.get(a.key_env, ""), json.loads(a.extra) if a.extra else None)
    try:
        app = App(make, _classifier, None if demo else a.rules, a.source, demo)
    except ValueError as err:  # 规则文件坏了
        if sys.stderr is None:  # 双击启动时没有命令行窗口，要弹窗说明
            import ctypes

            ctypes.WinDLL("user32").MessageBoxW(None, str(err), "eventsift", 0x10)
        raise SystemExit(str(err)) from None
    server, url = serve(app, a.port)
    app.start((lambda: None) if a.no_model else model)
    try:
        if a.no_window:
            print(url, flush=True)
            threading.Event().wait(a.seconds)
        else:
            app.flash = flasher()
            window, began = open_window(url), time.monotonic()
            while True:
                time.sleep(0.5)
                if window and window.poll() is not None:
                    if time.monotonic() - began > 5:
                        break  # 窗口关了
                    window = None  # 一开就退，说明转交给了已有的浏览器，只能看页面还在不在
                if not window and app.abandoned:
                    break
    except KeyboardInterrupt:
        pass
    finally:
        server.shutdown()
        app.close()
        model.close()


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

    w = sub.add_parser("live", help="接这台电脑上的真实信号：通知、系统状态、麦克风")
    w.add_argument("--source", nargs="+", choices=["notifications", "system", "microphone", "phone"], default=["notifications", "system"], help="麦克风和手机要写明才会打开")
    w.add_argument("--mic", default="", help="用哪个麦克风，写名字的一部分；不给就用系统默认的")
    w.add_argument("--list-mics", action="store_true", help="列出麦克风后退出")
    w.add_argument("--speech", type=Path, help="语音识别模型的文件夹")
    w.add_argument("--rules", type=Path, default=Path("eventsift-rules.json"), help="规则存在哪个文件，下次启动还在")
    w.add_argument("--log", type=Path, help="把每条信号的时间、类别和去向记进文件，不记内容，例如 captures/today.jsonl")
    w.add_argument("--log-text", action="store_true", help="连内容和人名一起记。文件里会有隐私，不要发给别人")
    w.add_argument("--seconds", type=float, help="运行多少秒后自动结束，不读键盘")
    w.add_argument("--verbose", action="store_true", help="没提醒的也显示出来")
    w.add_argument("--model", help="不给就只用规则和分类器")
    w.add_argument("--base-url", default="http://127.0.0.1:8080/v1")
    w.add_argument("--key-env", default="EVENTSIFT_API_KEY", help="从哪个环境变量读取 API Key")
    w.add_argument("--extra", help="附加到请求里的 JSON，例如关闭思考模式")
    w.set_defaults(func=cmd_live)

    ph = sub.add_parser("phone", help="配对安卓手机，接收它转发的通知")
    ph.add_argument("--list", action="store_true", help="列出配对过的手机")
    ph.add_argument("--remove", metavar="名字", help="取消配对")
    ph.set_defaults(func=cmd_phone)

    u = sub.add_parser("app", help="打开桌面界面")
    u.add_argument("--source", nargs="*", choices=["notifications", "system", "microphone", "phone"], default=["notifications", "system"], help="一开始就接上哪些")
    u.add_argument("--mic", default="", help="用哪个麦克风，写名字的一部分")
    u.add_argument("--speech", type=Path, help="语音识别模型的文件夹")
    u.add_argument("--rules", type=Path, default=Path("eventsift-rules.json"), help="规则存在哪个文件")
    u.add_argument("--demo", nargs="?", const="urgent", choices=list(SPECS), help="播放合成信号，不碰真实消息，规则也不保存")
    u.add_argument("--speed", type=float, default=10, help="演示的播放倍速")
    u.add_argument("--model", help="模型名，不给就问服务")
    u.add_argument("--no-model", action="store_true", help="不用大模型")
    u.add_argument("--base-url", default="http://127.0.0.1:8091/v1")
    u.add_argument("--key-env", default="EVENTSIFT_API_KEY", help="从哪个环境变量读取 API Key")
    u.add_argument("--extra", help="附加到请求里的 JSON，例如关闭思考模式")
    u.add_argument("--port", type=int, default=0)
    u.add_argument("--no-window", action="store_true", help="只启动服务并打印网址")
    u.add_argument("--seconds", type=float, help=argparse.SUPPRESS)
    u.set_defaults(func=cmd_app)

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

    from .realeval import add_commands

    add_commands(sub)
    a = p.parse_args(argv)
    a.func(a)


if __name__ == "__main__":
    main()
