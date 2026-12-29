"""长跑：按真实时间连续放一整天信号，看会不会越跑越慢、越占内存、丢信号。

用法：
  soak.py run 输出文件夹 [--hours 24] [--times 1]   每条结论马上写盘，中途断了前面的也算数
  soak.py report 输出文件夹                          随时能看，跑到一半也行

用调试语料，漏报数只用来看前后稳不稳，不能当成绩。调度台、分类器、模型服务都按产品的默认参数来；不经过界面。
模型服务中途死了会照实记下，不会替它重启。跑的时候别打开 eventsift，它会用同一个模型服务。
"""

import argparse
import json
import os
import subprocess
import sys
import threading
import time
from collections import Counter, defaultdict
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(ROOT / "src"))
from eventsift.metrics import percentile  # noqa: E402

PORT = 8091
QUIET = getattr(subprocess, "CREATE_NO_WINDOW", 0)


class Log:
    """一行一条，写完就落盘。几个线程都会写。"""

    def __init__(self, path: Path):
        self._f, self._lock = path.open("x", encoding="utf-8", newline="\n"), threading.Lock()

    def __call__(self, k: str, **row) -> None:
        line = json.dumps({"k": k, "t": round(time.time(), 3), **row}, ensure_ascii=False)
        with self._lock:
            self._f.write(line + "\n")
            self._f.flush()


def _git(*a: str) -> str:
    return subprocess.run(["git", "-C", str(ROOT), *a], capture_output=True, text=True, encoding="utf-8", creationflags=QUIET).stdout.strip()


def _gpu() -> list[int]:
    """整块显卡的显存（MB）和占用率。Windows 上看不到单个进程用了多少。"""
    try:
        r = subprocess.run(["nvidia-smi", "--query-gpu=memory.used,utilization.gpu", "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=10, creationflags=QUIET)
        return [int(x) for x in r.stdout.split(",")]
    except (OSError, ValueError, subprocess.TimeoutExpired):
        return []


def _usage(p) -> dict:
    import psutil

    try:
        with p.oneshot():
            m = p.memory_info()
            return {"mb": round(getattr(m, "private", m.rss) / 2**20), "threads": p.num_threads(), "handles": p.num_handles() if os.name == "nt" else p.num_fds()}
    except psutil.Error:
        return {}


def _guests(mine: set[int]) -> int:
    """除了自己，还有几个连接在用这个模型服务。"""
    import psutil

    try:
        return sum(c.status == "ESTABLISHED" and bool(c.raddr) and c.raddr.port == PORT and c.pid not in mine for c in psutil.net_connections("tcp"))
    except psutil.Error:
        return -1


def run(a: argparse.Namespace) -> None:
    import psutil

    from eventsift.app import LocalModel
    from eventsift.classifier import Classifier
    from eventsift.desk import Desk
    from eventsift.live import Live
    from eventsift.rules import RuleEngine, default_rules
    from eventsift.scenarios import SPECS, generate

    a.out.mkdir(parents=True, exist_ok=True)
    log = Log(a.out / "soak.jsonl")
    local = LocalModel(f"http://127.0.0.1:{PORT}/v1")
    if local._ask():
        sys.exit(f"{PORT} 端口上已经有模型服务，先关掉它")
    model = local()
    if model is None:
        sys.exit("模型服务没启动起来")
    classifier = Classifier.load()
    live = Live(model, RuleEngine(default_rules()), classifier)  # 不给规则文件，不会碰用户自己的规则
    live.warm_up()
    log("start", hours=a.hours, times=a.times, beat=a.beat, commit=_git("rev-parse", "--short", "HEAD"), dirty=bool(_git("status", "--porcelain")), model=model.name)

    sent = [0]
    got = [0]

    def outcome(o) -> None:
        got[0] += 1
        log("out", id=o.event.id, action=str(o.action), waited=round(o.waited, 3), into=o.into, reason=o.reason)

    desk = Desk(live, outcome, lambda s: log("trouble", text=s))
    began, stop = time.monotonic(), threading.Event()
    end = began + a.hours * 3600

    def until(t: float) -> bool:
        """等到 t。返回 False 表示到点收工了。"""
        return not stop.wait(max(0.0, min(t, end) - time.monotonic())) and time.monotonic() < end

    def talk(chats, start: float) -> None:
        for c in chats:
            if not until(start + c.ts):
                return
            t0, first = time.monotonic(), []
            try:
                answer = live.tell(c.text, time.time(), lambda _: first or first.append(time.monotonic() - t0))
            except Exception as err:
                log("trouble", text=f"对话失败：{err}")
                continue
            if live.engine.user_rules:  # 闲聊被听成改规则，要立刻撤掉，否则后面全是假漏报
                live.engine.set_user_rules((), time.time())
            log("chat", first=round(first[0], 3) if first else None, total=round(time.monotonic() - t0, 3), kind=answer.kind)

    def beat() -> None:
        me, server = psutil.Process(), psutil.Process(local.process.pid)
        dead = False
        while True:
            if not dead and (dead := local.process.poll() is not None):
                log("trouble", text=f"模型服务退出了，退出码 {local.process.returncode}")
            power = psutil.sensors_battery()
            log(
                "beat", sent=sent[0], got=got[0], waiting=len(desk._pending) + desk._inbox.qsize(), me=_usage(me), server=_usage(server),
                gpu=_gpu(), guests=_guests({me.pid, server.pid}), plugged=power.power_plugged if power else None,
            )  # fmt: skip
            if stop.wait(a.beat):
                return

    heart = threading.Thread(target=beat, daemon=True)
    heart.start()
    n = 0
    try:
        while time.monotonic() < end:
            for name in SPECS:
                seg, start = f"{n:03d}", time.monotonic()
                s = generate(name, "dev", 101 + n // len(SPECS)).compressed(a.times)
                log("segment", seg=seg, name=name)
                chatter = threading.Thread(target=talk, args=(s.chats, start), daemon=True)
                chatter.start()
                for e in s.events:
                    if not until(start + e.ts):
                        break
                    label = s.labels[e.id]
                    e = e.model_copy(update={"id": f"{seg}/{e.id}", "ts": time.time()})
                    # 急事编号要带上段号，否则下一轮的提醒会盖住这一轮的漏报
                    log("in", id=e.id, want=str(label.action), incident=label.incident and f"{seg}/{label.incident}")
                    desk.emit(e)
                    sent[0] += 1
                chatter.join()
                n += 1
                if time.monotonic() >= end:
                    break
    finally:
        desk.close()
        stop.set()
        heart.join(30)
        log("end", sent=sent[0], got=got[0])
        local.close()


def read(path: Path) -> list[dict]:
    """最后一行可能只写了一半，跳过；中间的坏行不放过。"""
    lines = path.read_text("utf-8").splitlines()
    out = []
    for n, line in enumerate(lines, 1):
        try:
            out.append(json.loads(line))
        except ValueError:
            if n < len(lines):
                raise ValueError(f"{path}:{n} 坏了") from None
    return out


def report(rows: list[dict], width: float = 3600.0) -> str:
    """按收到信号的时间分段统计。width 是每段多少秒。"""
    start = next(r for r in rows if r["k"] == "start")
    t0, last, done = start["t"], rows[-1]["t"], rows[-1]["k"] == "end"
    slot = lambda t: int((t - t0) // width)  # noqa: E731
    events = {r["id"]: r for r in rows if r["k"] == "in"}
    outs: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        if r["k"] == "out":
            outs[r["id"]].append(r)
    beats, chats = [r for r in rows if r["k"] == "beat"], [r for r in rows if r["k"] == "chat"]
    troubles = Counter(r["text"] for r in rows if r["k"] == "trouble")

    came: dict[str, dict] = {}  # 每件急事第一次出现
    alerts: dict[str, list[float]] = defaultdict(list)
    wrong = Counter()
    merged = bad = 0
    for i, e in events.items():
        if e["incident"]:
            came.setdefault(e["incident"], e)
        for o in outs[i][:1]:
            if o["into"]:
                merged += 1
                bad += e["incident"] is None or e["incident"] != events[o["into"]]["incident"]
            elif o["action"] == "notify":
                if e["incident"]:
                    alerts[e["incident"]].append(e["t"] + o["waited"])
                else:
                    wrong[slot(e["t"])] += 1
    ripe = last if done else last - 45  # 没跑完时，最后收到的可能还没判断
    lost = [i for i, e in events.items() if not outs[i] and e["t"] < ripe]
    twice = [i for i, o in outs.items() if len(o) > 1]
    stray = [i for i in outs if i not in events]

    step = start["beat"]
    gaps = [(a["t"], b["t"] - a["t"]) for a, b in zip(beats, beats[1:]) if b["t"] - a["t"] > step * 2.5]
    longest = max((b - a for a, b in zip([t0, *(t + g for t, g in gaps)], [*(t for t, _ in gaps), last])), default=0)

    num = lambda v, f="{:.1f}": "—" if v is None else f.format(v)  # noqa: E731
    out = [
        f"- 版本 {start['commit']}{'（有未提交的改动）' if start['dirty'] else ''}，模型 {start['model']}，{start['times']:g} 倍速",
        f"- {'跑完了' if done else '还没跑完，或中途断了'}：计划 {start['hours']:g} 小时，到现在 {(last - t0) / 3600:.2f} 小时，最长连续 {longest / 3600:.2f} 小时，心跳断档 {len(gaps)} 次"
        + "".join(f"（{time.strftime('%m-%d %H:%M', time.localtime(t))} 起 {g / 60:.0f} 分钟）" for t, g in gaps),
        f"- 信号 {len(events)} 条：没有结论 {len(lost)}，结论重复 {len(twice)}，来路不明 {len(stray)}；合并 {merged} 条，其中并错 {bad} 条",
        f"- 对话 {len(chats)} 句，其中没当成闲聊的 {sum(c['kind'] != 'chat' for c in chats)} 句",
        f"- 有别的程序在用模型服务的心跳 {sum(b['guests'] > 0 for b in beats)} 次，没插电的 {sum(b['plugged'] is False for b in beats)} 次",
        "- 出错提示：" + ("；".join(f"{t}（{n} 次）" for t, n in troubles.most_common(8)) or "无"),
        "",
        "| 时段 | 信号 | 急事漏报 | 误打扰 | 急事提醒 P95 / 最慢 | 超过 10 秒 | 对话首字 P50 / P95 | 本程序内存 | 模型服务内存 | 显存 | 线程 / 句柄 | 最长排队 |",
        "|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|",
    ]
    for h in range(slot(last) + 1):
        mine = {k: e for k, e in came.items() if slot(e["t"]) == h}
        delay = [min(alerts[k]) - e["t"] for k, e in mine.items() if k in alerts]
        first = [c["first"] for c in chats if slot(c["t"]) == h and c["first"] is not None]
        hb = [b for b in beats if slot(b["t"]) == h]
        mid = lambda f: num(percentile([v for b in hb if (v := f(b)) is not None], 0.5), "{:.0f}")  # noqa: E731
        out.append(
            f"| {h + 1} | {sum(slot(e['t']) == h for e in events.values())} | {len(mine) - len(delay)}/{len(mine)} | {wrong[h]} "
            f"| {num(percentile(delay, 0.95))} / {num(max(delay, default=None))} 秒 | {sum(d > 10 for d in delay)} "
            f"| {num(percentile(first, 0.5), '{:.2f}')} / {num(percentile(first, 0.95), '{:.2f}')} 秒 "
            f"| {mid(lambda b: b['me'].get('mb'))} MB | {mid(lambda b: b['server'].get('mb'))} MB | {mid(lambda b: b['gpu'][0] if b['gpu'] else None)} MB "
            f"| {mid(lambda b: b['me'].get('threads'))} / {mid(lambda b: b['me'].get('handles'))} | {max((b['waiting'] for b in hb), default=0)} |"
        )
    return "\n".join(out)


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(required=True)
    r = sub.add_parser("run")
    r.add_argument("out", type=Path)
    r.add_argument("--hours", type=float, default=24)
    r.add_argument("--times", type=float, default=1, help="压缩倍数，只在试脚本时用")
    r.add_argument("--beat", type=float, default=60, help="每隔多少秒记一次内存和显存")
    r.set_defaults(f=run)
    s = sub.add_parser("report")
    s.add_argument("out", type=Path)
    s.add_argument("--width", type=float, default=3600, help="每多少秒算一段")
    s.set_defaults(f=lambda a: print(report(read(a.out / "soak.jsonl"), a.width)))
    a = p.parse_args()
    a.f(a)


if __name__ == "__main__":
    main()
