"""节奏采集：只记信号什么时候来、从哪来、是哪一类、是否重复。

原文、标题、发送人、应用名都不落盘，也不存由它们算出来的哈希：短消息的哈希可以被猜出来。
是否重复在内存里比对，落盘的只有是或否。
落盘的每个字段都由 trace 和 _mark 重新写一遍，文字只能从固定的几个词里选。
"""

from __future__ import annotations

import argparse
import json
import os
import re
import threading
import time
from collections import Counter, defaultdict
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime
from itertools import accumulate
from pathlib import Path
from typing import Any

from ..events import Event

ACTIONS = ("start", "pause", "resume", "stop", "status", "delete")
FAMILIES = ("notifications", "system", "microphone")
TITLES = {"notifications": "电脑通知", "system": "系统状态", "microphone": "麦克风"}
SOURCES = frozenset({"im", "mail", "phone", "calendar", "voice", "screen", "system"})
KINDS = frozenset({"message", "notification", "reminder", "transcript", "window_changed", "metric", "alert", "presence"})
NAMES = {
    "im": "聊天", "mail": "邮件", "phone": "应用通知", "calendar": "日历", "voice": "有人说话", "screen": "切换应用", "system": "系统状态", "other": "其他",
}  # fmt: skip

BEAT = 60.0  # 每分钟记一次“还在采集”，没有它就分不清是没消息还是没在采集
WINDOW = 600.0  # 和规则层去重用同一个时间窗
_DAY = re.compile(r"\d{4}-\d\d-\d\d\.jsonl")

NOTICE = """要记录的：每条信号的到达时间、来源（例如聊天、邮件）、类别（例如消息、告警）、10 分钟内是否重复（只记是或否），还有采集是否正常。
不记录的：内容、标题、发送人、群名、应用名、网址、窗口标题。
程序要读到通知才知道它来了，内容只在内存里经过，不写硬盘、不上网、不给大模型。
为了比对是否重复，内存里会留 10 分钟的指纹，不写硬盘，暂停或关掉就清空。
记录只在这台电脑上：{folder}
从这些时间能看出你什么时候在用电脑，所以原始记录也不要发给别人。随时可以暂停或全部删除。
这次要接：{sources}"""
MIC_NOTICE = "麦克风：只按音量判断有没有人说话，不转文字，也不存录音。身边的人说话也会被记下时间，请先告诉他们。"


class Busy(RuntimeError):
    pass


def known(value: str, words: frozenset[str]) -> str:
    """不在固定词表里的一律写成 other，信号源就算填错了字段也漏不出原文。"""
    return value if value in words else "other"


def trace(e: Event, repeat: bool | None = None) -> dict[str, Any]:
    """一条信号落盘的全部内容。repeat 为 None 表示没法知道，不写这一项。"""
    row = {"t": round(float(e.ts), 1), "source": known(e.source, SOURCES), "kind": known(e.kind, KINDS)}
    return row if repeat is None else row | {"repeat": bool(repeat)}


class Repeats:
    """10 分钟内有没有来过一模一样的，算法和规则层去重相同。指纹只在内存里。"""

    def __init__(self) -> None:
        self._first: dict[str, float] = {}

    def __call__(self, e: Event) -> bool | None:
        if e.source == "voice":  # 没有转文字，不知道说的是不是同一句
            return None
        self._first = {k: t for k, t in self._first.items() if e.ts - t < WINDOW}  # 从第一次出现算起
        if e.dedup_key in self._first:
            return True
        self._first[e.dedup_key] = e.ts
        return False

    def forget(self) -> None:
        self._first.clear()


def _mark(mark: str, now: float, on: Sequence[str]) -> dict[str, Any]:
    return {"t": round(now, 1), "mark": mark, "on": [n for n in FAMILIES if n in on]}


class Store:
    """记录文件夹。每天一个文件；暂停和停止用标记文件传话，这样在别的窗口也能控制。"""

    def __init__(self, folder: Path):
        self.folder = Path(folder)
        self._paused, self._stop, self._lock, self._consent = (self.folder / n for n in ("paused", "stop", "lock", "consent.json"))

    def days(self) -> list[Path]:
        return sorted(p for p in self.folder.glob("*.jsonl") if _DAY.fullmatch(p.name))

    def append(self, row: dict[str, Any], now: float) -> None:
        # 写完就关，删除时不会被占用，断电最多坏最后一行
        with (self.folder / f"{datetime.fromtimestamp(now):%Y-%m-%d}.jsonl").open("a", encoding="utf-8", newline="\n") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    def pause(self, until: float | None = None) -> None:
        self.folder.mkdir(parents=True, exist_ok=True)
        self._paused.write_text("" if until is None else str(until), "utf-8")

    def resume(self) -> None:
        for left in reversed(range(20)):
            try:
                return self._paused.unlink(missing_ok=True)
            except PermissionError:  # 采集程序正好在读，等它读完
                if not left:
                    raise
                time.sleep(0.05)

    def paused(self, now: float) -> bool:
        try:
            until = self._paused.read_text("utf-8")
        except FileNotFoundError:
            return False
        except PermissionError:  # 正好在写
            return True
        if until and now >= float(until):
            self.resume()
            return False
        return True

    def stopping(self) -> bool:
        return self._stop.exists()

    @contextmanager
    def hold(self, wait: float = 0.5) -> Iterator[None]:
        """同一时间只有一个程序能拿到。程序崩溃时系统会自动放开。"""
        self.folder.mkdir(parents=True, exist_ok=True)
        end = time.monotonic() + wait
        with self._lock.open("a+b") as f:
            while not _grab(f):
                if time.monotonic() >= end:
                    raise Busy("已经有一个采集在运行")
                time.sleep(0.05)
            try:
                yield
            finally:
                _release(f)

    def running(self) -> bool:
        if not self._lock.exists():
            return False
        try:
            with self.hold(0):
                return False
        except Busy:
            return True

    def stop(self, wait: float = 15.0) -> None:
        """让正在跑的采集停下，等它真的停了才返回。"""
        if not self.running():
            return
        self._stop.touch()
        with self.hold(wait):
            self._stop.unlink(missing_ok=True)

    def delete(self, wait: float = 15.0) -> int:
        """先停下采集再删，免得删完又写出新的。只删自己写的文件，返回删了几天的记录。"""
        if not self.folder.exists():
            return 0
        self._stop.touch()
        with self.hold(wait):
            days = self.days()
            for p in (*days, self._paused, self._consent, self._stop):
                p.unlink(missing_ok=True)
        self._lock.unlink(missing_ok=True)
        try:
            self.folder.rmdir()
        except OSError:  # 里面还有别人的东西，不动
            pass
        return len(days)

    def agreed(self) -> set[str]:
        try:
            return set(json.loads(self._consent.read_text("utf-8"))["sources"])
        except (FileNotFoundError, ValueError, KeyError):
            return set()

    def agree(self, sources: Sequence[str]) -> None:
        self.folder.mkdir(parents=True, exist_ok=True)
        self._consent.write_text(json.dumps({"sources": sorted(self.agreed() | set(sources))}), "utf-8")


if os.name == "nt":
    import msvcrt

    def _grab(f: Any) -> bool:
        f.seek(0)
        try:
            msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError:
            return False
        return True

    def _release(f: Any) -> None:
        f.seek(0)
        msvcrt.locking(f.fileno(), msvcrt.LK_UNLCK, 1)

else:
    import fcntl

    def _grab(f: Any) -> bool:
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            return False
        return True

    def _release(f: Any) -> None:
        fcntl.flock(f, fcntl.LOCK_UN)


class Recorder:
    def __init__(self, store: Store, sources: dict[str, Any], say: Callable[[str], None] = print, *, beat: float = BEAT, poll: float = 0.5):
        """sources 的键是 FAMILIES 里的名字，值是信号源（见 desk.Source）。"""
        self.store, self.sources, self.say, self.beat, self.poll = store, sources, say, beat, poll
        self.ready = threading.Event()  # 已经开始，可以听停止的标记了
        self._write = threading.Lock()
        self._repeats = Repeats()
        self._live: dict[str, tuple[threading.Thread, threading.Event]] = {}
        self._broken: set[str] = set()

    def run(self) -> None:
        """一直跑到收到停止的标记。"""
        with self.store.hold():
            self.store._stop.unlink(missing_ok=True)
            on, due = False, 0.0
            try:
                while not self.store.stopping():
                    now = time.time()
                    if self.store.paused(now):
                        if on:
                            self._halt("pause")
                            on = False
                    elif not on or time.monotonic() >= due:
                        self._attach()  # 断掉的信号源也在这里重新接
                        self._put(_mark("alive" if on else "start", now, [n for n in self._live if n not in self._broken]))
                        on, due = True, time.monotonic() + self.beat
                    self.ready.set()
                    time.sleep(self.poll)
            finally:
                if on:
                    self._halt("stop")

    def _put(self, row: dict[str, Any], stop: threading.Event | None = None) -> None:
        with self._write:  # 暂停之后才送到的不记
            if stop is None or not stop.is_set():
                self.store.append(row, time.time())

    def _signal(self, e: Event, stop: threading.Event) -> None:
        with self._write:
            if not stop.is_set():
                self.store.append(trace(e, self._repeats(e)), time.time())

    def _attach(self) -> None:
        for name, source in self.sources.items():
            if name in self._live and self._live[name][0].is_alive():
                self._broken.discard(name)  # 重新接上后撑过了一次心跳
                continue
            stop = threading.Event()
            t = threading.Thread(target=self._work, args=(name, source, stop), daemon=True)
            self._live[name] = t, stop
            t.start()

    def _work(self, name: str, source: Any, stop: threading.Event) -> None:
        try:
            source.run(lambda e: self._signal(e, stop), stop)
            why = "自己退出了"
        except Exception as err:  # 错误文字里可能带着原文，只显示，不落盘
            why = str(err)
        if stop.is_set():
            return
        if name not in self._broken:  # 重试又失败的不再报
            self._broken.add(name)
            self.say(f"！{TITLES[name]}断了，会每分钟重试一次：{why}")
            self._put(_mark("lost", time.time(), [name]), stop)

    def _halt(self, mark: str) -> None:
        with self._write:
            for _, stop in self._live.values():
                stop.set()
            self._repeats.forget()
        for t, _ in self._live.values():
            t.join(5)
        self._live.clear()
        self._broken.clear()
        self._put(_mark(mark, time.time(), []))


@dataclass
class Summary:
    bad_lines: int = 0
    hours: dict[str, float] = field(default_factory=lambda: defaultdict(float))  # 日期 → 采集了几小时
    family_hours: dict[str, float] = field(default_factory=lambda: defaultdict(float))
    daily: Counter[str] = field(default_factory=Counter)  # 日期 → 条数，不含定时读数
    counts: Counter[tuple[str, str]] = field(default_factory=Counter)
    busiest: int = 0  # 最忙的一分钟来了几条。这个和下面的间隔只算通知和语音，不算切换应用和系统状态
    gaps: list[float] = field(default_factory=list)  # 相邻两条隔多久，不跨越没在采集的时段
    lost: Counter[str] = field(default_factory=Counter)
    compared: int = 0  # 比对过是否重复的通知
    repeats: int = 0


def summarize(store: Store, beat: float = BEAT) -> Summary:
    s = Summary()
    minutes: Counter[int] = Counter()
    last: float | None = None  # 上一次确认还在采集的时间；None 表示没在采集
    up: list[str] = []
    before: float | None = None  # 上一条信号的时间
    for path in store.days():
        for line in path.read_text("utf-8", errors="replace").splitlines():
            try:
                row = json.loads(line)
                t = float(row["t"])
                mark, on = row.get("mark"), row.get("on", [])
                pair = None if mark else (row["source"], row["kind"])
            except (ValueError, KeyError, TypeError, AttributeError):  # 断电时最后一行可能写了一半
                s.bad_lines += 1
                continue
            day = f"{datetime.fromtimestamp(t):%Y-%m-%d}"
            if mark == "lost":
                s.lost.update(on)
                up = [n for n in up if n not in on]
            elif mark:
                if last is not None and mark != "start" and 0 <= t - last <= beat * 2.5:  # 隔得更久说明电脑睡着了
                    s.hours[day] += (t - last) / 3600
                    for n in up:
                        s.family_hours[n] += (t - last) / 3600
                else:
                    before = None
                last, up = (t, on) if mark in ("start", "alive") else (None, [])
            else:
                s.counts[pair] += 1
                if pair[1] == "metric":  # 自己定时读的，不是到达的信号
                    continue
                s.daily[day] += 1
                if pair[0] in ("screen", "system"):
                    continue
                if isinstance(row.get("repeat"), bool):
                    s.compared += 1
                    s.repeats += row["repeat"]
                minutes[int(t // 60)] += 1
                if before is not None and t >= before:
                    s.gaps.append(t - before)
                before = t
    s.busiest = max(minutes.values(), default=0)
    return s


def report(s: Summary) -> str:
    from ..metrics import percentile
    from ..scenarios import burstiness

    total = sum(s.daily.values())
    if not s.hours and not total:
        return "还没有记录。"
    days = sorted(s.hours.keys() | s.daily.keys())
    weekend = sum(datetime.fromisoformat(d).weekday() >= 5 for d in days)
    out = [f"共 {len(days)} 天（周末 {weekend} 天），采集 {sum(s.hours.values()):.1f} 小时，收到 {total} 条信号。", ""]
    out += [f"  {d}  {s.hours.get(d, 0):5.1f} 小时  {s.daily.get(d, 0):5d} 条" for d in days] + [""]
    by_source: Counter[str] = Counter()
    for (source, kind), n in s.counts.items():
        by_source[source] += n if kind != "metric" else 0
    out.append("来源：" + "，".join(f"{NAMES.get(k, '其他')} {n}" for k, n in by_source.most_common() if n))
    if len(s.gaps) >= 2:
        b = burstiness(list(accumulate(s.gaps, initial=0.0)))
        out.append(f"只看通知和语音：最忙的一分钟 {s.busiest} 条；相邻两条的间隔，中位数 {percentile(s.gaps, 0.5):.0f} 秒；扎堆程度 B={b:.2f}（1 最扎堆）")
    if s.compared:
        out.append(f"通知里有 {s.repeats}/{s.compared} 条是 10 分钟内重复的（{s.repeats / s.compared:.0%}）")
    if s.lost:
        out.append("中途断过：" + "，".join(f"{TITLES.get(k, k)} {n} 次" for k, n in s.lost.items()))
    if s.bad_lines:
        out.append(f"有 {s.bad_lines} 行没写完整，已跳过。")
    return "\n".join(out)


def _source(name: str, mic: str) -> Any:
    if name == "notifications":
        from ..sources.notifications import Notifications

        return Notifications()
    if name == "system":
        from ..sources.system import System

        return System()
    from ..sources.microphone import Microphone

    return Microphone(lambda samples: "有人说话", mic)  # 不识别，给一句固定的话


def ask_consent(store: Store, sources: Sequence[str], ask: Callable[[str], str], say: Callable[[str], None]) -> bool:
    """没同意过的信号源要先问。以后多加一种，会再问一次。"""
    if set(sources) <= store.agreed():
        return True
    say(NOTICE.format(folder=store.folder, sources="、".join(TITLES[n] for n in sources)))
    if "microphone" in sources:
        say(MIC_NOTICE)
    try:
        answer = ask("输入“同意”开始，输入别的就退出：").strip()
    except EOFError:
        answer = ""
    if answer != "同意":
        return False
    store.agree(sources)
    return True


def _confirm_delete(store: Store, ask: Callable[[str], str], say: Callable[[str], None]) -> bool:
    try:
        answer = ask(f"要删掉 {len(store.days())} 天的记录，删了找不回来。输入“删除”确认：").strip()
    except EOFError:
        answer = ""
    if answer != "删除":
        say("没有删除。")
        return False
    say(f"已停止采集，删掉了 {store.delete()} 天的记录。")
    return True


def _state(store: Store) -> str:
    if not store.running():
        return "现在没有在采集。"
    return "采集暂停中。" if store.paused(time.time()) else "正在采集。"


def _show(store: Store, say: Callable[[str], None]) -> None:
    say(f"{_state(store)}\n{report(summarize(store))}")
    if days := store.days():
        say(f"\n原始记录在 {store.folder}，最后三行是：")
        for line in days[-1].read_text("utf-8", errors="replace").splitlines()[-3:]:
            say(f"  {line}")


def main(a: argparse.Namespace, ask: Callable[[str], str] = input, make: Callable[[str, str], Any] = _source) -> None:
    try:
        _main(a, ask, make)
    except Busy:
        raise SystemExit("采集程序没有及时停下，这一步没做完。关掉采集窗口再试一次。") from None


def _main(a: argparse.Namespace, ask: Callable[[str], str], make: Callable[[str, str], Any]) -> None:
    store = Store(a.dir)
    say = lambda s: print(s, flush=True)  # noqa: E731
    if a.action == "status":
        return _show(store, say)
    if a.action in ("pause", "resume", "stop") and not store.running():
        return say("现在没有在采集。")
    if a.action == "pause":
        store.pause(time.time() + a.minutes * 60 if a.minutes else None)
        return say(f"已暂停，{a.minutes:g} 分钟后自动继续。" if a.minutes else "已暂停。")
    if a.action == "resume":
        store.resume()
        return say("继续采集。")
    if a.action == "stop":
        store.stop()
        return say("已停止。记录还在。")
    if a.action == "delete":
        _confirm_delete(store, ask, say)
        return

    if store.running():
        raise SystemExit("已经有一个采集在运行。")
    names = list(dict.fromkeys(a.source))
    if not ask_consent(store, names, ask, say):
        return say("没有开始，什么都没记。")
    store.resume()
    failed: list[BaseException] = []
    leaving = threading.Event()
    recorder = Recorder(store, {n: make(n, a.mic) for n in names}, say)

    def work() -> None:
        try:
            recorder.run()
        except BaseException as err:  # 例如硬盘满了。线程里的错误要带回来告诉用户
            failed.append(err)
        if not leaving.is_set():
            say("采集已经停了，按回车关闭。")

    t = threading.Thread(target=work, daemon=True)
    t.start()
    while t.is_alive() and not recorder.ready.wait(0.05):  # 没准备好就叫停，会叫不住
        pass
    say("开始记录。把这个窗口最小化就行，关掉窗口就停止。\n可以输入：暂停、继续、查看、删除、退出。")
    try:
        while t.is_alive():
            match ask("").strip():
                case "暂停":
                    store.pause()
                    say("已暂停。")
                case "继续":
                    store.resume()
                    say("继续采集。")
                case "查看":
                    _show(store, say)
                case "删除":
                    leaving.set()
                    if _confirm_delete(store, ask, say):
                        break
                    leaving.clear()
                case "退出":
                    break
                case "":
                    pass
                case _:
                    say("没听懂。可以输入：暂停、继续、查看、删除、退出。")
    except EOFError:  # 没有键盘可读，就等别的窗口叫停
        while t.is_alive():
            t.join(1)
    except KeyboardInterrupt:
        pass
    leaving.set()
    if t.is_alive():
        store.stop()
    t.join(5)
    if failed:
        raise SystemExit(f"采集停了：{failed[0]}")
    say("已停止。")
