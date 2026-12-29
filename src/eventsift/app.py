"""桌面界面的后端：本机网页服务加一个 Edge 应用窗口，不需要另装东西。

页面里有真实消息，还能改规则，所以只监听本机，并且每次启动换一个令牌；别的网页拿不到，也发不进来。
"""

from __future__ import annotations

import json
import os
import queue
import secrets
import shutil
import subprocess
import threading
import time
from collections import OrderedDict, deque
from collections.abc import Callable
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib.resources import files
from pathlib import Path
from typing import Any

import httpx

from .classifier import Classifier
from .desk import Desk, Outcome
from .embed import models
from .events import Action, Event
from .live import Live
from .models import Interrupted, OpenAICompatible, Reply
from .realeval import LABELS
from .realeval.review import Review
from .rulechat import SOURCES, describe
from .rules import Rule, RuleEngine, default_rules
from .taste import FILE as TASTE
from .taste import Taste

FAMILY = {"voice": "microphone", "system": "system", "screen": "system"}  # 其余都算通知
_FILES = {"/": ("index.html", "text/html"), "/app.css": ("app.css", "text/css"), "/app.js": ("app.js", "text/javascript"), "/icon.svg": ("icon.svg", "image/svg+xml")}


def family(e: Event) -> str:
    if e.attrs.get("device") == "phone":
        return "phone"
    return FAMILY.get(e.source, "notifications")


def item(e: Event) -> dict[str, Any]:
    return {"id": e.id, "source": e.source, "who": e.sender or e.channel, "where": e.channel if e.channel != e.sender else "", "text": e.summary, "ts": e.ts}


def span(r: Rule, now: float) -> str:
    """期限的短写法，例如“18:00–明天 06:00”。一直有效时为空。"""

    def at(ts: float) -> str:
        t = datetime.fromtimestamp(ts)
        days = (t.date() - datetime.fromtimestamp(now).date()).days
        return {0: "", 1: "明天 "}.get(days, f"{t.month}/{t.day} ") + f"{t:%H:%M}"

    if r.daily:
        a, b = r.daily
        return f"每天 {a // 60:02d}:{a % 60:02d}–{b // 60:02d}:{b % 60:02d}"
    start, end = at(r.starts_at) if r.starts_at and r.starts_at > now else "", at(r.expires_at) if r.expires_at else ""
    return f"{start}–{end}" if start and end else f"{start} 起" if start else f"至 {end}" if end else ""


def chip(group: list[Rule], now: float) -> dict[str, Any]:
    """一组规则在界面上是一个小标签。"""
    r = group[0]
    kind = "only" if len(group) > 1 else "mute" if r.mode == "cap" else r.action.value
    label = "、".join([*(SOURCES.get(s, s) for s in r.sources), *r.who, *r.about[: 3 if r.about else 0]]) or "全部"
    if r.exclude:
        label += f"（除{'、'.join(r.exclude)}）"
    return {
        "id": r.id.rsplit("-", 1)[0],
        "kind": kind,
        "label": label,
        "when": span(r, now),
        "until": r.expires_at,
        "urgent_ok": group[-1].urgent_ok,
        "said": r.said,
        "detail": [describe(x, now, rest=n > 0) for n, x in enumerate(group)],
    }


class _Watched:
    """包一层大模型，好让界面知道它是不是还活着。"""

    simulated = False

    @property
    def local(self) -> bool:
        return getattr(self.model, "local", True)

    @property
    def interactive(self) -> bool:
        return getattr(self.model, "interactive", False)

    def __init__(self, model: OpenAICompatible, tell: Callable[[str], None]):
        self.model, self.tell, self.name = model, tell, model.name

    def chat(self, *a: Any, **kw: Any) -> Reply:
        try:
            r = self.model.chat(*a, **kw)
        except Interrupted:  # 是我们自己断开的，模型没坏
            raise
        except Exception:
            self.tell("error")
            raise
        self.tell("ready")
        return r


class App:
    def __init__(self, make_source: Callable[[str, App], Any], classifier: Callable[[], Classifier], rules_path: Path | None, on: list[str], demo: Any = None, labels: Path | None = LABELS, taste: Path | None = TASTE):
        self._make, self._load_classifier, self.demo = make_source, classifier, demo
        self._clients: list[queue.Queue[str]] = []
        self._lock = threading.Lock()
        self.alerts: deque[dict] = deque(maxlen=50)
        self.digest: deque[dict] = deque(maxlen=200)
        self.sources = {n: {"state": "off", "note": ""} for n in ("notifications", "phone", "microphone", "system")}
        self.pairing: dict[str, Any] | None = None  # 正等着手机来配对
        self._phone: Any = None
        self.model_state = "loading"
        self.flash: Callable[[], None] = lambda: None
        self.review = Review(None if demo else labels)  # 演示的不算数，不写盘
        self.live = Live(None, RuleEngine(default_rules()), None, rules_path)
        self.live.taste = Taste(None if demo else taste)
        self._recent: OrderedDict[str, Event] = OrderedDict()  # 界面上还看得到的，给反馈用
        self.busy = ""  # 正在演示或全屏：提醒照弹，但不显示内容
        self.desk: Desk | None = None
        self._stops: dict[str, Callable[[], None]] = {}
        self._first = on
        self._level_at = 0.0
        self.ever_seen, self.empty_since = False, time.monotonic()

    # -- 启动和关闭 --
    def start(self, model: Callable[[], OpenAICompatible | None]) -> None:
        """界面先出来，分类器和大模型在后台准备。"""
        threading.Thread(target=self._prepare, daemon=True).start()
        threading.Thread(target=self._connect, args=(model,), daemon=True).start()

    def _prepare(self) -> None:
        try:
            self.live.classifier = self._load_classifier()
        except FileNotFoundError as err:
            self.trouble(str(err))
            while self.model_state == "loading":
                time.sleep(0.2)
            if self.live.model is None:  # 谁也判断不了，硬接上只会每条都弹
                for n in self.sources:
                    self._set_source(n, "error", "缺少分类器和大模型，没法判断急不急")
                return
        self.desk = Desk(self.live, self._outcome, self.trouble, model_coming=lambda: self.model_state == "loading")
        if self.demo:
            for n in self.sources:
                self._set_source(n, "off" if n == "phone" else "on")
            self.desk.attach(_Tapped(self.demo, self))
        else:
            for n in self._first:
                self.toggle(n, True)

    def _connect(self, make: Callable[[], OpenAICompatible | None]) -> None:
        try:
            m = make()
        except Exception as err:
            self.trouble(f"大模型没有启动：{err}")
            m = None
        if m:
            self.live.model = self.live.rules.model = _Watched(m, self._model)
        self._model("ready" if m else "none")
        if getattr(m, "interactive", False):
            try:
                self.live.warm_up()
            except Exception:  # 预热只为第一句话快一点，出错时 _Watched 已经让图标变了
                pass

    def close(self) -> None:
        if self.desk:
            self.desk.close()
        self.review.close()

    # -- 发给界面 --
    def send(self, kind: str, **data: Any) -> None:
        line = f"data: {json.dumps({'type': kind, **data}, ensure_ascii=False)}\n\n"
        with self._lock:
            self._push(line)

    def _push(self, line: str) -> None:
        for q in list(self._clients):
            try:
                q.put_nowait(line)
            except queue.Full:  # 页面太久没来取，断开它，重连时会拿到完整的现状。绝不能让它拖住提醒
                self._clients.remove(q)
                q.get_nowait()
                q.put_nowait("")

    def join(self) -> queue.Queue[str]:
        q: queue.Queue[str] = queue.Queue(1000)
        rules = self.rules()
        with self._lock:  # 现状和之后的变化要接得上，中间不能漏
            now = {"alerts": list(self.alerts), "digest": list(self.digest), "sources": self.sources, "model": self.model_state, "rules": rules, "pair": self.pairing, "demo": bool(self.demo), "review": len(self.review) > 0, "busy": self.busy}
            q.put(f"data: {json.dumps({'type': 'hello', **now}, ensure_ascii=False)}\n\n")
            self._clients.append(q)
            self.ever_seen = True
        return q

    def leave(self, q: queue.Queue[str]) -> None:
        with self._lock:
            if q in self._clients:
                self._clients.remove(q)
            self.empty_since = time.monotonic()

    @property
    def abandoned(self) -> bool:
        """窗口关了几秒没回来。刷新页面不算。"""
        with self._lock:
            return not self._clients and time.monotonic() - self.empty_since > (15 if self.ever_seen else 60)

    def trouble(self, text: str) -> None:
        self.send("trouble", text=text)

    def rules(self) -> list[dict]:
        now = time.time()
        return [chip(g, now) for g in self.live.my_rules(now)]

    def _model(self, state: str) -> None:
        if state != self.model_state:
            self.model_state = state
            self.send("model", state=state)

    # -- 信号 --
    def arrived(self, e: Event) -> None:
        self.send("in", id=e.id, family=family(e))
        if e.kind == "presence" and e.source == "screen":
            self._occupy(str(e.attrs.get("busy", "")))

    def _occupy(self, busy: str) -> None:
        if busy != self.busy:
            self.busy = busy
            self.send("busy", what=busy)

    def _outcome(self, o: Outcome) -> None:
        self.review.add(o.event, o.action, o.into)
        row = item(o.event) if o.action in (Action.NOTIFY, Action.DIGEST) else None
        if row:
            with self._lock:
                self._recent[o.event.id] = o.event
                while len(self._recent) > 300:
                    self._recent.popitem(last=False)
        if o.into:
            with self._lock:
                if first := next((x for x in self.alerts if x["id"] == o.into), None):
                    first.setdefault("more", []).append(row)
                else:  # 那条已经划掉了，不再打扰，但也别让这条悄悄没了
                    self.digest.appendleft(row)
                self._push(f"data: {json.dumps({'type': 'out', 'id': o.event.id, 'family': family(o.event), 'action': 'merge' if first else 'digest', 'into': o.into, 'item': row}, ensure_ascii=False)}\n\n")
            return
        with self._lock:
            if row:
                (self.alerts if o.action is Action.NOTIFY else self.digest).appendleft(row)
            self._push(f"data: {json.dumps({'type': 'out', 'id': o.event.id, 'family': family(o.event), 'action': o.action, 'item': row}, ensure_ascii=False)}\n\n")
        if o.action is Action.NOTIFY:
            self.flash()

    def level(self, v: float) -> None:
        now = time.monotonic()
        if now - self._level_at > 0.06:
            self._level_at = now
            self.send("level", value=round(min(1.0, v / 3000), 3))

    def _set_source(self, name: str, state: str, note: str = "") -> None:
        self.sources = {**self.sources, name: {"state": state, "note": note}}
        self.send("source", name=name, state=state, note=note)
        if name == "phone" and state in ("off", "error") and self.pairing:
            self._pair(None)

    # -- 配对手机 --
    def _pair(self, card: dict[str, Any] | None) -> None:
        self.pairing = card
        self.send("pair", card=card)

    def _ready_phone(self, source: Any) -> None:
        """接上之前：配对过就报一下电脑地址，没配对过就直接给配对码。"""
        from .sources.phone import addresses

        self._phone = source
        source.on_paired = self._paired
        if names := source.names():
            self.send("phone", names=names, at=addresses())
        else:
            self._new_code(source)

    def _new_code(self, source: Any) -> None:
        from .sources.phone import CODE_SECONDS, addresses

        card = {"code": source.new_code(), "at": addresses(), "until": time.time() + CODE_SECONDS}
        self._pair(card)

        def expire() -> None:
            if self.pairing is not card:
                return
            self._pair(None)
            if self._phone is source and not source.names():  # 一台都没配上，没必要继续开着端口
                self.toggle("phone", False)

        t = threading.Timer(CODE_SECONDS, expire)
        t.daemon = True
        t.start()

    def _paired(self, name: str) -> None:
        self._pair(None)
        self._set_source("phone", "on")
        self.send("paired", name=name)

    # -- 界面发来的 --
    def toggle(self, name: str, on: bool) -> None:
        if name not in self.sources or self.desk is None:
            return
        if self.demo:
            self._set_source(name, "on" if on else "off")
            return
        if stop := self._stops.pop(name, None):
            stop()
            if name == "system":  # 不再知道是不是在演示了
                self._occupy("")
        if not on:
            self._set_source(name, "off")
            return
        self._set_source(name, "starting")

        def begin() -> None:  # 麦克风要先载入识别模型，不能让页面干等
            try:
                source = self._make(name, self)
                if name == "phone":
                    self._ready_phone(source)
            except Exception as err:
                self._set_source(name, "error", str(err))
                return
            self._stops[name] = self.desk.attach(_Tapped(source, self, name))

        threading.Thread(target=begin, daemon=True).start()

    def say(self, text: str, turn: str = "") -> dict[str, Any]:
        """turn 是页面给这句话编的号，边答边推给它。"""
        said: list[str] = []

        def show(piece: str) -> None:
            said.append(piece)
            self.send("say", turn=turn, text="".join(said).lstrip())

        if self.live.model is None:
            return {"kind": "error", "text": "大模型未连接"}
        try:
            a = self.live.tell(text, time.time(), show if turn else None)
        except Exception as err:
            return {"kind": "error", "text": f"大模型没有回应，规则没变。{err}"[:120]}
        rules = self.rules()
        if a.changed:
            self.send("rules", rules=rules)
        out: dict[str, Any] = {"kind": a.kind, "text": a.text}
        if a.rules:
            new = a.rules[0].id.rsplit("-", 1)[0]
            peek = lambda es: {"count": len(es), "last": [{"who": e.sender or e.channel, "text": e.summary} for e in es[-2:]]}  # noqa: E731
            out |= {"new": new, "less": peek(a.less), "more": peek(a.more), "unseen": a.unseen}
        return out

    def act(self, path: str, data: dict[str, Any]) -> dict[str, Any] | None:
        now = time.time()
        if path == "/say":
            return self.say(str(data.get("text", ""))[:300], str(data.get("turn", ""))[:40])
        if path == "/source":
            self.toggle(str(data.get("name")), bool(data.get("on")))
        elif path == "/pair":  # 再加一台手机
            if self.sources["phone"]["state"] == "on":
                self._new_code(self._phone)
        elif path == "/taste":
            return self.learn(str(data.get("id")), bool(data.get("alert")))
        elif path == "/taste/undo":
            self.live.taste.undo()
        elif path == "/undo":
            self.live.undo(now)
            self.send("rules", rules=self.rules())
        elif path == "/forget":
            self.live.forget(str(data.get("id")), now)
            self.send("rules", rules=self.rules())
        elif path == "/done":  # 处理完的提醒或汇总；不给编号就是整个列表
            ids = data.get("ids")
            with self._lock:
                for name in ("alerts", "digest"):
                    if data.get("list") == name:
                        old = getattr(self, name)
                        setattr(self, name, deque((x for x in old if ids is not None and x["id"] not in ids), old.maxlen))
        elif path == "/review":
            return self.start_review()
        elif path == "/review/answer":
            wants = data.get("wants")
            self.review.answer({str(k): str(v) for k, v in wants.items()} if isinstance(wants, dict) else {})
        elif path == "/review/finish":
            never = data.get("never")
            t = self.review.finish({str(k): v for k, v in never.items() if isinstance(v, int)} if isinstance(never, dict) else {})
            return {"right": t.alerts - t.wrong_alerts, "wrong": t.wrong_alerts, "missed": t.missed}
        else:
            return None
        return {}

    def learn(self, id: str, alert: bool) -> dict[str, Any]:
        """以后同一个人发来的同类消息，要提醒还是不用提醒。"""
        with self._lock:
            e = self._recent.get(id)
        trait = getattr(self.live.classifier, "trait", None)
        if e is None or trait is None:
            return {"error": "这条记不住了" if trait else "分类器还没准备好，暂时学不了"}
        self.live.taste.vote(e, Action.NOTIFY if alert else Action.DIGEST, trait)
        return {"who": e.sender or e.channel}

    def start_review(self) -> dict[str, Any]:
        m = self.live.model
        if m is not None and not getattr(m, "local", True):
            return {"error": "现在连着网上的模型，标注只能配本机模型用"}
        return {"items": [item(e) for e in self.review.start()]}


class _Tapped:
    """在信号源和调度台中间搭一下，让界面看到信号进来，也看到信号源断没断。"""

    def __init__(self, source: Any, app: App, name: str = ""):
        self.source, self.app, self.name, self.title = source, app, name, source.title

    def run(self, emit: Callable[[Event], None], stop: threading.Event) -> None:
        def tap(e: Event) -> None:
            if not self.name and self.app.sources[family(e)]["state"] != "on":
                return  # 演示时关掉了这一类
            self.app.arrived(e)
            emit(e)

        if self.name:
            self.app._set_source(self.name, "starting" if self.name == "phone" and self.app.pairing else "on")
        try:
            self.source.run(tap, stop)
        except Exception as err:
            if self.name and not stop.is_set():
                self.app._set_source(self.name, "error", str(err))


# ---- 网页服务 ----
def serve(app: App, port: int = 0) -> tuple[ThreadingHTTPServer, str]:
    """返回服务和带令牌的网址。"""
    token = secrets.token_urlsafe(24)

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *a: object) -> None: ...

        def _allowed(self) -> bool:
            host = f"127.0.0.1:{self.server.server_port}"
            if self.headers.get("Host") != host:  # 防止别的域名解析到本机来读
                return False
            if self.command == "POST" and self.headers.get("Origin") != f"http://{host}":
                return False
            cookies = dict(c.strip().split("=", 1) for c in self.headers.get("Cookie", "").split(";") if "=" in c)
            return secrets.compare_digest(cookies.get(f"eventsift{self.server.server_port}", ""), token)

        def _reply(self, code: int, body: bytes = b"", kind: str = "text/plain", **headers: str) -> None:
            self.send_response(code)
            for k, v in {"Content-Type": f"{kind}; charset=utf-8", "Content-Length": str(len(body)), "Cache-Control": "no-store", "X-Content-Type-Options": "nosniff", "Referrer-Policy": "no-referrer", "Content-Security-Policy": "default-src 'self'; frame-ancestors 'none'", **{k.replace("_", "-"): v for k, v in headers.items()}}.items():  # fmt: skip
                self.send_header(k, v)
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            if secrets.compare_digest(self.path.encode(), f"/?k={token}".encode()) and self.headers.get("Host") == f"127.0.0.1:{self.server.server_port}":
                self._reply(303, Location="/", Set_Cookie=f"eventsift{self.server.server_port}={token}; HttpOnly; SameSite=Strict; Path=/")
            elif not self._allowed():
                self._reply(403)
            elif self.path == "/events":
                self._events()
            elif self.path in _FILES:
                name, kind = _FILES[self.path]
                self._reply(200, files("eventsift").joinpath("ui", name).read_bytes(), kind)
            else:
                self._reply(404)

        def do_POST(self) -> None:
            size = self.headers.get("Content-Length", "0")
            body = self.rfile.read(min(int(size), 100_000)) if size.isdigit() else b""  # 先读完再回，否则对方可能收不到回答
            if not self._allowed():
                self._reply(403)
                return
            try:
                data = json.loads(body or b"{}")
                if not isinstance(data, dict):
                    raise ValueError
            except ValueError:
                self._reply(400)
                return
            got = app.act(self.path, data)
            self._reply(404 if got is None else 200, json.dumps(got, ensure_ascii=False).encode(), "application/json")

        def _events(self) -> None:
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            q = app.join()
            try:
                while True:
                    try:
                        line = q.get(timeout=2)
                    except queue.Empty:
                        line = ": 还在\n\n"  # 顺便发现窗口已经关了
                    if not line:
                        return
                    self.wfile.write(line.encode())
                    self.wfile.flush()
            except OSError:
                pass
            finally:
                app.leave(q)

    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server, f"http://127.0.0.1:{server.server_port}/?k={token}"


# ---- 窗口 ----
def open_window(url: str) -> subprocess.Popen | None:
    """用 Edge 或 Chrome 的应用模式开窗，没有地址栏。单独的配置文件夹，不动用户自己的浏览器。"""
    roots = [os.environ.get(k, "") for k in ("ProgramFiles(x86)", "ProgramFiles", "LocalAppData")]
    paths = [Path(r) / p for p in ("Microsoft/Edge/Application/msedge.exe", "Google/Chrome/Application/chrome.exe") for r in roots if r]
    exe = next((str(p) for p in paths if p.exists()), None) or shutil.which("msedge") or shutil.which("chrome")
    if not exe:
        import webbrowser

        webbrowser.open(url)
        return None
    profile = Path.home() / ".eventsift" / "window"
    return subprocess.Popen([
        exe, f"--app={url}", f"--user-data-dir={profile}", "--window-size=440,860", "--no-first-run", "--no-default-browser-check",
        "--disable-background-mode", "--disable-sync", "--autoplay-policy=no-user-gesture-required",
    ])  # fmt: skip


def flasher(title: str = "eventsift") -> Callable[[], None]:
    """窗口不在最前面时，让任务栏图标闪一闪。"""
    if os.name != "nt":
        return lambda: None
    import ctypes

    class Info(ctypes.Structure):
        _fields_ = [("size", ctypes.c_uint32), ("hwnd", ctypes.c_void_p), ("flags", ctypes.c_uint32), ("count", ctypes.c_uint32), ("timeout", ctypes.c_uint32)]

    u = ctypes.WinDLL("user32")
    u.FindWindowW.restype = u.GetForegroundWindow.restype = ctypes.c_void_p

    def flash() -> None:
        h = u.FindWindowW("Chrome_WidgetWin_1", title)
        if h and h != u.GetForegroundWindow():
            u.FlashWindowEx(ctypes.byref(Info(ctypes.sizeof(Info), h, 2 | 12, 5, 0)))  # 闪到窗口被打开为止

    return flash


# ---- 本机大模型 ----
def _die_together(p: subprocess.Popen) -> int | None:
    """让子进程跟着本程序一起结束，哪怕本程序是被强行关掉的。否则它会一直占着显存。"""
    if os.name != "nt":
        return None
    import ctypes

    k = ctypes.WinDLL("kernel32")
    k.CreateJobObjectW.restype = ctypes.c_void_p
    job = k.CreateJobObjectW(None, None)
    info = (ctypes.c_byte * 144)()  # JOBOBJECT_EXTENDED_LIMIT_INFORMATION，64 位下 144 字节
    ctypes.c_uint32.from_buffer(info, 16).value = 0x2000  # 句柄关闭时结束作业里的进程
    if k.SetInformationJobObject(ctypes.c_void_p(job), 9, info, len(info)):
        k.AssignProcessToJobObject(ctypes.c_void_p(job), ctypes.c_void_p(int(p._handle)))
    return job


# 五个槽位只用来各记住一段固定的提示词，同一时刻仍然只发一个请求。分小块读，用户说话时才能很快停下。
# 关掉内存里的提示词缓存：它默认会涨到 8GB，而各占一个槽位以后已经用不上
_SERVER = ("-np", "5", "-kvu", "-b", "128", "-ub", "128", "--cache-ram", "0", "--ctx-checkpoints", "4")


class LocalModel:
    """已经有模型服务就直接用；没有，但 models 里放着 llama.cpp 和模型文件，就启动一个。"""

    def __init__(self, base_url: str, name: str = "", key: str = "", extra: dict | None = None, folder: Path | None = None):
        self.base_url, self.name, self.key, self.extra, self.folder = base_url.rstrip("/"), name, key, extra, folder or models("llama").parent
        self.process: subprocess.Popen | None = None
        self._job: int | None = None

    def _ask(self) -> str | None:
        try:
            r = httpx.get(f"{self.base_url}/models", headers={"Authorization": f"Bearer {self.key}"} if self.key else {}, timeout=2)
            return self.name or r.json()["data"][0]["id"] if r.status_code == 200 else None
        except (httpx.HTTPError, ValueError, LookupError, TypeError):
            return None

    def __call__(self) -> OpenAICompatible | None:
        name = self._ask()
        url = httpx.URL(self.base_url)
        exe, weights = self.folder / "llama" / "llama-server.exe", sorted(self.folder.glob("*.gguf"))
        if not name and url.host in ("127.0.0.1", "localhost") and exe.exists() and weights:
            self.process = subprocess.Popen(
                [str(exe), "-m", str(weights[0]), "--host", "127.0.0.1", "--port", str(url.port or 80), "-c", "8192", "-ngl", "99", "--reasoning", "off", *_SERVER],
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )  # fmt: skip
            self._job = _die_together(self.process)
            end = time.monotonic() + 90
            while not name and time.monotonic() < end and self.process.poll() is None:
                time.sleep(0.5)
                name = self._ask()
        if not name:
            return None
        m = OpenAICompatible(self.base_url, name, self.key, self.extra, timeout=15)
        m.tune()
        return m

    def close(self) -> None:
        if self.process:
            self.process.kill()
