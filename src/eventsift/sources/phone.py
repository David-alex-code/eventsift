"""手机通知：安卓小应用（见 android/）把用户勾选的通知加密后发到同一局域网的这台电脑。

一次连接只有一问一答，都是 4 字节长度加内容。问：版本、类型、编号、随机数、密文；答：版本、类型、随机数、密文。
手机上每条通知有只增不减的编号，不大于已收到的最大编号就不再处理，所以重放和断线重发都不会多出信号。
通知内容只当数据：逐项取出文字，截短后放进 Event，不能带紧急程度，也不能改规则。
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import ipaddress
import json
import math
import os
import secrets
import socket
import struct
import subprocess
import threading
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from ..events import Event, strip_counter
from .notifications import to_event as toast_to_event

PORT = 47815
VERSION, PAIR, EVENTS, FAILED = 1, 1, 2, 0xFF
WRONG_CODE, NO_CODE, UNKNOWN = 1, 2, 3  # 出错时的回答没有加密，手机只拿来显示，不据此删东西

LETTERS = "23456789ABCDEFGHJKLMNPQRSTUVWXYZ"  # 去掉了容易看错的 0 1 I O
CODE_LENGTH, CODE_SECONDS, CODE_TRIES = 12, 300, 5
ROUNDS = 200_000

MAX_FRAME, MAX_SECONDS, MAX_CLIENTS = 256 * 1024, 5.0, 8
MAX_AGE = 2 * 3600  # 手机最多缓存这么久
_LIMITS = {"app": 60, "title": 200, "text": 500}
_LAN = [ipaddress.ip_network(n) for n in ("192.168.0.0/16", "10.0.0.0/8", "172.16.0.0/12")]


class Refused(Exception):
    """请求不对。code 不为空时告诉手机原因，否则直接断开。"""

    def __init__(self, code: int | None = None):
        super().__init__(code)
        self.code = code


# ---- 加密 ----
def subkey(secret: bytes, use: str) -> bytes:
    """两个方向用不同的密钥，电脑的回答不能被当成手机的请求发回来。"""
    return hmac.digest(secret, b"eventsift phone 1 " + use.encode(), "sha256")


def code_secret(code: str, salt: bytes) -> bytes:
    return hashlib.pbkdf2_hmac("sha256", tidy(code).encode(), salt, ROUNDS)


def tidy(code: str) -> str:
    return "".join(c for c in code.upper() if c in LETTERS)


def _aes(key: bytes) -> Any:
    try:
        from cryptography.hazmat.primitives.ciphers.aead import AESGCM
    except ImportError:
        raise RuntimeError('缺少加密组件，先运行 pip install "eventsift[phone]"') from None
    return AESGCM(key)


def unseal(secret: bytes, body: bytes) -> dict[str, Any]:
    from cryptography.exceptions import InvalidTag

    try:
        data = json.loads(_aes(subkey(secret, "ask")).decrypt(body[18:30], body[30:], body[:18]))
    except InvalidTag:
        raise PermissionError from None
    except (ValueError, RecursionError):
        raise Refused from None
    if not isinstance(data, dict):
        raise Refused
    return data


def seal_answer(secret: bytes, body: bytes, data: dict[str, Any]) -> bytes:
    """把请求的开头和随机数一起校验，旧的回答不能拿来冒充这一次的。"""
    nonce = secrets.token_bytes(12)
    return body[:2] + nonce + _aes(subkey(secret, "answer")).encrypt(nonce, json.dumps(data, ensure_ascii=False).encode(), body[:30])


# ---- 配对记录 ----
@dataclass
class Device:
    name: str
    key: str
    last: int = 0  # 收到过的最大编号


def book_path() -> Path:
    return Path.home() / ".eventsift" / "phone.json"


def load(path: Path) -> dict[str, Device]:
    try:
        return {k: Device(**v) for k, v in json.loads(path.read_text("utf-8")).items()}
    except FileNotFoundError:
        return {}
    except (ValueError, TypeError, AttributeError) as err:
        raise ValueError(f"配对记录坏了，删掉后重新配对：{path}（{err}）") from None


def save(path: Path, devices: dict[str, Device]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    new = path.with_suffix(".new")
    new.write_text(json.dumps({k: asdict(d) for k, d in devices.items()}, ensure_ascii=False, indent=1), "utf-8")
    os.replace(new, path)


# ---- 转成事件 ----
def _text(value: Any, limit: int) -> str:
    if not isinstance(value, str):
        return ""
    value = value[: limit * 4].encode("utf-8", "replace").decode()  # 半个表情会让后面的编码出错
    value = " ".join("".join(c if c.isprintable() else " " for c in value).split())
    return value if len(value) <= limit else value[: limit - 1] + "…"


def to_event(raw: dict[str, Any], device: str, now: float) -> Event | None:
    """和电脑通知用同一套转换，两边收到同一条消息时规则层认得出重复。没有文字时返回 None。"""
    app, title, text = (_text(raw.get(k), n) for k, n in _LIMITS.items())
    age = raw.get("age")
    if isinstance(age, bool) or not isinstance(age, (int, float)) or not math.isfinite(age):
        age = 0
    at = now - min(max(age, 0), MAX_AGE)  # 手机只报“多久以前”，两边时钟不准也没关系
    e = toast_to_event({"id": raw["n"], "at": at, "app": app, "lines": [title, strip_counter(text)]})
    return e and e.model_copy(update={"id": f"phone-{device[:8]}-{raw['n']}", "attrs": {"app": app, "device": "phone"}})


def _private(host: str) -> bool:
    return any(ipaddress.ip_address(host) in n for n in _LAN)


def is_lan(host: str) -> bool:
    return _private(host) or ipaddress.ip_address(host).is_loopback


def addresses() -> list[str]:
    """这台电脑的局域网地址。优先给有网关的网卡，免得把虚拟机、代理软件的地址拿去配对。"""
    if os.name == "nt":
        out = subprocess.run(["route", "print", "-4", "0.0.0.0"], capture_output=True, text=True, errors="replace", creationflags=subprocess.CREATE_NO_WINDOW).stdout
        # 每行：目标 掩码 网关 本机地址 跃点数
        routes = [r for line in out.splitlines() if len(r := line.split()) == 5 and r[0] == r[1] == "0.0.0.0" and r[4].isdigit()]
        if found := [r[3] for r in sorted(routes, key=lambda r: int(r[4])) if _private(r[3])]:
            return list(dict.fromkeys(found))
    return sorted(ip for ip in socket.gethostbyname_ex(socket.gethostname())[2] if _private(ip))


class Phone:
    title = "手机通知"

    def __init__(self, path: Path | None = None, port: int = PORT, host: str = "0.0.0.0", on_paired: Callable[[str], None] | None = None):
        self.path, self.port, self.host, self.on_paired = path or book_path(), port, host, on_paired
        self._lock = threading.Lock()
        self._last: dict[str, int] = {}  # 存盘失败时也不会重复处理
        self._code, self._expires, self._tries = "", 0.0, 0

    def new_code(self) -> str:
        """换一个配对码，旧的立即作废。用过一次、过期或错满次数后也作废。"""
        with self._lock:
            self._code = "".join(secrets.choice(LETTERS) for _ in range(CODE_LENGTH))
            self._expires, self._tries = time.monotonic() + CODE_SECONDS, CODE_TRIES
            return "-".join(self._code[i : i + 4] for i in range(0, CODE_LENGTH, 4))

    def names(self) -> list[str]:
        """配对过的手机。"""
        return [d.name for d in load(self.path).values()]

    def code_alive(self) -> bool:
        return bool(self._code) and self._tries > 0 and time.monotonic() < self._expires

    def run(self, emit: Callable[[Event], None], stop: threading.Event) -> None:
        _aes(bytes(32))  # 缺组件就现在说，别等手机连上来才发现
        if not load(self.path) and not self.code_alive():
            raise RuntimeError("还没有配对手机，先运行 eventsift phone")
        busy = threading.BoundedSemaphore(MAX_CLIENTS)
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as server:
            if os.name == "nt":  # 不让别的程序抢同一个端口
                server.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
            end = time.monotonic() + 1.0
            while True:
                try:
                    server.bind((self.host, self.port))
                    break
                except OSError as err:  # 关了马上再开，上一次的端口要过一会儿才放开
                    if time.monotonic() > end:
                        raise OSError(f"端口 {self.port} 用不了，可能另一个 eventsift 正在接收手机通知（{err}）") from None
                    if stop.wait(0.05):
                        return
            self.port = server.getsockname()[1]
            server.listen(MAX_CLIENTS)
            server.settimeout(0.2)
            while not stop.is_set():
                try:
                    conn, (host, _) = server.accept()
                except (TimeoutError, ConnectionError):
                    continue
                if not is_lan(host) or not busy.acquire(blocking=False):
                    conn.close()
                    continue
                threading.Thread(target=self._serve, args=(conn, emit, stop, busy), daemon=True).start()

    def _serve(self, conn: socket.socket, emit: Callable[[Event], None], stop: threading.Event, busy: threading.BoundedSemaphore) -> None:
        try:
            with conn:
                try:
                    answer = self._answer(_receive(conn), emit, stop)
                except Refused as err:
                    if err.code is None:
                        return
                    answer = bytes((VERSION, FAILED, err.code))
                conn.settimeout(MAX_SECONDS)
                conn.sendall(struct.pack(">I", len(answer)) + answer)
        except (OSError, ValueError):
            pass  # 网断了、存不了盘或配对记录坏了：手机没收到回答，会留着重发
        finally:
            busy.release()

    def _answer(self, body: bytes, emit: Callable[[Event], None], stop: threading.Event) -> bytes:
        if len(body) < 46 or body[0] != VERSION:
            raise Refused
        with self._lock:
            if stop.is_set():
                raise Refused
            if body[1] == PAIR:
                return self._pair(body)
            if body[1] == EVENTS:
                return self._events(body, emit)
        raise Refused

    def _pair(self, body: bytes) -> bytes:
        if not self.code_alive():
            raise Refused(NO_CODE)
        secret = code_secret(self._code, body[2:18])
        try:
            data = unseal(secret, body)
        except PermissionError:
            self._tries -= 1
            raise Refused(WRONG_CODE) from None
        try:
            ident, key = str(data["id"]), base64.b64decode(data["key"], validate=True)
            if len(bytes.fromhex(ident)) != 16 or len(ident) != 32 or len(key) != 32:
                raise ValueError
        except (KeyError, TypeError, ValueError):
            raise Refused from None
        ident = ident.lower()
        devices, name = load(self.path), _text(data.get("name"), 40) or "手机"
        old = devices.get(ident)
        devices[ident] = Device(name, base64.b64encode(key).decode(), old.last if old else 0)
        save(self.path, devices)
        self._code = ""
        if self.on_paired:
            self.on_paired(name)
        return seal_answer(secret, body, {"name": _text(socket.gethostname(), 40)})

    def _events(self, body: bytes, emit: Callable[[Event], None]) -> bytes:
        ident = body[2:18].hex()
        devices = load(self.path)  # 每次重读，这样在别处取消配对立即生效
        if (d := devices.get(ident)) is None:
            raise Refused(UNKNOWN)
        secret = base64.b64decode(d.key)
        try:
            data = unseal(secret, body)
        except PermissionError:
            raise Refused(UNKNOWN) from None
        items = data.get("items")
        if not isinstance(items, list):
            raise Refused
        last, now = max(d.last, self._last.get(ident, 0)), time.time()
        for raw in items:
            n = raw.get("n") if isinstance(raw, dict) else None
            if isinstance(n, bool) or not isinstance(n, int) or not last < n < 2**53:
                continue  # 收过的，或者不成样子的
            if e := to_event(raw, ident, now):
                emit(e)
            last = self._last[ident] = n
        if last != d.last:
            d.last = last
            save(self.path, devices)
        return seal_answer(secret, body, {"got": last})


def _receive(conn: socket.socket) -> bytes:
    """先看长度，太长就不收。整个请求限时，免得有人连上来不说话。"""
    end = time.monotonic() + MAX_SECONDS

    def read(size: int) -> bytes:
        buf = bytearray()
        while len(buf) < size:
            left = end - time.monotonic()
            if left <= 0:
                raise TimeoutError
            conn.settimeout(left)
            if not (part := conn.recv(min(65536, size - len(buf)))):
                raise ConnectionError
            buf += part
        return bytes(buf)

    (size,) = struct.unpack(">I", read(4))
    if size > MAX_FRAME:
        raise Refused
    return read(size)
