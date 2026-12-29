"""从反馈里学习：用户点过“不用提醒”或“要提醒”的消息，以后同一个人发来的同类消息照办。

只认同一个来源、会话、发送人，而且意思要很像。所以点过“团课要开始了”，不会连累“你的账号在异地登录”。
硬盘上不存原文，也不存名字：每次反馈只留 128 个数字和一段加了盐的摘要。这些数字仍可能透露大意，不要把文件发给别人。
"""

from __future__ import annotations

import json
import secrets
import threading
import time
from base64 import b64decode, b64encode
from collections.abc import Callable
from hashlib import sha256
from pathlib import Path

import numpy as np

from .events import Action, Event, strip_counter
from .orders import fingerprint

HEAD = Path(__file__).with_name("taste.npz")
FILE = Path.home() / ".eventsift" / "taste.json"
ALIKE = 0.65  # 调试题里，同类消息大多在 0.7 以上，同一个人说的别的事都在 0.6 以下
KEEP = 500


def load(head: np.ndarray, vector: Callable[[str], np.ndarray], path: Path | None = None) -> Callable[[str], np.ndarray] | None:
    """返回把一句话变成 128 个数的函数。直接比原来的向量分不开，要先去掉所有句子共有的成分。"""
    path = path or HEAD
    if not path.exists():
        return None
    with np.load(path) as z:
        if str(z["made_for"]) != fingerprint(head):
            return None
        mean, turn = z["mean"], z["turn"].astype(np.float32)

    def trait(text: str) -> np.ndarray:
        v = (vector(strip_counter(text)) - mean) @ turn
        return v / (np.linalg.norm(v) + 1e-9)

    return trait


class Taste:
    """path 为 None 时只记在内存里，演示用。"""

    def __init__(self, path: Path | None = None):
        self.path, self._lock = path, threading.Lock()
        self._salt, self._votes = secrets.token_hex(16), []
        if path and path.exists():
            try:
                data = json.loads(path.read_text("utf-8"))
                self._salt = data["salt"]
                self._votes = [(v["from"], Action(v["want"]), np.frombuffer(b64decode(v["v"]), np.float16).astype(np.float32), v["at"]) for v in data["votes"]]
            except (ValueError, KeyError, TypeError) as err:
                raise ValueError(f"反馈记录坏了，删掉它就能重新开始：{path}（{err}）") from None

    def __len__(self) -> int:
        return len(self._votes)

    def _from(self, e: Event) -> str:
        return sha256("\x1f".join((self._salt, e.source, e.channel, e.sender)).encode()).hexdigest()[:24]

    def vote(self, e: Event, want: Action, trait: Callable[[str], np.ndarray]) -> None:
        """want 是 NOTIFY（以后要提醒）或 DIGEST（以后不用提醒，放进汇总）。"""
        v = trait(e.summary)
        with self._lock:
            self._votes = [*self._votes, (self._from(e), want, v, time.time())][-KEEP:]
            self._save()

    def undo(self) -> None:
        with self._lock:
            self._votes = self._votes[:-1]
            self._save()

    def opinion(self, e: Event, trait: Callable[[str], np.ndarray]) -> Action | None:
        """像哪次反馈就照哪次办，都不像返回 None。一样像时听最近的。"""
        with self._lock:
            key = self._from(e)
            mine = [(want, v) for who, want, v, _ in self._votes if who == key]
        if not mine:
            return None
        now = trait(e.summary)
        like, _, want = max((round(float(v @ now), 2), n, want) for n, (want, v) in enumerate(mine))
        return want if like >= ALIKE else None

    def _save(self) -> None:
        if not self.path:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        rows = [{"from": who, "want": str(want), "v": b64encode(v.astype(np.float16).tobytes()).decode(), "at": round(at)} for who, want, v, at in self._votes]
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps({"salt": self._salt, "votes": rows}), "utf-8")
        tmp.replace(self.path)
