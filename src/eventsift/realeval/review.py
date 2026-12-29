"""事后标注：当天的消息只留在内存里，用户逐条说该不该提醒，标完一条丢一条。

写进硬盘的只有时间、来源、类别、程序的结论和用户的答案。方案见 docs/labeling-plan.md。
"""

from __future__ import annotations

import random
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .. import __version__
from ..events import Action, Event, strip_counter
from . import tally

SAMPLE = 200  # 没提醒的最多标这么多条，多了随机抽
KEEP = 5000  # 内存里最多留这么多条
_QUIET = ("window_changed", "metric", "presence")  # 切换窗口、CPU 读数这类，没提醒就不拿来问
_WEIGHT = {Action.NOTIFY: 3, Action.DIGEST: 2, Action.RECORD: 1, Action.IGNORE: 0}


@dataclass
class _Card:
    event: Event
    action: Action
    popped: bool  # 真的弹出来过。收进先前卡片里的不算


class Review:
    """path 为 None 时什么都不写，演示用。"""

    def __init__(self, path: Path | None, rng: random.Random | None = None):
        self.path, self.rng = path, rng or random.Random()
        self._lock = threading.Lock()
        self._cards: dict[str, _Card] = {}
        self._keys: dict[tuple, str] = {}  # 一模一样的只问一次
        self._asked: set[str] = set()
        self._passed: set[str] = set()  # 开始标的时候就在、但没抽到的
        self._skipped = 0  # 收到过、但没能标的
        self._rows: list[dict[str, Any]] = []  # 这一次标的

    def add(self, e: Event, action: Action, into: str | None = None) -> None:
        popped = action is Action.NOTIFY and into is None
        if e.kind in _QUIET and not popped:
            return
        key = (e.source, e.channel, e.sender, strip_counter(e.summary))
        with self._lock:
            old = self._cards.get(self._keys.get(key, ""))
            if old and e.ts - old.event.ts < 3600:
                if _WEIGHT[action] > _WEIGHT[old.action]:
                    old.action = action
                old.popped |= popped
                return
            self._cards[e.id], self._keys[key] = _Card(e, action, popped), e.id
            if len(self._cards) > KEEP:
                self._drop(next((k for k, c in self._cards.items() if not c.popped), next(iter(self._cards))))
                self._skipped += 1

    def _drop(self, id: str) -> _Card | None:
        c = self._cards.pop(id, None)
        if c:
            e = c.event
            key = (e.source, e.channel, e.sender, strip_counter(e.summary))
            if self._keys.get(key) == id:
                del self._keys[key]
        self._asked.discard(id)
        return c

    def __len__(self) -> int:
        with self._lock:
            return len(self._cards)

    def start(self) -> list[Event]:
        """这次要标的，已经打乱。程序当时怎么判断的不在里面。"""
        with self._lock:
            self._rows = []
            told = [k for k, c in self._cards.items() if c.popped]
            rest = [k for k, c in self._cards.items() if not c.popped]
            ids = told + self.rng.sample(rest, min(SAMPLE, len(rest)))
            self.rng.shuffle(ids)
            self._asked, self._passed = set(ids), set(self._cards) - set(ids)
            return [self._cards[k].event for k in ids]

    def answer(self, wants: dict[str, str]) -> None:
        """答完就写盘，并从内存里丢掉。没问过的编号不认。"""
        with self._lock:
            rows = []
            for id, want in wants.items():
                if want not in tally.WANTS or id not in self._asked:
                    continue
                c = self._drop(id)
                rows.append(tally.verdict(c.event, c.action, want) | {"v": __version__} | ({} if c.popped or c.action is not Action.NOTIFY else {"merged": True}))
            self._save(rows)

    def finish(self, never: dict[str, int]) -> tally.Tally:
        """never 是每个来源有几条该提醒、但程序根本没收到。抽样时没抽到的只记条数。"""
        with self._lock:
            now = time.time()
            rows = [tally.never_came(s, now) | {"v": __version__} for s, n in never.items() for _ in range(max(0, min(int(n), 50)))]
            left = [k for k in self._passed if k in self._cards]  # 标到一半新来的留着下次标
            for k in left:
                self._drop(k)
            if n := len(left) + self._skipped:
                rows.append(tally.not_labeled(now, n) | {"v": __version__})
            self._skipped = 0
            self._save(rows)
            return tally.tally(self._rows)

    def close(self) -> None:
        """关掉程序，没标的就没了，只留一个条数。从没标过的人不会因此多出一个文件。"""
        with self._lock:
            n = len(self._cards) + self._skipped
            self._cards.clear()
            self._keys.clear()
            self._asked.clear()
            self._skipped = 0
            if n and self.path and self.path.exists():
                self._save([tally.not_labeled(time.time(), n) | {"v": __version__}])

    def _save(self, rows: list[dict[str, Any]]) -> None:
        self._rows += rows
        if self.path and rows:
            tally.save(self.path, rows)
