"""人工标注的结果：每条信号只存时间、来源、类别、程序的结论和用户的答案，不存原文。

原文只留在内存，关掉程序就没了，这里不接触原文。原文在 review.py 里经过，方案见 docs/labeling-plan.md。
"""

from __future__ import annotations

import json
import math
from collections import Counter
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

from ..events import Action, Event
from .rhythm import KINDS, SOURCES, known

WANTS = ("notify", "digest", "none")  # 该马上提醒、晚点告诉就行、不用告诉


def verdict(e: Event, action: Action, want: str) -> dict[str, Any]:
    """一条标注落盘的全部内容。"""
    if want not in WANTS:
        raise ValueError(f"答案只能是 {WANTS}")
    return {"t": round(float(e.ts), 1), "source": known(e.source, SOURCES), "kind": known(e.kind, KINDS), "action": Action(action).value, "want": want}


def never_came(source: str, now: float) -> dict[str, Any]:
    """程序根本没收到、但该提醒的，只记来源，不让用户填文字。"""
    return {"t": round(now, 1), "source": known(source, SOURCES), "never_came": True}


def not_labeled(now: float, count: int) -> dict[str, Any]:
    """收到了、但没标的，只记有几条。"""
    return {"t": round(now, 1), "not_labeled": int(count)}


def save(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8", newline="\n") as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)


def load(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text("utf-8").splitlines() if line.strip()]


def interval(k: int, n: int, level: float = 0.95) -> tuple[float, float]:
    """比例的置信区间（Clopper-Pearson，偏保守）。"""
    if not 0 <= k <= n or n == 0:
        raise ValueError("要求 0 ≤ k ≤ n，且 n > 0")
    tail = (1 - level) / 2

    def at_most(j: int, p: float) -> float:
        return sum(math.comb(n, i) * p**i * (1 - p) ** (n - i) for i in range(j + 1))

    def solve(too_low: Callable[[float], bool]) -> float:
        a, b = 0.0, 1.0
        for _ in range(50):
            m = (a + b) / 2
            a, b = (m, b) if too_low(m) else (a, m)
        return a

    low = 0.0 if k == 0 else solve(lambda p: 1 - at_most(k - 1, p) < tail)
    high = 1.0 if k == n else solve(lambda p: at_most(k, p) > tail)
    return low, high


@dataclass(frozen=True)
class Tally:
    """能离开本机的就是这几个数。"""

    days: int
    signals: int
    alerts: int  # 程序提醒了几条
    wrong_alerts: int  # 其中不该来的
    wanted: int  # 收到的信号里该提醒的
    missed: int  # 其中没提醒的
    lost_digest: int  # 该汇总却没汇总也没提醒的
    never_came: int  # 该提醒、但程序根本没收到的
    not_labeled: int = 0  # 收到了、但没标的


def tally(rows: Iterable[dict[str, Any]]) -> Tally:
    c: Counter[str] = Counter()
    days = set()
    for r in rows:
        days.add(datetime.fromtimestamp(r["t"]).date())
        if r.get("never_came"):
            c["never_came"] += 1
            continue
        if n := r.get("not_labeled"):
            c["not_labeled"] += n
            continue
        told, want = r["action"] == Action.NOTIFY, r["want"]
        popped = told and not r.get("merged")  # 收进先前卡片里的，看得到，但没有再打扰一次
        c["signals"] += 1
        c["alerts"] += popped
        c["wrong_alerts"] += popped and want != "notify"
        c["wanted"] += want == "notify"
        c["missed"] += want == "notify" and not told
        c["lost_digest"] += want == "digest" and r["action"] not in (Action.NOTIFY, Action.DIGEST)
    return Tally(days=len(days), **{k: c[k] for k in ("signals", "alerts", "wrong_alerts", "wanted", "missed", "lost_digest", "never_came", "not_labeled")})


def describe(t: Tally) -> str:
    def rate(k: int, n: int) -> str:
        if not n:
            return f"{k}/{n}"
        low, high = interval(k, n)
        return f"{k}/{n}（{k / n:.1%}，95% 置信区间 {low:.1%}～{high:.1%}）"

    return "\n".join(
        [
            f"{t.days} 天，标注 {t.signals} 条。",
            f"该提醒没提醒：{rate(t.missed, t.wanted)}",
            f"不该来的提醒：{rate(t.wrong_alerts, t.alerts)}，平均每天 {t.wrong_alerts / max(1, t.days):.1f} 条",
            f"该汇总却漏掉：{t.lost_digest} 条",
            f"程序根本没收到：{t.never_came} 条",
            f"收到了、没标的：{t.not_labeled} 条",
        ]
    )
