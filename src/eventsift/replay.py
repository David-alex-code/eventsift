"""回放器：把录下来的信号按原来的节奏重新放一遍，可以加速。"""

from __future__ import annotations

import time
from collections.abc import Callable, Iterable, Iterator

from .events import Event


def replay(
    events: Iterable[Event],
    speed: float = 1.0,
    *,
    clock: Callable[[], float] = time.monotonic,
    sleep: Callable[[float], None] = time.sleep,
) -> Iterator[Event]:
    """speed=1 是原速，60 表示一分钟放完一小时。

    按“距开始多久”对齐，而不是逐条累加间隔，处理慢了也不会越拖越久。
    """
    if speed <= 0:
        raise ValueError("speed 必须大于 0")
    start = first = last = None
    for e in events:
        if start is None:
            start, first = clock(), e.ts
        elif e.ts < last:
            raise ValueError(f"事件没有按时间排序：{e.id}")
        last = e.ts
        wait = (e.ts - first) / speed - (clock() - start)
        if wait > 0:
            sleep(wait)
        yield e
