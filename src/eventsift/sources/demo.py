"""演示用的信号源：循环播放合成信号，不碰真实消息。"""

from __future__ import annotations

import threading
import time
from collections.abc import Callable
from itertools import count

from ..events import Event
from ..scenarios import generate


class Demo:
    title = "演示"

    def __init__(self, scenario: str = "urgent", speed: float = 10.0, seed: int = 1):
        self.scenario, self.speed, self.seed = scenario, speed, seed

    def run(self, emit: Callable[[Event], None], stop: threading.Event) -> None:
        for seed in count(self.seed):
            began, first = time.monotonic(), None
            for e in generate(self.scenario, "dev", seed).events:
                first = e.ts if first is None else first
                if stop.wait(max(0.0, began + (e.ts - first) / self.speed - time.monotonic())):
                    return
                emit(e.model_copy(update={"id": f"{seed}-{e.id}", "ts": time.time()}))
            if stop.wait(3):
                return
