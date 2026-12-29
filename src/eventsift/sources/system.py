"""本机状态：前台应用、是不是在演示或全屏、CPU、内存、电量、磁盘。

只记应用名，不读窗口标题，标题里常有聊天对象和文件名；也不截屏，是不是在演示直接问 Windows。
"""

from __future__ import annotations

import ctypes
import os
import shutil
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from ..events import Event


@dataclass(frozen=True)
class State:
    app: str  # 前台应用，读不到时为空
    cpu: float  # 以下都是百分比
    memory: float
    battery: int | None  # 没有电池时为 None
    plugged: bool
    disk_free_gb: float
    busy: str = ""  # “演示”或“全屏”，都不是时为空


class Watcher:
    """比较前后两次状态，有值得说的变化才产生事件。"""

    def __init__(self, metric_every: float = 60.0):
        self.metric_every = metric_every
        self._app = ""
        self._metric_at = float("-inf")
        self._busy = self._seen_busy = ""
        self._told: set[str] = set()  # 已经报过、还没恢复的告警，免得电量每掉 1% 就响一次

    def step(self, s: State, now: float) -> list[Event]:
        out = []

        def add(source: str, kind: str, channel: str, text: str, urgency: int = 0, **attrs: object) -> None:
            out.append(Event(attrs=attrs, id=f"{channel}-{now:.3f}", ts=now, source=source, kind=kind, channel=channel, sender="系统", summary=text, urgency=urgency))

        if s.app and s.app != self._app:
            self._app = s.app
            add("screen", "window_changed", "前台应用", f"切换到 {s.app}")
        if s.busy == self._seen_busy != self._busy:  # 连着两次一样才算，切换窗口的一瞬间不算
            old, self._busy = self._busy, s.busy
            add("screen", "presence", "屏幕", f"开始{s.busy}" if s.busy else f"{old}结束", busy=s.busy)
        self._seen_busy = s.busy
        if now - self._metric_at >= self.metric_every:
            self._metric_at = now
            add("system", "metric", "资源", f"CPU 占用 {s.cpu:.0f}%，内存占用 {s.memory:.0f}%")
        # 紧急程度只由读数决定，和任何人写的文字无关
        low = s.battery is not None and not s.plugged
        if self._alarm("battery", low and s.battery <= 7, not low or s.battery >= 12):
            add("system", "alert", "电源", f"电量只剩 {s.battery}%，没有接电源，快要自动关机了", 3)
        if self._alarm("disk", s.disk_free_gb < 1, s.disk_free_gb > 3):
            add("system", "alert", "磁盘", f"系统盘只剩 {s.disk_free_gb:.1f} GB，可能存不了文件", 2)
        return out

    def _alarm(self, name: str, bad: bool, recovered: bool) -> bool:
        if recovered:
            self._told.discard(name)
        if not bad or name in self._told:
            return False
        self._told.add(name)
        return True


class _Power(ctypes.Structure):
    _fields_ = [("ac", ctypes.c_ubyte), ("flag", ctypes.c_ubyte), ("percent", ctypes.c_ubyte), ("saver", ctypes.c_ubyte), ("left", ctypes.c_uint32), ("full", ctypes.c_uint32)]  # fmt: skip


class _Memory(ctypes.Structure):
    _fields_ = [("size", ctypes.c_uint32), ("load", ctypes.c_uint32), *((n, ctypes.c_uint64) for n in "abcdefg")]


class System:
    title = "系统状态"

    def __init__(self, every: float = 1.0):
        self.every = every

    def run(self, emit: Callable[[Event], None], stop: threading.Event) -> None:
        if os.name != "nt":
            raise RuntimeError("只支持 Windows")
        self._k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        self._u32 = ctypes.WinDLL("user32", use_last_error=True)
        self._u32.GetForegroundWindow.restype = ctypes.c_void_p
        self._u32.GetWindowThreadProcessId.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        self._k32.OpenProcess.restype = ctypes.c_void_p
        self._k32.CloseHandle.argtypes = [ctypes.c_void_p]
        self._k32.QueryFullProcessImageNameW.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_wchar_p, ctypes.c_void_p]
        watcher, self._times = Watcher(), self._cpu_times()
        while not stop.wait(self.every):
            for e in watcher.step(self._read(), time.time()):
                emit(e)

    def _cpu_times(self) -> tuple[int, int]:
        idle, kernel, user = (ctypes.c_uint64() for _ in range(3))
        self._k32.GetSystemTimes(ctypes.byref(idle), ctypes.byref(kernel), ctypes.byref(user))
        return idle.value, kernel.value + user.value  # kernel 里已经包含 idle

    def _read(self) -> State:
        (idle0, all0), (idle, total) = self._times, self._cpu_times()
        self._times = idle, total
        power, memory = _Power(), _Memory(size=ctypes.sizeof(_Memory))
        self._k32.GetSystemPowerStatus(ctypes.byref(power))
        self._k32.GlobalMemoryStatusEx(ctypes.byref(memory))
        return State(
            app=self._foreground(),
            cpu=100 * (1 - (idle - idle0) / max(1, total - all0)),
            memory=memory.load,
            battery=power.percent if power.percent <= 100 else None,  # 255 表示不知道或没有电池
            plugged=power.ac != 0,
            busy=self._occupied(),
            disk_free_gb=shutil.disk_usage(os.environ.get("SystemDrive", "C:") + "\\").free / 2**30,
        )

    def _occupied(self) -> str:
        """Windows 自己用这个接口决定要不要弹通知。"""
        state = ctypes.c_int()
        if ctypes.WinDLL("shell32").SHQueryUserNotificationState(ctypes.byref(state)):
            return ""
        return {2: "全屏", 3: "全屏", 4: "演示"}.get(state.value, "")

    def _foreground(self) -> str:
        pid = ctypes.c_uint32()
        self._u32.GetWindowThreadProcessId(self._u32.GetForegroundWindow(), ctypes.byref(pid))
        h = self._k32.OpenProcess(0x1000, False, pid.value) if pid.value else None  # 只要最低的查询权限
        if not h:
            return ""
        try:
            buf, n = ctypes.create_unicode_buffer(1024), ctypes.c_uint32(1024)
            return Path(buf.value).stem if self._k32.QueryFullProcessImageNameW(h, 0, buf, ctypes.byref(n)) else ""
        finally:
            self._k32.CloseHandle(h)
