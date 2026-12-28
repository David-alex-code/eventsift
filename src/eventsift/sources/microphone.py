"""麦克风：录音、切句、转文字。

录音只留在内存里，转完就丢，不写硬盘。听到的话只当信号，不能用来改规则，
否则电视里的人和客人也能关掉你的提醒。
"""

from __future__ import annotations

import ctypes
import os
import threading
import time
from collections import deque
from collections.abc import Callable, Iterator
from pathlib import Path

import numpy as np

from ..embed import models
from ..events import Event

RATE = 16000
FRAME = 480  # 30 毫秒


class Segmenter:
    """按音量切句：连着几帧明显比底噪响算开始，静下来 0.7 秒算说完。"""

    def __init__(self, ratio: float = 3.0, floor: float = 150.0, quiet: int = 23, shortest: int = 10, longest: int = 500):
        self.ratio, self.floor, self.quiet, self.shortest, self.longest = ratio, floor, quiet, shortest, longest
        self._levels: deque[float] = deque(maxlen=330)  # 最近 10 秒的音量，用来估底噪
        self._lead: deque[np.ndarray] = deque(maxlen=10)  # 开口前 0.3 秒，免得切掉第一个字
        self._talk: list[np.ndarray] = []
        self._loud = self._still = 0

    def feed(self, frame: np.ndarray) -> np.ndarray | None:
        """喂一帧，一句话说完时返回整句。"""
        level = float(np.sqrt(np.mean(frame.astype(np.float64) ** 2)))
        self._levels.append(level)
        loud = level > max(self.floor, self.ratio * float(np.percentile(self._levels, 10)))
        if not self._talk:
            self._lead.append(frame)
            self._loud = self._loud + 1 if loud else 0
            if self._loud >= 3:
                self._talk, self._still = list(self._lead), 0
                self._lead.clear()
            return None
        self._talk.append(frame)
        self._loud += loud
        self._still = 0 if loud else self._still + 1
        if self._still < self.quiet and len(self._talk) < self.longest:
            return None
        said, enough = np.concatenate(self._talk), self._loud >= self.shortest
        self._talk, self._loud = [], 0
        return said if enough else None  # 太短的多半是敲桌子、关门


class SenseVoice:
    """本地语音识别，跑在 CPU 上，不和大模型抢显存。需要 pip install eventsift[voice]。"""

    def __init__(self, folder: Path | None = None, threads: int = 2):
        folder = Path(folder or os.environ.get("EVENTSIFT_SPEECH") or models("sense-voice"))
        model, tokens = folder / "model.int8.onnx", folder / "tokens.txt"
        if not (model.exists() and tokens.exists()):
            raise FileNotFoundError(f"没找到语音识别模型：{model}")
        import sherpa_onnx

        self._r = sherpa_onnx.OfflineRecognizer.from_sense_voice(model=str(model), tokens=str(tokens), num_threads=threads, use_itn=True)

    def __call__(self, samples: np.ndarray) -> str:
        s = self._r.create_stream()
        s.accept_waveform(RATE, samples.astype(np.float32) / 32768)
        self._r.decode_stream(s)
        return s.result.text.strip()


class _Format(ctypes.Structure):
    _pack_ = 1
    _fields_ = [("tag", ctypes.c_uint16), ("channels", ctypes.c_uint16), ("rate", ctypes.c_uint32), ("bytes", ctypes.c_uint32), ("align", ctypes.c_uint16), ("bits", ctypes.c_uint16), ("extra", ctypes.c_uint16)]  # fmt: skip


class _Header(ctypes.Structure):
    _fields_ = [("data", ctypes.c_void_p), ("size", ctypes.c_uint32), ("got", ctypes.c_uint32), ("user", ctypes.c_void_p), ("flags", ctypes.c_uint32), ("loops", ctypes.c_uint32), ("next", ctypes.c_void_p), ("reserved", ctypes.c_void_p)]  # fmt: skip


class _Caps(ctypes.Structure):
    _pack_ = 1
    _fields_ = [("maker", ctypes.c_uint16), ("product", ctypes.c_uint16), ("version", ctypes.c_uint32), ("name", ctypes.c_wchar * 32), ("formats", ctypes.c_uint32), ("channels", ctypes.c_uint16), ("reserved", ctypes.c_uint16)]  # fmt: skip


def microphones() -> list[str]:
    """系统只给名字的前 31 个字符。"""
    mm, names = ctypes.WinDLL("winmm"), []
    for i in range(mm.waveInGetNumDevs()):
        caps = _Caps()
        mm.waveInGetDevCapsW(ctypes.c_size_t(i), ctypes.byref(caps), ctypes.sizeof(caps))
        names.append(caps.name)
    return names


def record(device: int, stop: threading.Event) -> Iterator[np.ndarray]:
    """不断给出 30 毫秒一帧的录音。备 4 秒缓冲，转文字时不会漏录。device 为 -1 是系统默认麦克风。"""
    mm, h = ctypes.WinDLL("winmm"), ctypes.c_void_p()
    size = ctypes.sizeof(_Header)

    def call(name: str, *args: object) -> None:
        if code := getattr(mm, name)(*args):
            raise OSError(f"麦克风打不开或断开了（{name} 错误 {code}）")

    fmt = _Format(1, 1, RATE, RATE * 2, 2, 16, 0)
    call("waveInOpen", ctypes.byref(h), ctypes.c_uint(device & 0xFFFFFFFF), ctypes.byref(fmt), None, None, 0)
    buffers = [ctypes.create_string_buffer(FRAME * 2) for _ in range(134)]
    headers = [_Header(ctypes.addressof(b), FRAME * 2) for b in buffers]
    try:
        for x in headers:
            call("waveInPrepareHeader", h, ctypes.byref(x), size)
            call("waveInAddBuffer", h, ctypes.byref(x), size)
        call("waveInStart", h)
        i, heard = 0, time.monotonic()
        while not stop.is_set():
            x = headers[i]
            if not x.flags & 1:  # 这一块还没录满
                if time.monotonic() - heard > 3:
                    raise OSError("麦克风 3 秒没有数据，可能被拔掉了")
                stop.wait(0.01)
                continue
            heard = time.monotonic()
            yield np.frombuffer(buffers[i].raw[: x.got], np.int16)
            call("waveInAddBuffer", h, ctypes.byref(x), size)
            i = (i + 1) % len(headers)
    finally:
        mm.waveInReset(h)
        for x in headers:
            mm.waveInUnprepareHeader(h, ctypes.byref(x), size)
        mm.waveInClose(h)


def to_event(text: str, at: float) -> Event | None:
    if not any(c.isalnum() for c in text):  # 只有标点，说明没听到话
        return None
    return Event(id=f"voice-{at:.3f}", ts=at, source="voice", kind="transcript", channel="麦克风", sender="环境", summary=text)


class Microphone:
    title = "麦克风"

    def __init__(self, transcribe: Callable[[np.ndarray], str], name: str = "", on_level: Callable[[float], None] | None = None):
        """name 是麦克风名字的一部分，不给就用系统默认的。on_level 每帧收到一次音量，给界面画音量用。"""
        self.transcribe, self.name, self.on_level = transcribe, name, on_level

    def run(self, emit: Callable[[Event], None], stop: threading.Event) -> None:
        if os.name != "nt":
            raise RuntimeError("只支持 Windows")
        device = -1
        if self.name:
            names = microphones()
            device = next((i for i, n in enumerate(names) if self.name.lower() in n.lower()), None)
            if device is None:
                raise ValueError(f"没有叫“{self.name}”的麦克风，现有：{'、'.join(names)}")
        cut = Segmenter()
        for frame in record(device, stop):
            if self.on_level and len(frame):
                self.on_level(float(np.sqrt(np.mean(frame.astype(np.float64) ** 2))))
            if len(frame) and (said := cut.feed(frame)) is not None and (e := to_event(self.transcribe(said), time.time())):
                emit(e)
