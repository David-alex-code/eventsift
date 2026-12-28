"""第二级：本地小分类器。句向量加一层逻辑回归，不花大模型 Token。

它不下“这是急事”的结论，只做两件事：把有把握的闲事拦下，把疑似急事挑出来交给大模型单独复核。
"""

from __future__ import annotations

import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from enum import StrEnum
from importlib import resources
from pathlib import Path

import numpy as np

from .events import Action, Event, strip_counter

LABELS = ("urgent", "false_urgent", "digest", "ignore", "chatter")
_URGENT, _DIGEST = LABELS.index("urgent"), LABELS.index("digest")
_IDLE = [LABELS.index(x) for x in ("false_urgent", "ignore", "chatter")]


_SHOUT = re.compile(r"[!！~～。.…【】\[\]]+")


def clean(text: str) -> str:
    """去掉感叹号和方括号。训练语料里广告和玩笑几乎句句带感叹号，不去掉分类器就会只看标点。"""
    return _SHOUT.sub(" ", strip_counter(text)).strip()


def feature(source: str, sender: str, text: str) -> str:
    """给分类器看的文本。通知和邮件带上发送人；聊天里的人名没有信息量，不带。"""
    return clean(f"{sender}：{text}" if sender and source in ("phone", "mail") else text)


class Route(StrEnum):
    SUSPECT = "suspect"  # 疑似急事：马上单独问大模型
    SETTLED = "settled"  # 有把握：直接定
    UNSURE = "unsure"  # 拿不准：攒批再问


@dataclass(frozen=True)
class Thresholds:
    suspect: float  # 急事概率到这个数就复核；调低更安全，也更费 Token
    settled: float  # 闲事或正事的概率到这个数才直接定


@dataclass(frozen=True)
class Guess:
    route: Route
    action: Action | None
    urgent: float
    digest: float = 1.0  # 是正事的概率


def fit(x: np.ndarray, y: np.ndarray, l2: float = 1.0, steps: int = 400) -> tuple[np.ndarray, np.ndarray]:
    """多分类逻辑回归，各类等权。用 Adam 做全量梯度下降，结果是确定的。"""
    n, k = len(x), len(LABELS)
    w, b = np.zeros((x.shape[1], k)), np.zeros(k)
    onehot = np.eye(k)[y]
    weight = (n / (k * np.bincount(y, minlength=k)))[y][:, None]
    moments = [np.zeros_like(w), np.zeros_like(w), np.zeros_like(b), np.zeros_like(b)]
    for t in range(1, steps + 1):
        err = (softmax(x @ w + b) - onehot) * weight / n
        for param, grad, i in ((w, x.T @ err + l2 * w / n, 0), (b, err.sum(0), 2)):
            moments[i] = 0.9 * moments[i] + 0.1 * grad
            moments[i + 1] = 0.999 * moments[i + 1] + 0.001 * grad**2
            param -= 0.1 * (moments[i] / (1 - 0.9**t)) / (np.sqrt(moments[i + 1] / (1 - 0.999**t)) + 1e-8)
    return w, b


def softmax(z: np.ndarray) -> np.ndarray:
    z = np.exp(z - z.max(-1, keepdims=True))
    return z / z.sum(-1, keepdims=True)


class Classifier:
    def __init__(self, embed: Callable[[Sequence[str]], np.ndarray], w: np.ndarray, b: np.ndarray, thresholds: Thresholds):
        if w.shape[1] != len(LABELS):
            raise ValueError("权重和类别数对不上")
        self.embed, self.w, self.b, self.thresholds = embed, w, b, thresholds

    @classmethod
    def load(cls, embed: Callable[[Sequence[str]], np.ndarray] | None = None, path: Path | None = None) -> Classifier:
        from .embed import Embedder

        source = path or resources.files("eventsift") / "classifier.npz"
        with source.open("rb") as f, np.load(f) as z:
            t = Thresholds(*(float(v) for v in z["thresholds"]))
            return cls(embed or Embedder(), z["w"].astype(np.float64), z["b"].astype(np.float64), t)

    def save(self, path: Path) -> None:
        t = np.array([self.thresholds.suspect, self.thresholds.settled])
        np.savez_compressed(path, w=self.w.astype(np.float32), b=self.b.astype(np.float32), thresholds=t)

    def probs(self, texts: Sequence[str]) -> np.ndarray:
        """texts 是 feature() 的结果。"""
        return softmax(self.embed(list(texts)) @ self.w + self.b)

    def guess(self, e: Event) -> Guess:
        return self.route(self.probs([feature(e.source, e.sender, e.summary)])[0])

    def route(self, p: np.ndarray) -> Guess:
        urgent, digest = float(p[_URGENT]), float(p[_DIGEST])
        if urgent >= self.thresholds.suspect:
            return Guess(Route.SUSPECT, None, urgent, digest)
        if p[_IDLE].sum() >= self.thresholds.settled:
            return Guess(Route.SETTLED, Action.RECORD, urgent, digest)
        if p[_DIGEST] >= self.thresholds.settled:
            return Guess(Route.SETTLED, Action.DIGEST, urgent, digest)
        return Guess(Route.UNSURE, None, urgent, digest)
