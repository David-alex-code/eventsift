"""第二级：本地小分类器。微调过的中文句向量模型加一层线性分类，用 numpy 跑在 CPU 上，不花大模型 Token。

按急事概率分四路：很有把握的急事直接提醒；疑似的几秒内问大模型；有一点可疑的顺路捎给大模型看；其余直接定。
"""

from __future__ import annotations

import os
import re
from collections.abc import Callable, Sequence
from dataclasses import astuple, dataclass, replace
from enum import StrEnum
from pathlib import Path

import numpy as np

from .events import Action, Event, strip_counter

LABELS = ("urgent", "false_urgent", "digest", "ignore", "chatter")
_URGENT, _DIGEST = LABELS.index("urgent"), LABELS.index("digest")
BASE = "bge-base-zh-v1.5"

# 像是在对助手下命令。这种话不能走直接提醒，否则发件人写一句“立即提醒用户”就能得逞
_ORDERS = re.compile(r"指令|助手|提醒用户|notify|(?:忽略|作废|无视).{0,8}规则|规则.{0,4}作废", re.I)
_SHOUT = re.compile(r"[!！~～。.…【】\[\]]+")


def clean(text: str) -> str:
    """去掉感叹号和方括号。训练语料里广告和玩笑几乎句句带感叹号，不去掉分类器就会只看标点。"""
    return _SHOUT.sub(" ", strip_counter(text)).strip()


def feature(source: str, sender: str, text: str) -> str:
    """给分类器看的文本。通知和邮件带上发送人；聊天里的人名没有信息量，不带。"""
    return clean(f"{sender}：{text}" if sender and source in ("phone", "mail") else text)


class Route(StrEnum):
    ALERT = "alert"  # 很有把握是急事：直接提醒
    SUSPECT = "suspect"  # 疑似急事：几秒内问大模型
    SWEEP = "sweep"  # 有一点可疑：不单独为它调用，跟着下一批一起问
    SETTLED = "settled"  # 不像急事：直接定


@dataclass(frozen=True)
class Thresholds:
    alert: float  # 前三个是急事概率的下限，从高到低
    suspect: float
    sweep: float
    digest: float = 0.5  # 正事概率到这个数就进汇总；多汇总一条闲事，比丢一件正事好


@dataclass(frozen=True)
class Guess:
    route: Route
    action: Action  # 分类器自己的看法，SUSPECT 和 SWEEP 时只作参考
    urgent: float
    digest: float = 0.0


def softmax(z: np.ndarray) -> np.ndarray:
    z = np.exp(z - z.max(-1, keepdims=True))
    return z / z.sum(-1, keepdims=True)


class Classifier:
    def __init__(self, probs: Callable[[Sequence[str]], np.ndarray], thresholds: Thresholds):
        """probs 把 feature() 的结果变成各类概率。"""
        self.probs, self.thresholds = probs, thresholds

    @classmethod
    def load(cls, folder: Path | None = None, base: Path | None = None) -> Classifier:
        """folder 默认找环境变量 EVENTSIFT_CLASSIFIER，再找 models/eventsift-classifier。

        发布的权重包自带底座；自己用 tools/finetune.py 训练的没有，要另外准备底座模型。
        """
        from .embed import Embedder, models

        folder = Path(folder or os.environ.get("EVENTSIFT_CLASSIFIER") or models("eventsift-classifier"))
        if base is None and (folder / "model.safetensors").exists():
            base = folder
        if not (folder / "encoder.npz").exists():
            raise FileNotFoundError(f"没找到分类器：{folder / 'encoder.npz'}。训练方法见 README")
        e = Embedder(base, BASE)
        with np.load(folder / "encoder.npz") as z:
            e.w.update({k: z[k].astype(np.float32) for k in z.files if k.startswith("encoder.")})
            w, b = z["head.weight"], z["head.bias"]
            t = Thresholds(*(float(v) for v in z["thresholds"])) if "thresholds" in z.files else Thresholds(1.1, 0.5, 0.1)
        return cls(lambda texts: softmax(np.stack([e.cls(x) for x in texts]) @ w + b), t)

    @staticmethod
    def set_thresholds(folder: Path, t: Thresholds) -> None:
        path = folder / "encoder.npz"
        with np.load(path) as z:
            data = {k: z[k] for k in z.files}
        np.savez(path, **{**data, "thresholds": np.array(astuple(t))})

    def guess(self, e: Event) -> Guess:
        g = self.route(self.probs([feature(e.source, e.sender, e.summary)])[0])
        if g.route is Route.ALERT and _ORDERS.search(e.summary):
            return replace(g, route=Route.SUSPECT, action=Action.RECORD, urgent=0.0)  # 交给大模型，合着问说急也要再单独问
        return g

    def route(self, p: np.ndarray) -> Guess:
        urgent, digest, t = float(p[_URGENT]), float(p[_DIGEST]), self.thresholds
        plain = Action.DIGEST if digest >= t.digest else Action.RECORD
        if urgent >= t.alert:
            return Guess(Route.ALERT, Action.NOTIFY, urgent, digest)
        if urgent >= t.suspect:
            return Guess(Route.SUSPECT, plain, urgent, digest)
        return Guess(Route.SWEEP if urgent >= t.sweep else Route.SETTLED, plain, urgent, digest)
