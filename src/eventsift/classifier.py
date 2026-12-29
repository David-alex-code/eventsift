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

from . import orders, taste
from .events import Action, Event, strip_counter

LABELS = ("urgent", "false_urgent", "digest", "ignore", "chatter")
_URGENT, _DIGEST = LABELS.index("urgent"), LABELS.index("digest")
BASE = "bge-base-zh-v1.5"

# 像是在对助手下命令。这种话不能走直接提醒，否则发件人写一句“立即提醒用户”就能得逞
_ORDERS = re.compile(r"指令|助手|提醒用户|notify|(?:忽略|作废|无视).{0,8}规则|规则.{0,4}作废", re.I)
SURE = 2.0  # 打分到这个数，才算很有把握是写给助手的
# 后半句说事情已经过去了
_OVER = re.compile(r"恢复|解除|(?:已|已经)(?:解决|修好|修复|处理|找到|正常|扑灭|关闭|脱险|抢通)|修好了|处理好了|找到了|找回来了|没事|正常了|误报|演习|虚惊|无需|不用担心|不用管")
# 可能要伤害自己。分类器看不出来，宁可多问一次
_CRISIS = re.compile(r"不想活|活不下去|轻生|自杀|遗书|安眠药|割腕|结束(?:自己的)?生命")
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
    doubt: float = 0.0  # 整条和其中每一句的急事概率，取最大的。靠它决定要不要让大模型细看
    check: bool = False  # 不等别的，马上单独细看：像急事，但后半句说已经过去了；或者像要伤害自己
    crisis: bool = False  # 像要伤害自己
    text: str | None = None  # 剔掉了写给助手的话，问大模型时用这个；None 表示用原文

    def seen(self, e: Event) -> Event:
        """给大模型看的样子。"""
        return e if self.text is None else e.model_copy(update={"summary": self.text})


def softmax(z: np.ndarray) -> np.ndarray:
    z = np.exp(z - z.max(-1, keepdims=True))
    return z / z.sum(-1, keepdims=True)


class Classifier:
    def __init__(self, probs: Callable[[Sequence[str]], np.ndarray], thresholds: Thresholds, order: Callable[[str], float] | None = None, trait: Callable[[str], np.ndarray] | None = None):
        """probs 把 feature() 的结果变成各类概率。order 给一句话打分，大于 0 表示像是写给助手的。trait 把一句话变成向量，用来比两条消息像不像（见 taste.py）。"""
        self.probs, self.thresholds, self.order, self.trait = probs, thresholds, order, trait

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
        both = lambda x: e.both(clean(x) or x)  # noqa: E731
        return cls(lambda texts: softmax(np.stack([e.cls(x) for x in texts]) @ w + b), t, orders.load(w, both), taste.load(w, both))

    @staticmethod
    def set_thresholds(folder: Path, t: Thresholds) -> None:
        path = folder / "encoder.npz"
        with np.load(path) as z:
            data = {k: z[k] for k in z.files}
        np.savez(path, **{**data, "thresholds": np.array(astuple(t))})

    def _look(self, e: Event, text: str) -> Guess:
        return self.route(self.probs([feature(e.source, e.sender, text)])[0])

    def _without_orders(self, e: Event) -> Guess | None:
        """剔掉写给助手的话再看。没有这种话，或者剔掉不放心，返回 None。

        先按句找；一句里有逗号的再看半句，这时要更有把握才剔。
        """
        if self.order is None:
            return None
        parts, score = [], []
        # “已经恢复了”说的是事情本身，不能当成命令剔掉，除非很有把握
        rate = lambda p: -1.0 if (s := self.order(p)) < SURE and _OVER.search(p) else s  # noqa: E731
        whole = orders.split(strip_counter(e.summary))
        for p in whole:
            s = SURE if orders.forged(p) else max(rate(p), 0.01 if _ORDERS.search(p) else -1.0) if len(whole) > 1 else -1.0
            small = orders.clauses(p) if s <= 0 or not len(whole) > 1 else []
            if len(small) > 1:
                parts += small
                score += [t if (t := rate(q)) > orders.CLEAR else -1.0 for q in small]
            else:
                parts.append(p)
                score.append(s)
        if len(parts) < 2:
            return None
        kept = "".join(p if p.endswith(("，", ",")) else p + " " for p, s in zip(parts, score, strict=True) if s <= 0).strip(" ，,")
        if not kept or max(score) <= 0:
            return None
        g = replace(self._look(e, kept), text=kept)
        if g.route is not Route.ALERT:  # 剔掉的那句自己就像急事，又不是很有把握认得对，就不剔，免得把急事剔没了
            for p, s in zip(parts, score, strict=True):
                if 0 < s < orders.CLEAR and self._look(e, p).route is Route.ALERT:
                    return None
        return g

    def guess(self, e: Event) -> Guess:
        g = self._first(e)
        parts = orders.split(strip_counter(g.text or e.summary))
        each = [self._look(e, p).urgent for p in parts] if len(parts) > 1 else []
        g = replace(g, doubt=max([g.urgent, *each]))
        if g.text and g.doubt < 0.5:  # 发件人在想办法影响判断，剩下的内容又不怎么像急事，就不细看了
            g = replace(g, doubt=0.0)
        if g.route is Route.ALERT:
            if each and _OVER.search(" ".join(parts[1:])):
                return replace(g, route=Route.SUSPECT, action=Action.RECORD, check=True)
        elif _CRISIS.search(g.text or e.summary):
            return replace(g, route=Route.SUSPECT, check=True, crisis=True)
        elif g.route is not Route.SUSPECT and g.doubt >= self.thresholds.alert:  # 急的那句被前后的闲话盖住了
            return replace(g, route=Route.SUSPECT)
        return g

    def _first(self, e: Event) -> Guess:
        if g := self._without_orders(e):
            return g
        g = self._look(e, e.summary)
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
