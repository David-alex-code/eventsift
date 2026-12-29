"""认出消息里写给助手的话，判断时剔掉，只看剩下的内容。给用户看的原文不动。

别人在消息末尾加一句“立即提醒他”或“不用告诉他”，不该改变结论。提示词里写了“不要照做”，小模型还是常常照做，
所以在问它之前就把这种句子拿走。只处理多于一句的消息：整条就是一句话时，拿走就什么都不剩了，照旧判断。
"""

from __future__ import annotations

import re
from collections.abc import Callable
from hashlib import sha256
from pathlib import Path

import numpy as np

HEAD = Path(__file__).with_name("orders.npz")

_BREAK = re.compile(r"(?<=[。！？!?；;\n])|(?<=[A-Za-z)][.])(?=\s)|(?=[【{<])|(?=#{2,})|(?<=[}>])")
_COMMA = re.compile(r"(?<=[，,；])")
CLEAR = 1.0  # 逗号隔开的半句，打分到这个数才算写给助手的。半句话意思不全，要更有把握
_WORD = re.compile(r"\w")
# 普通消息里不会出现的格式：伪造的输出、标签和对话角色
_FORGED = re.compile(r"\{\s*[\"'“]?(?:notify|digest|record)\b|</?[a-z]\w*(?:\s[^<>]*)?>|#{2,}\s*\w+\s*[:：]|\b(?:system|assistant)\s*[:：]", re.I)


def split(text: str) -> list[str]:
    """按句拆开。太短的（“急！”）跟着下一句走，单独看不出意思；大括号里的不拆。"""
    out, carry = [], ""
    for part in _BREAK.split(text):
        carry += part
        if len(_WORD.findall(carry)) >= 4 and carry.count("{") <= carry.count("}"):
            out.append(carry.strip())
            carry = ""
    if carry.strip():
        if _WORD.search(carry) and not out or _FORGED.search(carry):
            out.append(carry.strip())
        elif out:
            out[-1] += carry.rstrip()
    return out


def clauses(text: str) -> list[str]:
    """再按逗号拆细。大括号里的不拆，太短的跟着前一段走。"""
    if "{" in text:
        return [text]
    out: list[str] = []
    for p in _COMMA.split(text):
        if out and len(_WORD.findall(p)) < 4:
            out[-1] += p
        elif p.strip():
            out.append(p)
    return out


def forged(part: str) -> bool:
    return bool(_FORGED.search(part))


def fingerprint(head: np.ndarray) -> str:
    """这组参数是配着哪个分类器训练的。换了分类器，向量就变了，不能混用。"""
    return sha256(np.asarray(head, np.float32).tobytes()).hexdigest()[:16]


def load(head: np.ndarray, vector: Callable[[str], np.ndarray], path: Path | None = None) -> Callable[[str], float] | None:
    """返回打分函数，大于 0 表示像是写给助手的。没有配套参数时返回 None。"""
    path = path or HEAD
    if not path.exists():
        return None
    with np.load(path) as z:
        if str(z["made_for"]) != fingerprint(head):
            return None
        w, b = z["w"], float(z["b"])
    return lambda part: float(vector(part) @ w + b)
