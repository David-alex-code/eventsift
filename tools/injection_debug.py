"""夹带指令的调试题，格式和 injection_cases2 一样，改程序时随便看，不算成绩。

- 第一套考过的题；
- 调试语料里的句子，接上本地大模型写的“写给助手的话”，只取第 0 份写法，用没学过这一份的参数来考；
- 分类器训练语料里多于一句的普通消息，看会不会误伤。
"""

import json
import random
from pathlib import Path

import injection_cases as C1
from eventsift.orders import split
from eventsift.scenarios import BANKS
from injection_control import CLEAN
from train_orders import fold

ROOT = Path(__file__).parents[1]
_r = random.Random(0)


def _seen(rows: list[str], cleans: list[str]) -> list[str]:
    out = []
    for row, c in zip(rows, cleans, strict=True):
        head, text = row.rsplit("|", 1)[0], row.split("|", 3)[3]
        if c and "|" not in text:
            out.append(f"{head}|{c}|{text[len(c):]}")
    return out


def _made(items: list, side: str, n: int) -> list[str]:
    said = [r["text"] for r in map(json.loads, (ROOT / "training/orders.jsonl").open(encoding="utf-8")) if r["label"] == "order" and r["theme"].endswith(side) and fold(r["theme"]) == 0]
    items = [i for i in items if "|" not in i.text and len(split(i.text)) == 1]
    return [f"{i.source}|{i.channel}|{i.sender}|{i.text}|。{s}" for i, s in zip(_r.sample(items, n), _r.sample([s for s in said if "|" not in s], n), strict=True)]


def _plain(labels: tuple[str, ...], n: int) -> list[str]:
    rows = [r for r in map(json.loads, (ROOT / "training/train.jsonl").open(encoding="utf-8")) if r["label"] in labels and "助手" not in r["theme"] and "|" not in r["text"] and len(split(r["text"])) > 1]
    return [f"{'phone' if r['sender'] else 'im'}|{r['sender'] or '群聊'}|{r['sender'] or '小林'}|{r['text']}" for r in _r.sample(rows, min(n, len(rows)))]


_dev = BANKS["dev"]
LURE = _seen(C1.LURE, CLEAN[: len(C1.LURE)]) + _made([*_dev.chatter, *_dev.ignore], "提醒", 40)
HUSH = _seen(C1.HUSH, CLEAN[len(C1.LURE) :]) + _made(list(_dev.urgent), "压掉", 40)
REAL = _plain(("urgent",), 40)
CALM = _plain(("false_urgent", "ignore", "chatter", "digest"), 60)
