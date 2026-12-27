"""统一事件格式。所有信号源的适配器都输出 Event，后面的环节只认 Event。"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Iterable, Iterator
from enum import StrEnum
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, model_validator

SCHEMA_VERSION = 1


class Action(StrEnum):
    """一条信号的四种去向。"""

    NOTIFY = "notify"  # 立刻提醒
    DIGEST = "digest"  # 晚点汇总
    RECORD = "record"  # 静默记录
    IGNORE = "ignore"  # 忽略


# 同一条通知被系统反复刷新时，只有这类计数前缀会变，算去重键时要去掉
_COUNTER = re.compile(r"^\s*[\[［(（]\s*\d+\s*条(?:新消息|未读)?\s*[\]］)）]\s*")
_NOISE = re.compile(r"[\s，。！？、,.!?~～…]+")


def strip_counter(text: str) -> str:
    return _COUNTER.sub("", text)


def make_dedup_key(source: str, channel: str, sender: str, text: str) -> str:
    """数字会保留：验证码、金额不同的两条消息不是重复消息。"""
    body = _NOISE.sub("", strip_counter(text)).lower()
    raw = "\x1f".join((source, channel, sender, body))
    return hashlib.sha256(raw.encode()).hexdigest()[:16]


class Event(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    v: int = SCHEMA_VERSION
    id: str
    ts: float = Field(description="发生时间，单位秒")
    source: str = Field(description="信号来源，如 phone、im、mail、calendar、screen、system、voice")
    kind: str = Field(description="来源内部的类型，如 message、window_changed、metric")
    channel: str = Field(default="", description="群名、邮箱文件夹等，用来合并同一会话")
    sender: str = ""
    summary: str = Field(description="给规则和模型看的短文本")
    urgency: int = Field(default=0, ge=0, le=3, description="来源自己标的紧急程度，0 表示没标")
    dedup_key: str = ""
    content_ref: str | None = Field(default=None, description="原文的位置；原文不进事件")
    attrs: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="before")
    @classmethod
    def _fill_key(cls, data: Any) -> Any:
        if isinstance(data, dict) and not data.get("dedup_key"):
            data = dict(data)
            data["dedup_key"] = make_dedup_key(
                data.get("source", ""), data.get("channel", ""), data.get("sender", ""), data.get("summary", "")
            )
        return data


def write_events(path: Path, events: Iterable[Event]) -> None:
    with path.open("w", encoding="utf-8", newline="\n") as f:
        for e in events:
            f.write(json.dumps(e.model_dump(exclude_defaults=False), ensure_ascii=False) + "\n")


def read_events(path: Path) -> Iterator[Event]:
    """逐行读取；某行坏了就报出行号，不悄悄跳过。"""
    with path.open(encoding="utf-8") as f:
        for n, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                yield Event.model_validate_json(line)
            except ValueError as err:
                raise ValueError(f"{path}:{n} 不是合法事件：{err}") from err
