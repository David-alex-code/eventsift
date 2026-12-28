"""检查和导入别人出的题。

题目存在用户目录，不进仓库。程序只报行号和问题，不显示题目内容，这样调程序的人不会提前看到题。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import zipfile
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass, field
from datetime import date
from decimal import Decimal
from pathlib import Path
from typing import Any
from xml.etree import ElementTree

ORIGIN = Path.home() / ".eventsift" / "outside"
WARNING = "这里是别人出的考题，只用来出最终成绩。不得用于训练、写规则、调提示词或调参数，也不要给写程序的人和 AI 看。\n"

ABOUT, MESSAGES, SAYINGS = "先填这里", "写消息", "怎么吩咐"
FROM = {"聊天消息": ("im", "message"), "邮件": ("mail", "message"), "应用通知": ("phone", "notification"), "身边有人说话": ("voice", "transcript")}
WANT = {"马上打断我": "notify", "晚点告诉我": "digest", "不用告诉我": "none"}
SHARE = {"可以公开": True, "只用来算分": False}
ASKED = {"notify": 15, "digest": 10, "none": 15}  # 请每个人各写几条
LONGEST = 500

# 出题说明里请大家不要写真实信息，这里再拦一道
_PRIVATE = (
    ("像手机号", re.compile(r"(?<!\d)1[3-9]\d[ -]?\d{4}[ -]?\d{4}(?!\d)")),
    ("像证件号或银行卡号", re.compile(r"(?<!\d)\d{15,19}(?!\d)|(?<!\d)\d{17}[Xx]")),
    ("像邮箱地址", re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+")),
)
_NOISE = re.compile(r"[\W_]+")
_CELL = re.compile(r"([A-Z]+)\d+")


class BadSheet(ValueError):
    pass


def _xml(z: zipfile.ZipFile, name: str) -> ElementTree.Element:
    info = z.getinfo(name)
    if info.file_size > 20_000_000:
        raise BadSheet("表格太大，不像是填好的出题表")
    raw = z.read(name)
    if b"<!DOCTYPE" in raw:  # 正常的表格没有这个，恶意文件会用它撑爆内存
        raise BadSheet("表格内容不正常，没有读")
    return ElementTree.fromstring(raw)


def _text(node: ElementTree.Element) -> str:
    """一格可能分成几段不同格式的文字；注音不算。"""
    return "".join(t.text or "" for path in ("{*}t", "{*}r/{*}t") for t in node.findall(path))


def read_sheets(path: Path) -> dict[str, dict[int, list[str]]]:
    """读 xlsx：表名 → 行号 → 各列文字。只用标准库。"""
    try:
        with zipfile.ZipFile(path) as z:
            names = set(z.namelist())
            shared = [_text(si) for si in _xml(z, "xl/sharedStrings.xml").findall("{*}si")] if "xl/sharedStrings.xml" in names else []
            targets = {r.get("Id"): r.get("Target", "") for r in _xml(z, "xl/_rels/workbook.xml.rels")}
            out = {}
            for s in _xml(z, "xl/workbook.xml").iterfind("{*}sheets/{*}sheet"):
                rid = next(v for k, v in s.attrib.items() if k.endswith("}id"))
                target = targets[rid]
                sheet = _xml(z, target.lstrip("/") if target.startswith("/") else f"xl/{target}")
                out[s.get("name", "")] = {int(r.get("r")): _row(r, shared) for r in sheet.iterfind("{*}sheetData/{*}row")}
            return out
    except (zipfile.BadZipFile, KeyError, StopIteration, ElementTree.ParseError, TypeError) as err:
        raise BadSheet("读不了这个文件。请另存为 .xlsx 再试") from err


def _row(row: ElementTree.Element, shared: list[str]) -> list[str]:
    out: list[str] = []
    for c in row.findall("{*}c"):
        m = _CELL.fullmatch(c.get("r", ""))
        n = 0
        for ch in m[1] if m else "":
            n = n * 26 + ord(ch) - 64
        out += [""] * ((n or len(out) + 1) - len(out))
        kind, v = c.get("t"), c.findtext("{*}v") or ""
        if kind == "s":
            v = shared[int(v)]
        elif kind == "inlineStr":
            v = "".join(_text(x) for x in c.findall("{*}is"))
        elif kind in (None, "n") and v:
            v = format(Decimal(v), "f")  # 长数字不写成 1E+10
            v = v.rstrip("0").rstrip(".") if "." in v else v
        out[(n or len(out)) - 1] = re.sub(r"\s+", " ", v).strip()
    return out


def _table(rows: dict[int, list[str]], *heads: str) -> list[tuple[int, dict[str, str]]]:
    """按表头的字找列，列被挪动过也认得。"""
    for n, row in sorted(rows.items()):
        where = {h: next((i for i, cell in enumerate(row) if cell.startswith(h)), None) for h in heads}
        if None not in where.values():
            return [(k, {h: r[i] if i < len(r) else "" for h, i in where.items()}) for k, r in sorted(rows.items()) if k > n]
    raise BadSheet(f"找不到表头“{heads[0]}”，请用原来的模板填")


@dataclass
class Paper:
    """一个人出的一份题。problems 不为空就不能导入。"""

    author: str = ""
    public: bool = False
    messages: list[dict[str, Any]] = field(default_factory=list)
    sayings: list[dict[str, str]] = field(default_factory=list)
    problems: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)


def plain(text: str) -> str:
    return _NOISE.sub("", text).lower()


def seen_texts(root: Path | None = None) -> set[str]:
    """开发时用过的句子。和它们一样的题要标出来，成绩里分开算。"""
    from dataclasses import fields

    from ..corpus import Bank, Item
    from ..scenarios import BANKS

    out = {plain(i.text) for b in BANKS.values() for f in fields(Bank) for i in getattr(b, f.name) if isinstance(i, Item)}
    train = (root or Path(__file__).parents[3]) / "training" / "train.jsonl"
    if train.exists():
        with train.open(encoding="utf-8") as f:
            out |= {plain(json.loads(line)["text"]) for line in f if line.strip()}
    return out


def _private(where: str, texts: Iterable[str]) -> list[str]:
    return [f"{where}：里面有一串{what}，请换成编的（例如把几位数字改成 X）" for what, p in _PRIVATE if any(p.search(t) for t in texts)]


def check(path: Path, author: str = "", used: frozenset[str] | set[str] = frozenset(), seen: frozenset[str] | set[str] = frozenset()) -> Paper:
    """used 是别的出题人写过的，重复了不收；seen 是开发时用过的，只标记。"""
    sheets, p = read_sheets(path), Paper()
    if missing := [n for n in (ABOUT, MESSAGES) if n not in sheets]:
        raise BadSheet(f"缺少“{'”“'.join(missing)}”这一页，请用原来的模板填")

    about = {r[0]: r[1] if len(r) > 1 else "" for r in sheets[ABOUT].values() if r and r[0]}
    p.author = author or about.get("你的编号", "")
    if not re.fullmatch(r"P\d\d", p.author):
        p.problems.append("编号要写成 P01 这样，不要写名字。也可以导入时用 --as P01 指定")
    if about.get("都是编的或改写过的吗") != "是":
        p.problems.append("“都是编的或改写过的吗”要选“是”，否则可能带着真实的隐私")
    if about.get("用 AI 写了吗") != "没有":
        p.problems.append("“用 AI 写了吗”要选“没有”，用 AI 写的不能当考题")
    if (share := about.get("可以公开吗", "")) not in SHARE:
        p.problems.append("“可以公开吗”没有选")
    p.public = SHARE.get(share, False)

    mine: dict[str, int] = {}
    for n, r in _table(sheets[MESSAGES], "从哪来", "谁发的", "群名", "消息内容", "你希望怎样", "为什么"):
        if not any(r.values()):
            continue
        where = f"“{MESSAGES}”第 {n} 行"
        source, who, group, text, want = r["从哪来"], r["谁发的"], r["群名"], r["消息内容"], r["你希望怎样"]
        bad = [f"{where}：没有写消息内容"] if not text else []
        if source not in FROM:
            bad.append(f"{where}：“从哪来”要从下拉里选")
        if want not in WANT:
            bad.append(f"{where}：“你希望怎样”要从下拉里选")
        if not who and source != "身边有人说话":
            bad.append(f"{where}：没有写谁发的")
        if len(text) > LONGEST:
            bad.append(f"{where}：超过 {LONGEST} 字")
        bad += _private(where, r.values())
        key = plain(text) or text
        if text and key in mine:
            bad.append(f"{where}：和第 {mine[key]} 行一样")
        elif text and key in used:
            bad.append(f"{where}：和别人写的一样，请换一条")
        mine.setdefault(key, n)
        p.problems += bad
        if bad:
            continue
        src, kind = FROM[source]
        channel, sender = {"im": (group or who, who), "mail": ("收件箱", who), "phone": (who, who), "voice": ("麦克风", "环境")}[src]
        p.messages.append(
            {"id": f"{p.author}-m{len(p.messages) + 1:02d}", "source": src, "kind": kind, "channel": channel, "sender": sender, "text": text,
             "want": WANT[want], "why": r["为什么"], "seen": key in seen}
        )  # fmt: skip

    if SAYINGS in sheets:
        for n, r in _table(sheets[SAYINGS], "你会怎么说", "还应该马上告诉你的", "不该再打断你的"):
            if not any(r.values()):
                continue
            say, still, quiet = r.values()
            where = f"“{SAYINGS}”第 {n} 行"
            bad = [f"{where}：没有写你会怎么说"] if not say else []
            if not (still or quiet):
                bad.append(f"{where}：后面两格至少写一格")
            bad += [f"{where}：要写成“谁：说了什么”" for t in (still, quiet) if t and not re.match(r"[^:：]+[:：].+", t)]
            bad += _private(where, r.values())
            p.problems += bad
            if not bad:
                p.sayings.append({"id": f"{p.author}-s{len(p.sayings) + 1}", "say": say, "still": still, "quiet": quiet})

    if not p.messages and not p.problems:
        p.problems.append("一条消息都没有写")
    got = Counter(m["want"] for m in p.messages)
    for label, key in WANT.items():
        if got[key] < ASKED[key]:
            p.notes.append(f"“{label}”写了 {got[key]} 条，请的是 {ASKED[key]} 条")
    if same := sum(m["seen"] for m in p.messages):
        p.notes.append(f"有 {same} 条和开发时用过的句子一样，已标记，成绩里要分开算")
    return p


class Box:
    """题库文件夹。一个人一个文件，反悔了删掉那个文件就行。"""

    def __init__(self, folder: Path):
        self.folder, self.lock_file = Path(folder), Path(folder) / "locked.json"

    def papers(self) -> list[Path]:
        return sorted(self.folder.glob("P[0-9][0-9].json"))

    def load(self) -> list[dict[str, Any]]:
        return [json.loads(p.read_text("utf-8")) for p in self.papers()]

    def digest(self) -> str:
        h = hashlib.sha256()
        for p in self.papers():
            h.update(p.name.encode() + b"\0" + p.read_bytes() + b"\0")
        return h.hexdigest()

    def locked(self) -> str | None:
        return json.loads(self.lock_file.read_text("utf-8"))["sha256"] if self.lock_file.exists() else None

    def lock(self) -> str:
        if not self.papers():
            raise ValueError("还没有题，不能锁定")
        if self.locked() is None:
            self.lock_file.write_text(json.dumps({"sha256": self.digest(), "date": f"{date.today()}"}), "utf-8")
        return self.locked()

    def add(self, p: Paper, replace: bool = False) -> None:
        if p.problems:
            raise ValueError("还有问题没改，不能导入")
        if self.locked():
            raise ValueError("题库已经锁定，不能再改。要加题，请用 --dir 另建一套")
        path = self.folder / f"{p.author}.json"
        if path.exists() and not replace:
            raise ValueError(f"{p.author} 导入过了。要换成新的，加上 --replace")
        self.folder.mkdir(parents=True, exist_ok=True)
        (self.folder / "不得用于调参.txt").write_text(WARNING, "utf-8")
        row = {"notice": WARNING.strip(), "author": p.author, "public": p.public, "messages": p.messages, "sayings": p.sayings}
        path.write_text(json.dumps(row, ensure_ascii=False, indent=1) + "\n", "utf-8", newline="\n")

    def summary(self) -> str:
        papers = self.load()
        if not papers:
            return "还没有导入过题。"
        want = Counter(m["want"] for p in papers for m in p["messages"])
        out = [
            f"{len(papers)} 个人，消息 {sum(want.values())} 条（" + "，".join(f"{k} {want[v]}" for k, v in WANT.items()) + f"），吩咐 {sum(len(p['sayings']) for p in papers)} 句。",
            f"可以公开的 {sum(p['public'] for p in papers)} 份；和开发时用过的句子一样的 {sum(m['seen'] for p in papers for m in p['messages'])} 条。",
        ]
        if n := want["notify"]:
            most = max(sum(m["want"] == "notify" for m in p["messages"]) for p in papers)
            if len(papers) > 1 and most > 0.25 * n:
                out.append(f"有一个人写的急事占了 {most / n:.0%}，偏多，最好再找几个人。")
        if lock := self.locked():
            out.append(f"已锁定：{lock}" if lock == self.digest() else "！锁定之后题目被改过，这套题不能再出成绩。")
        return "\n".join(out)


def main(a: argparse.Namespace) -> None:
    box = Box(a.dir)
    if a.action == "status":
        return print(box.summary())
    if a.action == "lock":
        try:
            return print(f"已锁定，之后不能再加题。请把这串校验值提交进仓库：\n{box.lock()}")
        except ValueError as err:
            raise SystemExit(str(err)) from None
    if not a.files:
        raise SystemExit("要写明检查哪个文件")
    if a.author and len(a.files) > 1:
        raise SystemExit("--as 一次只能用于一个文件")
    seen, failed = seen_texts(), 0
    for path in a.files:
        try:
            author = check(path, a.author).author
            used = {plain(m["text"]) for q in box.load() if q["author"] != author for m in q["messages"]}  # 换新版时，不和自己的旧版比
            p = check(path, author, used, seen)
            if a.action == "import" and not p.problems:
                box.add(p, a.replace)
        except (OSError, ValueError) as err:
            print(f"✗ {path.name}：{err}")
            failed += 1
            continue
        done = "没有导入" if p.problems else "已导入" if a.action == "import" else "没有问题"
        print(f"{'✗' if p.problems else '✓'} {path.name}：{done}，消息 {len(p.messages)} 条，吩咐 {len(p.sayings)} 句")
        for line in p.problems + [f"提醒：{n}" for n in p.notes]:
            print(f"    {line}")
        failed += bool(p.problems)
    if failed:
        raise SystemExit(1)
