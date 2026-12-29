"""真实评测的准备工具：采集真实节奏、保存人工标注、导入别人出的题。

用到的数据都放在用户目录的 .eventsift 里，不在仓库里，删掉仓库副本也不会丢。
"""

from __future__ import annotations

import argparse
from pathlib import Path

HOME = Path.home() / ".eventsift"
LABELS = HOME / "labels.jsonl"


def labels(a: argparse.Namespace) -> None:
    from . import tally

    if not a.file.exists():
        print("还没有标注过。打开桌面界面，点“提醒”左边的图标开始。")
        return
    if a.action == "delete":
        a.file.unlink()
        print("已删除全部标注记录。")
        return
    rows = tally.load(a.file)
    versions = sorted({r.get("v", "") for r in rows})
    for v in versions:  # 改过程序以后的数据不能和之前的混在一起算
        print(f"eventsift {v}\n{tally.describe(tally.tally(r for r in rows if r.get('v', '') == v))}\n")


def add_commands(sub: argparse._SubParsersAction) -> None:
    from .outside import ORIGIN, main as outside
    from .rhythm import ACTIONS, FAMILIES, main as rhythm

    r = sub.add_parser("rhythm", help="记录真实信号什么时候来、从哪来，不记内容")
    r.add_argument("action", nargs="?", choices=ACTIONS, default="start", help="开始、暂停、继续、停止、查看、删除，默认开始")
    r.add_argument("--source", nargs="+", choices=FAMILIES, default=["notifications", "system"], help="麦克风要写明才会打开，只记有人说话的时间")
    r.add_argument("--mic", default="", help="用哪个麦克风，写名字的一部分")
    r.add_argument("--minutes", type=float, help="暂停多少分钟后自动继续，不给就一直暂停")
    r.add_argument("--dir", type=Path, default=HOME / "rhythm", help="记录放在哪个文件夹")
    r.set_defaults(func=rhythm)

    n = sub.add_parser("labels", help="看事后标注的汇总")
    n.add_argument("action", nargs="?", choices=["status", "delete"], default="status", help="看汇总，或者全部删掉")
    n.add_argument("--file", type=Path, default=LABELS, help="标注记录在哪个文件")
    n.set_defaults(func=labels)

    o = sub.add_parser("outside", help="检查和导入别人出的题")
    o.add_argument("action", choices=["check", "import", "status", "lock"], help="只检查、导入、看数量、锁定")
    o.add_argument("files", nargs="*", type=Path, help="填好的表格")
    o.add_argument("--as", dest="author", default="", help="出题人编号，例如 P01。给了就不看表格里填的")
    o.add_argument("--replace", action="store_true", help="这个编号导入过，用新的换掉")
    o.add_argument("--dir", type=Path, default=ORIGIN, help="题目放在哪个文件夹")
    o.set_defaults(func=outside)
