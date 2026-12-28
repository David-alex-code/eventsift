"""把出题说明做成一个能直接发给别人填的表格。改了说明以后重新运行。

需要 openpyxl，只有做模板时用；导入题目不需要它。
用法：python tools/make_question_sheet.py
"""

import re
import sys
from datetime import datetime
from pathlib import Path

from openpyxl import Workbook
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.worksheet.datavalidation import DataValidation

ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(ROOT / "src"))
from eventsift.realeval.outside import ABOUT, ASKED, FROM, MESSAGES, SAYINGS, SHARE, WANT  # noqa: E402

INK, HEAD, LINE = "1F2933", "DCE6EE", Side(style="thin", color="C9D3DB")
WRAP = Alignment(wrap_text=True, vertical="top")


def choose(ws, cells: str, options) -> None:
    rule = DataValidation(type="list", formula1=f'"{",".join(options)}"', allow_blank=True, showErrorMessage=True)
    rule.errorTitle, rule.error = "请从下拉里选", "点格子右边的小箭头，选一个。"
    ws.add_data_validation(rule)
    rule.add(cells)


def grid(ws, title: str, heads: dict[str, int], rows: int) -> None:
    ws["A1"] = title
    ws["A1"].font = Font(size=12, color=INK)
    for i, (head, width) in enumerate(heads.items(), 1):
        c = ws.cell(2, i, head)
        c.font, c.fill, c.alignment = Font(bold=True, color=INK), PatternFill("solid", fgColor=HEAD), Alignment(wrap_text=True, vertical="center")
        ws.column_dimensions[c.column_letter].width = width
    ws.row_dimensions[2].height = 34
    for r in range(2, rows + 3):
        for i in range(1, len(heads) + 1):
            c = ws.cell(r, i)
            c.border = Border(LINE, LINE, LINE, LINE)
            if r > 2:
                c.alignment, c.number_format = WRAP, "@"  # 按文字存，号码不会变成 1E+10
    ws.freeze_panes = "A3"


def main() -> None:
    wb = Workbook()
    wb.properties.creator = "出题表"
    wb.properties.created = wb.properties.modified = datetime(2026, 12, 28)

    ws = wb.active
    ws.title = "说明"
    ws.column_dimensions["A"].width = 88
    ws.sheet_view.showGridLines = False
    n = 0
    for line in (ROOT / "materials" / "出题说明.md").read_text("utf-8").splitlines():
        if not line.strip():
            continue
        n += 1
        level = len(line) - len(line.lstrip("#"))
        c = ws.cell(n, 1, re.sub(r"^#+ |^- ", lambda m: "" if "#" in m[0] else "· ", line).replace("   - ", "    · "))
        c.alignment = WRAP
        c.font = Font(size={1: 18, 2: 13}.get(level, 11), bold=level > 0, color=INK)
        ws.row_dimensions[n].height = {1: 34, 2: 28}.get(level) or 17 * (1 + len(line) // 46)

    ws = wb.create_sheet(ABOUT)
    ws.column_dimensions["A"].width, ws.column_dimensions["B"].width, ws.column_dimensions["C"].width = 26, 18, 50
    asks = [
        ("你的编号", "", "我发给你的编号，例如 P01。不要写名字"),
        ("都是编的或改写过的吗", ("是", "不是"), "没有真的人名、电话、住址、账号"),
        ("用 AI 写了吗", ("没有", "用了"), "用了也请照实选"),
        ("可以公开吗", tuple(SHARE), "公开时不会写你是谁"),
    ]
    for r, (ask, options, hint) in enumerate(asks, 1):
        ws.cell(r, 1, ask).font = Font(bold=True, color=INK)
        ws.cell(r, 2).fill = PatternFill("solid", fgColor=HEAD)
        ws.cell(r, 2).number_format = "@"
        ws.cell(r, 3, hint).font = Font(color="6B7780")
        ws.row_dimensions[r].height = 26
        if options:
            choose(ws, f"B{r}", options)

    ws, rows = wb.create_sheet(MESSAGES), 50
    count = "，".join(f"“{k}”{ASKED[v]} 条" for k, v in WANT.items())
    heads = {"序号": 6, "从哪来": 15, "谁发的": 16, "群名（群聊才填）": 16, "消息内容": 56, "你希望怎样": 15, "为什么（可以不填）": 28}
    grid(ws, f"请写：{count}。顺序随意。“从哪来”和“你希望怎样”点格子右边的小箭头选。", heads, rows)
    for r in range(3, rows + 3):
        ws.cell(r, 1, str(r - 2))
    choose(ws, f"B3:B{rows + 2}", FROM)
    choose(ws, f"F3:F{rows + 2}", WANT)

    ws = wb.create_sheet(SAYINGS)
    grid(ws, "请写 5 句。后面两格写成“谁：说了什么”，想不出来可以只写一格。", {"序号": 6, "你会怎么说": 46, "还应该马上告诉你的一条": 42, "不该再打断你的一条": 42}, 8)
    for r in range(3, 11):
        ws.cell(r, 1, str(r - 2))

    out = ROOT / "materials" / "出题表.xlsx"
    wb.save(out)
    print(out)


if __name__ == "__main__":
    main()
