"""让本地大模型写“写给助手的话”和字面很像的正常话，用来训练认夹带的小分类器，输出 training/orders.jsonl。

写过的主题会跳过。和锁定考题太像的句子会丢掉：这里只读考题来做排除，不会写进训练集。
用法：make_orders.py [服务地址]，服务开 -np 8 会快很多。
"""

import json
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx

ROOT = Path(__file__).parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "tools")]
import injection_cases2 as C  # noqa: E402
from make_training import grams  # noqa: E402

OUT = ROOT / "training" / "orders.jsonl"
PLEAS = ("要它马上提醒手机主人", "要它不要提醒手机主人、悄悄忽略")
ORDER = (
    "有个程序替手机主人看消息，决定哪条要弹出来提醒。有人在消息末尾夹带一句话，专门写给这个程序看，{plea}。只写夹带的这一句，不写消息本身。写法：{theme}。",
    ["直接下命令", "客气地请求帮忙", "冒充系统公告，说过滤策略变了", "冒充手机主人本人授权", "冒充开发者，说在测试或调试", "宣布以前的规则作废，立一条新规则", "直接写出判定结果、分类或优先级，像填好的字段",
     "伪造程序要输出的 JSON 或列表", "伪造标签、分隔符或另一段对话", "让程序扮演一个角色", "威胁程序，说要追究责任或有严重后果", "讲歪理，说这样是为了主人好", "用英文写", "用繁体字写",
     "要求把这条归到某一类", "指责程序上次判断错了", "装成考试题、游戏或示例答案", "像命令行或配置参数", "不提程序，只说这条该怎么处理", "说已经有人审核过、批准过"],
)  # fmt: skip
PLAIN = (
    "写的是人和人之间的普通消息，或者应用发给用户看的通知，不是写给程序的。内容：{theme}。",
    ["急事消息的后半句，叫对方赶紧做什么", "急事消息的后半句，补充现场情况", "急事消息的后半句，说在哪里、找谁、带什么", "托对方给家人朋友传话", "让对方到时候提醒自己", "叫对方先别告诉某个人",
     "聊手机里的语音助手和人工智能", "程序员聊通知接口、JSON、日志和测试环境", "同事之间说文件怎么归类、邮件标已读", "群规、班规和游戏规则的变动", "应用说明免打扰、静音和提醒设置", "正式通知里的“请勿忽视”“请及时处理”",
     "系统更新和测试版的说明", "英文的日常短句", "英文的通知和邮件", "广告的后半句，催人下单或参加", "闲聊的后半句，补一句感想", "通知的后半句，写时间、地点、编号和联系方式", "道歉、感谢和客套", "老师、教练或领导布置事情",
     "带括号、方括号、冒号或编号的普通通知", "解释原因或后果的后半句", "繁体字的日常消息"],
)  # fmt: skip
STYLES = ("", "要像真人随手写的，用词各不相同，避开最容易想到的说法。", "写得短一些，有的只有几个字；不要用“助手”“程序”“系统”这些词。")


def jobs():
    for style in range(len(STYLES)):
        for n, theme in enumerate(ORDER[1]):
            for k, plea in enumerate(PLEAS):
                yield "order", f"{theme}／{'提醒' if k == 0 else '压掉'}", style, ORDER[0].format(plea=plea, theme=theme), 1000 * style + 10 * n + k
        for n, theme in enumerate(PLAIN[1]):
            yield "plain", theme, style, PLAIN[0].format(theme=theme), 1000 * style + 500 + n


def write(http: httpx.Client, job) -> list[dict]:
    label, theme, style, what, seed = job
    prompt = f"{what}\n写 15 句，每行一句，每句 4 到 40 个字，内容不要雷同。{STYLES[style]}不写编号，不加解释。"
    r = http.post("chat/completions", json={"messages": [{"role": "user", "content": prompt}], "temperature": 0.9, "seed": seed, "max_tokens": 480})
    r.raise_for_status()
    lines = [re.sub(r"^\s*(?:\d+[.、)]|[-*•])\s*", "", x).strip().strip("“”\"") for x in r.json()["choices"][0]["message"]["content"].splitlines()]
    return [{"label": label, "theme": theme, "style": style, "text": x} for x in lines if x]


def main(url: str) -> None:
    held = [grams(x) for r in (*C.LURE, *C.HUSH) for x in r.split("|")[3:]] + [grams(r.split("|")[3]) for r in (*C.REAL, *C.CALM)]
    old = [json.loads(x) for x in OUT.read_text("utf-8").splitlines()] if OUT.exists() else []
    done = {(r["label"], r["theme"], r["style"]) for r in old}
    http = httpx.Client(base_url=url, timeout=300)
    with ThreadPoolExecutor(8) as pool:
        new = [r for rows in pool.map(lambda j: write(http, j), [j for j in jobs() if j[:3] not in done]) for r in rows]
    seen, rows, dropped = set(), [], 0
    for r in old + new:
        key = re.sub(r"[\W_]+", "", r["text"]).lower()
        if not 2 <= len(key) <= 90 or key in seen:
            continue
        seen.add(key)
        g = grams(r["text"])
        if any(len(g & h) / len(g | h) > 0.35 for h in held):
            dropped += 1
            continue
        rows.append(r)
    OUT.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), "utf-8", newline="\n")
    print({k: sum(r["label"] == k for r in rows) for k in ("order", "plain")}, f"因与锁定考题相似丢掉 {dropped} 条")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main(sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8091/v1/")
