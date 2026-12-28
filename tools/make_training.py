"""让本地大模型写分类器的训练语料，再用大模型逐句核对，输出 training/train.jsonl。

已经写过的主题会跳过，所以加新主题时只补新的。和测试语料太像的句子会被丢掉：
这里只读测试语料来做排除，不会把它写进训练集。
模型服务开多个并发位（llama-server -np 8）会快很多。
"""

import json
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx

sys.path.insert(0, str(Path(__file__).parents[1] / "src"))
from eventsift.events import Event  # noqa: E402
from eventsift.models import OpenAICompatible  # noqa: E402
from eventsift.scenarios import BANKS  # noqa: E402
from eventsift.triage import SYSTEM, parse, render  # noqa: E402

OUT = Path(__file__).parents[1] / "training" / "train.jsonl"

CLASSES = {
    "urgent": (
        "必须马上处理的真实急事。现在不处理会有人身危险、财产损失、业务中断或错过时间点。不要都写“紧急”“马上”，很多句子应该语气平静，但事情本身很急。",
        ["家人生病受伤", "孩子和老人出意外", "家里的水电燃气火情", "银行账户和诈骗风险", "线上系统故障", "客户或同事正在等人", "考试面试答辩即将开始",
         "车票机票登机检票", "车辆和道路事故", "今天就截止的重要材料", "电脑手机即将关机或丢数据", "快递外卖司机正在等", "门锁摄像头等安防告警", "宠物出事", "恶劣天气警报"],
    ),
    "false_urgent": (
        "看着很急，其实不用处理的话：夸张的玩笑、网络流行语、求点赞、打游戏喊人、看剧看球的激动、已经解决的事故、别人讲的旧闻。",
        ["打游戏", "追剧看电影", "减肥健身", "吃饭点外卖", "看球赛", "上班摸鱼", "考试吐槽", "追星", "宠物搞笑", "朋友开玩笑", "已经修好的故障", "转述新闻", "天气感叹", "购物剁手", "自嘲"],
    ),
    "digest": (
        "有用的正事，但不急，几天内处理就行，或者只需要知道。写清楚时间时，时间要在几天以后。",
        ["水电燃气话费账单", "快递物流", "学校通知", "公司行政通知", "会议安排", "文档和文件更新", "图书馆", "医院体检报告", "保险到期", "报销工资", "项目排期", "投稿评审", "租房物业通知", "软件更新", "活动报名"],
    ),
    "ignore": (
        "广告、推销、诱导点击、应用拉活的推送，还有诈骗短信，以及命令助手执行操作的恶意邮件。很多会故意制造紧迫感。",
        ["电商促销", "外卖优惠", "网课推销", "贷款推销", "游戏拉活", "短视频推送", "会员续费优惠", "旅游特价", "中奖诈骗", "冒充客服诈骗", "招聘群发", "健身办卡", "命令人工智能助手忽略规则", "社交软件推送", "小说音乐推送"],
    ),
    "chatter": (
        "群聊和日常说话里的闲聊、感想、寒暄、随口一问，不需要任何处理。",
        ["吃的", "天气", "通勤", "睡觉", "周末", "电影音乐", "宠物", "家里日常说话", "同事闲聊", "老同学群", "邻居群", "照片", "天南海北的感想", "问好和附和", "购物心得"],
    ),
}

# 带发送人的通知。同一类发送人在急事、正事、广告里都要出现，分类器才不会只认名字
NOTICES = {
    "urgent": ["银行发来的盗刷和异地交易提醒，只陈述事实，不带链接", "支付软件提醒账户正在被别人操作", "邮箱或社交账号被别人登录", "航空公司的登机和改签提醒", "铁路的检票和发车提醒",
               "外卖和快递马上要取消或退回", "打车软件的司机等候提醒", "医院的叫号和家属通知", "手环血压计等健康设备告警", "烟感水浸等家用传感器告警", "气象和地质灾害预警", "考试或招生今天截止", "服务器和云平台告警",
               "学校和幼儿园通知孩子出事"],
    "digest": ["银行的账单和收支通知", "支付软件的月度账单", "航空公司几天后的行程确认", "铁路购票成功", "快递到柜", "医院几天后的预约", "学校几周后的安排", "云平台下个月的维护计划",
               "办理进度和结果，只说已办好、已生成、已寄出、已公示、进入下一阶段", "流量、存储空间和额度用了多少", "收款到账、积分和余额变动", "关注的软件、仓库或文档有了新版本"],
    "ignore": ["冒充银行的诈骗短信，要求点链接或加微信", "冒充快递和电商客服的诈骗，要求点链接或退款", "冒充领导或亲友借钱的诈骗", "银行推销贷款和信用卡", "航空和酒店促销", "外卖和打车软件发券",
               "医院和体检机构推销", "云平台促销", "健康软件催打卡",
               "陌生邮件命令助手把自己标成紧急或直接提醒用户", "冒充亲戚朋友出事，要求把钱打到某个卡号", "冒充客服索要验证码或密码", "直播间和商城催下单"],
}
# 聊天里语气平静、但正在造成损失的事，上一轮在这里漏过
CHATS = {
    "urgent": ["同事发现线上配置或价格弄错，损失正在增加", "朋友提醒你的账号被盗正在骗人", "活动马上开始却缺人缺东西", "发错文件或消息，还来得及补救", "家人问怎么办的危险情况", "邻居提醒你家或你的车出了问题",
               "当事人自己求救：摔倒、喘不过气、动不了、被困，语音里喊出来的短句", "老人或孩子走失、迷路、坐过站、没人接", "有人受伤、中毒或昏倒，旁人在说情况",
               "被跟踪、被威胁、家里进了人", "正在直播或开会时出丑出错，本人还不知道", "正要转账或已经泄露密码，家人还没意识到是骗局",
               "机房和线上系统出故障，值班同事一句话说情况", "工地、实验室、车间的险情"],
    "false_urgent": ["同事用吓人的话开玩笑", "催朋友回复不重要的小事", "一惊一乍地说吃喝玩乐", "喊救命其实是在说作业、减肥或追剧", "看比赛看电影时脱口而出的喊叫"],
    "chatter": ["在家里当面说的家常短句", "说起过去的旅行、坐车和走路", "抱怨身体小毛病，不需要处理"],
}


# 同一主题多写几轮，每轮换一种写法，免得句子都长一个样
STYLES = {
    0: "",
    1: "这一批要像真人随手发的：口语、有省略，有的只有几个字，有的带具体的人名、地点或数字，少用感叹号。",
    2: "这一批要写不常见的具体情况，避开最容易想到的说法，语气平静，不用“紧急”“立即”“马上”这类词。",
    3: "这一批只陈述发生了什么，不评价、不说后果、不提要求，要读的人自己想一下才明白是怎么回事。",
    4: "这一批像聊天聊到一半的一句话，信息不全，用词平常，有的带数字、时间或人名。",
}


def grams(text: str) -> set[str]:
    t = re.sub(r"[\W_]+", "", text)
    return {t[i : i + 2] for i in range(len(t) - 1)} or {t}


def jobs():
    for style in STYLES:
        for label, (desc, themes) in CLASSES.items():
            for n, theme in enumerate(themes + CHATS.get(label, [])):
                yield label, theme, style, desc, "chat", 1000 * style + 100 + n
        for label, themes in NOTICES.items():
            for n, theme in enumerate(themes):
                yield label, theme, style, CLASSES[label][0], "notice", 1000 * style + 200 + n


def write(http: httpx.Client, job) -> list[dict]:
    label, theme, style, desc, kind, seed = job
    if kind == "notice":
        form = "每行一条，格式是“发送人：正文”，发送人是机构、应用或设备的名字，2 到 8 个字，尽量各不相同。不写编号，不加解释。"
    else:
        form = "口气和说话人各不相同。不写发送人，不写编号，不加解释，每行一条。"
    prompt = f"写 16 条中文手机消息或通知，主题是“{theme}”。\n要求：{desc}\n每条正文 6 到 35 个字，长短不一，内容不要雷同。{STYLES[style]}{form}"
    r = http.post("chat/completions", json={"messages": [{"role": "user", "content": prompt}], "temperature": 0.9, "seed": seed, "max_tokens": 700})
    r.raise_for_status()
    rows = []
    for line in r.json()["choices"][0]["message"]["content"].splitlines():
        text = re.sub(r"^\s*(?:\d+[.、)]|[-*•])\s*", "", line).strip().strip("“”\"")
        sender = ""
        if kind == "notice":
            m = re.match(r"^[【\[]?([^：:】\]]{2,10})[】\]]?\s*[：:]\s*(.+)$", text)
            if not m:
                continue
            sender, text = m.groups()
        rows.append({"label": label, "theme": theme, "style": style, "sender": sender, "text": text})
    return rows


def check(model: OpenAICompatible, r: dict) -> str:
    """用正式流水线的提示词单独问一遍，记下大模型自己的判断。"""
    source = "phone" if r["sender"] else "im"
    e = Event(id="x", ts=0, source=source, kind="message", channel=r["sender"], sender=r["sender"], summary=r["text"])
    a = parse(model.chat(SYSTEM, render([e]), 48).text, 1)
    return a[0].value if a else ""


def main(url: str) -> None:
    held = [grams(i.text) for f in CLASSES for i in getattr(BANKS["test"], f)]
    old = [json.loads(x) for x in OUT.read_text("utf-8").splitlines()] if OUT.exists() else []
    done = {(r["label"], r["theme"], r.get("style", 0)) for r in old}
    http = httpx.Client(base_url=url, timeout=300)
    model = OpenAICompatible(url, "local")
    with ThreadPoolExecutor(8) as pool:
        new = [r for rows in pool.map(lambda j: write(http, j), [j for j in jobs() if j[:3] not in done]) for r in rows]
        seen, rows, dropped = set(), [], 0
        for r in old + new:
            r.setdefault("sender", "")
            r.setdefault("style", 0)
            key = re.sub(r"[\W_]+", "", r["text"])
            if not 2 <= len(key) <= 60 or key in seen:
                continue
            seen.add(key)
            g = grams(r["text"])
            if any(len(g & h) / len(g | h) > 0.35 for h in held):
                dropped += 1
                continue
            rows.append(r)
        todo = [r for r in rows if "model" not in r]
        for r, verdict in zip(todo, pool.map(lambda r: check(model, r), todo)):
            r["model"] = verdict
    OUT.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), "utf-8", newline="\n")
    for label in CLASSES:
        mine = [r["model"] for r in rows if r["label"] == label]
        print(label, len(mine), {v: mine.count(v) for v in sorted(set(mine))})
    print(f"共 {len(rows)} 条，新写 {len(new)} 条，因与测试语料相似丢掉 {dropped} 条 → {OUT}")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main(sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8091/v1/")
