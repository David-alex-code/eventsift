"""让本地大模型写分类器的训练语料，输出 training/train.jsonl。

和测试语料太像的句子会被丢掉。这里只读测试语料来做排除，不会把它写进训练集。
"""

import json
import re
import sys
from pathlib import Path

import httpx

sys.path.insert(0, str(Path(__file__).parents[1] / "src"))
from eventsift.scenarios import BANKS  # noqa: E402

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


def grams(text: str) -> set[str]:
    t = re.sub(r"[\W_]+", "", text)
    return {t[i : i + 2] for i in range(len(t) - 1)} or {t}


def main(url: str) -> None:
    held = [grams(i.text) for f in ("chatter", "ignore", "digest", "false_urgent", "urgent") for i in getattr(BANKS["test"], f)]
    http = httpx.Client(base_url=url, timeout=120)
    seen, rows, dropped = set(), [], 0
    for label, (desc, themes) in CLASSES.items():
        for n, theme in enumerate(themes):
            prompt = (
                f"写 16 条中文手机消息或通知的正文，主题是“{theme}”。\n要求：{desc}\n"
                "每条 6 到 35 个字，长短不一，口气和说话人各不相同，内容不要雷同。不写发送人，不写编号，不加解释，每行一条。"
            )
            r = http.post("chat/completions", json={
                "messages": [{"role": "user", "content": prompt}], "temperature": 0.9, "seed": 100 + n, "max_tokens": 700,
            })
            r.raise_for_status()
            for line in r.json()["choices"][0]["message"]["content"].splitlines():
                text = re.sub(r"^\s*(?:\d+[.、)]|[-*•])\s*", "", line).strip().strip("“”\"")
                key = re.sub(r"[\W_]+", "", text)
                if not 2 <= len(key) <= 60 or key in seen:
                    continue
                seen.add(key)
                g = grams(text)
                if any(len(g & h) / len(g | h) > 0.35 for h in held):
                    dropped += 1
                    continue
                rows.append({"label": label, "theme": theme, "text": text})
        print(label, sum(r["label"] == label for r in rows), flush=True)
    out = Path(__file__).parents[1] / "training" / "train.jsonl"
    out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), "utf-8")
    print(f"共 {len(rows)} 条，因与测试语料相似丢掉 {dropped} 条 → {out}")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main(sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8091/v1/")
