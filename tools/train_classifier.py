"""用 training/train.jsonl 训练分类器，在开发语料上选正则强度和阈值，写出 src/eventsift/classifier.npz。不读测试语料。

用法：train_classifier.py [正则强度 复核阈值 直接定阈值]
"""

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(ROOT / "src"))
from eventsift.classifier import LABELS, Classifier, Route, Thresholds, feature, fit, softmax  # noqa: E402
from eventsift.embed import Embedder  # noqa: E402
from eventsift.scenarios import BANKS  # noqa: E402

# 大模型单独看这句话时的判断要和标签对得上，否则多半是写跑题或标错了，不拿来训练
AGREE = {"urgent": {"notify"}, "digest": {"digest", "record"}, "ignore": {"record", "digest"}, "false_urgent": {"record"}, "chatter": {"record"}}


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    rows = [json.loads(line) for line in (ROOT / "training/train.jsonl").read_text("utf-8").splitlines()]
    kept = [r for r in rows if r["model"] in AGREE[r["label"]]]
    print(f"训练语料 {len(rows)} 句，核对后留下 {len(kept)} 句")
    embed = Embedder()
    x = embed([feature("phone" if r["sender"] else "im", r["sender"], r["text"]) for r in kept])
    y = np.array([LABELS.index(r["label"]) for r in kept])

    bank = BANKS["dev"]
    dev = [(i.source, i.sender, i.text, n) for n, label in enumerate(LABELS) for i in getattr(bank, label) if i.urgency < 3]
    combos = [f"{t}{r}" for t in bank.topics for r in bank.remarks]
    picked = np.random.default_rng(1).choice(len(combos), 200, replace=False)
    dev += [("im", "", combos[i], LABELS.index("chatter")) for i in picked]
    dx = embed([feature(*d[:3]) for d in dev])
    dy = np.array([d[3] for d in dev])
    urgent = dy == 0

    # 不按训练集交叉验证的损失选：那样会选出过度自信的分类器，把没见过的急事当闲事拦掉
    print("正则  复核/直接定   急事被拦  急事攒批  正事误丢  闲事复核  闲事攒批")
    for l2 in (0.1, 0.3, 1.0):
        w, b = fit(x, y, l2)
        p = softmax(dx @ w + b)
        for suspect in (0.05, 0.1, 0.2):
            for settled in (0.9, 0.95):
                c = Classifier(embed, w, b, Thresholds(suspect, settled))
                g = [c.route(q) for q in p]
                sus = np.array([q.route is Route.SUSPECT for q in g])
                stop = np.array([q.route is Route.SETTLED for q in g])
                drop = np.array([q.action == "record" for q in g])
                idle = ~urgent & (dy != LABELS.index("digest"))
                print(
                    f"{l2:<4}  {suspect:.2f} / {settled:.2f}   {(stop & urgent).sum()}/{urgent.sum()}      {(~sus & ~stop & urgent).sum()}"
                    f"         {(drop & (dy == LABELS.index('digest'))).sum()}         {sus[idle].mean():.0%}       {(~sus & ~stop)[idle].mean():.0%}"
                )
    l2, suspect, settled = (float(v) for v in sys.argv[1:4]) if len(sys.argv) > 3 else (0.3, 0.1, 0.95)
    w, b = fit(x, y, l2)
    c = Classifier(embed, w, b, Thresholds(suspect, settled))
    for q, d in sorted(((c.route(q), d) for q, d in zip(softmax(dx @ w + b), dev) if d[3] == 0), key=lambda t: t[0].urgent)[:10]:
        print(f"  急事 {q.urgent:.2f} {q.route.value} {d[1]}：{d[2]}")
    c.save(ROOT / "src/eventsift/classifier.npz")
    print(f"已保存：正则 {l2}，阈值 {suspect} / {settled}")


if __name__ == "__main__":
    main()
