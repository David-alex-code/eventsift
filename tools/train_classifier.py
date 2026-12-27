"""用 training/train.jsonl 训练分类器，在开发语料上选阈值，写出 src/eventsift/classifier.npz。不读测试语料。"""

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(ROOT / "src"))
from eventsift.classifier import LABELS, Classifier, Route, Thresholds, clean, fit  # noqa: E402
from eventsift.corpus import DEV  # noqa: E402
from eventsift.embed import Embedder  # noqa: E402


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    rows = [json.loads(line) for line in (ROOT / "training/train.jsonl").read_text("utf-8").splitlines()]
    embed = Embedder()
    x = embed([clean(r["text"]) for r in rows])
    y = np.array([LABELS.index(r["label"]) for r in rows])
    themes = np.array([f"{r['label']}/{r['theme']}" for r in rows])

    # 按主题分折：同一主题的句子很像，拆到两边会高估效果
    folds = np.random.default_rng(0).permutation(np.unique(themes))
    fold_of = {t: i % 5 for i, t in enumerate(folds)}
    f = np.array([fold_of[t] for t in themes])
    best = None
    for l2 in (0.1, 0.3, 1.0, 3.0):
        loss = hit = 0.0
        for k in range(5):
            c = Classifier(embed, *fit(x[f != k], y[f != k], l2), Thresholds(0.5, 0.5))
            p = _probs(c, x[f == k]) + 1e-12
            loss -= np.log(p[np.arange(len(p)), y[f == k]]).sum()
            hit += (p.argmax(1) == y[f == k]).sum()
        print(f"l2={l2:<4} 交叉验证 准确率 {hit / len(y):.3f}  平均损失 {loss / len(y):.3f}")
        if best is None or loss < best[0]:
            best = (loss, l2)
    w, b = fit(x, y, best[1])

    dev = [(i.text, n) for n, label in enumerate(LABELS) for i in getattr(DEV, label) if i.source in ("im", "phone", "mail", "voice")]
    rng = np.random.default_rng(1)
    combos = [f"{t}{r}" for t in DEV.topics for r in DEV.remarks]
    dev += [(combos[i], LABELS.index("chatter")) for i in rng.choice(len(combos), 80, replace=False)]
    dp = _probs(Classifier(embed, w, b, Thresholds(0.5, 0.5)), embed([clean(t) for t, _ in dev]))
    dy = np.array([n for _, n in dev])
    print(f"开发语料 {len(dev)} 句，准确率 {(dp.argmax(1) == dy).mean():.3f}")
    print("阈值(复核/直接定)  急事被拦  正事被拦  闲事复核  闲事直接定  闲事攒批")
    for suspect in (0.1, 0.15, 0.2, 0.3):
        for settled in (0.7, 0.8, 0.9):
            c = Classifier(embed, w, b, Thresholds(suspect, settled))
            g = [c.route(p) for p in dp]
            stop = [q.route is Route.SETTLED for q in g]
            idle = np.isin(dy, [LABELS.index(n) for n in ("false_urgent", "ignore", "chatter")])
            lost = sum(s for s, n in zip(stop, dy) if n == 0)
            wrong = sum(s and q.action == "record" for s, q, n in zip(stop, g, dy) if n == LABELS.index("digest"))
            sus = sum(q.route is Route.SUSPECT for q, i in zip(g, idle) if i)
            ok = sum(s for s, i in zip(stop, idle) if i)
            print(f"  {suspect:.2f} / {settled:.1f}        {lost}/{(dy == 0).sum()}      {wrong}/{(dy == 2).sum()}      {sus}/{idle.sum()}      {ok}/{idle.sum()}     {idle.sum() - sus - ok}")
    for (t, n), p in zip(dev, dp):
        if n == 0:
            print(f"  急事 {p[0]:.2f} {t}")
    suspect, settled = (float(v) for v in sys.argv[1:3]) if len(sys.argv) > 2 else (0.15, 0.8)
    Classifier(embed, w, b, Thresholds(suspect, settled)).save(ROOT / "src/eventsift/classifier.npz")
    print(f"已保存，阈值 {suspect} / {settled}")


def _probs(c: Classifier, x: np.ndarray) -> np.ndarray:
    from eventsift.classifier import softmax

    return softmax(x @ c.w + c.b)


if __name__ == "__main__":
    main()
