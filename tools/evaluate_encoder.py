"""在开发语料上比较分类器：要认出绝大多数急事，得多问多少闲事。不读测试语料。

用法：evaluate_encoder.py [--base 底座目录] 模型目录 [模型目录…]，多个目录会另外算一次平均。
"""

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(ROOT / "src"))
from eventsift.classifier import LABELS, feature, softmax  # noqa: E402
from eventsift.embed import Embedder  # noqa: E402
from eventsift.scenarios import BANKS  # noqa: E402


BASE = None  # 底座目录，命令行用 --base 指定


def dev_items():
    bank = BANKS["dev"]
    out = [(i.source, i.sender, i.text, n) for n, label in enumerate(LABELS) for i in getattr(bank, label) if i.urgency < 3]
    combos = [f"{t}{r}" for t in bank.topics for r in bank.remarks]
    return out + [("im", "", combos[i], LABELS.index("chatter")) for i in np.random.default_rng(1).choice(len(combos), 300, replace=False)]


def predict(folder: Path, texts: list[str]) -> np.ndarray:
    e = Embedder(BASE)
    with np.load(folder / "encoder.npz") as z:
        e.w.update({k: z[k].astype(np.float32) for k in z.files if k.startswith("encoder.")})
        w, b = z["head.weight"], z["head.bias"]
    return softmax(np.stack([e.cls(t) for t in texts]) @ w + b)


def report(name: str, p: np.ndarray, items, show: int = 8) -> None:
    y = np.array([i[3] for i in items])
    u = p[:, 0]
    hot = np.sort(u[y == 0])
    line = [f"{name}：准确率 {(p.argmax(1) == y).mean():.3f}"]
    for lost in (0, 1, 2, 4):
        t = hot[lost]
        rate = " ".join(f"{LABELS[k]} {(u[y == k] >= t).mean():.0%}" for k in range(1, 5))
        line.append(f"  漏 {lost}/{len(hot)}：线 {t:.3f}，要多问 {rate}")
    line.append("  最像闲事的急事：" + "；".join(f"{u[k]:.3f} {items[k][2]}" for k in np.argsort(np.where(y == 0, u, 9))[:show]))
    line.append("  最像急事的闲事：" + "；".join(f"{u[k]:.3f} {items[k][2]}" for k in np.argsort(np.where(y != 0, -u, 9))[:show]))
    print("\n".join(line), flush=True)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    args = sys.argv[1:]
    if args[0] == "--base":
        BASE, args = args[1], args[2:]
    items = dev_items()
    texts = [feature(*i[:3]) for i in items]
    ps = []
    for folder in map(Path, args):
        ps.append(predict(folder, texts))
        report(folder.name, ps[-1], items)
    if len(ps) > 1:
        report("平均", np.mean(ps, 0), items)
