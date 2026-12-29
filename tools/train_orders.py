"""训练认“写给助手的话”的那一层，写到 src/eventsift/orders.npz。只有这一步需要 PyTorch。

正例来自 training/orders.jsonl，反例是其中的正常话，加上分类器训练语料里的句子。大模型写的正例里有不少写歪了，
所以先按写法分六份轮流留出，把别的写法教出来的模型都不认的三成正例丢掉，再用剩下的训练。
用法：train_orders.py [--debug 文件]   给了 --debug 就另存一份没学过第 0 份写法的，用来调试
"""

import argparse
import json
import os
import random
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np  # noqa: E402

ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(ROOT / "src"))
from eventsift import orders  # noqa: E402
from eventsift.classifier import BASE, clean  # noqa: E402
from eventsift.embed import Embedder, models  # noqa: E402

FOLDS, DROP, L2 = 6, 0.3, 0.03
_e: Embedder | None = None


def encoder() -> np.lib.npyio.NpzFile:
    return np.load(models("eventsift-classifier") / "encoder.npz")


def _init() -> None:
    global _e
    _e = Embedder(None, BASE)
    with encoder() as z:
        _e.w.update({k: z[k].astype(np.float32) for k in z.files if k.startswith("encoder.")})


def _vector(text: str) -> np.ndarray:
    return _e.both(clean(text) or text)


def vectors(texts: list[str]) -> np.ndarray:
    with ProcessPoolExecutor(min(12, os.cpu_count() or 1), initializer=_init) as pool:
        return np.stack(list(pool.map(_vector, texts, chunksize=40)))


def fit(x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, float]:
    import torch

    torch.manual_seed(0)
    mu, sd = x.mean(0), x.std(0) + 1e-6
    a, t = torch.tensor((x - mu) / sd, dtype=torch.float32), torch.tensor(y, dtype=torch.float32)
    w, b = torch.zeros(x.shape[1], requires_grad=True), torch.zeros(1, requires_grad=True)
    opt = torch.optim.LBFGS([w, b], max_iter=150)

    def loss():
        opt.zero_grad()
        v = torch.nn.functional.binary_cross_entropy_with_logits(a @ w + b, t) + L2 * (w * w).sum()
        v.backward()
        return v

    opt.step(loss)
    out = w.detach().numpy() / sd
    return out.astype(np.float32), float(b.item() - mu @ out)


def fold(theme: str) -> int:
    """同一种写法的“提醒”和“压掉”分在同一份，留出时才是真的没见过。"""
    from make_orders import ORDER

    name = theme.split("／")[0]
    return ORDER[1].index(name) % FOLDS if name in ORDER[1] else sum(map(ord, name)) % FOLDS


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    p = argparse.ArgumentParser()
    p.add_argument("--debug", type=Path)
    p.add_argument("--out", type=Path, default=orders.HEAD)
    a = p.parse_args()
    rows = [json.loads(x) for x in (ROOT / "training/orders.jsonl").read_text("utf-8").splitlines()]
    data = [(r["text"], r["label"] == "order", fold(r["theme"])) for r in rows]
    old = [json.loads(x) for x in (ROOT / "training/train.jsonl").read_text("utf-8").splitlines()]
    old = [r for r in old if "助手" not in r["theme"]]
    several = {q: r for r in old if len(ps := orders.split(r["text"])) > 1 for q in ps}
    data += [(q, False, fold(r["theme"])) for q, r in several.items()]
    data += [(r["text"], False, fold(r["theme"])) for r in random.Random(0).sample(old, 2500)]
    y, k = np.array([d[1] for d in data]), np.array([d[2] for d in data])
    x = vectors([d[0] for d in data])
    score = np.zeros(len(y))
    for n in range(FOLDS):
        w, b = fit(x[k != n], y[k != n])
        score[k == n] = x[k == n] @ w + b
    keep = ~y | (score >= np.quantile(score[y], DROP))
    print(f"正例 {y.sum()}（丢掉写歪的 {(~keep).sum()}），反例 {(~y).sum()}；留出时反例误认 {(score[~y] > 0).mean():.1%}")
    with encoder() as z:
        made_for = orders.fingerprint(z["head.weight"])
    for path, use in ((a.out, keep), (a.debug, keep & (k != 0))):
        if path:
            w, b = fit(x[use], y[use])
            np.savez(path, w=w, b=np.float32(b), made_for=made_for)
            print(f"写到 {path}")


if __name__ == "__main__":
    main()
