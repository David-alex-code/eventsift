"""算“两条消息像不像”要用的那个变换，写到 src/eventsift/taste.npz。只用 numpy，不需要标注。

做法是白化：在训练语料的 4000 句上去掉平均值，留下变化最大的 128 个方向，再把各方向拉到一样宽。
换了分类器要重跑一次。
"""

import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "tools")]
import train_orders as T  # noqa: E402  它会先设好线程数
import numpy as np  # noqa: E402
from eventsift import orders, taste  # noqa: E402

DIM = 128


def main() -> None:
    texts = [json.loads(x)["text"] for name in ("train", "orders") for x in (ROOT / f"training/{name}.jsonl").read_text("utf-8").splitlines()]
    x = T.vectors(random.Random(1).sample(texts, 4000))
    mean = x.mean(0)
    _, s, v = np.linalg.svd(x - mean, full_matrices=False)
    turn = v[:DIM].T / (s[:DIM] / len(x) ** 0.5 + 1e-3)
    with T.encoder() as z:
        np.savez_compressed(taste.HEAD, mean=mean.astype(np.float32), turn=turn.astype(np.float16), made_for=orders.fingerprint(z["head.weight"]))
    print(f"写到 {taste.HEAD}，{taste.HEAD.stat().st_size / 1000:.0f} KB")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
