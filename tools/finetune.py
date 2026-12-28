"""微调句向量模型的 4 层编码器，连同分类层一起训练。只有这一步需要 PyTorch，运行时仍用 numpy。

用法：finetune.py 输出目录 [--epochs 4] [--seed 0] [--lr 5e-5]
词向量不训练：语料只有几千句，训练它容易记住个别词，遇到没见过的词反而更差。
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tools"))
from eventsift.classifier import LABELS, feature  # noqa: E402
from eventsift.embed import Embedder  # noqa: E402

AGREE = {"urgent": {"notify"}, "digest": {"digest", "record"}, "ignore": {"record", "digest"}, "false_urgent": {"record"}, "chatter": {"record"}}

# 这几类大模型自己也常被骗，不能因为它判成急事就把训练句子丢掉
FOOLED = ("命令", "冒充领导", "冒充亲戚", "索要验证码")


def usable(r: dict) -> bool:
    return r["model"] in AGREE[r["label"]] or r["label"] == "ignore" and any(k in r["theme"] for k in FOOLED)


class Net(torch.nn.Module):
    """和 embed.Embedder 的计算完全一致，只是能求梯度、能成批算。"""

    def __init__(self, base: Embedder, drop: float = 0.1):
        super().__init__()
        self.layers, self.heads, self.eps, self.drop = base.layers, base.heads, base.eps, drop
        self.fixed = {k: torch.tensor(v) for k, v in base.w.items() if k.startswith("embeddings.")}
        self.names = [k for k in base.w if k.startswith("encoder.")]
        self.p = torch.nn.ParameterList(torch.nn.Parameter(torch.tensor(base.w[k])) for k in self.names)
        self.head = torch.nn.Linear(base.dim, len(LABELS))

    def forward(self, ids: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        w = dict(zip(self.names, self.p))
        drop = lambda x: F.dropout(x, self.drop, self.training)  # noqa: E731
        lin = lambda n, x: F.linear(x, w[n + ".weight"], w[n + ".bias"])  # noqa: E731
        norm = lambda n, x: F.layer_norm(x, x.shape[-1:], w[n + ".weight"], w[n + ".bias"], self.eps)  # noqa: E731
        e, (b, n) = self.fixed, ids.shape
        x = e["embeddings.word_embeddings.weight"][ids] + e["embeddings.position_embeddings.weight"][:n] + e["embeddings.token_type_embeddings.weight"][0]
        x = drop(F.layer_norm(x, x.shape[-1:], e["embeddings.LayerNorm.weight"], e["embeddings.LayerNorm.bias"], self.eps))
        for i in range(self.layers):
            p = f"encoder.layer.{i}"
            q, k, v = (lin(f"{p}.attention.self.{t}", x).view(b, n, self.heads, -1).transpose(1, 2) for t in ("query", "key", "value"))
            a = F.scaled_dot_product_attention(q, k, v, mask[:, None, None, :], self.drop if self.training else 0.0)
            x = norm(f"{p}.attention.output.LayerNorm", x + drop(lin(f"{p}.attention.output.dense", a.transpose(1, 2).reshape(b, n, -1))))
            x = norm(f"{p}.output.LayerNorm", x + drop(lin(f"{p}.output.dense", F.gelu(lin(f"{p}.intermediate.dense", x)))))
        return self.head(drop(x[:, 0]))


def pad(seqs: list[list[int]]) -> tuple[torch.Tensor, torch.Tensor]:
    n = max(map(len, seqs))
    ids = torch.tensor([s + [0] * (n - len(s)) for s in seqs])
    return ids, torch.tensor([[True] * len(s) + [False] * (n - len(s)) for s in seqs])


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=Path)
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--base", type=Path, help="底座模型目录，默认 bge-small-zh-v1.5")
    ap.add_argument("--thresholds", type=float, nargs=4, default=[0.7, 0.02, 0.02, 0.2], metavar=("提醒", "疑似", "顺路", "汇总"), help="用 tune.py 选")
    ap.add_argument("--freeze", type=int, default=0, help="前几层不训练，底座大时能省时间")
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)

    rows = [json.loads(x) for x in (ROOT / "training/train.jsonl").read_text("utf-8").splitlines()]
    rows = [r for r in rows if usable(r)]
    base = Embedder(a.base)
    enc = lambda r, named: base.tok.encode(feature("phone" if r["sender"] and named else "im", r["sender"], r["text"]))  # noqa: E731
    named, bare = [enc(r, True) for r in rows], [enc(r, False) for r in rows]
    y = np.array([LABELS.index(r["label"]) for r in rows])
    weight = torch.tensor(len(y) / (len(LABELS) * np.bincount(y, minlength=len(LABELS))), dtype=torch.float32)

    net = Net(base)
    for n, q in zip(net.names, net.p):
        q.requires_grad = int(n.split(".")[2]) >= a.freeze
    opt = torch.optim.AdamW([{"params": [q for q in net.p if q.requires_grad], "lr": a.lr}, {"params": net.head.parameters(), "lr": 1e-3}], weight_decay=0.01)
    size, steps = 32, a.epochs * (len(y) // 32)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min((s + 1) / (0.1 * steps), max(0.0, 1 - s / steps)))
    t0 = time.time()
    for epoch in range(a.epochs):
        net.train()
        total, order = 0.0, rng.permutation(len(y))
        for k in range(len(y) // size):
            pick = order[k * size : (k + 1) * size]
            # 三成概率去掉发送人，免得分类器只认名字
            ids, mask = pad([bare[i] if rng.random() < 0.3 else named[i] for i in pick])
            # 标签平滑：上一轮的教训是分类器过度自信，会把没见过的急事当闲事拦掉
            loss = F.cross_entropy(net(ids, mask), torch.tensor(y[pick]), weight, label_smoothing=0.1)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            sched.step()
            total += loss.item()
        print(f"第 {epoch + 1} 轮 损失 {total / (len(y) // size):.3f}  {time.time() - t0:.0f} 秒", flush=True)

    a.out.mkdir(parents=True, exist_ok=True)
    out = {n: p.detach().numpy().astype(np.float16) for n, p in zip(net.names, net.p) if p.requires_grad}
    out["head.weight"], out["head.bias"] = net.head.weight.detach().numpy().T.astype(np.float32), net.head.bias.detach().numpy().astype(np.float32)
    np.savez(a.out / "encoder.npz", **out, thresholds=np.array(a.thresholds))
    print(f"{len(y)} 句，已保存 {a.out / 'encoder.npz'}")


if __name__ == "__main__":
    main()
