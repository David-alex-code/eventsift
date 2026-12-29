"""用 numpy 跑 BERT 类句向量模型（默认 BAAI/bge-small-zh-v1.5），只用 CPU，不需要 PyTorch。

显存要留给大模型，所以这一级特意不碰显卡。
"""

from __future__ import annotations

import json
import os
import unicodedata
from collections.abc import Sequence
from pathlib import Path

import numpy as np

REPO = "BAAI/bge-small-zh-v1.5"


def models(name: str) -> Path:
    """模型文件夹 name 在哪：先看当前目录的 models，再看用户目录的 .eventsift/models。都没有时返回前者。"""
    places = [Path("models") / name, Path.home() / ".eventsift" / "models" / name]
    return next((p for p in places if p.exists()), places[0])


def find_model(path: str | Path | None = None, repo: str = REPO) -> Path:
    """依次找：传入的路径、环境变量 EVENTSIFT_EMBED、models/ 目录、本机的 Hugging Face 缓存。"""
    tried = [Path(p) for p in (path, os.environ.get("EVENTSIFT_EMBED")) if p]
    if not tried:
        repo = repo if "/" in repo else f"BAAI/{repo}"
        name = repo.split("/")[1]
        tried = [models(name)]
        cache = Path.home() / ".cache/huggingface/hub" / f"models--{repo.replace('/', '--')}" / "snapshots"
        tried += sorted(cache.glob("*"))
    for p in tried:
        if (p / "model.safetensors").exists() and (p / "vocab.txt").exists():
            return p
    raise FileNotFoundError(f"没找到句向量模型，请下载 {repo} 并用 EVENTSIFT_EMBED 指定目录。找过：{[str(p) for p in tried]}")


def _load_safetensors(path: Path) -> dict[str, np.ndarray]:
    raw = np.memmap(path, dtype=np.uint8, mode="r")
    size = int.from_bytes(raw[:8].tobytes(), "little")
    header = json.loads(raw[8 : 8 + size].tobytes())
    kinds = {"F32": np.float32, "F16": np.float16}
    out = {}
    for name, info in header.items():
        if name == "__metadata__" or info["dtype"] not in kinds:
            continue
        a, b = info["data_offsets"]
        flat = np.frombuffer(raw[8 + size + a : 8 + size + b].tobytes(), dtype=kinds[info["dtype"]])
        out[name] = flat.reshape(info["shape"]).astype(np.float32)
    return out


class WordPiece:
    """BERT 中文分词：汉字单独成词，其他按空白和标点切开后做最长匹配。"""

    def __init__(self, vocab: Path):
        # 词表里有 U+2028 这类字符，splitlines 会把它们当换行，编号就全错位了
        words = vocab.read_text("utf-8").rstrip("\n").split("\n")
        self.ids = {w: i for i, w in enumerate(words)}
        self.unk, self.cls, self.sep = (self.ids[t] for t in ("[UNK]", "[CLS]", "[SEP]"))

    @staticmethod
    def _split(text: str) -> list[str]:
        # 官方配置不转小写，但词表里没有大写字母，APP、B12 会全变成未知词，所以这里有意转小写
        text = "".join(c for c in unicodedata.normalize("NFD", text.lower()) if unicodedata.category(c) != "Mn")
        out: list[str] = []
        word = ""
        for c in text:
            code, cat = ord(c), unicodedata.category(c)
            if code in (0, 0xFFFD) or (cat.startswith("C") and c not in "\t\n\r"):
                continue
            han = 0x4E00 <= code <= 0x9FFF or 0x3400 <= code <= 0x4DBF or 0xF900 <= code <= 0xFAFF or 0x20000 <= code <= 0x2FA1F
            ascii_symbol = 33 <= code <= 47 or 58 <= code <= 64 or 91 <= code <= 96 or 123 <= code <= 126
            if c.isspace() or han or ascii_symbol or cat.startswith("P"):
                if word:
                    out.append(word)
                    word = ""
                if not c.isspace():
                    out.append(c)
            else:
                word += c
        return out + [word] if word else out

    def encode(self, text: str, limit: int = 128) -> list[int]:
        ids: list[int] = []
        for word in self._split(text):
            pieces, start = [], 0
            while start < len(word):
                for end in range(len(word), start, -1):
                    hit = self.ids.get(("##" if start else "") + word[start:end])
                    if hit is not None:
                        pieces.append(hit)
                        start = end
                        break
                else:
                    pieces = [self.unk]
                    break
            ids += pieces
        return [self.cls, *ids[: limit - 2], self.sep]


def _gelu(x: np.ndarray) -> np.ndarray:
    # 精确 GELU 要用 erf，numpy 没有；这个有理近似的误差小于 1.5e-7
    z = np.abs(x) / np.sqrt(2, dtype=np.float32)
    t = 1 / (1 + 0.3275911 * z)
    poly = t * (0.254829592 + t * (-0.284496736 + t * (1.421413741 + t * (-1.453152027 + t * 1.061405429))))
    erf = np.sign(x) * (1 - poly * np.exp(-z * z))
    return (0.5 * x * (1 + erf)).astype(np.float32)


class Embedder:
    def __init__(self, path: str | Path | None = None, repo: str = REPO):
        folder = find_model(path, repo)
        cfg = json.loads((folder / "config.json").read_text("utf-8"))
        self.layers, self.heads, self.eps = cfg["num_hidden_layers"], cfg["num_attention_heads"], cfg["layer_norm_eps"]
        self.dim = cfg["hidden_size"]
        self.w = {k.removeprefix("bert."): v for k, v in _load_safetensors(folder / "model.safetensors").items()}
        self.tok = WordPiece(folder / "vocab.txt")

    def _linear(self, name: str, x: np.ndarray) -> np.ndarray:
        return x @ self.w[f"{name}.weight"].T + self.w[f"{name}.bias"]

    def _norm(self, name: str, x: np.ndarray) -> np.ndarray:
        mean = x.mean(-1, keepdims=True)
        var = ((x - mean) ** 2).mean(-1, keepdims=True)
        return (x - mean) / np.sqrt(var + self.eps) * self.w[f"{name}.weight"] + self.w[f"{name}.bias"]

    def cls(self, text: str) -> np.ndarray:
        """最后一层的 [CLS] 向量，没有归一化。"""
        return self.run(text)[0]

    def both(self, text: str) -> np.ndarray:
        """中间一层的平均和最后一层的 [CLS] 接在一起。微调只动了后一半层，中间层还留着句子本来的意思。"""
        last, middle = self.run(text)
        return np.concatenate([middle, last])

    def run(self, text: str) -> tuple[np.ndarray, np.ndarray]:
        ids = self.tok.encode(text)
        n, h = len(ids), self.heads
        x = self.w["embeddings.word_embeddings.weight"][ids]
        x = x + self.w["embeddings.position_embeddings.weight"][:n] + self.w["embeddings.token_type_embeddings.weight"][0]
        x = self._norm("embeddings.LayerNorm", x)
        for i in range(self.layers):
            p = f"encoder.layer.{i}"
            q, k, v = (
                self._linear(f"{p}.attention.self.{part}", x).reshape(n, h, -1).transpose(1, 0, 2)
                for part in ("query", "key", "value")
            )
            att = q @ k.transpose(0, 2, 1) / np.sqrt(q.shape[-1], dtype=np.float32)
            att = np.exp(att - att.max(-1, keepdims=True))
            att /= att.sum(-1, keepdims=True)
            mixed = (att @ v).transpose(1, 0, 2).reshape(n, -1)
            x = self._norm(f"{p}.attention.output.LayerNorm", x + self._linear(f"{p}.attention.output.dense", mixed))
            y = self._linear(f"{p}.output.dense", _gelu(self._linear(f"{p}.intermediate.dense", x)))
            x = self._norm(f"{p}.output.LayerNorm", x + y)
            if i == self.layers // 2 - 1:
                middle = x.mean(0)
        return x[0], middle

    def _one(self, text: str) -> np.ndarray:
        v = self.cls(text)
        return v / np.linalg.norm(v)  # bge 用归一化的 [CLS] 向量

    def __call__(self, texts: Sequence[str]) -> np.ndarray:
        return np.stack([self._one(t) for t in texts]) if texts else np.empty((0, self.dim), np.float32)
