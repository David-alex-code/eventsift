"""把底座和微调权重打成一个能直接用的包，准备发布。用法：pack_weights.py 输出目录

底座的 6～11 层已经被微调过的替换，不用带上；其余按原精度保存，判决和分开放时完全一样。
"""

import hashlib
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).parents[1]
BASE, TUNED = ROOT / "models/bge-base-zh-v1.5", ROOT / "models/eventsift-classifier"


def main() -> None:
    import numpy as np

    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    with np.load(TUNED / "encoder.npz") as z:
        tuned = {k for k in z.files if k.startswith("encoder.")}
    raw = np.memmap(BASE / "model.safetensors", dtype=np.uint8, mode="r")
    size = int.from_bytes(raw[:8].tobytes(), "little")
    old = json.loads(raw[8 : 8 + size].tobytes())
    keep = {k: v for k, v in old.items() if k != "__metadata__" and k.removeprefix("bert.") not in tuned and "pooler" not in k}
    header, at = {}, 0
    for k, v in keep.items():
        n = v["data_offsets"][1] - v["data_offsets"][0]
        header[k], at = {**v, "data_offsets": [at, at + n]}, at + n
    head = json.dumps(header).encode()
    head += b" " * (-len(head) % 8)
    with (out / "model.safetensors").open("wb") as f:
        f.write(len(head).to_bytes(8, "little") + head)
        for v in keep.values():
            a, b = v["data_offsets"]
            f.write(raw[8 + size + a : 8 + size + b].tobytes())
    shutil.copy2(TUNED / "encoder.npz", out)
    for name in ("vocab.txt", "config.json"):
        shutil.copy2(BASE / name, out)
    cfg = json.loads((out / "config.json").read_text("utf-8"))
    cfg.pop("_name_or_path", None)
    (out / "config.json").write_text(json.dumps(cfg, indent=2), "utf-8", newline="\n")
    shutil.copy2(ROOT / "tools/model_card.md", out / "README.md")
    names = ("model.safetensors", "encoder.npz", "vocab.txt", "config.json")
    lines = [f"{hashlib.file_digest((out / n).open('rb'), 'sha256').hexdigest()}  {n}" for n in names]
    (out / "SHA256SUMS").write_text("\n".join(lines) + "\n", "utf-8", newline="\n")
    print("\n".join(lines), f"\n共 {sum(p.stat().st_size for p in out.iterdir()) / 1e6:.0f} MB")


if __name__ == "__main__":
    main()
