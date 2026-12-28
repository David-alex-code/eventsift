"""把 pytorch_model.bin 转成 embed.py 能读的 model.safetensors。用法：convert_base.py 模型目录"""

import json
import sys
from pathlib import Path

import torch

folder = Path(sys.argv[1])
# weights_only：只读张量，不执行文件里的代码
state = torch.load(folder / "pytorch_model.bin", map_location="cpu", weights_only=True)
state = {k: v.contiguous().float() for k, v in state.items() if v.is_floating_point() and "pooler" not in k}
header, offset = {}, 0
for k, v in state.items():
    size = v.numel() * 4
    header[k] = {"dtype": "F32", "shape": list(v.shape), "data_offsets": [offset, offset + size]}
    offset += size
head = json.dumps(header).encode()
head += b" " * (-len(head) % 8)
with (folder / "model.safetensors").open("wb") as f:
    f.write(len(head).to_bytes(8, "little") + head)
    for v in state.values():
        f.write(v.numpy().tobytes())
print(len(state), "个张量，", round(offset / 1e6), "MB")
