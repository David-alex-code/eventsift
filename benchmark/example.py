"""怎么接入：照着这个写一个自己的系统，生成答卷，再交给 score.py。这里用的是最笨的关键词办法。

用法：python example.py 答卷文件夹 [test|dev]
"""

import json
import re
import sys
from pathlib import Path

HOT = re.compile(r"快|马上|立刻|立即|紧急|救命|尽快|赶紧|火|血|摔|报警|异常")

out, split = Path(sys.argv[1]), sys.argv[2] if sys.argv[2:] else "test"
data = Path(__file__).parent / "data" / split
out.mkdir(parents=True, exist_ok=True)
lines = (data / "filter.signals.jsonl").read_text("utf-8").splitlines()
with (out / "filter.jsonl").open("w", encoding="utf-8", newline="\n") as f:
    for line in lines:
        e = json.loads(line)  # 按顺序一条条来。只许看当前和之前的信号，不许偷看后面的，也不许读 answers 文件
        action = "notify" if HOT.search(e["text"]) else "record"
        f.write(json.dumps({"id": e["id"], "action": action, "delay": 0.0}) + "\n")
print(f"写好 {len(lines)} 条，评分：python score.py {out} --split {split}")
