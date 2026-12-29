"""把 eventsift 的结论写成公开基准的答卷。

用法：
  benchmark_answers.py filter runs.json 流水线 输出文件夹     转换 eventsift bench --out 存下的结论
  benchmark_answers.py ask 模型名 服务地址 输出文件夹 [test]   合并和改规则两项，现场问模型
"""

import json
import os
import random
import sys
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
ROOT = Path(__file__).parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "tools")]
import eval_merge  # noqa: E402
import eval_rulechat  # noqa: E402
import merge_cases as M  # noqa: E402
import rulechat_cases as C  # noqa: E402
from build_benchmark import FULL, write  # noqa: E402
from eventsift.events import Action  # noqa: E402
from eventsift.merge import MAX_TOKENS, SYSTEM, Merger, question, repeated  # noqa: E402
from eventsift.models import OpenAICompatible  # noqa: E402
from eventsift.scenarios import generate  # noqa: E402


def filtering(path: Path, pipeline: str, out: Path) -> None:
    runs, rows = json.loads(path.read_text("utf-8")), []
    total = {p: sum(r["tokens_in"] + r["tokens_out"] for r in runs if r["pipeline"] == p) for p in ("direct", pipeline)}
    for r in (r for r in runs if r["pipeline"] == pipeline):
        for e in generate(r["stream"], "test", r["seed"]).events:
            d = r["decisions"][e.id]
            rows.append({"id": e.id, "action": d["action"], "delay": max(0.0, round(d["at"] - e.ts, 3))} | ({"into": d["into"]} if d["into"] else {}))
    write(out / "filter.jsonl", rows)
    calls = sum(r["calls"] for r in runs if r["pipeline"] == pipeline)
    usage = {"calls": calls, "tokens": total[pipeline], "baseline_tokens": total["direct"]}
    (out / "usage.json").write_text(json.dumps(usage) + "\n", "utf-8", newline="\n")


def merging(cases, model) -> list[dict]:
    rng, rows = random.Random(1), []
    for n, (old, new, _) in enumerate(cases):
        earlier = [old, *(c[0] for c in rng.sample([c for i, c in enumerate(cases) if i != n], 2))]
        rng.shuffle(earlier)
        m, e, into = Merger(), eval_merge.event(new, 9, eval_merge.NOW + 300), None
        for i, r in enumerate(earlier):
            m.add(eval_merge.event(r, i, eval_merge.NOW + i))
        for s in m.offer(e):
            if repeated(model.chat(SYSTEM, question(s, e), MAX_TOKENS).text) and m.fold(s, e):
                into = "abc"[int(s.id)]
                break
        rows.append({"id": f"m{n + 1:02d}", "into": into})
    return rows


def ruling(cases, names, model) -> list[dict]:
    rows = []
    for n, case in enumerate(cases):
        seen = []

        def watch(chat, spec, real=eval_rulechat.probe):  # 记下每个探针的实际去向
            why = real(chat, spec)
            wanted = spec.partition("@")[0].rsplit(">", 1)[1]
            seen.append(why.rsplit(" ", 1)[1] if why else None if wanted == "q" else FULL[wanted])
            return why

        keep, eval_rulechat.probe = eval_rulechat.probe, watch
        try:
            why, _, _, a = eval_rulechat.run(case, names, model)
        finally:
            eval_rulechat.probe = keep
        kind = "undo" if a.kind == "undo" else "change" if a.changed else "list" if a.kind == "list" else "none"
        rows.append({"id": f"r{n + 1:02d}", "kind": kind, "actions": [x or Action.DIGEST.value for x in seen]})  # q 类只要求不提醒，静音后都进汇总
    return rows


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    if sys.argv[1] == "filter":
        return filtering(Path(sys.argv[2]), sys.argv[3], Path(sys.argv[4]))
    model, out, split = OpenAICompatible(sys.argv[3], sys.argv[2]), Path(sys.argv[4]), (sys.argv[5:] or ["test"])[0].upper()
    write(out / "merge.jsonl", merging(getattr(M, split), model))
    write(out / "rules.jsonl", ruling(getattr(C, split), getattr(C, f"{split}_NAMES"), model))


if __name__ == "__main__":
    main()
