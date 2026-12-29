"""用 benchmark/baselines 里的答卷重算排行榜，打印成 Markdown。"""

import importlib.util
import sys
from pathlib import Path

ROOT = Path(__file__).parents[1]
NAMES = {
    "eventsift-qwen3.5-4b": "**eventsift + Qwen3.5-4B**",
    "eventsift-gemma-4-e2b": "eventsift + Gemma 4 E2B",
    "eventsift-qwen3.5-2b": "eventsift + Qwen3.5-2B",
    "eventsift-minicpm5-2b": "eventsift + MiniCPM5-2B",
    "direct-qwen3.5-4b": "Qwen3.5-4B，来一条问一次",
    "direct-gemma-4-e2b": "Gemma 4 E2B，来一条问一次",
    "direct-qwen3.5-2b": "Qwen3.5-2B，来一条问一次",
    "direct-minicpm5-2b": "MiniCPM5-2B，来一条问一次",
    "keywords": "关键词（`example.py`）",
}


def table() -> str:
    spec = importlib.util.spec_from_file_location("score", ROOT / "benchmark/score.py")
    s = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(s)
    out = ["| 系统 | 急事漏报 | 误打扰 | 重复提醒 | 正事丢失 | 最慢提醒 | Token | 同一件事并上 | 误并 | 改规则 |", "|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|"]
    for folder, name in NAMES.items():
        r = s.evaluate(ROOT / "benchmark/baselines" / folder, ROOT / "benchmark/data/test")
        f, m, c, u = r["filter"]["all"], r.get("merge"), r.get("rules"), r.get("usage")
        extra = f"{m['same_ok']}/{m['same']} | {m['new'] - m['new_ok']}/{m['new']} | {c['right']}/{c['total']}" if m and c else "— | — | —"
        out.append(f"| {name} | {f['missed']}/{f['urgent']} | {f['false_alarms']} | {f['repeats']} | {f['lost_digest']}/{f['digests']} | {f['slowest']:.1f} 秒 | {format(u['tokens'], ',') if u else 0} | {extra} |")
    return "\n".join(out)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    print(table())
