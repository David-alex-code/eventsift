"""换大模型，其余一律不动，看成绩还在不在。逐个启动服务、考完、关掉，不同时跑。

用法：compare_models.py 输出文件夹 模型.gguf… [--smoke]
每个模型考三样：信号筛选（来一条问一次 和 本方案）、聊天改规则、跨来源合并。
--smoke 只用调试语料跑一小段，看能不能加载、答得对不对格式。
"""

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

import httpx

ROOT = Path(__file__).parents[1]
PORT = 8091
URL = f"http://127.0.0.1:{PORT}/v1"


def up() -> bool:
    try:
        return httpx.get(f"http://127.0.0.1:{PORT}/health", timeout=2).status_code == 200
    except httpx.HTTPError:
        return False


def vram() -> str:
    r = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader"], capture_output=True, text=True)
    return r.stdout.strip()


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("out", type=Path)
    p.add_argument("models", type=Path, nargs="+")
    p.add_argument("--smoke", action="store_true")
    a = p.parse_args()
    if up():
        sys.exit(f"{PORT} 端口上已经有模型服务，先关掉它")
    env = os.environ | {"PYTHONPATH": str(ROOT / "src"), "PYTHONUTF8": "1", "OPENBLAS_NUM_THREADS": "1"}
    failed = False
    for gguf in a.models:
        name, out = gguf.stem.lower(), a.out / gguf.stem.lower()
        out.mkdir(parents=True, exist_ok=False)  # 考过的不覆盖
        before = vram()
        with (out / "server.log").open("wb") as log:
            server = subprocess.Popen(
                [str(ROOT / "models/llama/llama-server.exe"), "-m", str(gguf), "--host", "127.0.0.1", "--port", str(PORT), "-c", "8192", "-np", "1", "-ngl", "99", "--reasoning", "off"],
                stdout=log, stderr=log,
            )  # fmt: skip
            try:
                t0 = time.monotonic()
                while not up():
                    if server.poll() is not None or time.monotonic() - t0 > 180:
                        raise RuntimeError(f"没启动起来，见 {out / 'server.log'}")
                    time.sleep(0.5)
                print(f"## {name}\n显存 {before} → {vram()}", flush=True)
                bench = [sys.executable, "-m", "eventsift", "bench", "--pipeline", "direct", "cascade", "--model", name, "--base-url", URL, "--out", str(out)]
                jobs = {"bench": [*bench, "--split", "dev", "--scenario", "daily", "--seeds", "1"]} if a.smoke else {
                    "bench": [*bench, "--split", "test", "--seeds", "1", "2", "3", "4", "5", "6"],
                    "rulechat": [sys.executable, str(ROOT / "tools/eval_rulechat.py"), "test", name, URL],
                    "merge": [sys.executable, str(ROOT / "tools/eval_merge.py"), "test", name, URL],
                }  # fmt: skip
                for job, cmd in jobs.items():
                    t0 = time.monotonic()
                    r = subprocess.run(cmd, cwd=ROOT, env=env, capture_output=True, text=True, encoding="utf-8")
                    (out / f"{job}.txt").write_text(r.stdout + ("" if r.returncode == 0 else r.stderr), "utf-8")
                    failed |= r.returncode != 0
                    print(f"{job}：{'完成' if r.returncode == 0 else '失败，退出码 ' + str(r.returncode)}，{time.monotonic() - t0:.0f} 秒", flush=True)
            except RuntimeError as err:
                failed = True
                print(f"## {name}\n{err}", flush=True)
            finally:
                server.kill()
                server.wait()
        while up():
            time.sleep(0.2)
    sys.exit(failed)


if __name__ == "__main__":
    main()
