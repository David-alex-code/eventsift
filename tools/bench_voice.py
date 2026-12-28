"""语音全链路：合成语音按真实时间送进麦克风这一环，量识别对不对、提醒快不快。

用法：bench_voice.py 音频文件夹 [模型名 服务地址]。没有的音频用 Windows 自带的中文语音现合成。
用调试语料；合成语音比真人在房间里说话清楚得多，成绩会偏乐观。
"""

import json
import os
import subprocess
import sys
import threading
import time
import wave
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(ROOT / "src"))
import numpy as np  # noqa: E402

from eventsift.classifier import Classifier  # noqa: E402
from eventsift.desk import Desk  # noqa: E402
from eventsift.events import Action  # noqa: E402
from eventsift.live import Live  # noqa: E402
from eventsift.models import OpenAICompatible  # noqa: E402
from eventsift.pipelines import warm_up  # noqa: E402
from eventsift.rules import RuleEngine, default_rules  # noqa: E402
from eventsift.scenarios import BANKS  # noqa: E402
from eventsift.sources import microphone as mic  # noqa: E402

_SPEAK = """
Add-Type -AssemblyName System.Speech
$s = New-Object System.Speech.Synthesis.SpeechSynthesizer
$s.SelectVoiceByHints('NotSet', 'NotSet', 0, 'zh-CN')
$f = New-Object System.Speech.AudioFormat.SpeechAudioFormatInfo 16000, 'Sixteen', 'Mono'
foreach ($x in ([IO.File]::ReadAllText('LIST', [Text.Encoding]::UTF8) | ConvertFrom-Json)) { $s.SetOutputToWaveFile($x.path, $f); $s.Speak($x.text) }
$s.Dispose()
"""


def speech(folder, items):
    folder.mkdir(parents=True, exist_ok=True)
    paths = [folder.resolve() / f"{n:02d}.wav" for n in range(len(items))]
    todo = folder.resolve() / "list.json"
    todo.write_text(json.dumps([{"path": str(p), "text": t} for p, (t, _) in zip(paths, items)], ensure_ascii=False), "utf-8")
    subprocess.run(["powershell.exe", "-NoProfile", "-Command", _SPEAK.replace("LIST", str(todo))], check=True)
    out = []
    for p in paths:
        with wave.open(str(p)) as w:
            x = np.frombuffer(w.readframes(w.getnframes()), np.int16)
        loud = np.flatnonzero(np.abs(x) > 300)
        out.append(x[loud[0] : loud[-1]] // 3)  # 掐掉头尾静音，音量压到平常说话的大小
    return out


def distance(a, b):
    row = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        last, row[0] = row[0], i
        for j, y in enumerate(b, 1):
            last, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, last + (x != y))
    return row[-1]


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    bank = BANKS["dev"]
    urgent = [i.text for i in bank.urgent if i.source == "voice"]
    plain = [i.text for i in bank.chatter + bank.false_urgent if i.source == "voice"]
    urgent, plain = (list(dict.fromkeys(x)) for x in (urgent, plain))
    urgent, plain = urgent[:: max(1, len(urgent) // 10)][:10], plain[:: max(1, len(plain) // 8)][:8]
    items = sorted([(t, True) for t in urgent] + [(t, False) for t in plain], key=lambda x: hash_order(x[0]))
    clips = speech(Path(sys.argv[1]), items)

    rng, parts, ends, at = np.random.default_rng(1), [], [], 0
    for c in clips:  # 每句之间静 2 秒
        gap = np.zeros(32000, np.int16)
        parts += [gap, c]
        at += len(gap) + len(c)
        ends.append(at / mic.RATE)
    sound = np.concatenate([*parts, np.zeros(32000, np.int16)])
    sound = np.clip(sound + rng.normal(0, 40, len(sound)), -32768, 32767).astype(np.int16)
    began, done = [0.0], threading.Event()

    def record(device, stop):
        began[0] = time.monotonic()
        for i in range(0, len(sound) - mic.FRAME, mic.FRAME):
            time.sleep(max(0, began[0] + (i + mic.FRAME) / mic.RATE - time.monotonic()))
            yield sound[i : i + mic.FRAME]
        done.set()

    mic.record = record
    model = OpenAICompatible(sys.argv[3], sys.argv[2], timeout=15) if len(sys.argv) > 3 else None
    if model:
        warm_up(model)
    classifier, listen, spent, got = Classifier.load(), mic.SenseVoice(), [], []
    classifier.probs(["预热"])

    def transcribe(x):
        t0 = time.perf_counter()
        text = listen(x)
        spent.append(time.perf_counter() - t0)
        return text

    desk = Desk(Live(model, RuleEngine(default_rules()), classifier), lambda o: got.append((time.monotonic() - began[0], o)), print)
    desk.attach(mic.Microphone(transcribe))
    done.wait()
    time.sleep(9)
    desk.close()

    heard = {n: [] for n in range(len(items))}
    for t, o in got:  # 按切句时刻归到最近说完的那一句
        n = max((k for k, end in enumerate(ends) if end <= t - o.waited + 0.05), default=0)
        heard[n].append((t, o))
    wrong = total = missed = alarms = 0
    slow = []
    for n, (text, hot) in enumerate(items):
        plainly = "".join(c for c in text if c.isalnum())
        said = "".join(o.event.summary for _, o in heard[n])
        bad = distance(plainly, "".join(c for c in said if c.isalnum()))
        alert = [t - ends[n] for t, o in heard[n] if o.action is Action.NOTIFY]
        wrong, total = wrong + bad, total + len(plainly)
        missed += hot and not alert
        alarms += bool(alert) and not hot
        slow += alert if hot else []
        print(f"{'急' if hot else '　'} {'提醒' if alert else '——'} 错 {bad} 字 {text} → {said}")
    print(f"字错率 {wrong / total:.1%}；急事漏报 {missed}/{len(urgent)}；误打扰 {alarms}/{len(plain)}；"
          f"说完到提醒最慢 {max(slow, default=0):.1f} 秒；识别一句最慢 {max(spent):.2f} 秒；切出 {len(spent)} 段，应为 {len(items)} 段")  # fmt: skip


def hash_order(text):
    import hashlib

    return hashlib.md5(text.encode()).hexdigest()


if __name__ == "__main__":
    main()
