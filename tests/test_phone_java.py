"""手机端和电脑端对接：编译安卓应用里的 Wire.java，在电脑上运行，连真的 Phone。需要 JDK 17，没有就跳过。"""

import os
import shutil
import subprocess
import threading
import time
from pathlib import Path

import pytest

pytest.importorskip("cryptography")
from eventsift.sources.phone import Phone

ROOT = Path(__file__).parents[1]
WIRE = ROOT / "android/app/src/main/java/io/github/davidalexcode/eventsift/Wire.java"


def jdk():
    """EVENTSIFT_JDK 指向 JDK 17，不给就用 PATH 里的；版本太旧的不算。"""
    home = os.environ.get("EVENTSIFT_JDK")
    javac = shutil.which("javac", path=str(Path(home) / "bin")) if home else shutil.which("javac")
    if not javac:
        return None
    version = subprocess.run([javac, "-version"], capture_output=True, text=True)
    words = (version.stdout + version.stderr).split()
    return Path(javac).parent if len(words) == 2 and words[1].split(".")[0].isdigit() and int(words[1].split(".")[0]) >= 17 else None


def test_the_app_code_talks_to_the_real_computer_side(tmp_path):
    if not (tools := jdk()):
        pytest.skip("没有 JDK 17")
    subprocess.run([tools / "javac", "-encoding", "UTF-8", "-d", tmp_path, WIRE, ROOT / "tests/java/WireCheck.java"], check=True)
    got, stop = [], threading.Event()
    pc = Phone(tmp_path / "phone.json", port=0, host="127.0.0.1")
    code = pc.new_code()
    t = threading.Thread(target=pc.run, args=(got.append, stop), daemon=True)
    t.start()
    while not pc.port:
        time.sleep(0.01)
    try:
        run = [tools / "java", "-cp", tmp_path, "io.github.davidalexcode.eventsift.WireCheck", f"127.0.0.1:{pc.port}", code]
        out = subprocess.run(run, capture_output=True, text=True, timeout=30)
    finally:
        stop.set()
        t.join(3)
    assert out.stdout.splitlines() == ["wrong 1", "pair true", '{"got": 1}', '{"got": 1}', "unknown 3"], out.stderr
    assert [(e.channel, e.sender, e.summary) for e in got] == [("项目群", "张三", "服务器挂了")]
