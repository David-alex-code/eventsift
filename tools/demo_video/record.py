"""录演示视频：真的分类器和大模型，合成的消息。不碰真实消息，也不录桌面。

用法：record.py 输出文件夹 [场景…]，不写场景就全录，写“拼接”就只把录好的接起来。需要 playwright、edge-tts、ffmpeg 和 8091 端口上的大模型服务。
旁白由 edge-tts 合成，文字会发给微软的语音服务。
"""

import asyncio
import base64
import json
import re
import subprocess
import sys
import threading
import time
import wave
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "src"))
from playwright.sync_api import sync_playwright  # noqa: E402

from eventsift.app import App, serve  # noqa: E402
from eventsift.classifier import Classifier  # noqa: E402
from eventsift.events import Event  # noqa: E402
from eventsift.models import OpenAICompatible  # noqa: E402
from eventsift.scenarios import generate  # noqa: E402

VOICE, RATE, FPS = "zh-CN-YunxiNeural", 48000, 60

NARRATION = {
    "open": "手机、邮件、群聊，一天几百上千条消息。让本地大模型每条都看，它就没空跟你说话；不看，又怕漏掉急事。",
    "flow": "这是 eventsift。每个圆点是一条信号，落在弦上。不要紧的，当场化掉。正事，落进汇总。拿不准的，停下来等大模型。只有急事，会压弯这根弦，变红，弹到你面前。",
    "how": "每条信号先过规则，再过一个只用 CPU 的小分类器。有把握的，当场就定。剩下拿不准的，攒几秒，合并成一次，才去问大模型。",
    "rule": "不想被打扰，直接说一句。规则马上生效，还会告诉你，刚才哪些提醒会因此消失。真正的急事，照样会来。听错了，点一下就撤销。",
    "merge": "同一件事，群里说一遍，监控又报一遍，只提醒你一次。后来的，收进同一张卡片。点开，能看到原话。",
    "talk": "你一开口，后台的判断马上让路，答完再接着干。消息再密，也不用等。",
    "label": "它判断得对不对，你说了算。每天花几分钟，标一下今天的消息。原文只留在内存里，关掉就没了。存下来的，只有你的答案。",
    "score": "同样的信号，同一个模型。Token 少了百分之九十三点五。急事漏报，从十三件降到六件。提醒到的急事，全部在十秒以内。这是合成数据上的成绩。诈骗消息有时还会骗过它，真实消息也还没有测。",
    "end": "题库、评分脚本和每个模型的答卷，全部公开。欢迎拿你的系统来比一比。",
}  # fmt: skip


def e(at, source, channel, sender, text, kind="message"):
    return at, dict(source=source, channel=channel, sender=sender, summary=text, kind=kind)


def background(scene, seed, start, step, n, skip=()):
    """调试语料里的闲聊和杂事当背景，去掉急事，免得抢戏。"""
    s, out = generate(scene, "dev", seed), []
    for x in s.events:
        if s.labels[x.id].action.value in ("record", "ignore", "digest") and x.source in ("im", "mail", "phone", "calendar") and not any(w in x.summary for w in skip):
            out.append((start + step * len(out), dict(source=x.source, channel=x.channel, sender=x.sender, summary=x.summary, kind=x.kind)))
        if len(out) == n:
            return out
    return out


FEED = {
    # 诈骗消息有时会骗过它，这里不放，旁白和文档里都写明了
    "flow": [*background("daily", 1, 1.0, 0.62, 26, skip=("表哥", "快件丢失")), e(5.9, "phone", "菜鸟驿站", "菜鸟驿站", "您的包裹已到驿站，请凭取件码领取", "notification"), e(6.7, "mail", "收件箱", "行政", "下周三前请提交年终总结"),
             e(11.3, "im", "合租", "室友", "厨房水管爆了，水漫到客厅了"), e(14.0, "phone", "短信", "银行", "您的账户正在异地登录，如非本人操作请立即冻结", "notification")],
    "rule": [e(0.3, "im", "球友群", "阿豪", "场地十分钟后就要被收走了，赶紧来人"), *background("daily", 2, 0.9, 1.3, 8), e(6.6, "im", "球友群", "小梁", "快点快点，三缺一就等你了"), e(8.6, "im", "家人", "妈妈", "你爸摔了一跤，正送去医院")],
    "merge": [e(0.6, "im", "运维值班", "小赵", "线上支付挂了！快来看"), *background("daily", 3, 1.2, 1.1, 8), e(4.2, "system", "监控", "告警", "支付服务不可用，错误率 98%", "alert")],
    "talk": background("storm", 1, 0.2, 0.28, 60),
    "label": [e(0.2, "im", "项目组", "阿文", "客户十分钟后到公司，方案还没打印"), e(0.5, "im", "高中同学", "阿远", "晚安各位"), e(0.8, "phone", "菜鸟驿站", "菜鸟驿站", "您的包裹已到驿站，请凭取件码领取", "notification"), e(1.1, "im", "家人", "妈妈", "周末回来吃饭吗"), e(1.4, "phone", "商城", "商城", "年货节满 300 减 50，点击领券", "notification"), e(1.7, "mail", "收件箱", "行政", "下周三前请提交年终总结")],
}
LEAD = {"label": 12.0}  # 先跑这么多秒再开始录
FAMILIES = ("notifications", "phone", "microphone", "system")


class Feed:
    title = "演示"

    def __init__(self, rows):
        self.rows, self.go = sorted(rows, key=lambda r: r[0]), threading.Event()

    def run(self, emit, stop):
        self.go.wait()
        began = time.monotonic()
        for n, (at, x) in enumerate(self.rows):
            if stop.wait(max(0, began + at - time.monotonic())):
                return
            emit(Event(id=f"d{n}", ts=time.time(), **x))
        stop.wait()


def act(name, page, wait):
    """每个场景里人做的事。wait(t) 等到开录后第 t 秒。"""

    def type_in(text, at):
        wait(at)
        page.click("#words")
        page.type("#words", text, delay=95)
        page.wait_for_timeout(250)
        page.keyboard.press("Enter")

    if name == "rule":
        type_in("球友群今晚别吵我", 2.6)
        wait(12.2)
        page.click(".pill")
    elif name == "merge":
        page.wait_for_selector(".from", timeout=15000)
        page.wait_for_timeout(1900)
        page.click(".from")
    elif name == "talk":
        type_in("帮我想三个周末出去玩的点子", 0.8)
    elif name == "label":
        page.click("#review-open")
        for t in (2.6, 3.7, 4.6, 5.6, 6.6, 7.6):
            wait(t)
            text = page.locator(".ask.at .what").inner_text()
            page.keyboard.press("1" if "方案" in text else "2" if re.search("包裹|总结", text) else "3")
        wait(9.2)
        page.click("#review-rest")
        wait(11.0)
        page.click("#review-rest")


def sh(*a):
    subprocess.run([str(x) for x in a], check=True)


def seconds(path):
    return float(subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(path)], capture_output=True, text=True, check=True).stdout)


async def speak(name, out):
    import edge_tts

    cues, talk = [], edge_tts.Communicate(NARRATION[name], VOICE, rate="+4%", boundary="WordBoundary")
    with (out / f"{name}.mp3").open("wb") as f:
        async for c in talk.stream():
            if c["type"] == "audio":
                f.write(c["data"])
            else:
                cues.append((c["offset"] / 1e7, (c["offset"] + c["duration"]) / 1e7, c["text"]))
    # 按标点切成一句句字幕，用字的位置去对时间
    lines, at, text = [], 0, NARRATION[name]
    spans = []
    for a, b, w in cues:
        k = text.find(w, at)
        if k >= 0:
            spans.append((k, a, b))
            at = k + len(w)
    for m in re.finditer(r"[^，。；：]+(?:[，；：][^，。；：]{1,7}(?=[，。；：]))?[，。；：]?", text):
        mine = [(a, b) for k, a, b in spans if m.start() <= k < m.end()]
        if mine:
            lines.append((mine[0][0], mine[-1][1], m[0].strip("，。；： ")))
    return [(a, lines[i + 1][0] if i + 1 < len(lines) else b + 0.6, t) for i, (a, b, t) in enumerate(lines)]


def film(name, seconds_long, page, out, classifier, model):
    feed = Feed(FEED[name])
    app = App(lambda n, a: feed, lambda: classifier, None, [], demo=feed)
    pings, zero = [], [None]
    app.flash = lambda: zero[0] and pings.append(time.monotonic() - zero[0])
    server, url = serve(app)
    app.start(lambda: model)
    while app.desk is None or app.model_state == "loading":
        time.sleep(0.05)
    time.sleep(2.5)  # 等四段提示词预热完
    page.goto(url)
    page.wait_for_selector("header [data-state=on]")
    page.wait_for_timeout(700)
    lead = LEAD.get(name, 0)
    if lead:
        feed.go.set()
        page.wait_for_timeout(lead * 1000)
    frames, cdp = [], page.context.new_cdp_session(page)

    def got(m):
        frames.append((m["metadata"]["timestamp"], base64.b64decode(m["data"])))
        cdp.send("Page.screencastFrameAck", {"sessionId": m["sessionId"]})

    cdp.on("Page.screencastFrame", got)
    cdp.send("Page.startScreencast", {"format": "jpeg", "quality": 95, "maxWidth": 996, "maxHeight": 1944, "everyNthFrame": 1})
    zero[0], wall = time.monotonic(), time.time()
    feed.go.set()

    def wait(t):
        page.wait_for_timeout(max(0, (zero[0] + t - time.monotonic()) * 1000))

    act(name, page, wait)
    wait(seconds_long)
    cdp.send("Page.stopScreencast")
    folder = out / f"{name}-frames"
    folder.mkdir(exist_ok=True)
    for old in folder.iterdir():
        old.unlink()
    lines = ["ffconcat version 1.0"]
    for i, (t, data) in enumerate(frames):
        (folder / f"{i:05d}.jpg").write_bytes(data)
        start = max(0.0, t - wall) if i else 0.0
        end = frames[i + 1][0] - wall if i + 1 < len(frames) else seconds_long
        lines += [f"file '{i:05d}.jpg'", f"duration {max(0.001, end - start):.4f}"]
    (folder / "list.txt").write_text("\n".join([*lines, f"file '{len(frames) - 1:05d}.jpg'"]), "utf-8")
    page.goto("about:blank")
    server.shutdown()
    threading.Thread(target=app.close, daemon=True).start()
    print(f"  {name}：{len(frames)} 帧，提醒 {[round(p, 1) for p in pings]}", flush=True)
    return pings


def chime(track, at):
    """和界面里的提示音一样的两个音。"""
    for k, hz in ((0, 784), (0.13, 1175)):
        t = np.arange(int(0.7 * RATE)) / RATE
        tone = 0.16 * np.sin(2 * np.pi * hz * t) * np.minimum(1, t / 0.012) * np.exp(-6.5 * t)
        i = int((at + k) * RATE)
        n = min(len(tone), len(track) - i)
        if n > 0:
            track[i : i + n] += tone[:n]


def build(name, cues, out, page, big, classifier, model):
    long = seconds(out / f"{name}.mp3") + (1.0 if name not in ("end", "talk", "merge") else 2.6)
    app = name in FEED
    pings = film(name, long, page, out, classifier, model) if app else []
    # 台面：动画按时间一帧帧截，动完以后停在最后一帧
    stage = out / f"{name}-stage"
    stage.mkdir(exist_ok=True)
    for old in stage.iterdir():
        old.unlink()
    big.evaluate("n => show(n)", name)
    end = big.evaluate("() => Math.max(0, ...document.getAnimations().map(a => a.effect.getComputedTiming().endTime))") / 1000
    for i in range(int(min(end, long) * 30) + 2):
        big.evaluate("t => seek(t)", i * 1000 / 30)
        big.screenshot(path=stage / f"{i:04d}.jpg", type="jpeg", quality=95)
    for i, (_, _, text) in enumerate(cues):
        big.evaluate("([n, t]) => cue(n, t)", [name, text])
        big.screenshot(path=stage / f"cue{i}.png", omit_background=True)
    mask = out / "mask.png"
    if not mask.exists():
        sh("ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "color=black:s=498x972,format=gray,geq=lum='255*lte(hypot(max(0,abs(X-248.5)-215),max(0,abs(Y-485.5)-452)),34)'", "-frames:v", 1, mask)
    sound = np.zeros(int(long * RATE), np.float32)
    for p in pings:
        chime(sound, p)
    with wave.open(str(out / f"{name}.wav"), "wb") as w:
        w.setparams((1, 2, RATE, 0, "NONE", ""))
        w.writeframes((np.clip(sound, -1, 1) * 32767).astype("<i2").tobytes())
    cmd = ["ffmpeg", "-v", "error", "-y", "-framerate", 30, "-i", stage / "%04d.jpg", "-i", out / f"{name}.mp3", "-i", out / f"{name}.wav"]
    graph, last, k = [f"[0:v]fps={FPS},tpad=stop_mode=clone:stop_duration={long:.2f}[v0]"], "v0", 3
    if app:
        cmd += ["-f", "concat", "-safe", 0, "-i", out / f"{name}-frames" / "list.txt", "-loop", 1, "-i", mask]
        graph += [f"[3:v]fps={FPS},scale=498:972:flags=lanczos,format=rgba,tpad=stop_mode=clone:stop_duration=3[a]", "[4:v]format=gray[m]", "[a][m]alphamerge[p]", "[v0][p]overlay=1240:54:shortest=0[v1]"]
        last, k = "v1", 5
    for i, (a, b, _) in enumerate(cues):
        cmd += ["-i", stage / f"cue{i}.png"]
        graph.append(f"[{last}][{k + i}:v]overlay=enable='between(t,{a:.2f},{b:.2f})'[c{i}]")
        last = f"c{i}"
    graph.append("[1:a]aresample=48000,apad[n];[2:a]volume=1[s];[n][s]amix=inputs=2:duration=longest:normalize=0,aformat=channel_layouts=stereo[au]")
    sh(*cmd, "-filter_complex", ";".join(graph), "-map", f"[{last}]", "-map", "[au]", "-t", f"{long:.3f}", "-r", FPS, "-c:v", "libx264", "-preset", "medium", "-crf", 19, "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "160k", out / f"{name}.mp4")
    return long, cues


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    out = Path(sys.argv[1]).resolve()
    out.mkdir(parents=True, exist_ok=True)
    names = [] if "拼接" in sys.argv[2:] else sys.argv[2:] or list(NARRATION)
    if names:
        shoot(names, out)
    if all((out / f"{n}.mp4").exists() for n in NARRATION):
        join(out)


def shoot(names, out):
    classifier = Classifier.load()
    classifier.probs(["预热"])
    model = OpenAICompatible("http://127.0.0.1:8091/v1", "qwen3.5-4b", timeout=15)
    model.tune()
    talk = {n: asyncio.run(speak(n, out)) for n in names}  # playwright 占着事件循环，要在它之前做
    with sync_playwright() as pw:
        b = pw.chromium.launch(channel="msedge")
        page = b.new_context(viewport={"width": 440, "height": 859}, device_scale_factor=2, color_scheme="light").new_page()
        big = b.new_context(viewport={"width": 1920, "height": 1080}).new_page()
        big.goto((HERE / "stage.html").as_uri())
        for n in names:
            t = time.time()
            long, cues = build(n, talk[n], out, page, big, classifier, model)
            (out / f"{n}.json").write_text(json.dumps({"long": long, "cues": cues}, ensure_ascii=False), "utf-8")
            print(f"{n}：{long:.1f} 秒，制作用时 {time.time() - t:.0f} 秒", flush=True)
        b.close()


def join(out):
    (out / "all.txt").write_text("".join(f"file '{n}.mp4'\n" for n in NARRATION), "utf-8")
    sh("ffmpeg", "-v", "error", "-y", "-f", "concat", "-safe", 0, "-i", out / "all.txt", "-vf", "scale=in_range=pc:out_range=tv,format=yuv420p", "-af", "loudnorm=I=-16:TP=-1.5:LRA=11,aresample=48000",
       "-c:v", "libx264", "-preset", "slow", "-crf", 20, "-color_range", "tv", "-c:a", "aac", "-b:a", "160k", "-movflags", "+faststart", out / "demo.mp4")  # fmt: skip
    print(f"成片 {seconds(out / 'demo.mp4'):.0f} 秒，{(out / 'demo.mp4').stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
