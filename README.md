# eventsift

让只能同时处理一两个请求的本地大模型，也能全天接收消息、邮件、语音和电脑状态：**先筛选，再决定要不要问模型。**

![信号落在弦上：不要紧的化掉，急事压弯弦、变红，成为提醒](docs/demo.gif)

画面里是合成信号。每个圆点是一条信号：不要紧的在弦上化掉，拿不准的停下来等大模型，正事落进“汇总”，急事压弯弦、变红、穿过去。

**[看 2 分钟演示视频](docs/demo.mp4)**，画面由真的分类器和大模型实时判断，消息是编的。

> 早期版本（0.12.0）。成绩都来自合成数据，真实信号只验证过能接通，没有评测过准不准。请不要用它处理不能漏的提醒。

## 成绩

和“来一条就问一次大模型”相比，同样的信号、同一个模型（Qwen3.5-4B，Q4 量化，6GB 显存笔记本，并发 1）：

| | 来一条问一次 | eventsift |
|---|--:|--:|
| Token | 1,311,459 | **85,576（少 93.5%）** |
| 模型调用 | 6858 | **434** |
| 急事漏报 | 13/300 | **6/300** |
| 误打扰 | 225 | **87** |
| 同一急事重复提醒 | 198 | **0** |
| 急事提醒延迟 P95 | **0.4 秒** | 7.4 秒 |

参数锁定后用两套新题各考一次，表中是合计，由 0.10.1 及以前的程序答的。急事提醒比基线慢，是因为拿不准的急事最多等 7 秒，合并提问来省 Token；最慢的一次是 7.7 秒。消息每分钟约 600 条时，对话首字延迟 P95 是 0.5 秒，基线是 33.3 秒（虚拟时钟，不含听懂改规则那一步）。

漏报 2.0% 刚好压在我们定的线上，95% 置信区间约 0.7%～4.3%。测试方法、每轮结果和失败案例见[实验报告](docs/report.md)。

**消息更像真实情况时，省得少一些。** 上面的考题每条只有一句话。换成多句、有上下文、成群到达的消息，急事占近四分之一，锁题后只考一次：

| | 来一条问一次 | 0.10.1 | 0.12.0（现在） |
|---|--:|--:|--:|
| Token | 85,316 | 12,879（少 84.9%） | **12,886（少 84.9%）** |
| 急事漏报 | 13/100 | 4/100 | **2/100** |
| 误打扰 | **12** | 20 | 20 |

0.12.0 让大模型先写出是什么事、什么状态，再下结论，所以漏得少，又不多花 Token。题只有 100 件急事，差两三件可能是碰巧。在上面那种单句考题上重测（题已看过，不算新成绩），Token 少 94.3%，漏报 2/150。见[记录](results/2026-12-29-life2.md)。

## 开始

需要 Python 3.11 以上。桌面界面和真实信号目前只支持 Windows，评测不依赖 Windows，但还没在其他系统上试过。

```
git clone https://github.com/David-alex-code/eventsift
cd eventsift
pip install -e .
```

**1. 准备分类器。** 下载 [eventsift-classifier](https://modelscope.cn/models/Davidbud/eventsift-classifier)（322MB），放到 `models/eventsift-classifier`。不需要 PyTorch，也不占显存。

**2. 准备大模型。** 任何 OpenAI 兼容的服务都行，默认连 `http://127.0.0.1:8091/v1`。复现成绩请用 [llama.cpp b13733](https://github.com/ggml-org/llama.cpp/releases/tag/b13733) 和 [Qwen3.5-4B-Q4_K_M.gguf](https://modelscope.cn/models/unsloth/Qwen3.5-4B-GGUF)：把 llama.cpp 解压到 `models/llama`，模型文件放进 `models`，界面会自动启动它。

**3. 打开。**

```
eventsift app --demo     # 播放合成信号，不碰真实消息
eventsift app            # 接真实信号，也可以双击 eventsift.cmd
```

语音是可选的，见[配置说明](docs/configuration.md#语音识别)。

## 能做什么

- **接三种真实信号：** 电脑通知、系统状态（前台应用、CPU、内存、电量、磁盘）和麦克风语音。麦克风默认关闭。
- **一句话改规则，立即生效：** 例如“接下来一小时只有妈妈找我才提醒”。改完会列出最近哪些提醒会因此消失，可以撤销。
- **对话优先：** 你一发话，正在跑的后台判断立刻让路，答完再接着判断，不丢信号。后台满载时，首字延迟 P95 从 1.4～1.9 秒降到约 0.6 秒。
- **同一件事只提醒一次：** 群里和监控先后说支付挂了，后来的收进先前那张卡片，点来源图标看原文。拿不准的照常提醒。
- **判断得对不对，你说了算：** 每天花几分钟标一下当天的消息，就知道提醒对了几条、多打扰几条、漏了几条。原文只留在内存，不写硬盘。
- **点一下就学会：** 在提醒上点“不用提醒”，或在汇总里点“要提醒”，以后同一个人发来的相似消息就照办，可以撤销。只记数字，不记原文。
- **演示时不泄露：** 放演示或全屏时，提醒照常弹出，但内容是模糊的，点一下才看得到。
- **不互相挡：** 一条信号在等大模型时，后面来的急事照样马上提醒。
- **出错时宁可多提醒：** 大模型连不上，疑似急事直接提醒；某个信号断了，图标上会出现红色感叹号。
- **数据留在本机：** 使用本机模型时，消息内容不会发到网上。录音不写硬盘，日志默认不记内容。

## 做法

```
信号 → 统一事件 → 规则（去重、放行、忽略）→ 小分类器 ┬ 很像急事：直接提醒
                                                    ├ 疑似急事：最多等 7 秒，合并问大模型
                                                    └ 不像急事：直接进汇总或只记录
```

前两级不花大模型 Token。更多见[架构说明](docs/architecture.md)。

接一种新信号，只要写一个类：

```python
class Doorbell:
    title = "门铃"

    def run(self, emit, stop):
        while not stop.wait(1):
            if pressed():
                emit(Event(id=new_id(), ts=time.time(), source="phone", kind="notification",
                           channel="门铃", sender="门铃", summary="有人按门铃"))
```

## 还没做好的

- 多句、成群到达的消息上，Token 少 84.9%，过了课题要求的 80%，没到我们自己定的 90%；漏报 2/100 刚好压在 2% 的线上，题少，不能说已经达标。
- 同样的消息，误打扰比来一条问一次还多（20 比 12），多是对话里的铺垫句、已经解决的事和诈骗。
- 对烟雾报警这类消息点“不用提醒”，以后同类报警也只进汇总，请谨慎。
- 会议软件里只共享一个窗口时，认不出正在演示。
- 测试题、规则和训练主题都是用 AI 辅助编写的，出自同一方，成绩会偏乐观。
- 测过四个大模型：省 Token 和 10 秒内提醒都成立，漏报 ≤2% 只有 Qwen3.5-4B 和 Gemma 4 E2B 做到，Qwen3.5-2B 漏 13/150，MiniCPM5-2B 漏 18/150。见[记录](results/2026-12-28-models.md)。
- 会被一部分诈骗和恶意邮件骗到，造成误提醒。它们不能让程序执行别的动作。
- 改规则的说法一绕就可能听错：最近一套新说法首次考试做对 49/62（79%）。之后改过，还没有用新说法重考。
- 语音只用合成语音测过，还没有用真人说话验证。
- 自己画弹窗、不经过系统通知中心的程序收不到，电脑版微信很可能就是这样。
- 不同来源说的同一件事，大约四分之一没合并上，会再提醒一次；偶尔也会把有新变化的并进旧卡片（锁定题 32 件里 1 件），原文留在卡片里。
- [安卓通知转发](docs/phone.md)只在模拟器里试过，没有真机验证。

## 复现成绩

```
llama-server -m Qwen3.5-4B-Q4_K_M.gguf --host 127.0.0.1 --port 8091 -c 8192 -np 1 -ngl 99 --reasoning off
eventsift bench --split test --pipeline direct cascade --seeds 1 2 3 4 5 6 --model qwen3.5-4b-q4_k_m --base-url http://127.0.0.1:8091/v1 --out runs/test
```

约需 17 分钟，得到的是现在的程序在第二套题（复考）上的成绩：203 次调用、37,583 Token、漏报 2/150。旧程序是 190 次、37,402 Token、3/150。没有显卡也能花 1 分钟核对：`python benchmark/score.py benchmark/baselines/eventsift-qwen3.5-4b`。每一步该看到什么，见[复现说明](docs/reproduce.md)。

## 文档

- [架构说明](docs/architecture.md)：各部分怎么配合，怎么接新信号，安全边界
- [配置说明](docs/configuration.md)：命令、环境变量、模型和规则文件
- [手机通知](docs/phone.md)：安卓应用怎么装、怎么配对，加密怎么做
- [复现说明](docs/reproduce.md)：从重新评分到完整重跑，每档要多久、该看到什么
- [公开基准](benchmark/README.md)：题目、答案、评分脚本和排行榜，任何系统都能参加
- [真实评测](docs/real-eval.md)：节奏采集、请别人出题、每天标注
- [实验报告](docs/report.md)：评测方法、对比、失败案例、怎么复现

## 许可证

代码同时发布在 [GitHub](https://github.com/David-alex-code/eventsift) 和[魔搭](https://modelscope.cn/models/Davidbud/eventsift)，分类器在[魔搭](https://modelscope.cn/models/Davidbud/eventsift-classifier)。

代码和训练语料用 [Apache-2.0](LICENSE)。用到的模型和程序各有自己的许可证，本仓库不包含它们：

| 名称 | 用途 | 许可证 |
|---|---|---|
| [bge-base-zh-v1.5](https://modelscope.cn/models/BAAI/bge-base-zh-v1.5) | 分类器的底座 | MIT |
| [Qwen3.5-4B](https://modelscope.cn/models/unsloth/Qwen3.5-4B-GGUF) | 大模型，也用来生成训练语料 | Apache-2.0 |
| [llama.cpp](https://github.com/ggml-org/llama.cpp) | 运行大模型 | MIT |
| [SenseVoice](https://github.com/modelscope/FunASR#license) | 语音识别模型，可选 | FunASR 模型许可证 |
| [sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx) | 运行语音识别，可选 | Apache-2.0 |
