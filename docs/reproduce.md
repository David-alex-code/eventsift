# 复现说明

三档，按需要选。每一档都写了该看到什么。

| 档 | 要准备什么 | 多久 | 能核对什么 |
|---|---|--:|---|
| 一、重新评分 | 只要 Python | 1 分钟 | 排行榜上的数字确实由公开的答卷算出来 |
| 二、跑测试 | 装依赖 | 2 分钟 | 代码能用，题目没有被改过 |
| 三、完整复现 | 6GB 显存，下载约 3.1GB | 30 分钟 | 成绩能从头跑出来 |

我们用的环境：Windows 11，Python 3.12.10，RTX 3060 笔记本（6GB），numpy 2.5.0，httpx 0.28.1，pydantic 2.13.4。

```
git clone https://github.com/David-alex-code/eventsift
cd eventsift
```

魔搭上也有同样的代码：`git clone https://www.modelscope.cn/Davidbud/eventsift.git`。

## 一、重新评分

不用安装任何东西：

```
python benchmark/score.py benchmark/baselines/eventsift-qwen3.5-4b
```

应该看到漏报 3/150、误打扰 33、Token 37,402（少 94.3%）、改规则 60/62、合并 18/24。这份答卷是旧程序答的，和下面用现在的程序跑出来的不同。`benchmark/baselines` 里其他文件夹同样可以评。

## 二、跑测试

建议用单独的虚拟环境：

```
python -m venv .venv
.venv\Scripts\activate
pip install -e ".[dev]"
pytest
```

没有 JDK 17 时，会跳过 1 条安卓加密测试；没有下载分类器时，会跳过用到它的测试。测试会检查题目的校验值，以及公开基准的数据和语料逐字节相同。

## 三、完整复现

**1. 下载。**

| 文件 | 放到 | 校验值（SHA-256） |
|---|---|---|
| [eventsift-classifier](https://modelscope.cn/models/Davidbud/eventsift-classifier) 全部文件 | `models/eventsift-classifier/` | 见其中的 `SHA256SUMS` |
| [Qwen3.5-4B-Q4_K_M.gguf](https://modelscope.cn/models/unsloth/Qwen3.5-4B-GGUF) | `models/` | `00fe7986ff5f6b463e62455821146049db6f9313603938a70800d1fb69ef11a4` |
| [llama.cpp b13733](https://github.com/ggml-org/llama.cpp/releases/tag/b13733) 的 Windows Vulkan 版，解压 | `models/llama/` | 压缩包 `c06aa333603a04de06e0689de24bb2ce04c1f85f8ce7ff980a9adf7073c3fb60` |

**2. 考试。** 一条命令，会自己启动和关掉大模型服务。8091 端口不能被占用，期间不要跑别的重活，否则延迟不准：

```
python tools/compare_models.py runs/repro models/Qwen3.5-4B-Q4_K_M.gguf
```

**3. 对照。** 结果在 `runs/repro/qwen3.5-4b-q4_k_m/`，`bench.txt` 的合计应该是：

| 流水线 | 模型调用 | Token | 急事漏报 | 误打扰 | 重复提醒 | 正事丢失 |
|---|--:|--:|--:|--:|--:|--:|
| direct | 3429 | 655,484 | 7/150 | 103 | 100 | 18/243 |
| cascade | 203 | 37,583 | 2/150 | 32 | 0 | 5/243 |

`rulechat.txt` 应该是 60/62，`merge.txt` 应该是 18/24 和 31/32。

cascade 那一行是 0.12.0 的。想得到 README 里复考的数字（190 次调用、37,402 Token、漏报 3/150），请用 0.10.1 的代码。上面这些数字，2026-12-29 用 0.12.0 完整跑过一遍。

2026-12-28 我们用一份新克隆的代码、全新的虚拟环境（numpy 2.6.0、httpx 0.29.0、pydantic 2.14.4）走过一遍（当时的程序），6858 条结论和正式成绩逐条相同，用时约 21 分钟。模型文件用的是本机已有的，核对过校验值，没有重新下载；电脑也是同一台，还没有在别的电脑上试过。

延迟取决于显卡：我们最慢的一次提醒是 7.7 秒，其中 7 秒是故意等着合并提问。换显卡、驱动或 llama.cpp 版本后，模型的个别回答可能不同，相差一两件是正常的。

## 其他结果怎么复现

| 结果 | 命令 |
|---|---|
| 四个模型对比 | `python tools/compare_models.py 输出文件夹 模型.gguf …` |
| 消息密集时的对话延迟 | `eventsift bench --split test --pipeline direct cascade --scenario storm --compress 20 --seeds 1 2 --model qwen3.5-4b-q4_k_m --base-url http://127.0.0.1:8091/v1` |
| 更像真实消息的考题、从反馈里学习 | `python tools/eval_life.py` 和 `python tools/eval_life_extra.py`，参数见[第一套](../results/2026-12-29-life.md#复现)和[第二套](../results/2026-12-29-life2.md#复现)的记录 |
| 消息里夹带命令 | `python tools/eval_injection2.py`，参数见[记录](../results/2026-12-29-injection2.md#复现)；第一套题用 `tools/eval_injection.py` |
| 对话优先 | `python tools/bench_talk.py`，服务参数见[配置说明](configuration.md#模型放哪里) |
| 重新训练分类器 | 见[配置说明](configuration.md#自己训练分类器)。会有细微差别，不会逐位相同 |
| 公开基准的数据 | `python tools/build_benchmark.py` |
| 演示视频 | `python tools/demo_video/record.py 输出文件夹` |

第五轮的 150 句已经并入调试语料，仓库里的 `test` 是复考用的那一套。README 里的合计是两轮相加；第五轮的原始表格在[这里](../results/2026-12-28-round5.md)。

## 复现不了的

- 真实通知、麦克风和手机接收，每个人的电脑不同，没有可比的数字。
- 节奏采集和事后标注只有本人能做，原文不保存，只能公布汇总。
