# 配置说明

## 命令

| 命令 | 用途 |
|---|---|
| `eventsift app` | 桌面界面。加 `--demo` 播放合成信号 |
| `eventsift live` | 命令行版，接真实信号 |
| `eventsift phone` | 配对安卓手机，见[手机通知](phone.md) |
| `eventsift chat` | 一边回放合成信号，一边改规则 |
| `eventsift generate` | 生成合成信号和标准答案 |
| `eventsift replay 文件` | 按原节奏回放信号，显示规则层的判断 |
| `eventsift bench` | 对比几条流水线，出成绩 |
| `eventsift rhythm`、`outside`、`labels` | 真实评测：采集节奏、导入别人出的题、看标注汇总，见[真实评测](real-eval.md) |

每个命令加 `-h` 看全部选项。常用的：

| 选项 | 命令 | 说明 |
|---|---|---|
| `--source` | `app`、`live` | 接哪些信号：`notifications`、`system`、`microphone`、`phone`。默认前两种 |
| `--mic 名字` | `app`、`live` | 用哪个麦克风，写名字的一部分。`eventsift live --list-mics` 列出全部 |
| `--demo 场景`、`--speed 倍速` | `app` | 场景：`daily`、`storm`、`repeat`、`urgent` |
| `--base-url`、`--model` | 都有 | 大模型服务。`app` 不写模型名会自己问服务 |
| `--no-model` | `app` | 不用大模型。疑似急事会直接提醒，误报明显变多 |
| `--rules 文件` | `app`、`live`、`chat` | 规则存在哪里，默认是当前目录的 `eventsift-rules.json` |
| `--log 文件` | `live` | 记录每条信号的时间、类别、去向和字数，不记内容 |
| `--log-text` | `live` | 连内容和人名一起记。文件里会有隐私，不要发给别人 |

## 环境变量

| 变量 | 说明 |
|---|---|
| `EVENTSIFT_API_KEY` | 大模型服务的 API Key。不要写进命令行 |
| `EVENTSIFT_CLASSIFIER` | 分类器文件夹 |
| `EVENTSIFT_SPEECH` | 语音识别模型文件夹 |

## 模型放哪里

先找当前目录的 `models`，再找用户目录的 `.eventsift/models`。装好以后想在任何目录运行，就放后者。

```
models/
├── eventsift-classifier/     分类器
├── sense-voice/              语音识别，可选
├── llama/llama-server.exe    llama.cpp，可选，放了就能自动启动
└── Qwen3.5-4B-Q4_K_M.gguf    大模型，可选
```

自己启动 llama.cpp 时，建议加上和自动启动相同的参数，对话才能最快打断后台：

```
llama-server -m Qwen3.5-4B-Q4_K_M.gguf --host 127.0.0.1 --port 8091 -c 8192 -ngl 99 --reasoning off -np 5 -kvu -b 128 -ub 128 --cache-ram 0 --ctx-checkpoints 4
```

自动启动的条件：`--base-url` 指向本机、那里没有服务在运行，并且上面两个文件都在。关闭界面时一起退出。它大约占 3GB 显存。

用云端 API 时，疑似急事的内容会发给对方，请自己判断是否合适。

## 语音识别

```
pip install -e ".[voice]"
```

下载 [SenseVoice 模型](https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-int8-2024-07-17.tar.bz2)（163MB），把里面的 `model.int8.onnx` 和 `tokens.txt` 放进 `models/sense-voice`。识别在 CPU 上进行。

## 规则文件

`eventsift-rules.json` 由程序维护，一般不用手改。想从头开始，关掉程序后删掉它就行。文件坏了程序会拒绝启动并说明原因，不会悄悄丢掉你的规则。

## 反馈记录

点过的“不用提醒”和“要提醒”记在用户目录的 `.eventsift/taste.json`，里面没有消息原文。想全部忘掉，关掉程序后删掉它就行。

## 自己训练分类器

```
pip install -e ".[train]"
python tools/convert_base.py models/bge-base-zh-v1.5
python tools/finetune.py models/eventsift-classifier --base models/bge-base-zh-v1.5 --epochs 3 --freeze 6 --lr 6e-5 --seed 3 --threads 10
```

先把 [bge-base-zh-v1.5](https://modelscope.cn/models/BAAI/bge-base-zh-v1.5) 下载到 `models/bge-base-zh-v1.5`。CPU 上约 20 分钟。线程数和 PyTorch 版本不同，结果会有细微差别。换语料或底座后，用 `tools/tune.py` 在调试语料上重新选阈值。

认“写给助手的话”和从反馈里学习，用的都是这个分类器的句向量。换了分类器要再跑一次 `python tools/train_orders.py` 和 `python tools/train_taste.py`，否则这两步会自动关掉。
