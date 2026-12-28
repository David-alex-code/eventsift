---
license: mit
language:
- zh
base_model:
- BAAI/bge-base-zh-v1.5
tags:
- text-classification
- notification
- agent
---

# eventsift-classifier

判断一条中文消息急不急的小模型，供 [eventsift](https://github.com/David-alex-code/eventsift) 使用：在问大模型之前先筛一遍，省 Token，也让急事不用排队。在 CPU 上运行，一条约 0.1 秒，不占显存，只依赖 numpy。

## 使用

把整个文件夹放到 `models/eventsift-classifier`，或者 `~/.eventsift/models/eventsift-classifier`，也可以用环境变量 `EVENTSIFT_CLASSIFIER` 指定位置。

```python
from eventsift.classifier import Classifier
from eventsift.events import Event

c = Classifier.load()
print(c.guess(Event(id="1", ts=0, source="im", kind="message", sender="同事", summary="服务器挂了，用户都登不上")))
```

## 内容

| 文件 | 说明 |
|---|---|
| `model.safetensors` | 底座的词向量和第 0～5 层，没有改动 |
| `encoder.npz` | 微调后的第 6～11 层、线性分类头和四个阈值 |
| `vocab.txt`、`config.json` | 来自底座 |

五个类别：急事、假急事（夸张、玩笑）、正事、广告诈骗、闲聊。程序按急事概率分流：≥0.7 直接提醒，0.02～0.7 交给大模型，更低的直接定。正事概率 ≥0.2 进汇总。

## 训练

- **底座：** BAAI/bge-base-zh-v1.5（MIT），冻结前 6 层，训练 3 轮。
- **数据：** 12012 句中文短消息，由 Qwen3.5-4B 生成，再由它逐句核对，没有经过人工逐句检查，也没有真实用户数据。
- **复现：** 见仓库里的 `tools/finetune.py` 和 `training/train.jsonl`。

## 成绩

和规则、大模型（Qwen3.5-4B）一起使用，两套新题各考一次，共 300 句急事：漏报 6 句（2.0%，95% 区间约 0.7%～4.3%），Token 比逐条提问少 93.5%。这是整条流水线的成绩，不是这个小模型单独的成绩。

## 局限

- 训练和测试都是合成的中文短句，用 AI 辅助编写，出自同一方，真实消息上的表现没有测过。
- 单独用会把一部分闲话判成“疑似急事”，这些本来是留给大模型排除的。
- 会被一部分诈骗消息骗到。
- 不要用在医疗、安防等不能漏的场合。

## 许可证

MIT。底座 bge-base-zh-v1.5 的版权声明：Copyright (c) 2022 staoxiao，MIT License。
