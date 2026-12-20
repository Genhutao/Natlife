# N1 的日期记忆和线索回忆

[本机实验页](http://127.0.0.1:18085/) · [概念上下文和短效专注力](N1_BASE_TRAINING.md) · [Galaxy 聊天](http://127.0.0.1:18082/)

## 验证到哪一步

N1 现在可以把一句经历更新到一小块会话权重中。给了具体日期、事件类别和同伴，模型可以从已衰减的权重里读回内容和来源序号。这里用的是模拟日期、合成经历和固定题组。尚未验证真实使用一个月后的效果。实验页单独运行，正式聊天模型的权重没有更换。

在实验页选择“写入记忆”，逐句输入“我把照片放在书房。”“我中午跟阿秋一起吃了香菇面。”“晚餐我吃了橘子。”。概念提问“照片在哪儿？”得到“在书房。”。推进一天，日历回忆“昨天晚上吃的是什么？”得到“橘子”，来源第 3 轮。再推进 23 天，直接问午饭未检出。加上阿秋得到“香菇面”，来源第 2 轮。换成阿冬未检出。这是一次浏览器实测。空闲动作只给出泛泛的追问，没能接上这次经历。

## 模型如何更新

- [时间编码器](natlife/timeline.py)在同一套 N1 稀疏块中对一个短句做双向编码，学习事件类别、相对日期、写入、显著性、人物、询问和内容边界。可逆的字符与字节编码允许复制未见词。每层从 4 个专家选择 2 个，另有共享层。共 2,296,251 个参数，180,859 个参与时间编码训练。字符嵌入冻结。
- [会话权重](natlife/trace_memory.py)通过预测误差的外积迭代。查询时只有矩阵、日期和观察计数。普通与鲜明两个通道分别衰减。每个日期内有早餐、午餐、晚餐、出行、地点、活动、心情和读物 8 个位置。相同日期和类别只尝试保留最后一次有效更新。每个位置保留最多 8 个内容符号、4 个同伴符号、强度和 20 位来源。每个会话的这部分矩阵占 1,615,872 字节。来源位也可能因混合写入而错误，不能代替原始证据。
- [线索校准](natlife/cue_train.py)按合成监督训练。两个拟合半衰期约 9.39 和 378.62 天，后者超过窗口，不能外推成年尺度的保存能力。日历硬上限含当天共 32 天，满 32 天移出。读取分数综合检索线索、日期、事件类型和是否在询问。分数用于选择和弃答，未做真实置信度校准。
- 实验页把陈述分别写给概念模型和时间模型。物品、多跳关系和短效专注由概念模型处理，用户选择提问方式。两路还没有共同学会自动决定何时调用对方。标签页互相隔离，30 分钟闲置回收，刷新重开。网页显示专家贡献和候选来源。空闲按钮只发起一次无问题推理。
- 这类会话更新会改变再次读取的结果，结束会话不会修改共享基础参数。没有据此证明自主意识、自发学习、情感体验或不受限通用记忆。

## 对照结果

| 实验 | 结果 |
| --- | --- |
| [早期编码与读出](natlife/results/episode_n1_baseline.json) | 1,024 次写入后 82/96，曾出现 6 次错来源 |
| [改读出后](natlife/results/episode_n1.json) | 86/96，错来源降至 0，仍有弃答 |
| [最初时间模型](natlife/results/n1_timeline_days.json) | 长流 195/256，改写题 214/256 |
| [扩展语序](natlife/results/n1_calendar_days.json) | 改写题 253/256 |
| [加入线索](natlife/results/n1_recall_days.json) | 改写题 254/256 |
| [加入真假对照和连续片段解码](natlife/results/n1_contrast_days.json) | 连续写入 4,096 条后 256/256，另一组 768 条改写后 256/256 |
| [手写回归](natlife/results/n1_contrast_audit.json) | 21/21，含次日改口、真实经历与原计划、相似人名、跨月闰日 |
| [DirectML](natlife/results/gpu_n1_contrast.json) | RX 5500 XT 与 CPU 14/14 对齐，目标和来源 14/14 正确，权重最大绝对差约 1.79e-7 |

每组长流只查 32 天内 8 类最新事件的内容和来源。4,096 是写入量，实际查询为 256 次。多轮改进使用过这些题组的错误反馈，因此表格是回归结果。手写题首轮 [20/21](natlife/results/n1_recall_audit.json)，训练更多否定和计划的对照后修复。另有一条从“橘子”变成“晚橘子”的[旧读出反例](natlife/results/episode_n1_contrast_topk.json)。逐字符取高分容易拼接两个位置，最后改为按标签对数几率选择总分最高的连续片段，允许空片段。

[线索消融](natlife/results/episode_n1_contrast.json)中，每组均为 96 例。次日回忆全对。第 24 天，普通事件无提示全部弃答，给正确人名全部回忆正确，类似的错误人名全部弃答。关闭同伴匹配后正确回忆由 96 降到 0。鲜明事件无提示正确率为 96/96，禁用鲜明通道后为 0/96。关闭衰减能恢复这些普通事件。合成监督专门设定了这类保留目标，不能据此推断人类记忆的实际规律。

## 本机复现

从仓库根目录运行。旧的单独餐饮实验需先准备 N1 的 n1_depth 权重。会话权重和训练产物不进 Git。CPU 训练与 GPU 推理分别使用本机已有环境。

```powershell
python -m natlife.episode_train
python -m natlife.retention_train
python -m natlife.episode_eval
python -m natlife.timeline_train
python -m natlife.timeline_train --extend --steps 6800
python -m natlife.cue_train
python -m natlife.recall_train
python -m natlife.recall_train --contrast
python -m natlife.episode_eval n1_contrast
python -m natlife.timeline_eval n1_contrast
python -m natlife.timeline_audit n1_contrast
python -m natlife.timeline_session
python -m natlife.n1_lab --port 18085
```

在另一个 PowerShell 窗口执行 `$env:PYTHONPATH="$PWD/.tools/torch241"` 和 `python -m natlife.timeline_gpu n1_contrast`。早期报告保留历史读出，当前复跑默认使用新读出。完整 PyTorch 序列化文件的摘要用于标明本次测试所用权重，重新训练可能产生不同摘要。
