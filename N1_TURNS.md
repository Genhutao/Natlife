# N1 什么时候接话

[本机聊天](http://127.0.0.1:18108/) 使用 N1 的短时注意、概念和日历记忆、发言与动作控制器，以及新训练的轮次模型。每个标签页有独立会话。把网页留在前台并打开自动运行，可看到一次输入后跟进、停顿、继续、无声工作或休息。发言发生在当前 WebSocket 会话，关页后不会再发消息。

## 训练和执行

语句编码器给出听、等、简答、换题和交接等信号的概率，循环网络保留当前轮次状态。原来的 [主动性模型](N1_INITIATIVE.md) 决定这次是否发言、用哪种方式说、何时再评估。网页提供计时和动作回执，新的输入可以让未发布的后台结果失效。上方显示可核验的活动、来源与实际输出。一次动作和下一次决策可以在两个线程里重叠。这里测到了主动行为，主观体验无法从这些表现中证实。

- 请求暂停时保留未完成的计划和来源。说“接着讲吧”后由模型判断还有没有内容可讲。换日清掉临时交接，重新启动模拟清掉上个行动计划。
- 请求先听完整段时，后续输入照常更新状态，延后发言。交接时只保留最后一条待说内容及其来源，不能保证把多段融合成一个完整回答。
- 轮次控制是单独训练的神经模块，张量接口连接决策和发音。时钟、状态分支、暂停恢复和网页收发由程序实现。没有把用户测试句写进回复路由。

### 对照

| 参数 | 留出句式分类 /112 | 对话时机 /68 |
|---|---:|---:|
| n1_timing | — | 62 |
| n1_turns | 80 | 68 |
| n1_interval | 77 | 66 |
| n1_handoff | 80 | 68 |
| n1_dialogic | 82 | 68 |

最后一版加入“我听别人说”和“你听我说”、当句结束后交接等对比。固定集反复复测后属于开发回归。另有 38/38 次连续轮次许可判断。RX 5500 XT 上 DirectML 对照 CPU，112 个编码分类和 800 个时序动作一致，张量最大绝对误差低于 0.000005。见[连续判断](natlife/results/audit_n1_dialogic.json)、[设备对照](natlife/results/gpu_n1_dialogic.json)和[完整对话](natlife/results/probes_n1_dialogic.json)。

实测浏览器三组新对话与六个主动发言、打断、设备操作场景。讲灯塔故事时被叫停，等到用户允许后续讲，最后一条自行发出。请求先听完后说紧张，交还话轮时回应紧张，并引用第二轮。猫咪对“喜欢我嘛喵”“！”和“没让你回来呀”保持猫的口吻。29 段独立生活对话的意图为 36/73，角色 21/30，情绪 5/9，事实 1/29。“我昨晚没睡好”仍可能被判问候。旧版 Adhara2 的 15 组 57 个自动信号都通过，网页新测中倾听请求却被追问今天的计划。两条推理路径分别记录。

## 从概念提取答案的实验

另训 1,686,153 参数的读取器。每轮记录键、候选片段、时间和说话轮次，前六轮保留全部候选起点，较远轮次保留优先级最高的八个起点。每个起点最多取 12 个编码符号，保留不超过 128 条、32 天内的用户输入痕迹。含可恢复原词的数值片段，只在当前会话中使用。它不能证明已经把经历巩固进长期基模权重。

第一版 n1_facts 在 2,350 题留出改写中完整命中 1,212 题。去掉线索连接后为 420，去掉概念后为 882，去掉短时专注后为 1,207。关闭额外联想居然有 1,228，尚无证据证明这一步有益。每种干扰长度各 96 题，0、8、32、96 条干扰分别正确 50、37、28、22。使用端到端答案、来源与无证据时的判断计分。[实验记录](natlife/results/eval_n1_facts.json)

追加说话人和日常语义练习后，n1_cues 在同样的 2,350 题中命中 1,709。另一组生活练习为 1,571/2,048。固定抽样顺序后同一批干扰题分别正确 71、68、62、51。最后一组有 23 次来源出错。去掉概念或线索连接降到 705 或 900，去掉额外联想、短时专注或混合单元却分别为 1,725、1,710 和 1,711。后面三项在这批题上没有正向证据。两个读取器的 GPU 各 61 例与 CPU 一致。接入 [隔离网页](http://127.0.0.1:18109/) 后真实对话事实只命中 3/29，故 18108 默认未启用。[改写和干扰测试](natlife/results/eval_n1_cues.json) · [接入后对话](natlife/results/probes_n1_dialogic_cues.json)

## 复现

先准备 [N1 主动对话依赖](N1_INITIATIVE.md) 和 n1_attentive。训练权重只在本机保存。命令从仓库根目录执行。

```powershell
python -m natlife.turntaking_train
python -m natlife.turntaking_train --wide
python -m natlife.turntaking_train --detailed
python -m natlife.floor_refine
python -m natlife.floor_refine --scope
python -m natlife.floor_average
python -m natlife.floor_refine --speaker
python -m natlife.turntaking_audit --name n1_dialogic
python -m natlife.dialogue_web --port 18108 --version n1_attentive --associative --proactive --turn-taking
```

另开终端执行网页、对话与独立读取器测试。两种 audit 的 GPU 版本另加 `--gpu`，需项目 DirectML 环境。若要将实验读取器接入隔离网页，额外传入 `--facts n1_cues` 并更换端口。

```powershell
python -m natlife.initiative_browser --port 18108
python -m natlife.turntaking_browser --port 18108
python -m natlife.conversation_probe_eval --port 18108 --tag n1_dialogic
python -m natlife.fact_train --steps 13600 --threads 3
python -m natlife.fact_audit
python -m natlife.fact_train --name n1_cues --steps 16800 --batch-size 24 --threads 3
python -m natlife.fact_audit --name n1_cues
```
