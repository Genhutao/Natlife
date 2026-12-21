# N1 的身份、短期角色记忆和连续发言

在本机打开 [实验聊天页](http://127.0.0.1:18123/)。这是 N1 的独立实验，旧的 Galaxy v0.1 和它的 Adhara2 权重仍可分别测试。这里没有把远端模型接到 N1，训练文本、权重文件和浏览器验证各自分开。

## 角色与身份

- 同一句话可以同时携带用户的名字、角色名和旁人的名字。场景编码器和视角编码器分别学习场景、指代、称呼边界与角色切换，后者有 1,816,902 个参数。判定结果进入原有短效专注和概念状态，再接收当前会话的纠错。
- 每次对话以 7,956 字节的临时权重矩阵保存角色、名字、物件、约定等线索。每行可携带八个符号、原始轮号与强度。训练的门控决定写入、遗忘和读取。退出角色时可以舍弃角色名和道具，保留用户称呼。矩阵能恢复原字，不能当成匿名信息。关闭会话后丢弃。
- 两个称呼的归属错了，后续即使读得很准，也可能说错。单独给正确场景标签时，三类记忆读回 288/288，真实输入仍有指代、反问、引用角色和多意图干扰。这个差距要单独记录。

| 诊断版本 | 角色状态 /148 | 指定称呼 /46 | 整段全部满足 /20 |
| --- | ---: | ---: | ---: |
| n1_dialogic | 94 | 3 | 0 |
| n1_cast | 103 | 9 | 0 |
| n1_props | 115 | 8 | 0 |
| n1_viewpoint | 127 | 29 | 4 |
| n1_nuance | 140 | 36 | 9 |
| n1_discourse | 142 | 38 | 12 |
| n1_shared | 142 | 38 | 12 |

以上是持续迭代的身份回归集。每轮检查生成完成、角色标签、指定称呼、措辞限制与避免混淆，134/148 轮同时满足。[逐轮结果](natlife/results/identity_n1_shared.json) 中，书里出现骑士会被当成进入扮演，登记游客姓名有时回答了向导的名字。另一套 [29 组对话](natlife/results/probes_n1_shared.json) 有 139 轮，角色 30/30、发言时机 68/68、意图 37/73、事实 1/29、心情 5/9。角色稳定性不能代表语言理解已合格。

## 同一话题中的主动发言

用户说完一句后，时钟可以继续唤醒模型。每次都从当前线索、记忆可用度、心情、简短要求和已发记录选择等待、继续处理或发言。通用控制器决定休息时，仍有活跃焦点就先给焦点一次判断机会。一个新输入会使并发计算中的旧结果失效。发言引用指向原始用户轮，页面只显示活动、可见表达与来源。

续发策略有 19,991 个参数，故事轨迹 GRU 有 18,389 个参数。它们和场景表达解码器分别训练。故事解码器学了四条有开头、中段和结尾的情节以及角色口吻，主角用拷贝头填入。能续发不代表会写任意故事，也没有证明主观意识。

[真实浏览器测试](natlife/results/narrative_n1_shared.json) 全程只输入用户消息，没有调用手动推进。白鲸、红狐狸分别主动续发两次。换话题和静音后无旧故事补发。普通聊天送出紫围巾后，模型先道谢，再问是不是自己挑的。还验证了 [小猫收到礼物、骑士保管物件、起雾后回想地点、改名和退出](natlife/results/browser_n1_shared.json)。第一版复测暴露了普通聊天休息太久、礼物补发重复道谢的问题，现已分开“开场”和“补充”的解码器选择。

在 Radeon RX 5500 XT 的 DirectML 上核对 CPU。[角色记忆](natlife/results/gpu_n1_shared_memory.json) 的 1,536 次决定一致，[续发决策](natlife/results/gpu_n1_discourse.json) 的 1,536 次决定一致，其中 1,515 次与另抽的同类抽象目标相符。[故事序列](natlife/results/gpu_n1_narrative.json) 1,024 组共 6,144 个动作和 260 条表达一致。这些是组件测试，网页默认 CPU 运行。

## 复现

沿用 [对话基础训练](N1_TURNS.md) 及其前置模型。在仓库根目录运行。训练文件名和权重摘要见 `natlife/results/train_n1_*.json`。新视角编码器使用 `n1_viewpoint`，保留既有主动发言模型的 `n1_perspective`。

```powershell
python -m natlife.theatre_train
python -m natlife.theatre_train --varied
python -m natlife.theatre_train --voice
python -m natlife.cast_train
python -m natlife.cast_train --props --steps 6100 --threads 2
python -m natlife.cast_memory_train
python -m natlife.cast_memory_train --props
python -m natlife.cast_memory_train --shared
python -m natlife.recall_phrases
python -m natlife.viewpoint_train
python -m natlife.viewpoint_train --nuance --steps 12300 --threads 3
python -m natlife.viewpoint_train --discourse --steps 9600 --threads 2
python -m natlife.afterthought_train
python -m natlife.afterthought_voice
python -m natlife.shared_voice
python -m natlife.narrative_train
python -m natlife.dialogue_web --version n1_attentive --associative --proactive --turn-taking --theatre n1_shared --afterthought --port 18123
```

另开终端，按顺序运行以下脚本。带 GPU 的脚本使用安装了 torch-directml 的环境。

```powershell
python -m natlife.identity_eval --port 18123 --tag n1_shared
python -m natlife.conversation_probe_eval --port 18123 --tag n1_shared
python -m natlife.narrative_browser --port 18123 --tag n1_shared
python -m natlife.cast_browser --port 18123 --tag n1_shared
python -m natlife.initiative_browser --port 18123
python -m natlife.turntaking_browser --port 18123
python -m natlife.cast_audit --name n1_shared
python -m natlife.cast_audit --name n1_shared --gpu
python -m natlife.narrative_audit
```
