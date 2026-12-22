# 自主调节、持续回顾和短时联想

[本机试聊](http://127.0.0.1:18168/) ｜ [调节实验](natlife/results/train_n1_tempo.json) ｜ [联想实验](natlife/results/train_n1_reverie_trace.json) ｜ [显卡复核](natlife/results/gpu_autonomy3.json) ｜ [独立对话记录](natlife/results/open_dialogue_auto68.json)

## 在页面上看什么

顶部的持续思考区默认选中“自主调节”。连接期间，模型可以选择休息、自由联想、轻量、标准或深入。按钮可以改成指定强度或者暂停。关闭主动发言只停止自动发言和自动执行。页面仍能持续回顾。顶部列出实际完成的观察、耗时和可跳转的消息来源。自由联想会标明想象，不引用对话。关闭页面会停止这个会话的后台工作。

空白页静置后可以问“你刚才在想什么”。再试着告诉它“蓝卡收在小盒里”“小盒在书房”，问“蓝卡在哪里”。看到上方的关联结果后，重复询问刚才在想什么。实测第一次能复述屏幕上刚显示过的想象，第二次能复述“蓝卡 → 小盒 → 书房”，同时带上两条原始消息。口语理解仍有漏判，例如“你刚才的自由联想是什么”和“你刚才在想什么东西”在额外探测时没有被正确识别。

## 怎样选择算力

[调节网络](natlife/mental_pace.py)有 4,310 个可训练参数。它读取当前尚未处理的概念数量、未解决的问题、变更冲突、回忆深度、模拟任务、计划、情绪强度、近期活动、空闲程度、计算消耗、联想间隔及发言状态。训练时给定合成工作负载，分别估算五种动作的效用以及下次检查间隔。运行时只做一次前向，输出动作价值和唤醒速度。当前任务越复杂，可以投入的检索深度越高，刚刚完成的计算会暂时增加继续投入的代价。每次唤醒允许模型保持静默。

在 32,000 个新生成的合成状态中，与训练所用效用准则一致的有 31,872 个。移去工作特征后只有 13,004 个一致，深入计算从 14,312 次降为 0。去掉情绪特征为 30,550 个一致。去掉休息与新鲜度历史后，联想从 466 次降为 0。这衡量了对预设效用的拟合，无法证明具备主观体验或自我意识。调节网络和联想网络目前是 N1 内的独立学习模块，尚未融合进 Adhara2 的主干权重。

[运行通道](natlife/attention_stream.py)与发言分开。需要实际证据时调用原有的注意力网络，使用相应强度推进逐跳回忆。同步核验不能插入联想。异步任务在接收新事件和发送前检查版本。回忆产出由同一会话写入端核验，只有原有发言控制器可以决定主动补答。资源调节不会替用户发消息。

[联想网络](natlife/reverie.py)使用情绪向量和前序词组自回归生成，采样使用独立随机状态。训练用 14 组原创意象、2,856 种组合和 50,552 个询问与干扰样本。另留出 728 种组合。700 次采样得到 591 种不同文本，99 次组合未在训练时出现，697 次四段均在相同主题内。语料范围有限。这个指标无法证明开放创作能力。询问测试的 20 条正例和 40 条反例都分对了，这批样本属于开发诊断。

页面只留存最近一次已展示的有效核验或联想，以及最近一次联想的短时引用。最多跨两次输入，超过 120 秒或跨日期后无法通过该通道复述。切换档案、暂停或重置会清除引用。历史面板仍可查看本次连接中最近的 48 条记录。单次想象不产生事实、不作为训练样本、不会增加个人概念权重。用于避免重复开头的短期列表只在当前连接内保留最近 12 条。用户主动要求复述后，这条回答按普通聊天日志设置处理。

## 验证范围

- 显卡为 Radeon RX 5500 XT，使用 DirectML。融合 GRU 不可用，按原权重展开三个门运算后复测。八个网络的前向和离散选择均通过。调节网络 512 次选择一致，联想网络四个位置各 56 次、两类读取判定各 60 次一致。网页整体仍以 CPU 推理。
- 隔离网页验证了空白会话、主动发言关闭、刚展示过的想象、真实证据复述、重置与换日、深度回忆、手机宽度、输入草稿和暂停。一次多组 Chromium 同跑时，打断检查出现旧轮事件，单独完整重跑两次均通过。测试在浏览器发送更正之前就开始计数，未能定位该次事件的准确时序。保留原断言和并发风险。
- 另一个 Galaxy 接口的固定 57 轮回归已逐段阅读。N1 的 38 轮独立对话中，情绪更正和位置更新表现较好。四项指定来源中三项齐全。转述、租房限制、角色受阻后的续演和假设生日仍有误答。表面标签或来源命中不代表语义正确。

## 本地复现

已有 N1 基础权重的工作区可以从仓库根目录运行下列命令。训练默认拒绝覆盖已存在的本地权重。公开仓库不包含本机适配器，也不包含个人日志。

```powershell
python -B -m natlife.mental_pace_train
python -B -m natlife.reverie_train
python -B -u -m natlife.dialogue_web --port 18168 --version n1_attentive --associative --proactive --turn-taking --facts n1_everyday --theatre n1_recipient --afterthought --stance n1_polarity --floor-name n1_participation --policy n1_revisions --reflection --scope --journal --growth --topic n1_discourse_depth --profiles --citation --verbatim n1_exactcontrast_scope --affective n1_affective_v2 --retention n1_durability --imprint n1_incremental --attention n1_attention_budget --frames n1_participant_frames_v3 --resumption n1_resumption --quantities n1_quantity_context --motives n1_role_goal_general --motive-policy n1_role_goal_policy --reinstatement n1_reinstate --autonomy n1_tempo
```

另开终端运行验证。

```powershell
python -B -m pytest -q tests/test_mental_pace.py tests/test_attention_stream.py tests/test_reactivation.py
python -B -m natlife.autonomy_browser --port 18168
python -B -m natlife.reactivation_browser --port 18168 --tag check_recall
python -B -m natlife.attention_browser --port 18168 --tag check_attention
python -B -m natlife.open_dialogue_audit --port 18168 --seed 721762 --tag check_open
python -B -m natlife.dialogue_chain --tag current
```

在装有 torch-directml 的兼容环境运行下列显卡检查。

```powershell
python -B -m natlife.reactivation_gpu --quantity n1_quantity_context --tempo n1_tempo --reverie n1_reverie_trace --tag check_autonomy
```
