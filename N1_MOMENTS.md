# N1 的短时线索、感受变化和文字模仿

[本机试聊](http://127.0.0.1:18251/)使用现有的 [N1 关系模型](N1_RELATIONSHIPS.md)与本轮训练的读写部件。一次输入只提供当轮文字和有界的概念状态。检索时可以返回多条可核对的来源。测试在隔离页面进行，个人档案与聊天日志关闭。网页仍是实验版本。

## 三段实测

- 先后说不喜欢自己、喜欢自己、又不喜欢自己，再问看法的变化。模型提到了中间的肯定，列出三次陈述和这次提问。追问“改口之前呢”时，引用第 2 轮的肯定和上一轮的提问线索。把三次表达的方向反过来，也能保留中间的低落。
- 角色扮演中，小猫听懂 95+32 后选择暂时不算。追问一个不存在的旧版本时它说找不到。再问原题结果，它仍能指出题目和未计算的状态。到第 7 轮要求认真算时才得出 127。离开角色后不能把旧角色的题目当成本轮的任务。
- “你好喵”仍作问候。“你也喵”和“你喵喵叫给我听”可以得到一声文字回应。再要两声时，依据上次发声的对象。换成狗或鸭子后只沿用新对象。明确的复述请求保留原文。这里测的是文本输出，没有合成声音。

## 实现与边界

[时间读取](natlife/moment.py)把问题分成查哪个时间和查什么。时间轴区分最初、前一版、最近、比较。对象可以是题目、结果、用户对自己的感受或紧接上轮的省略。当前问题单独编码。序数有独立的嵌入。模型没有看到可选答案。[证据选择](natlife/moment_session.py)只检查同日同角色的短时状态。

[任务记录](natlife/request_session.py)按修改保留浅层版本。重试替换这一版的执行记录。早先要求与最近一次执行分别可查。回看接口不接收计算器。未执行、计算失败、已验证的零和无记录有不同状态。超过六轮或十分钟的旧版本不可用。新问题不能刷新旧版本寿命。首次记录过期后，不能让尚存的中间版本冒充最初版本。

[关系续训](natlife/relationship_appraisal_fit.py)同时教评价方向、对象和说话者，加入评价作品、转述、假设等干扰。用户亲述的自我评价最多追溯六轮且不到四分钟。撤回使更早的说法失效。连续同方向陈述合并为一段，并保留各自来源。比较时取回所有变化段。只有第一段和最后一段相同也不足以断定中间没有变化。这里记录的是说话时的陈述顺序，“从前我……”之类的表达尚不能统一成真实日历时间。

[模仿读取](natlife/imitation.py)复用当前句编码器，分别预测动作和对象。[短时绑定](natlife/imitation_session.py)只在相邻发言、同角色、无主动插话时承接省略对象。首次明确的对象最多有效四轮且不到 150 秒。停止动作会关闭沿用。现有静音、倾听、延迟、逐字复述均有独立的状态。模型负责识别意图，程序管理证据权限、有效期与排程，表达网络从有限的已学组合中生成文字。这里没有验证自由语言生成、一般人格或生物意义的自我意识。

## 训练与检验

| 部件 | 训练规模 | 观察 |
| --- | --- | --- |
| [时间初训](natlife/results/train_n1_moment.json)与[续训](natlife/results/train_n1_moment_scope.json) | 429,698 行后再训 399,421 行 | 同分布双项正确 5,062/5,067，激活 2,254 次中 2,252 次正确 |
| [自我评价](natlife/results/train_n1_relationship_appraisal.json) | 488,086 行 | 多项全对 4,062/4,078，接受 2,436 次中 2,435 次正确 |
| [文字模仿](natlife/results/train_n1_imitation_scope.json) | 291,600 行 | 双项正确 5,309/5,311，接受 1,974 次，开发组 63 条全部符合分类目标 |
| [时间表达](natlife/results/train_n1_moment_voice_path.json)与[发声表达](natlife/results/train_n1_imitation_voice.json) | 492 及 36 个组合 | 训练组合逐字重建，不能据此推断开放泛化 |

模型参数会受训练影响，网页每次聊天没有重新训练这几个网络。数据由项目课程合成，包含旧课程回放。不同轮的训练行数不可相加算独立样本。开发输入参与了错误分析。训练时对模仿开发组排除归一化后的输入，不能排除所有历史模型的相似说法。

[79 步网页记录](natlife/results/moment_browser_ref51.json)逐步核对了语义字段、正文、来源和可见摘要，全部通过。沿用的[自我指代](natlife/results/reference_browser_ref51.json) 62 步、[决定和执行](natlife/results/choices_browser_ref51.json) 36 步、[请求](natlife/results/requests_browser_ref51.json) 29 步、[用意](natlife/results/purpose_browser_ref51.json) 62 步、[交谈邀请](natlife/results/invitation_live_ref51.json) 11 步、[经历](natlife/results/occasion_browser_ref51.json) 9 组、[重启](natlife/results/interaction_browser_cold51.json) 33 项也通过。各组有交集。

[真实等待](natlife/results/impulse_browser_ref51.json)的八项检查通过。同伴比较场景约 61 秒后主动问到第 1、3 轮不同的食物，跳过另一位同伴。另一个场景在约 13 秒和 124 秒两次发言。等待期间页面需保持活动。固定区域展示状态摘要和依据。此处验证了允许发言与继续后台处理可以分开。[GPU](natlife/results/gpu_choices_ref51.json)在 Radeon RX 5500 XT 上比对 12 个网络的 DirectML 与 CPU 前向结果，89,434 个离散决定相同。输入准备、上下文管理、选择、训练与网页服务使用 CPU。

### 尚未解决

[开放聊天](natlife/results/open_dialogue_ref51.json)、[参与者](natlife/results/participant_conversation_ref51.json)和[跨轮情绪](natlife/results/temporal_chat_ref51.json)与 18245 的对应输入、输出和来源比较没有变化。这只说明没有观察到变化。额外的自由对话中，模仿后“再来一题”虽然没有误触发喵叫，却得到结束对话的回应。“我叫喵喵”也会遇到称呼识别问题。先要求不回应再解除时，有时不能准确接回被推迟的请求。时间模型在 110 条开发样本上漏掉了“我说的是你第一次看到的算式”和“改口前我对自己的感受呢”。不能推断一般语言理解已经达标。

本轮还逐条阅读了旧版 18081 接口的 15 段、57 步对话。否认误判、情绪倾听、角色转换、地点变更及偏好改口均保留关键事实，有些位置回答仍会引用整句。这是独立的旧接口回归，不能代替 N1 网页测试。

## 复现

需要本机已有的[前序部件](N1_RELATIONSHIPS.md#复现)和原有运行依赖。用未生成本轮权重和报告的副本执行。正式使用时保留自己的档案，本组浏览器测试自动隔离。

```powershell
python -B -m natlife.moment_fit
python -B -m natlife.moment_scope_fit
python -B -m natlife.moment_voice_fit
python -B -m natlife.relationship_appraisal_fit
python -B -m natlife.imitation_fit
python -B -m natlife.imitation_voice_fit
python -B -m pytest -q tests/test_moment.py tests/test_imitation.py
python -B -u -m natlife.dialogue_web --port 18251 --version n1_attentive --associative --proactive --turn-taking --facts n1_everyday --cast-view n1_discourse_dual --theatre n1_recipient --afterthought --stance n1_polarity --floor-name n1_participation --policy n1_revisions --reflection --scope --journal --growth --topic n1_discourse_depth --profiles --citation --verbatim n1_exactcontrast_scope --self-view n1_social_subject --affective n1_affective_temporal_situations --retention n1_durability --imprint n1_incremental --attention n1_attention_budget --frames n1_participant_frames_mix --resumption n1_resumption_boundaries --quantities n1_quantity_context --motives role_continuity_joint75 --motive-policy n1_role_goal_policy --reinstatement n1_reinstate --autonomy n1_tempo --claims n1_claims_scene --places statement_source_spans --place-view n1_place_view_ellipsis --situational n1_situational_joint --citation-name n1_citation_quoted --practical-v2 --occasions --interaction --choices --reference --moments --outcomes n1_outcome_observed_edges
```

服务就绪后，另开终端。最后一条需要 DirectML 环境。复测用新标签保留上次结果。

```powershell
python -B -m natlife.moment_browser --port 18251 --tag check51
python -B -m natlife.reference_browser --port 18251 --tag check51
python -B -m natlife.impulse_browser --port 18251 --tag check51
python -B -m natlife.interaction_browser --choices --reference --moments --tag restart51
python -B -m natlife.choices_gpu --reference --moments --tag check51
```
