# N1 跨经历回忆与补充线索

[聊天实验页](http://127.0.0.1:18093/) · [日期记忆](N1_TIME_MEMORY.md) · [情绪和角色](N1_AFFECT.md)

## 现在能做什么

可以先说“今天我跟程雨一起去了海洋馆。”和“今天中午我和程雨一起吃了冰粉。”，在网页模拟推进 24 天，问“我去海洋馆那天中午吃了什么？”。网页显示“我记得是冰粉。”和两条可点击的原始消息。单独问“24天前中午我吃的是什么？”可能想不起来，再说“那天我跟程雨一起的。”能补全答案。换成同音的程语，模型没有把这两个人当成同一人。

日期和同伴缺失时，线索读取分支用地点、活动、书名、饮食等词的向量检索当天，再读取当天另一类事件。意图、起点、终点、人名和物品跨度都来自训练。两次访问都必须有有效来源，无法归属时可预测空结果。上一问未能完成时保留目标与日期分布，补充线索可以继承这个目标。推进时间会移动日期分布。普通新话题将替换未完成的查询。

本轮引入两个共享字符向量表的 N1 分支。一个从句子判断当前在做什么，另一个擅长提取日期线索，前者的关联读取概率决定两套端点和跨度预测的权重。n1_bond 代表这一组合，加载 n1_focused_link 和 n1_calendar_route，另有匹配器 n1_link_match。8 种用途覆盖一般对话、关联询问、补充同伴、补充事件、日历写入、日历读取、自定义角色名、情绪与记忆一起更新。推理不会查训练问句。对话记录和大段历史不会拼到新问题前面。

短期专注和概念向量仍由 N1 循环状态维护。日历用带时间衰减的临时张量权重，分为普通、显著两个通道，按写入误差更新。证据读出层从两处记忆强度、词向量相似度、同伴相似度、线索是否出现及日期约束计算分数，并学习何时无法唯一确定。标量匹配器的合成校准集为 537,600 条，独立同分布抽样 4,096 条全对。这一数字不包含自然语言输入和生成。

## 模拟长时流

[原始记录](natlife/results/n1_bond_faded_audit.json)连续写入 384 个模拟日，每日 10 条，共 3,840 条。每 32 天对仍在窗口的日期逐一查问。原始分母保留了同一窗口内地点重复四次和食物重复两次的歧义。回复内容和来源顺序必须同时正确。这里直接向日历写入事件，检查的是日期编码、临时权重与跨事件读出。对话路径另有 [真实逐轮回放](natlife/results/dialogue_n1_attentive_linked.json)。

| 查询 | 符合预期 | 错答 | 未作答 |
| --- | ---: | ---: | ---: |
| 地点找午餐 | 380/384 | 0 | 4 |
| 地点和同伴找午餐 | 383/384 | 0 | 1 |
| 午餐反查地点 | 382/384 | 0 | 2 |
| 换掉一位同行者 | 384/384 | 0 | 384 |
| 换成相似地点 | 384/384 | 0 | 384 |
| 超过日期窗口 | 384/384 | 0 | 384 |

手写跨事件题 11/11，补充线索 4/4。单独使用 [focused_link](natlife/results/n1_focused_link_faded_audit.json) 时把“海洋馆”截成“馆”，补充线索只答对 3/4。[双分支 DirectML 测试](natlife/results/gpu_n1_bond.json)在 Radeon RX 5500 XT 上通过 15/15，来源、日期和文本与 CPU 相同，最大绝对偏差小于 0.00046。设备检查会把不支持算子的 CPU 回退警告视为错误。网页仍使用 CPU。

## 限制与反例

32 天是张量容量。当天同一类只存一个主要值，多件同类经历会干扰或被覆盖。一天一组关联只支持固定的八类，无法自由串起任意事件、多个日期或任意人物关系。单轮上限 94 个编码符号，物品最多 8 个、同伴最多 4 个符号。没有跨连接的个人持久存储，用户原话只用于当前输入及网页显示。模型不保证每个回答里的“记下了”都准确，应对照界面的写入标记和回忆测试。说“我之前跟小肖去过花木园。”后仅给今天的午餐，两个事件的日期关系并没有确定，实测未找回匹配。一条“我梦见今天中午吃了馄饨。”没有写成真实午餐，但感知层误判为开心。

## 复现

先按 [N1 日期记忆](N1_TIME_MEMORY.md) 和 [N1 情绪训练](N1_AFFECT.md) 准备权重。训练顺序如下。两个匹配器独立训练，difficult 覆盖强衰减。

```powershell
python -m natlife.link_train
python -m natlife.link_train --extend
python -m natlife.link_train --grounded
python -m natlife.link_train --social
python -m natlife.link_train --refine
python -m natlife.link_calibrate
python -m natlife.link_calibrate --difficult
python -m natlife.link_audit --match n1_link_match --encoder-name n1_bond
python -m natlife.dialogue_audit n1_attentive --associative
python -m natlife.link_gpu --encoder-name n1_bond
python -m natlife.dialogue_web --port 18093 --version n1_attentive --associative
```

GPU 命令需要独立的 DirectML 环境。在第二个终端运行 `python -m natlife.dialogue_browser --port 18093 --links`。四个临时网页会话检查了自动回顾、静默、跨天回忆、手机页面宽度、纠正与撤销、姓名切换、情绪写入以及来源跳转。测试图和对话暂存在本机被忽略的 adapters 目录。
