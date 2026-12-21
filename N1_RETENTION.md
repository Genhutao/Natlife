# Galaxy N1 的跨日固化与回忆实验

在 [N1 经验模型](N1_GROWTH.md) 上增加了可按概念地址生长的个人权重。网页实验服务使用较稳定的 n1_exact。依赖已在本机训练的权重。公开仓库不包含个人档案、对话日志、教师密钥和本地模型文件。

```powershell
python -B -m natlife.dialogue_web --port 18157 --version n1_attentive --associative --proactive --turn-taking --facts n1_everyday --theatre n1_recipient --afterthought --stance n1_polarity --floor-name n1_participation --policy n1_revisions --reflection --scope --journal --growth --topic n1_discourse_depth --profiles --citation --verbatim n1_exact --affective n1_affective_v2 --retention n1_durability
python -B -m natlife.binding_browser --port 18157
python -B -m natlife.activity_browser --port 18157
python -B -m natlife.open_dialogue_audit --port 18157 --seed 923818 --tag calendar
python -B -m natlife.binding_eval
```

## 每个人能学到什么

- 第一次观察只在概念图里添加关系。当前实验允许类别、特点、用途三个稳定关系进入固化候选。位置、容器、保管人另走事件图，保留时间先后。引号中被指定逐字复述的内容只经过短期复述通道。
- 至少三个不同日期提供相同的概念关系，才有资格形成一行权重。这个下限是实验设计。同日重复没有额外票数。出现反例就中止这一串确认。每个地址由对象和关系类型组成。每次有效更新用学习过的更新率拟合目标表示的残差。每行有 8 × 64 个可变浮点参数，最多 96 行。保留来源编号、日期及显著性。共享词嵌入将行向量译回概念。
- 核对译回的内容后，压掉这个地址在近期关系和压缩区中的重复记录。其他模块如同类经验、事实阅读、日历和用户选择保留的本机聊天日志仍可能含相关信息。固化不等于隐私删除。档案和日志可分别删除。训练过的共享参数不会在对话中被直接改写。
- 只有从线索能到达的固化行参与解码。时间、重要程度、确认间隔和之后的观察量共同影响读出。低置信悬置与不可恢复的删除有区别。新事实冲突会撤销旧权重。时间衰减和干扰依据模拟经历拟合，没有真实人类纵向数据。
- 训练语言和更新经验分开测。教师只看到原创占位符句式和合成对话。核验后的句式重新填入随机词，让模型学习从不同口语形式提取同一种关系。采用 [AutoIF](https://github.com/QwenLM/AutoIF) 的可执行约束检查思路。未将第三方评测题当作训练集。

## 证据与反例

[结构化消融](natlife/results/retention_n1.json) 用 120 个随机未见词组成对象和属性。移走近期与压缩区、只序列化固化参数和来源，再读取时 120 个都能复原。清零矩阵后全都无法回答。只替换矩阵，120 个答案都随之改变。同日重复 12 次及仅有两日证据均未固化。固定的普通强度在第 35 天没有读出，显著组第 60 天仍能读出。此实验的两组使用相同的日期安排，不能据此推算现实记忆期限。另有一次 2,197 条无关关系的干扰对照。关闭干扰影响才重新读出旧特征。

[独立自由问答](natlife/results/open_dialogue_calendar.json) 共八组 38 轮。多跳物品位置、改动和追问依据能连贯回答。转述方向、具体角色动机、日常计划、算术、倾听后的主动恢复和未提供的生日仍有错误。另用隔离浏览器实际检查了四组情景。第 24 天无提示时没想起午餐，补充同伴或当天行程后能回答。换一种提示说法仍有漏判。

[设备对照](natlife/results/gpu_n1_transfer_heads.json) 覆盖复述、依据追问、情绪记忆的前向与部分梯度。网页仍用 CPU。这些验证不涵盖完整 GPU 聊天，也不能证明主观意识或开放共情能力。网页展示判断、来源与可复核的状态变化。代码题按排除训练重合后的独立完整程序计分，见 [代码评测](CODE_JUDGE.md)。
