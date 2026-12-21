# N1 的持续回顾与逐次学习

## 本机复现

以下实验需要本机模型。权重、连接凭证、个人档案和实际对话仅留在本机。先读 [长期权重](N1_RETENTION.md)。所有跨天试验均为模拟日期。

```powershell
python -B -m natlife.imprint_train
python -B -m natlife.attention_budget_train
python -B -m natlife.incremental_audit
python -B -m natlife.dialogue_web --port 18160 --version n1_attentive --associative --proactive --turn-taking --facts n1_everyday --theatre n1_recipient --afterthought --stance n1_polarity --floor-name n1_participation --policy n1_revisions --reflection --scope --journal --growth --topic n1_discourse_depth --profiles --citation --verbatim n1_exact --affective n1_affective_v2 --retention n1_durability --imprint n1_incremental --attention n1_attention_budget
python -B -m natlife.attention_browser --port 18160
python -B -m natlife.binding_browser --port 18160
python -B -m natlife.activity_browser --port 18160
python -B -m natlife.open_dialogue_audit --port 18160 --seed 913740 --tag continuous
```

训练命令仅用于尚无该权重的环境。复查已有权重直接运行评估。网页默认深入回顾。右侧开关控制主动发言及模拟任务自动执行，关闭后顶部仍可独立回顾。在顶部选择暂停，聊天仍能继续。浏览器保持连接且持续回顾开启时，连接不因常规闲置到期。断开连接时终止该会话的回顾。历史摘要在本页最多保留 48 条。

## 时间与记忆

每次读到对象的类别、用途或属性，都可以更新该地址的临时权重。相同事实在一天里只更新一次。重复的问句、模型自己的回答和自主回顾都不提供新证据。发生冲突时，旧方向撤销，从当次观察重新积累。具备至少三天的相符观察、足够的权重强度和留存概率才会转为持久权重。三天是实验下限。每次写入都检查临时权重的期限，默认间隔上限 31 天。临时方向本身不会作为已知答案读出。短期内仍可通过单次观察找回刚说过的事实。

[更新器](natlife/results/train_n1_incremental.json)使用 443.52 万次合成观察学习后续一致概率。每条轨迹有多个关联样本。在另一随机种子的 24 万次预测上，完整模型的 Brier 误差为 0.1771，去掉前一步权重后为 0.2227。完整模型筛出的 50,570 条预测有 94.07% 与后续模拟观察吻合。此结果仅衡量该仿真。

[跨进程试验](natlife/results/incremental_n1.json)生成 120 个随机对象，先后三天在独立 Python 进程中写入，每天只在本机传递参数、概念地址及来源，移除事件张量、档案区和类别示例。第四个进程只获得问题地址。120 项都能恢复，追溯到三个观察及三个指代来源。去除临时权重或把它清零后无法固化。只替换最终矩阵时，答案都跟随矩阵变化。新证据撤销了旧结论，原会话分支保持原状。此试验跳过了自然语言解析。

## 自主活动

[注意力模型](natlife/results/train_n1_attention_budget.json)根据当前线索、冲突、未决问题、投入程度和已完成的检查选择回顾对象。训练采用带成本的合成选择任务。每次选择四个候选时，在 2,048 组留出任务中，1,974 次与模拟效用最高的选择一致。去除线索和证据条件后为 839 次。它可在同步返回前核验，也可在独立的只读工作线程内异步回看。结果是从真实读取路径、参数消融、情绪归属或行动预测生成的公开摘要。没有把内部激活转写成私密独白。遇到新输入后丢弃过期结果。

浏览器实测关闭主动发言后仍可以串联手环、纸盒和客厅，接着核对两条来源。位置更改后，先同步核对变更，再异步读到门房。暂停后不再回顾，恢复后从当前状态继续。开启主动发言时，故事一次输入后有两次接续，保留未发送草稿。两次观察到输出和下一步决策的并行重叠，时长约为 1.30 和 1.53 毫秒。用户要求安静、新输入打断计划和重置均另测。此版回顾检查仅提供只读结果，选择正文和主动续发仍通过既有发言模型。主观意识没有得到证明。

[八组开放对话](natlife/results/open_dialogue_continuous.json)包含 38 轮真实输出。两跳位置、改口后的追问及情绪归属有进步，传话、算术、角色动机、条件假设和恢复发言仍出现答非所问。另一个[发言权候选](N1_RESUMPTION.md)改善了恢复请求，但会把部分普通角色台词判成限制发言，故保留两版的试验数据。

## 语言训练单独验证

[平衡回放](natlife/results/balanced_n1_sprout_balanced.json)保留旧词向量，使用 6,270 种教师核验的表达和自研课程训练。剔除历史训练重合与以前测过的说法后，697 种新的句式各生成两个例子。意图和两处指称同时正确从 654/1,394 提到 1,284/1,394。不过在带干扰和来源核验的短句、口语记忆测试中，原版为 175/198、191/198，新版只有 173/198、175/198。实验网页保留原来的编码器。

[Adhara2 第 96 秩适配器](natlife/results/train_studio96.json)有 220 个模块、57,177,600 个可训练参数，其中 51,279,360 个收到了梯度。4,144 条训练样本中有 3,176 条多轮。对同一 120 个留出目标的平均负对数似然从 [3.1173](natlife/results/free_studio96_studio80.json) 降到 [3.0150](natlife/results/free_studio96.json)。38 轮自由问答中仍编造生日或颠倒人物，没有替换网页后端。
