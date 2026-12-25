# N1 的场景记忆、说话人和短期回查

2026-12-25 · [本机试聊](http://127.0.0.1:18280/) · [前版](N1_WORD_ADJUSTMENT.md) · [完整目标](HANDOVER_PLAN.md)

## 截图中的问题

小猫刚说喜欢小鱼干，用户也要吃，旧版却说要抱玩具。接着问为什么不给吃，它把这句当成了要求解释推测。这里有三个独立问题。当前动作的对象是什么，谁向谁要，递出后是否真的收到。角色语气只决定怎么说。

本轮用本机合成对照续训 N1 专项网络。没有使用聊天原文做线上自训练，没有新增教师调用，也没有把这些分数计入 Adhara2 基座的语言能力。网页继续使用 CPU。训练权重、会话和日志都留在本机，仓库提供课程、检查点指纹和隔离评测。

## 模型在用哪些线索

- 场景读出器同时预测行为、参与方、来源、感受、回应、下一阶段及词段边界。模型从已发出的喜好回复中定位食物，或从用户当前话语取得新对象。用增长模型的字符向量和学到的阶段方向绑定对象，换阶段重新寻址。弱读出有一次独立复核机会，要求关键字段一致。读出保留原始来源、写入时间和角色，当轮表述不进入提示词。
- 仅在确认发出的回合提交角色场景。递出、收下、被告知没收到、改口拒绝分开记录。回查不刷新起点，相隔 9 轮或 210 秒失效，也可能因强度衰减提前失效。退出角色或跨日不复用。没有实际投喂动作，也不会写成用户现实经历。
- 对赞美、批评、撤回和听取建议分别建模。命名的第三人按身份寻址。两名候选人并存且代词无法确定时保留未知。说话人偏好保留不足 10 轮、230 秒，评价保留不足 7 轮、165 秒。再次夸奖可改变角色动作，再问一次不会增加夸奖次数。
- “你刚才说什么”和“上一句我说了什么”按说话人读取现有单轮 L1。上一条主动补话另有一个最多 384 字的临时槽。回查限同一天、180 秒内，只有实际交付才是可用的补话。问原话只读选中的一端，原有持续复读指令优先。回查刚刚递过食物的回复时，下一句仍能沿引用找到原对象。
- 新问句头共用场景字符投影。说话人对照续训后，在食品换词上从 836/888 退到 832/888，部署时将它用于回查原话，食品询问用前一版。精确原话、动作状态和长期经验是三种不同证据。本次没有证明场景进入永久权重。

## 结果与边界

| 检查 | 本机结果 | 口径 |
| --- | --- | --- |
| [场景](natlife/results/train_n1_word_sharing_commit.json) | 273275 个训练条件，旧难例 198/205，另组 33/37，短句留出 779/780 | 主模型 632303 参数，表达头 154111。含回放和共同句型 |
| [评价](natlife/results/train_n1_reception_appraisal_interactions.json) | 迁移 266/276，其他行为 2406/2406 | 每句三种历史 |
| [说话人和建议](natlife/results/train_n1_affective_reception_questions.json) | 新增 40306 条，迁移 177/198，提问 38/45 | 语义与身份都对 |
| [问句首轮](natlife/results/train_n1_word_inquiry.json)、[换词](natlife/results/train_n1_word_inquiry_transfer.json)、[地址对照](natlife/results/train_n1_word_inquiry_addresses.json) | 同批迁移 304、448、432 / 488，最后一版地址对照 148/148 | 各版读出器 170935 参数，表达头 128899。每句四种可用性。开发集有先前失败样本 |
| [角色网页](natlife/results/word_sharing_browser_scene75.json)、[说话节奏](natlife/results/word_adjustment_browser_adjust74.json)、[复合请求](natlife/results/word_contrast_browser_adjust74.json) | 本机隔离会话，57/57、52/52、39/39 | 核查实际输出、来源、操作和界面。部分起点来自已知问题 |
| [DirectML](natlife/results/gpu_word_sharing_scene74.json) | Radeon RX 5500 XT，12 组 3155 行，33573 次最高分选择全部一致，最大绝对差 0.00006676 | CPU 与 GPU 的前向数值对照，未测整页 GPU 服务 |
| 自动化测试 | 485 项及 297 个子测试通过 | 既有损坏转移测试触发一条零元素张量警告 |

另读了 19 组 134 轮真实网页对话。自动发言关闭、档案关闭。与上述回归存在重合，不合并报成功率。13 轮角色对话里，第 9 轮抱怨没分到食物时引用第 1 轮角色、第 7 轮食物、第 8 轮分食和当前第 9 轮。第 10 轮仍区分递出和收到，直到用户确认才改成收到。另一组先问原话再说没拿到，能重新递出。主动补话的来源另有单元测试。

仍有失败。换问几种别的食物再问是否拿到时会找不到原先的线索。“你别急，我有点委屈”可能被判为暂停。“为什么你这么说”有时只给泛泛的理由。个别新名词如枸杞会导致读出器放弃。复杂指代、主动情感表达、原生长期经验和独立高难编程仍需单独验证。

## 本机复测

需要已有的本机基础检查点和浏览器环境。已有训练结果不会被同名任务覆盖。干净的实验副本可按以下次序训练各增量模块。只读核对现有结果时，直接从启动页开始。

```powershell
foreach ($part in @('reception_fit','reception_source_fit','reception_questions','reception_appraisal_fit','reception_appraisal_extend','word_sharing_fit','word_sharing_transfer','word_sharing_scope','word_sharing_merge','word_sharing_commit','word_inquiry_fit','word_inquiry_transfer','word_inquiry_addresses')) {
    python -B -m "natlife.$part"
    if ($LASTEXITCODE) { throw $part }
}
```

```powershell
python -B -u -m natlife.dialogue_web --port 18280 --version n1_attentive --associative --proactive --turn-taking --facts n1_everyday --cast-view n1_discourse_dual --theatre n1_recipient --afterthought --stance n1_polarity --floor-name n1_participation --policy n1_revisions --reflection --scope --journal --growth --topic n1_discourse_depth --profiles --citation --verbatim n1_exactcontrast_scope --self-view n1_social_subject --affective n1_affective_temporal_situations --retention n1_durability --imprint n1_incremental --attention n1_attention_budget --frames n1_participant_frames_mix --resumption n1_resumption_boundaries --quantities n1_quantity_context --motives role_continuity_joint75 --motive-policy n1_role_goal_policy --reinstatement n1_reinstate --autonomy n1_tempo --claims n1_claims_scene --places statement_source_spans --place-view n1_place_view_ellipsis --situational n1_situational_joint --citation-name n1_citation_quoted --practical-v2 --occasions --interaction --choices --reference --moments --word-use --exchange --gesture --contrast --adjustment --reception --sharing --outcomes n1_outcome_observed_edges
```

另开终端，换用未占用的报告标签。硬件检查需配置本机 torch-directml 环境。

```powershell
python -B -m natlife.word_sharing_browser --port 18280 --tag review1
python -B -m natlife.word_adjustment_browser --port 18280 --tag review1
python -B -m natlife.word_contrast_browser --port 18280 --tag review1
python -B -m pytest -q tests/test_reception_scene.py tests/test_word_inquiry.py
python -B -m natlife.word_sharing_gpu --tag review1
```
