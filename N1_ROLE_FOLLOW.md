# 小猫在什么情况下会想接着说

2026-12-25 · [本机试聊](http://127.0.0.1:18283/) · [上一版场景和记忆](N1_WORD_SHARING.md) · [目标](HANDOVER_PLAN.md)

小猫经常突然把毛线球推过来，要求交换躲藏。旧的空闲分支按循环次数选表达。沉默期间的检查也会改变序号，类似的对话节奏反复落到同一句，开口前没有核对是否真的在玩。即便用户没有提过玩具、也没有约定谁藏谁找，这句话照样能出现。

## 在哪里改

- 在 N1 中增训一个 16,768 参数的动机网络和一个 142,078 参数的角色表达网络。输入取自已完成的对话动作、前一轮概念线索、情绪、主动倾向、安静时长、角色和话权。动机、愿不愿意开口、是否关联上一轮分开预测。没有增加用户提示词。
- 同一回合的空闲检查可以更新意愿，同一回合只抽一次随机数。多检查几次不会额外获得发言机会。更换角色、角色来源不符、过期和跨日后不再使用旧场景。只有相邻两轮在 145 秒内且属于同一次扮演，才能关联之前的线索。当前机会少于 180 秒。引用展示实际角色来源、已采纳的上下文来源和当轮编号。
- 当前分支每次互动至多主动续说一次。发送后才记录选过的表达，并保留最近四次的动机和表达编号。最近四条自身发言还会提取短期字对指纹，避免原句和高度相似的句子。没有把聊天原文长期写入档案或权重。这些局部限制属于运行层，不代表模型已经学会不受限制地组织长篇对话。
- 功能开关 `--role-follow` 依赖 `--sharing` 及 `--autonomy`。它负责空闲时的角色续说。直接回答、已有的任务和经历回忆仍由原路径负责。关掉主动发言仍保留后台更新。

## 实测和局限

[训练记录](natlife/results/train_n1_role_follow.json)中的 74,000 条合成状态用于教学，另取 8,400 条同分布状态核验。动机 8,371 条正确，来源关联 8,400 条正确，4,436 条应保持沉默的状态里误邀 0 条。切换语境、情绪压力、话权和角色的反事实检查见[测试](tests/test_role_follow.py)。4 类角色、8 类可发言动机，每类学了 5 种表述，共 160 条，属于有限表达。上游语义判断错了仍可能带偏动机。没有将此计作基座理解提升、独立创造力或主观体验。

首轮网页中四个相同开场出现两种主动回应，其中一种出现三次。固定同一份公开测试上下文，128 个种子中原来的通用去重器只留下两个可选表达。它把不同发言混进了同一宽泛类别。针对角色改用上述重复检验后，五种表达和保持安静都能出现。同一回合反复检查不会更换措辞。新对话彼此隔离，仍有可能碰巧说相同的话。

[七组真实网页](natlife/results/role_follow_browser_cat77.json)使用独立会话和真实时间，末轮后观察至少 36 秒。四个相同开场最终都主动接了亲近的话，共三种说法，均引用第 3 和第 4 轮。难过时小猫说“（耳朵朝你转过来）想说的时候，我都听着喵。”要求安静和陈述口味时均未主动插话。七组都没有自行发起交换躲藏。七组的自动检查只验证空闲机会、来源、实际展示和持续更新，不能替代逐条语义检查。**发现一处即时回答错误**，用户说“我喜欢吃蛋挞”，系统反问最爱哪道菜。这是把陈述误读为询问，需要另行修复。切换角色和表白的即时回应也仍会重复。

[前一版互动](natlife/results/word_sharing_browser_role77.json)、[节奏](natlife/results/word_adjustment_browser_adjust77.json)和[复合请求](natlife/results/word_contrast_browser_adjust77.json)分别通过 57、52 和 39 轮。另两组 134 轮自由对话的输出与上一版逐字相同，上一版记录的其他错误仍存在。旧 API 的独立多轮检查与页面成绩分开。网页继续使用 CPU。[Radeon RX 5500 XT / DirectML](natlife/results/gpu_role_follow_role76.json)前向比较覆盖 1,600 个状态、160 条表达，动机、来源、阈值及字符选择与 CPU 一致，开口意愿最大绝对差约 4.77×10⁻⁷。没有测试 GPU 训练或整页 GPU 推理。

## 复现

沿用前版的本机依赖和权重。新增权重和测试报告使用新文件名，已有文件不会覆盖。先在独立目录训练，已有对应检查点则直接启动。末两条浏览器和 GPU 检查需要新标签与各自环境。

```powershell
python -B -m natlife.role_follow_fit
python -B -u -m natlife.dialogue_web --port 18283 --version n1_attentive --associative --proactive --turn-taking --facts n1_everyday --cast-view n1_discourse_dual --theatre n1_recipient --afterthought --stance n1_polarity --floor-name n1_participation --policy n1_revisions --reflection --scope --journal --growth --topic n1_discourse_depth --profiles --citation --verbatim n1_exactcontrast_scope --self-view n1_social_subject --affective n1_affective_temporal_situations --retention n1_durability --imprint n1_incremental --attention n1_attention_budget --frames n1_participant_frames_mix --resumption n1_resumption_boundaries --quantities n1_quantity_context --motives role_continuity_joint75 --motive-policy n1_role_goal_policy --reinstatement n1_reinstate --autonomy n1_tempo --claims n1_claims_scene --places statement_source_spans --place-view n1_place_view_ellipsis --situational n1_situational_joint --citation-name n1_citation_quoted --practical-v2 --occasions --interaction --choices --reference --moments --word-use --exchange --gesture --contrast --adjustment --reception --sharing --role-follow --outcomes n1_outcome_observed_edges
python -B -m pytest -q tests/test_role_follow.py
python -B -m natlife.role_follow_browser --port 18283 --tag replay77
python -B -m natlife.role_follow_gpu --tag dmlreplay77
```
