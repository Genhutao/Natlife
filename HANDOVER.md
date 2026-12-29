# Galaxy v0.1 交接记录

> **2026-12-29 省略第一人称主语的共情自述** · 新增 `affect_scope.py`，仅对“我被老板骂了，很难过”这类第一人称复合自述补全第二个“我”，避免情感模型将后句误归对方。8 个新会话全部为 `affective/sad/empathize`、用户显著度 1.0，追问“能安慰安慰我吗”8/8 进入 `affect_follow/comfort`，两轮各出现 3、4 种表达。“我朋友被老板骂了，很难过”“他说他很伤心”仍保持 `acknowledge_other`。当前 18301 PID 33540。公开报告见 [live_affect_omitted_subject_2026_12_29.json](natlife/results/live_affect_omitted_subject_2026_12_29.json)，相关回归 93 passed。

> **2026-12-29 流泪问句的身体与主观情绪边界** · `self_question_dialogue.py` 新增 `embodied_emotion`。“小明说他很难过 → 你哭了吗”连续两轮分别进入第三方 `affective` 与自身 `self_question/embodied_emotion`，不再误答“还没有刚才的代码”。回答明确没有真实身体、泪腺和可观察流泪反应，文字悲伤不冒充身体反应，主观感受仍无法核实，`answered=false, embodied=false, fixed_persona=false, written=false`。当前 18301 PID 36128。公开报告见 [live_tears_self_question_2026_12_29.json](natlife/results/live_tears_self_question_2026_12_29.json)，说明见 [N1_EMBODIED_EMOTION_BOUNDARY.md](N1_EMBODIED_EMOTION_BOUNDARY.md)。相关回归 86 passed。

> **2026-12-29 会话内提醒意图与取消来源** · 新增 `reminder_dialogue.py`，修复“明天早上八点提醒我吃药”被误读成焦虑。后续“那明天八点要做什么”和“我刚才让你提醒什么来着”均回查吃药、时间和来源 `[1]`；错日期返回 `time_mismatch`；取消后再次询问返回已在第 2 轮取消，来源 `[1,2]`。状态明确标为 `intent_saved=true, delivery=false/unavailable_session_only`，没有伪装系统闹钟。当前 18301 PID 29408。公开报告见 [live_reminder_intent_2026_12_29.json](natlife/results/live_reminder_intent_2026_12_29.json)，说明见 [N1_REMINDER_INTENT.md](N1_REMINDER_INTENT.md)。相关回归 74 passed。持久闹钟、定时投递与关闭页面后的恢复尚未实现。

> **2026-12-29 会话环境状态与天气未知边界** · 新增 `environment_query_dialogue.py`。用户亲口报告“今天下雨了／今天天气真好”会保存同日会话状态、来源轮与原文，标为 `reported=true, observed=false, user_reported_unverified`。后续“今天天气怎么样”按报告回答并保留来源 `[1]`；问温度或明天天气时明确缺失，不补造。无记录天气问句 8 个新会话出现 4 种未知表达；翻译、转述和跨日不进入该状态。当前 18301 PID 4060。公开报告见 [live_environment_state_2026_12_29.json](natlife/results/live_environment_state_2026_12_29.json)，说明见 [N1_ENVIRONMENT_STATE.md](N1_ENVIRONMENT_STATE.md)。相关回归 76 passed。实时天气 API、户外传感器和第三方转述天气图仍未接入。

> **2026-12-29 直接致谢与元语言分流** · 新增 `gratitude_dialogue.py`，修复“你好 → 谢谢你的陪伴”被调整头误答成“抱歉让你等”。8 个新会话 8/8 进入 `gratitude/acknowledge/addressed_to=agent`，出现 4 种中性回复，`written=false`、`fixed_persona=false`。元语言“谢谢是什么意思”、翻译、转述与复述请求不进入致谢头；有前文的复述正确进入 `verbatim`。当前 18301 PID 26908。公开报告见 [live_gratitude_2026_12_29.json](natlife/results/live_gratitude_2026_12_29.json)，说明见 [N1_GRATITUDE.md](N1_GRATITUDE.md)。相关回归 115 passed。

> **2026-12-29 自述情绪优先与共情追问** · 修复日记记录压过情感模型、以及此前 18301 从未载入 `n1_affect_follow_c` 的真实缺口。“我今天被老板骂了，有点难过”在 12 个新会话中 12/12 进入 `affective/sad/empathize`，同时保留日记 `occasions.recent=1`。下一轮“能安慰安慰我吗” 12/12 进入 `word_use/affect_follow`，陈述型共情回复后的请求也不再落成“谢谢”。共情头现位于通用 `turn_link` 前，并可在没有 turn-link 时独立载入。当前 18301 PID 35552。公开报告见 [live_affect_empathy_2026_12_29.json](natlife/results/live_affect_empathy_2026_12_29.json)，说明见 [N1_AFFECTIVE_ROUTING.md](N1_AFFECTIVE_ROUTING.md)。相关回归 105 passed。省略时间的自述情绪变体已由后续第一人称范围规范化修复；“你哭了吗”已由后续身体能力边界入口修复；“谢谢你的陪伴”已由后续致谢路由修复。

> **2026-12-29 直接引语主体与否定传播** · 多领域真实巡检修复 `小明说“我明天不来” → 小明明天来吗` 的残缺回答。新增 `quoted_statement.py`，分别保存转述者、引语主体、时间、动作、否定极性，固定 `fact_status=quoted_not_observed`、`observed=null`，后续同动作问句按引语极性回答，换动作明确返回不匹配。第三人称转述、否定问法、到期失效和代词不明均不猜。当前 18301 PID 33968，真实报告见 [live_quoted_statement_2026_12_29.json](natlife/results/live_quoted_statement_2026_12_29.json)，说明见 [N1_QUOTED_STATEMENT.md](N1_QUOTED_STATEMENT.md)。相关回归 89 passed。同一巡检仍暴露天气、提醒、起名、游戏邀约和难过共情的通用语义缺口，目标继续保持 active。

> **2026-12-29 最近聊天日志回归与嵌套信念实质修正** · 只读审计本机私有 SQLite 日志后，在 18301 新进程 PID 27828 复测旧失败句。用户身份、开放反事实拆解、亲密问法、触摸不等于听见、小猫食物追问均通过。新增态度谓词嵌套信念，“小娴说阿澈认为你不喜欢他”分别保存转述者小娴、持有人阿澈、主体你与看法“不喜欢他”为 `believed_not_observed`；后续“阿澈真的知道你的态度吗”返回 `knowledge_unstated`，不把“认为”升级为“知道”。条件追问现区分同一条件未知行动、同条件相反行动、不同条件，共 14 项定向测试通过。三种旧问题各取 8 个新会话，表层表达为 4、3、3 种；一次开放自问后无输入 12 秒收到 19 条独立 awareness，学习到的 `n1_tempo` 全部选择 `deep`，阶段从 0 推进到 18，0 次强制发言；更长的 15.6 秒探针连续 24 条 `deep` 到阶段 23。未解决关注再次复核时保留完整负担，普通旧线索仍降权，焦点进度独立于 24 条 `seen` 窗口。24 步模拟保持 22 步 `deep`，后 2 步因疲劳自行降为 `normal`。“你爱我吗”连续两次实测也不再把疑问升级成陪伴绑定，内部冲动保持“留意”，激活值 0.2184／0.2447、压力 0、未考虑发言。复合退出句现由 `performance_exit_dialogue.py` 在语义入口前分段：“结束扮演，你爱我吗”和“别演了。你爱我吗？”均先确认退出，再进入普通语义澄清，内部激活降为 0.2954；“退出角色，请扮演一只小猫”会退出旧表演并进入新角色，见 [live_performance_exit_2026_12_29.json](natlife/results/live_performance_exit_2026_12_29.json)。当前 18301 PID 28412。证据见 [live_recent_chat_semantics_2026_12_29.json](natlife/results/live_recent_chat_semantics_2026_12_29.json)，说明见 [N1_RECENT_CHAT_REGRESSION_AUDIT.md](N1_RECENT_CHAT_REGRESSION_AUDIT.md)。仍明确限制为复核摘要依赖有限模板、已占持续角色槽位的复合退出只返回退出提示而不同轮回答后半句、开放语言与 90% 高难独立编程均未达标。

> **2026-12-29 wave110 部分归档与教师 402** · `broad110` 在序号 62,600 遇到教师 `http_402` 后停止；冻结器已以 `through=174619` 归档部分 `wave110`，生成 8,592、复核 8,508、缺 3,408，新训练 5,208 段／开发 642 段。公开报告见 [breadth_wave110.json](natlife/results/breadth_wave110.json)，详见 [ADHARA_BREADTH.md](ADHARA_BREADTH.md)。不得把它称为完整 12,000 序号窗口；额度恢复后从 62,600 续建 `broad110b`/`wave110b`。

> **2026-12-29 事件图与翻译引用边界** · 18301 当前 PID 27344，启动参数已增加 `--episode-graph`。借书链答“小娴”，角色内交付答“晓南”，退出角色后“你是谁”不被污染；多跳位置链答“车库”，来源 `[1,2,3,4]`。新增 `translation_dialogue.py`，修复“把钥匙在客厅翻译成英语”被当成位置陈述并污染回查的问题。公开报告见 [live_episode_graph_translation_scope_2026_12_29.json](natlife/results/live_episode_graph_translation_scope_2026_12_29.json)，说明见 [N1_TRANSLATION_SCOPE.md](N1_TRANSLATION_SCOPE.md)。条件追问与嵌套信念仍失败。另完成 v6 翻译 LoRA 的 lr 1e-4 对照，开发集仍精确/近似 0/20，平均相似度 0.3105，低于 lr 5e-4 的 0.3226，候选拒绝。相关回归 25 passed。

> **2026-12-29 常驻思考与开放自我问题修正** · 当前入口 [18301](http://127.0.0.1:18301/)，新验证进程 PID 25872（旧 18301 PID 27420 已停止；18093–18096 未动）。后台思考已从按发言递增的单一依据改为独立常驻流：开放定义、反事实自问、自我开放问题、比较和语义拆解被标为 `unresolved`，自动选 `deep` 并持续保留关注；已看过的关注点不会从评估集合消失。顶部固定面板显示“常驻思考 · 过程”，回复依据只留在消息内部。新增 `self_question_dialogue.py` 入口覆盖“你是什么样的人／你的性格／爱好／平时喜欢做什么／喜欢听故事吗／觉得聪明吗”等问法，只确认语义并允许不知道或反问，不设固定人格、爱好或评价。18301 真实 WebSocket 与 408px 浏览器复测全部通过，报告见 [live_resident_thought_self_questions_2026_12_29.json](natlife/results/live_resident_thought_self_questions_2026_12_29.json)。同时把 `listen110floor` 候选与 `floor1` 的对照写入 [N1_LISTEN110.md](N1_LISTEN110.md)：候选在 feeling/correction/unrelated 上回退，不晋升默认。 另把真实日志中的“我只是想骂你！”从无法理解改为 `tease/vent` 情绪发泄识别，仅理解意图、不写经历、不附护栏，18301 新连接实测 3 种表达，报告见 [live_vent_intent_2026_12_29.json](natlife/results/live_vent_intent_2026_12_29.json)。新增 [N1_UTTERANCE_LINK.md](N1_UTTERANCE_LINK.md)，用会话内最近两条真实陈述回答“这两句话的联系”：名字来源两句判为改写补充，共享“累”判为同主题而不声称因果，缺句时要求补充，不写长期记忆；真实 18301 多轮探针 6 次得到 4 种表达，相关回归 64 passed，证据见 [live_utterance_link_2026_12_29.json](natlife/results/live_utterance_link_2026_12_29.json)。又新增 [N1_PLACE_CLOSURE.md](N1_PLACE_CLOSURE.md)，对 `container/located` 链做唯一最新证据的保守闭包，四跳“钥匙→盒子→背包→车→车库”在 18301 返回“去车库找”并保留来源 `[1,2,3,4]`，缺终段时仍停在“车”；相关 35 项回归与 600 subtests 通过，报告见 [live_place_closure_2026_12_29.json](natlife/results/live_place_closure_2026_12_29.json)。新增短输入澄清入口，单个拉丁字母加标点（如「a.」）不再被误答成「不用谢」，而是询问误按还是表达含义，不写经历；8 次新连接得到 4 种表达，相关回归 52 passed，报告见 [live_clarify_input_2026_12_29.json](natlife/results/live_clarify_input_2026_12_29.json)。18301 当前 PID 25848。 真实日志“你认为我是谁”的主谓误换已修复为 `user_identity`，明确对象是用户，缺依据回答不确定；四轮原句 18301 复测通过，8 次新连接得到 3 种表达，相关回归 36 passed，证据见 [live_user_identity_2026_12_29.json](natlife/results/live_user_identity_2026_12_29.json)。当前 18301 PID 27824。最新整仓 Python 回归（`python -B -m pytest -q tests`）为 **2335 passed、3 skipped、1 warning、10352 subtests passed**（617.40 秒）。 跨四个独立 Python 进程重跑 `incremental_audit`，120 个合成概念、17 项控制全部 120/120 通过，覆盖三天递增、同日重复不更新、晋升持久绑定、关权重失效、修正重置、压缩、删除、跨主体隔离和修订回滚；当前源码哈希报告见 [incremental_n1.json](natlife/results/incremental_n1.json)。 新增 `test_profile_store.py` 集成测试，验证同一数值绑定经网页 `Profiles` 的 SQLite `pack/save/load/install` 重载后仍能回答原属性，矩阵置零则失效，且序列化载荷不含原文本；24 项普罗档案/绑定/注意力测试通过。 新增 [TRANSLATION_BOOTSTRAP.md](TRANSLATION_BOOTSTRAP.md) 与 `translation_distill.py`，使用本机 Qwen3.5-4B GGUF 生成翻译引导集：v1 经目标脚本、回译与主语保持门控接受 55/64（日 25、英 30）；v2 扩展到 94 个种子（+62），接受 152/188；v3 用 Gemma3-4B 独立重译回译，选出 116 条 Gemma 与 36 条 Qwen 回退；v4 丢弃全部回退并过滤实体不一致和不完整日文，保留 112 条（英语 66、日语 46）。公开报告为 [translation_bootstrap.json](natlife/results/translation_bootstrap.json)、[translation_bootstrap_v2.json](natlife/results/translation_bootstrap_v2.json)、[translation_bootstrap_v3.json](natlife/results/translation_bootstrap_v3.json)、[translation_bootstrap_v4.json](natlife/results/translation_bootstrap_v4.json)；私有材料仅在本机忽略目录，尚未训练进 Adhara。 随后用 101 条训练分片训练两个翻译 LoRA 候选（r8/1epoch 平均相似度 0.2886，r16/3epoch 0.3897，基座 0.2095），但 11 条开发集均精确 0/11、近似 0/11，出现跨输入套用训练句的错误，全部拒绝且未改聊天权重；入口与失败报告已提交。 随后自动生成 80 个中文口语种子并扩展翻译集，v5 最终保留 77 条，v4+v5 合并为 v6 189 条（训练 169、开发 20）；v6 候选训练损失抖动至 4.2925，开发集精确/近似 0/20，平均相似度 0.2546→0.3226，仍拒升。系统提示和“中文：/日语：”模板的基座对照也分别下降至 0.1135 与 0.0614，未采用。整仓回归（`python -B -m pytest -q tests`）为 **2328 passed、3 skipped、1 warning、10352 subtests passed**（646.22 秒）；定向回归 99 passed。`studio400code` 本轮 4200/7879 步体检：238,240,000 可训练参数、220 模块，code 最近 50 步损失 0.02451、language 2.27974、weights 0.70215，见 [train_status_studio400code_4200.json](natlife/results/train_status_studio400code_4200.json)，仍在后台运行（最新只读游标约 4700/7879）；`broad110` 覆盖 12,000 个序号，每个序号约需生成加复核两次请求，当前约 12,201 次请求仍在运行。已启动 8 小时只读冻结监视器 PID 22148，只在 `finished broad110` 且原 PID 退出后以最终 accepted rowid 归档 `wave110`，不得重复启动。

> **2026-12-29 当前复测入口** · 当前聊天入口为 [18301](http://127.0.0.1:18301/)，隔离入口为 [18301?transient](http://127.0.0.1:18301/?transient)。18300 是旧进程，不可用于验证本轮持续思考和比较语义修补。当前进程使用同一组 N1 专家，并已加载常驻关注、比较问题分流与最新语音头。最新人工与在线证据、剩余边界见 [N1_CONTINUOUS_THINKING.md](N1_CONTINUOUS_THINKING.md)，权重内化论文对照见 [TRAINING_RESEARCH.md](TRAINING_RESEARCH.md)。

> 最新真实 WebSocket 复测：同会话连续五次“你开心吗”有 4 种语义不变的表层表达；反事实自问、定义和负面颜色问题的新会话各有 3–4 种且不预设人格。“行星齿轮和开普勒轨道的异同”已按比较问题理解为两个对象及其关系，`recorded=false`、成长写入为零，随后拆解保持原对象与来源。关闭主动发言后 10 秒内收到 12 次 awareness，首轮为 `normal`，其后模型自行降为持续 `low`，从未成为 `rest`，未附发消息。普通驻留话题由真实 `n1_tempo` 选 `low`，未完成事项选 `deep`。该证据不等于人类式意识。

> 前一提交的整仓 Python 回归为 **2279 passed、3 skipped、1 deselected、1 warning、10352 subtests passed**（626.09 秒）。本轮定向回归 92 passed、8 subtests passed；另验证发言结束并推进一个空 tick 后仍收到 `normal` 预测／专注与持续 `low`，不会因 tick 清空后台思考。与此前相同，排除的 1 项是既有 Flutter 构建产物环境条件测试。

> **2026-12-29 论文训练入口进展** · 最新整仓回归为 **2287 passed、3 skipped、1 deselected、1 warning、10352 subtests passed**（608.31 秒），随后新增的元诊断契约使论文训练定向测试为 **9 passed**。新增独立 `consolidated_code_fit.py`，在未来代码课程中实现固定预算线性学习率再升温、余弦再衰减与每 100 步一次的 Reptile 插值 `anchor + ε(current-anchor)`，`ε=0.1`，并记录每次 `mer.distance`、学习率和汇总诊断。论文原长程设置是 `k=500`，本项目 7,900 步按 100 步耐久断点缩放。新增 `paper_fit.py` 以每 8 批次的较小尺度接入 `Experience` 的明确核验纠正候选，保留留出、对照、试探、回滚；模拟训练验证了学习率、参数回拉与预中断不发布半成品。两个入口尚未完成真实 0.3B 全量训练与能力门控，不算性能提升证据。当前 `studio400code` 仍独立运行，未修改其来源哈希。完整论文依据与受控消融顺序见 [TRAINING_RESEARCH.md](TRAINING_RESEARCH.md)。

> **2026-12-29 多层语义进展** · 该提交整仓回归 **2304 passed、3 skipped、1 deselected、1 warning、10352 subtests passed**（603.48 秒），相关定向回归 **118 passed**。新增 [N1_MULTILAYER_SEMANTICS.md](N1_MULTILAYER_SEMANTICS.md)：`conditional_plan.py` 将前提与行动保存为短期条件关系，反条件明确未知、条件行动不被说成一定、多条规则分别保留；`object_trace.py` 保存“把某物落在某处”的最后报告及来源，不把最后位置冒充当前已核实；`nested_pronoun.py` 扩展一般转述，区分转述者、看法持有人与行动主体，“认为”不被写成“看见”。真实 18301 临时会话已复测原失败句及“周末阿澈来／不来”“下雨的时候呢”“阿澈真的看见了吗”等改写，回答 `recorded=false`。证据见 [live_multilayer_semantics_2026_12_29.json](natlife/results/live_multilayer_semantics_2026_12_29.json)。这些是可核验的局部语义能力，不等于开放世界语言理解已完备。

> **2026-12-29 记混日期更正进展** · 该提交整仓回归 **2307 passed、3 skipped、1 deselected、1 warning、10352 subtests passed**（628.52 秒），情节与时间相关定向回归 **150 passed、254 subtests passed**。新增 [N1_TEMPORAL_CORRECTION.md](N1_TEMPORAL_CORRECTION.md) 与 `event_time_correction.py`：明确的日期改口会按旧日期和上一轮来源定位原情节，保留食物／人物／地点等数值词向量，重新编码数字日期并以原轮、更正轮共同作证明；旧日期行被移除，只保留迁移后的一个事件，并从保留行重放相关习惯支持。两个时间读取入口将区域表达“上前天”等义归一到大前天。真实 18301 临时会话中，“昨天中午牛肉面”更正为“上前天中午”后，上前天回查得到牛肉面且来源 `[1,2]`，昨天回查不再命中；“前天饺子→今天”同样通过。证据见 [live_temporal_correction_2026_12_29.json](natlife/results/live_temporal_correction_2026_12_29.json)。

> **2026-12-29 有序指令理解进展** · 该提交整仓回归 **2313 passed、3 skipped、1 deselected、1 warning、10352 subtests passed**（616.63 秒）。新增 [N1_PROCEDURE_PLAN.md](N1_PROCEDURE_PLAN.md) 与 `procedure_plan.py`：明确“先／再／最后”指令保存动作和顺序，可回查第一／最后／完整步骤；“关窗了吗”“开窗了吗”区分相同要求、相反动作与未要求动作，并始终保持 `executed=false`、完成状态未知，不把语言指令冒充真实执行。真实 18301 临时会话已复测带逗号与无逗号两种原句，以及相同、相反、未要求动作回执。证据见 [live_procedure_semantics_2026_12_29.json](natlife/results/live_procedure_semantics_2026_12_29.json)。该路径不连接或控制现实设备，也不解决隐式任务、并发冲突与结果合并。

> **2026-12-29 意愿归属进展** · 最新整仓回归 **2320 passed、3 skipped、1 deselected、1 warning、10352 subtests passed**（616.23 秒），角色、阶段观感与意愿相关定向回归 **211 passed**。新增 [N1_VOLITION_ATTRIBUTION.md](N1_VOLITION_ATTRIBUTION.md) 与 `volition_attribution.py`：普通请求分别保存请求者、被要求的执行者、动作与执行者自己的动机。“我想让阿澈帮我拿包”只建立请求，不推出阿澈愿意或已经做；明确“不是阿澈自己想”会否定主动愿望但保留请求归属，反序句同样成立。追问可分别回答谁提出请求、谁执行以及执行者是否愿意；主动机未说明时保持未知。真实 18301 临时会话已验证原句、反序句和普通请求，全部 `executed=false`、`recorded=false`。证据见 [live_volition_attribution_2026_12_29.json](natlife/results/live_volition_attribution_2026_12_29.json)。该层不替代角色系统，也不解决复杂胁迫、承诺、多人协商与实际执行。

> **2026-12-29 训练数据与监测进展** · 最新整仓回归 **2324 passed、3 skipped、1 deselected、1 warning、10352 subtests passed**（687.38 秒）。`broad110` 已从本机被忽略的教师凭据恢复入口启动，区间 54,000–65,999，模型 `deepseek-v4.1-flash-1214`，三并发、每批上限 20,000,000 token、全局硬上限 4,999,999,999 token；`listen110` 序号 9,600–10,799 已结束，2,432 个请求有 2,400 个有效。`program110` 序号 1000–1199 已结束，两段离线 Pyodide／WASM 验收分别接受 19/100 与 22/100，合计 41/200；最终 `code5` 合并历史三批和这两段，接受 72 道、58 训练、14 开发、重叠／去重拒绝 0，hash `220e7718ed008ca95f89ae37e826857a47d72b33de79cc1a4fae947cdfc5ba0b`。公开训练入口已支持 `--code-archive code5`；真实 tokenizer 预览为 497 道训练题、218 个代码批次重复 9 次共 1,962 代码步、0 长样本跳过加 5,854 回放共 7,816 步，尚未启动训练。`joint_status.py` 与 [studio400code 3200 步报告](natlife/results/train_status_studio400code_3200.json) 保留；3200 步代码训练损失四段 1.19467→0.46921→0.14907→0.06190 只说明固定训练题高度拟合，不能计作独立编程，语言损失维持约 2.37–2.45。`studio400code` 继续运行；broad110 尚未完成或冻结，不把未结算请求、生成统计或训练损失计为能力提升。教师历史总账启动时约 94,196,948 token，原始数据留在本机，密钥未进入 Git。

> **2026-12-29 listen110 实际训练分支** · `listen110` 封闭教师视图为训练 744 对、开发 75、测试 92，关键监督 2,570、保留表面 934，视图 hash `04e52659a7be60bab4071c910389a86f530c15a6c1518a4ac9e5dfa7234e9432`，聚合见 [listening110_teacher.json](natlife/results/listening110_teacher.json)。正确使用 `--corpus 27138` 训练 `n1_listen_listen110new.pt` 3,900 步、宽度 32、关系链接预热 1,600 步，最终损失 0.07876、报告参数 289,788，权重 SHA 与报告一致；遗漏 corpus 的旧数据对照不算候选。同作者编写对照上，新头事件 57/96（旧 24）、纠正 20/24（旧 9）、撤回 24/24、空 24/24、无关 21/24（旧 22）；自然开发 150 标签通过 121、双方 52 对，但投入／感受组普通头未覆盖。从头头因无关拒答回退 1 不作为首选；随后从 `balanced` 续训 `n1_listen_listen110pa.pt` 2,200 步，报告参数 237,009，权重 SHA 与报告一致。对照为事件 43/96（父 24）、纠正 17/24（父 9）、撤回 24/24、空 24/24、无关 22/24（与父相同），自然开发 118/150、双方 49 对；未观察到这些作者组回退，故设为下一轮联合／floor 优先父候选，但尚未接入线上分层状态机，也不在本轮替换默认权重。设计与边界见 [N1_LISTEN110.md](N1_LISTEN110.md)。

> **2026-12-28 复测入口** · 当前聊天入口为 [18300](http://127.0.0.1:18300/)，它的隔离复测入口是 [18300?transient](http://127.0.0.1:18300/?transient)。18296 保留为未启用 `n1_trace_context_a` 的对照。18300 显式载入 `n1_trace_context_a` 与 `n1_role_focus_m`、`n1_stage_view_u`、`n1_food_span_c`、`n1_referent_share`、`n1_program_sketch_factors`、`statement_source_observedc` 与 `n1_place_surveyc`。转述主体、替人请求和逐人追问见 [STAGE_RELATION.md](STAGE_RELATION.md)，入门程序入口与边界见 [PROGRAM_ENTRY.md](PROGRAM_ENTRY.md)。公开仓库未包含个人档案、原始私聊、教师密钥或权重。

> 前一轮整仓 Python 回归为 **2269 passed、3 skipped、1 deselected、1 warning、10352 subtests passed**，`python -B -u -m natlife.dialogue_chain --foreground-slots 1 --tag candidate` 为 **57/57、15/15 组完整**；本轮相关定向回归为 **54 passed**。被排除的 1 项是 `test_standalone_ui.py::test_ui_missing_friendly_page_and_disabled`：工作区在测试期间已生成真实的 `galaxy_ui/build/web`，与测试假定没有 UI 构建产物的环境条件冲突，和本轮 N1 改动无关。持续思考已与发言解耦，真实网页在无新输入时继续产生独立 awareness，显示模型自选的 `low/normal/deep` 档位与轮换的可核验活动摘要；相同问法的新会话在此前固定路由上出现 4 种表层表达。显式偏好可写入、改正和回查；反事实自我设想与“尝试拆解理解一下”的连续追问验证通过，只做语义理解与诚实澄清，不强制附加人设，也不再误落到口味问题。当前网页实测已通过逐人追问、饭菜经历与跨 0/2/4 天三种写法的习惯区分、位置传闻与亲眼核实、倾听静默和入门程序边界。静置主动发言曾在没有新输入 13.27 秒后产生 `voluntary=true` 的消息。`她说他想吃锅贴，但我只是替她要一口` 继续保存两个事实；`n1_stage_view_u` 能回答“她本人意愿未知”“他本人想吃”“第三个人没有依据”，允许同一幕的复合句保存三名主体的转述/替人请求，并能在真实网页中完整处理未见食物“三明治、芝士、披萨、鱼丸、虾滑”。食物跨度 `n1_food_span_c` 的原 200 条留出为 200/200，人工 7 条为 7/7；这仍只覆盖短句和有限改写。开放容器多跳、高难独立编程和自我意识尚未达标，目标继续保持 active。跨层忘记也覆盖显式偏好，“我喜欢香菜”后说“把香菜忘掉”会清除该偏好且保留其它偏好，随后查询香菜返回无可靠喜好记录。自然语言撤回“把牛肉面那几次都忘掉”或“我说错了，我从来没吃过牛肉面”会删除对应情节行和派生的习惯模式，真实网页确认移除 3 条情节与 1 个习惯后，再问习惯只返回记录不足，不再恢复牛肉面。习惯问句头会把“我最常吃的是什么”“我平时通常吃什么”映射到结构化习惯查询，隔日重复三次后真实网页返回“几次提到的都是牛肉面”、`habit=true` 并保留三轮来源。新增嵌套指代头会区分“小明说小红觉得小刚会迟到”中的观点层与补充事实，首轮不把推测当事实，追问“他自己是谁”时返回小明与小刚的歧义候选。显式对比纠错“昨天不是吃了锅贴，是吃了饺子”会替换同日旧事实，后续“我昨天吃的什么”从新事件回答饺子并保留更正轮来源。默认无角色语义头现在覆盖负面口味/颜色偏好、审美判断、自我愿望、自我评价与真实能力边界；短时计划记忆可保存“晚上打算喝粥”并在“晚饭呢”“我晚饭打算喝什么”上按来源回查，也能取消和跨日失效。随后对最近网页日志的回归修复已上线：定义问句不再误落到兴趣，反事实自我设想只澄清语义，触摸、调侃、做爱/交配等词不再被误写成长期经历或恋爱；默认非角色语音改为可核验的语义澄清，覆盖兴趣、口味、颜色、动物、音乐、亲密态度和当前状态，明确角色扮演仍保留角色内表达。真实网页同一问题四次出现三种表层表达。关闭发言后 15 秒仍输出 4 次独立 awareness，未强制抢话。本轮相关回归 68 项通过，其中探针测试另含 386 个子测试；语义与小语音头提交为 4977d20，后续默认语音外推修复见本轮新提交。

> **2026-12-28 长任务状态** · `studio384` 已在 **4240/5757** 的安全断点暂停，续训文件为 `natlife/adapters/studio384.resume.pt`，其余 `studio384` 推荐评测与门控尚未执行。为消除两个大模型争用，先运行 `studio400code`：父 `studio304`、秩 400、总 7,879 步，其中 25 道 `code4` 训练题重复 81 次共 2,025 代码步，另配 5,854 步广域回放，使用八线程最优吞吐。`studio304` 在 `code4` 的 6 道留出题上为 **0/6 通过、0/6 可解析**，规范报告为 [code_eval_code4_base304.json](natlife/results/code_eval_code4_base304.json)。`broad109` 已完成 42000–53999 全部区间并冻结为 `wave109`，接受 11,969 个唯一序号，公开汇总见 [breadth_wave109.json](natlife/results/breadth_wave109.json)；`studio400code` 已超过 2200/7879 步并持续运行，尚未执行最终代码与回放评测。默认非角色语音去固定人设证据见 [N1_DEFAULT_SEMANTIC_VOICE.md](N1_DEFAULT_SEMANTIC_VOICE.md)。

> **2026-12-26 最新接手入口 · [完整目标、实测差距与分阶段计划](HANDOVER_PLAN.md)**
> [安静、倾听与开口实验](N1_VOICE_SCOPE.md)能区分部分双重否定，旧短语和名字识别有回退，未替换默认配置。
> [联合蒸馏与跨日学习](ADHARA_BREADTH.md)更新见[秩 256 回放与新训练](ADHARA_INTERVENTION.md)。秩 288 多次访问的临时权重回忆 39/120，成对双对 11/60。短事件双对仍为 0/54。[秩 304 课程](STORY_WRITE.md)正在训练。
> [短期关系图与多来源网页实测](EPISODE_GRAPH.md)新输入 55/59。[撤回与引用](NATIVE_PATTERN.md)有改进但竞争线索回退，实验版未设为默认。试聊见[短追问与已送达消息](N1_TURN_LINK.md)，[隔离试验页](http://127.0.0.1:18288/?transient)。暂停发言和食物指代尚有失败。
> [Adhara2 秩 208 联合训练与对照](ADHARA_JOINT.md)在合成材料提供线索时有进步。裸权重恢复、开放语义与编程仍未通过。
> 前一版试聊见[小猫主动续说与线索](N1_ROLE_FOLLOW.md)，[本机入口](http://127.0.0.1:18283/)。
>
> 前版试聊见[角色场景、情绪与多来源回查](N1_WORD_SHARING.md)，上版见[说话节奏、回应长短和回查](N1_WORD_ADJUSTMENT.md)。原生基座实验见[支持证据与实际写入](ADHARA_NATIVE_SPAN.md)，编程见[可选操作与独立完成率](N1_PROGRAM_DEFAULT.md)。
>
> 上一版见[复合请求与否定范围](N1_WORD_CONTRAST.md)和[角色动作方向](N1_WORD_GESTURE.md)。离线研究见[撤回范围与内容核对](ADHARA_NATIVE_COUPLED.md)。
>
> 此前见[引语与角色互动](N1_WORD_EXCHANGE.md)、[原生记忆跨话题读写](ADHARA_NATIVE_TELLING.md)及[程序操作迁移](N1_PROGRAM_FOLD.md)。
>
> 最新验证见[称呼、实际动作和省略追问](N1_WORD_USE.md)、[跨日巩固](ADHARA_NATIVE_VISIT.md)、[替代线索](ADHARA_NATIVE_METRIC.md)和[图算法迁移](N1_PROGRAM_SHIFT.md)。
>
> 主任务已恢复，尚未整体验收。先看[短时写入、巩固和遗忘](ADHARA_NATIVE_PLASTIC.md)、[事实核验与改口](ADHARA_NATIVE_EVIDENCE.md)、[配对训练与异作者迁移](N1_PROGRAM_PAIRED.md)及[短时线索和感受变化](N1_MOMENTS.md)、[原生记忆 v6](ADHARA_NATIVE_ALIGNMENT.md)和[程序约束跨算法迁移](N1_PROGRAM_GENERAL.md)。新增[自我指代、感受与多条依据](N1_RELATIONSHIPS.md)、[听懂、选择和实际执行](N1_CHOICES.md)、[跨日经验与选择](N1_INTERACTION.md)、[原生权重写入](ADHARA_NATIVE_TRACE.md)、[理解、选择和用意](N1_PURPOSE.md)、[经历核验](N1_OCCASION_VERIFY.md)和[编程迁移诊断](N1_PROGRAM_BINDER.md)。先读[持续关注与主动发言](N1_IMPULSE.md)、[多线索经历回忆](N1_OCCASIONS.md)和计划，再按需查历史记录。本机未提交改动、权重和后台评测请另查 `natlife/adapters/RESUME_ON_HOST.md`，该文件不进公开仓库。

| 接手时先确认 | 当前结论 |
| --- | --- |
| [新版 N1 试聊页](http://127.0.0.1:18280/) | 18270 留作对照，18081 是独立的 API 路径。历史版本端口需运行前确认 |
| 首要研究问题 | 第一个回忆入口失效后，模型能否自主换线索，找回同一件事，核对其他解释，必要时再主动补答 |
| 秩 192 | 本机已从恢复点完成导出。只读原生权重时，熟悉问法 9/72、新问法 0/72，两边都答对 0/72 对。未替换现用模型 |
| 独立编程 | 固定高难排除已教学结构后仍为 0/20，目标至少 18/20 |
| 恢复顺序 | 先查已有结果与失败对话，再串联自然语言、短时专注、多入口回忆、长期权重与实际行动。按 [AGENTS.md](AGENTS.md) 验收 |

## 历史记录

以下各段中的“当前”“新版”和端口均指各自记录当时的状态。若与新计划有出入，优先核实运行进程、模型指纹和最新实测。

> 2026-12-23 · [现用聊天页](http://127.0.0.1:18189/) · [情绪、说话人与时机](N1_EXPERIENCE_SPEAKERS.md) · [秩 176 对照](ADHARA_CUES.md#成对学习后的迁移) · [逐词编程](N1_ORDER_PROGRAM.md#逐词生成程序)。N1 网页已做 93 轮隔离试聊和 31 项 DirectML 前向对照。Adhara2 长历史筛选后 252/288，另一批改写问题有依据且答对 176/300，缺少材料时比前版更易猜测。高难新结构独立完成 0/20。未把实验学生替换到网页。

> 2026-12-23 · [同一条线索中的人物与地点、剧情决定和多日反馈](N1_MULTIPLE_READS.md) · [本机试聊](http://127.0.0.1:18183/)。转述可以保留说话人和修订来源。人物换问法回放 113/144。退出角色后偶尔冒出旧名字，情绪变化和开放建议仍不稳定。

> 2026-12-23 · [Adhara2 秩 160 的阅读与证据对照](ADHARA_CUES.md#阅读追问和证据变化)。516 段留出对话中 239 段全部精确命中。另测仅替换事实的 80 组时，仅 2 组全部通过。自由聊天仍会弄错说话人和更正后的地点，未替换聊天服务。

> 2026-12-23 · [多日体验、情绪与建议的权重对照](N1_OUTCOME.md) · [本机实验页](http://127.0.0.1:18179/)。浏览器验证三日重载、反向反馈和移除权重。普通表达下不提供选项时找全来源并选对 54/128，间接表达 0/128。开放语义、角色和编程仍未达标。

> 2026-12-23 · [观点、核实、任务约束与多来源检索](N1_EVIDENCE.md) · [本机实验页](http://127.0.0.1:18178/)。新问法下地点与观点严格通过 239/336。17 项 DirectML 前向一致。角色中途变化、口语情绪、实际建议和独立编程仍有缺口。

> 2026-12-22 · [自主调节、无外部线索联想与公开核验](N1_AUTONOMY.md) · [本机试聊](http://127.0.0.1:18168/)。调节与主动发言分开。空闲能联想，有任务能深入回忆。DirectML 八个模块通过。开放语义、并发打断和跨算法编程仍需验证与改进。

> 2026-12-22 · [持续回忆与自主补答](N1_REACTIVATION.md) · [本机试聊](http://127.0.0.1:18165/)。高强度读取可在同一问题后重建多跳来历。跨日积累、普通检索、沉默与打断已做对照。[跨算法迁移](N1_TRANSFER_CODE.md)固定高难仍为 0/20。开放语义、情绪和独立编程未达标。

> 2026-12-22 · [持续回顾与逐次学习](N1_INCREMENTAL.md) · [本机实验](http://127.0.0.1:18160/)。支持独立调整回顾强度和主动发言。120 个合成概念通过跨进程、去原始事件及权重干预。开放语义和独立编程仍未达标。

> 2026-12-22 · [跨日概念权重、来源和遗忘验证](N1_RETENTION.md) · [本机实验页](http://127.0.0.1:18157/)。三个日期的相同线索可形成可变权重。已做原记录移除、参数替换和独立对话测试。开放语义、情感及独立编程仍在验证。

> 2026-12-21 · [N1 跨日经验、并行来源、短时专注和本地聊天测试](N1_GROWTH.md)。实验服务 18146，个人档案与原始日志仅保存在本机。

> 2026-12-21 · [N1 程序扩容与重合审计](CODE_JUDGE.md)。最大实验 1,485 个程序、610.87 万个可训练参数。熟悉程序的独立改写 11/64。两版各有一道高难题通过小样例，均与训练实现重合，独立得分仍为 0/20。

> 2026-12-21 · [N1 身份与主动续发](N1_CAST.md) · [本机试聊](http://127.0.0.1:18123/)。角色状态 142/148，完整身份对话 12/20。故事能主动续发并接受打断，普通对话事实追问仍为 1/29。

> 2026-12-21 · [N1 程序规划与选稿](CODE_JUDGE.md)。训练扩至 1,025 个程序。同类组合 138/144，独立高难 0/20，选稿后仍为 0/20。

> 2026-12-21 · [发言时机和片段记忆实验](N1_TURNS.md) · [本机试聊](http://127.0.0.1:18108/)。可在同一会话自主续发、暂停、听完再回应。发言时机 68/68，真实事实追问仍仅 1/29，独立句式 82/112。

> 2026-12-21 · [操作经验更新与自然对话盲测](N1_EXPERIENCE.md) · [本机新版](http://127.0.0.1:18100/)。模拟设备通过回执学习读数可信度，可选择保存在当前浏览器。独立日常对话的事实追问只命中 1/29。

> 2026-12-21 · [N1 代码课程复测](CODE_JUDGE.md)。训练扩至 994 个程序，同类组合 139/144，独立高难 0/20。新权重留作对照，未切换对话模型。

> 2026-12-21 · [主动对话与模拟设备](N1_INITIATIVE.md) · [本机主动聊天](http://127.0.0.1:18099/)。单次输入可产生多条主动发言，也可静默。原版与主动版分别记录分数。

> 2026-12-21 · [N1 线索串联](N1_CUE_JOIN.md) · [情绪、当事人和角色](N1_AFFECT.md) · [本机试聊](http://127.0.0.1:18093/)。日历按线索关联同日事件，支持补充同伴或地点、情绪与回忆并行写入、来源跳转。固定检查 49/49，独立改写和多轮意图仍有漏判。

> [N1 连续对话、角色、情绪与会话纠错](N1_CONVERSATION.md) · [本机实验页](http://127.0.0.1:18087/) · 除固定反馈链外，记录了改写迁移、来源、消融和真实浏览器复测。软件中的自我状态不能证明主观意识。

> [N1 日期记忆与线索回忆](N1_TIME_MEMORY.md) · [本机 N1 实验页](http://127.0.0.1:18085/) · 含模拟 32 日流、来源核对和 DirectML 复测。实验页与 18082 聊天页分开。

> [N1 基模训练、计划与复现](N1_BASE_TRAINING.md) · [高难代码判题](CODE_JUDGE.md) · N1 实验权重和网页 Galaxy 仍分别验证。

> [认知运行架构评估与实测](COGNITIVE_RUNTIME.md) · 空闲回顾支持记录回查，偏好按对象和时间更新。

> [情感追问与角色连续性实测](RELATION_CHECK.md) · 网页增加 companion52、beat44、reaction48 三个按需加载的适配器。旧版验证数字保留作对照。

> 对话更新见 [多轮实测](DIALOGUE_CHECK.md)。网页按需加载 repair44、repair52、python40，完整训练还用到中间权重 repair48。下文旧版数据保留作对照。

> [新版网页说明与复测](WEB_LIFE.md) · [打开本机聊天](http://127.0.0.1:18082/)。网页已接入分层记忆、空闲整理、个人技能、习惯、并行生成、日常对话和戏剧角色。109 项测试通过，四分支 API 的 24 项发布检查仍通过。下文保留各阶段的对照记录。

本机 18081 运行原 API，18082 运行新网页。首次部署还要准备 conversation40 和 scenes44，训练命令见上方说明。个人数据在被 Git 忽略的 natlife/adapters/web_life 下。不要将隔离验收得到的派单权重复制到个人档案。仍需改善开放问答、长剧情、指代和对人物动机的跟踪。

> 更新后的[自定义角色](PERSONA_ACCEPTANCE.md)使用第四个适配器 roles36。[网页入口](http://127.0.0.1:18082/)支持角色延续、切换及退出。完整回归见 [role_upgrade](natlife/results/release_role_upgrade.json)。100 项测试和 24 项本地检查通过。此前三分支数据保留作对照。

2026-12-20 ｜ 工作区 `I:\AI-new-Fram` · [GitHub main](https://github.com/Genhutao/Natlife) · [训练与复现](GALAXY_RUN.md) · [结果与限制](GALAXY_VALIDATION.md)

## 当前研究目标尚在进行

多轮交付按 [AGENTS.md](AGENTS.md) 逐段实测。当前 9 组 32 轮，116 项测试。先核对 [最新测试和反例](DIALOGUE_CHECK.md)，不能沿用旧的通过状态宣称全部目标实现。高难独立编程两组共 0/20，仍未达到 90% 目标。继续保留未见题、程序执行反例、训练数据隔离和对话复核。自我状态、情绪回路、长时线索归类和具身多专家协同仍是研究目标。

## 当前可运行版本

```powershell
Set-Location -LiteralPath 'I:\AI-new-Fram'
python -m natlife.verify_release role_upgrade
python -m natlife.galaxy_runtime
```

默认组合为 galaxy24、social_balanced、skills36 和 roles36。项目名与模型默认身份仍为 Galaxy v0.1，文件名中的数字表示秩。旧 v0.1、v0.2 和 roleplay 仅作为对照。早期 19 份中间权重已归档到本机 `natlife/adapters/archive_20261220`，原始 02:50 交接记录备份在 `.tools/HANDOVER_0250.md`。当前组合的各代父权重和用于复核的实验副本需保留。原始基座、适配器、个人反馈与密钥不进 Git。

从现有自研 Adhara2 0.3B 冻结权重重训，未找到更大可直接加载的自研基座。本轮数据含 40 个项目、改写、多轮、角色、情绪、常识、计算、澄清、诚实与冲突核验。混合集 657 行，各阶段完整输入去重后 1,587 条。主能力分支覆盖 220 个模块，可训练参数从 v0.2 的 9.53M 增至 21.44M。

## 验收与使用边界

- 100 项测试通过，含冻结权重。24 个本机发布检查全过。当前证据见 [发布组合](natlife/results/release_final36.json)、[上下文](CONTEXT_ACCEPTANCE.md)、[人格](PERSONA_ACCEPTANCE.md)。
- 片状记忆在星桥 24 轮、云桥 48 轮均全召回。脚本预先写入结构化事实。普通聊天用 `/remember 名称 内容` 写入，同名替换。当前会话关闭后不会持久保留这些项目。
- 人格 25/25，情境 8/8，真实模型常规题 25/26，迁移 29/32，新题 16/20。独立成对题经人工复核为 4/10 对。优先继续研究方向颠倒、给定信息利用、简单算术和核验质量。保留失败样例，避免把原题放进训练。R1 大规模预训练和通用可靠性、R3 真实设备专家分页与能耗尚未达成。
- `/task` 自主选择连续思考、执行、并行或结束，`/stop` 中止。默认执行限本地生成。空闲时回顾任务并产生联想，`/ideas` 查看。记录见 [异步测试](natlife/results/async_galaxy24.json)。
- 短任务或 `/practice` 后用 `/fix` 和 `/ok` 核验。空闲训练在个人目录独立进行，设有留出、通用对照和试用回滚。已验证模拟规则的同类迁移，[秩 36 升至 40](natlife/results/experience_skills36.json)，重载后新作品派单从 0/8 至 8/8。无证据表明未获反馈时能自动辨别任意错误。一个档案目录只允许一个写进程。
- 默认推理和训练用 CPU。RX 5500 XT 的 DirectML 原生三分支数值对照，以及 Vulkan 外部 4B 教师的两套上下文和人格对照均已运行。不要把外部教师成绩算入 Galaxy。

## 工程注意事项

Adhara2 子模块与 `external/adhara2_hf_artifacts/hf_soul_full` 本地基座需分别准备。多轮编码末尾只去掉 EOS，不重复添加 AI_ID。计算 loss 时移位一位并遮蔽 prompt。旧低秩合并要考虑极窄层的 SVD 实际秩。升级系统提示需同步重测各基线。数据和模型的文件散列由验证器校对。训练和 GPU 验证请按 [手册](GALAXY_RUN.md) 指定的依赖环境执行。


> 参数晋升改为离线门控决定：`studio320` 虽有 8 项熟悉记忆进步，但触发 7 项泛化/删除/跨日护栏，已被正式拒绝；当前选定 Adhara 候选保持 `studio304`，由 `natlife/selected_models.json` 持久登记；后续候选必须相对它通过门控。后台候选：`studio384`（秩 384、220 模块、228,710,400 可训练参数）已从 `studio320` 启动 5757 步训练，使用 9824 段扩展教师窗口；完成前不计入成果。当前聊天服务继续使用已验证的 N1 多专家，不替换为未通过联合/跨日评估的 Adhara 候选。
