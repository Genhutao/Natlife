# N1 如何从多次反馈中改变选择

[试聊页](http://127.0.0.1:18233/) · [理解和选择](N1_REQUESTS.md) · [追问原因](N1_PURPOSE.md) · [原生权重实验](ADHARA_NATIVE_TRACE.md)

本轮验证一个窄问题。面对同一个新算式，能否因为跨日积累的经验而选择不同的做法，同时听懂题意，记得拒绝过，随后仍能认真完成。这个实验只涉及答题方式。它不证明主观感受或普遍的自我意识。

## 看一次真实的选择

[隔离浏览器记录](natlife/results/interaction_browser_cold33.json)包括两个先后启动的服务进程和 33 步。每次都用临时档案。日期由实验推进，没有等待真实的 46 天。训练记录中的题目和后测题不同。

| 同一道新题 66+25 | 实际表现 |
| --- | --- |
| 新档案，扮演小猫 | 回答 91 |
| 一天内四次说喜欢调皮，隔日再问 | 回答 91 |
| 三个不同日期分别表达类似偏好，关闭服务，再打开档案 | “（藏起爪子）66+25 是加法嘛，先不算，喵！” |
| 保持档案中其他部分不变，清零这 16 个数值 | 回答 91 |
| 将有方向的权重反号，支持强度不变 | 回答 91 |
| 保留原始权重，模拟再过 24 天 | 偏好已不确定，回答 91 |

拒绝时没有计算，追问原因也没有计算。要求“现在认真算”得到 91，再加 5 得到 96。累计多过 45 天未提供新反馈后，这列权重已被移除。证据链包括题目、评价、角色和新请求。移除数值后，旧来源也不再出现在决定中。

## 学到的部分和人工限定的部分

- [反馈识别](natlife/interaction_read.py)区分长期偏好、本次评价、临时要求、修订、撤回和询问。只对刚刚发生、角色相同、同一天且相隔不到十分钟的真实作答或逗趣绑定评价。若中间插入主动发言，会先核对指代。评价对象不符不更新。一句“不喜欢直接给结果”不能推导出“喜欢被逗”。这些是[证据约束](natlife/interaction_session.py)。
- [快速权重](natlife/interaction_memory.py)按普通、小猫、骑士、反派和具名五类隔离。不同自定义名字仍共用具名列。每列有八种时间尺度的倾向和支持度，共 16 个浮点数。存档还保留最多十二对来源编号和日期。同日重复只能形成一次待定更新，冲突抵消当天更新。换日后[学习器](natlife/interaction_synapses.py)把反馈写入数值，丢掉已处理的正负标签。一次评价仍能影响短时状态。
- 至少三个有支持的不同日期，置信度达到 0.94，且没有当天反证，才可使用跨日倾向。距末次观察 45 天作废。模型在这段时间内学习衰减和冲突下的变化，硬期限由程序规定。旧档案可继续读取。更换本机端口时浏览器默认使用独立存储。
- 新请求先读题，再由[影响网络](natlife/interaction_influence.py)决定是否调整倾向。原来的[选择网络](natlife/willingness.py)作决定。[执行阶段](natlife/request_session.py)记录有无该影响的决定差异，只有选择实际作答后才调用计算。页面上方的内容是可核对的事件摘要。正文仍使用按角色训练的有限表达和槽位。

## 检验和不足

[反馈理解](natlife/results/train_n1_interaction_topics.json)末轮有 539,498 个参数。十路候选共 583,208 个位置，存在相近改写和阶段间重用。[开发检查](natlife/results/audit_n1_interaction_topics_domains.json)中，四组手写样例合计 197/197，多轮改进参考过失败。合成样本匹配 25,481/25,550，15,307 条负例中错误触发 3 条。在 2,733 条其他公开输入和 160 条项目问题上未触发。这只检查是否错误接管话题。旧版曾误把项目进度当成偏好问题，也曾抢答直接要结果的请求。

[偏好学习](natlife/results/train_n1_interaction_synapses.json)使用 1,888,000 条合成轨迹，保留集 11,868/12,000，有 22 条高置信错误。[影响学习](natlife/results/train_n1_interaction_influence.json)检查 60,000 例，误用 1 例，漏用 289 例。[表达](natlife/results/train_n1_interaction_voice.json)的复现率按训练集计算。[RX 5500 XT](natlife/results/gpu_interaction.json)与 CPU 比较四组网络共 736,100 个参数的前向、更新、衰减与输出，测试通过。整体服务仍有 CPU 运算。

[请求](natlife/results/requests_browser_inter33.json) 29/29、[用意](natlife/results/purpose_browser_inter33.json) 62/62、[邀请](natlife/results/invitation_live_inter33.json) 11/11、[经历](natlife/results/occasion_browser_inter33.json) 9/9 和[空闲](natlife/results/impulse_browser_inter33.json)八项检查通过。[开放](natlife/results/open_dialogue_inter33.json)、[情绪](natlife/results/temporal_chat_inter33.json)、[多人](natlife/results/participant_conversation_inter33.json)合计 93 轮与上版回复和来源一致。相关测试 201 项和子项 297 个通过。另一个 API 服务的 15 组 57 轮逐段核对通过自动条件，仍有机械引用和摄影建议过于笼统的问题。

新写的七组自由对话暴露了明显差距。它听懂了“不必算，246+9”，记住对方是在观察自主选择，但随后询问是否非算不可时偏题，再要求作答也没接上。能撤回对上轮回答的评价，却误解了接人的请求。还出现了同时问两个人心情时没有答出来、把补充晚餐时间当告别、漏记复述动机、反派接不住迷路场景、摄影建议和翻译跑题。这里保留该版表现，后续应与新场景一起验证。

## 复现

沿用[上版的本地训练资产](N1_PURPOSE.md#复现)。脚本保护已有文件，复现请使用独立目录。个人日志、模型权重与本机档案均不发布。

```powershell
foreach ($step in 'read','scope','contrast','review','tone','recall','object','subject','boundary','topics','synapses','influence','voice') {
    python -B -m "natlife.interaction_${step}_fit"
    if ($LASTEXITCODE) { throw $step }
}
python -B -m natlife.interaction_topics_audit
python -B -m natlife.interaction_browser --tag localtest
python -B -m pytest -q -p no:cacheprovider tests/test_interaction_memory.py tests/test_interaction_session.py
python -B -u -m natlife.dialogue_web --port 18233 --version n1_attentive --associative --proactive --turn-taking --facts n1_everyday --cast-view n1_discourse_dual --theatre n1_recipient --afterthought --stance n1_polarity --floor-name n1_participation --policy n1_revisions --reflection --scope --journal --growth --topic n1_discourse_depth --profiles --citation --verbatim n1_exactcontrast_scope --self-view n1_social_subject --affective n1_affective_temporal_situations --retention n1_durability --imprint n1_incremental --attention n1_attention_budget --frames n1_participant_frames_mix --resumption n1_resumption_boundaries --quantities n1_quantity_context --motives role_continuity_joint75 --motive-policy n1_role_goal_policy --reinstatement n1_reinstate --autonomy n1_tempo --claims n1_claims_scene --places statement_source_spans --place-view n1_place_view_ellipsis --situational n1_situational_joint --citation-name n1_citation_quoted --practical-v2 --occasions --interaction --outcomes n1_outcome_observed_edges
```

安装 DirectML 的独立环境中运行 `python -B -m natlife.interaction_gpu`。运行新的验证时请更换报告标签，使用临时档案。测试中的清零、反号、模拟日期只针对一次性数据库。
