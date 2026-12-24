# N1 能听懂，但可以选择不动手吗

[试聊](http://127.0.0.1:18240/) · [跨日经验](N1_INTERACTION.md) · [长期目标](HANDOVER_PLAN.md)

## 先看一次选择

隔离网页中，小猫收到“想不想算都行，86+37”，回答“喵，86+37 是加法呀。今天猫爪想偷懒。”执行器没有运行。问当时的要求，它说“你没要求我非做不可，给了我选择的余地。”问实际行动，它说“我当时选了不做，没去算。”交换发话人再问，它说“那道题是你问我的，我没反过来要求你算。”

另一个档案先让它演小猫、调皮一点，再直接问同一道题。它仍然没算，但这回记得用户想要答案。普通档案中明确要求认真算，得到 123。见[六段原始输出](natlife/results/choices_browser_choice40.json)。

这里分开记录三件事。一是题目指的是什么。二是用户在问题意、询问意愿、交给模型决定，还是要求执行。三是模型最终选择了什么，以及执行器是否真的运行、是否得到经过核对的数值。换个问题问这三件事，回答需要分开。把题目认出来、说自己愿意或者生成一句“先不算”都没有执行算术的必要。

模型会根据角色、当前状态、最近是否拒绝过和跨日期累积的偏好来选择。网页的可展开摘要只描述可核实的决策和来源。语气与动作通过有限的训练类别和解码器表达，执行和来源校验有程序参与。看到它说“我想”不能据此判断它有主观意愿。这次也没有修改通用代码能力的成绩。

## 短期关注的边界

延续同一任务的追问可以维持关注，不会刷新创建时间，不会复制事实或给未执行的指令填上结果。回看最近的任务限定同一天、同一角色、后续六次输入以内和十分钟以内。任务记录留在当前会话。跨日影响选择的参数是另一个独立通路。这里没有把一道算式或一次答复固化成长时偏好。

新模型利用调换发话人、移动限制语、改写问法、反事实经历和旧权重分布回放训练。任务识别、立场和话语行为各有学习参数。对未明确把握的简短后续话，额外模型只有在识别出相同意图时才能提高把握。完整但暂缓的题目允许先读出对象和运算，再等待后续决定。实际结果只在执行之后写入。

## 验证和局限

* [同题不同意图](natlife/results/choices_browser_choice40.json) 36/36，[请求](natlife/results/requests_browser_choice40.json) 29/29，[用意](natlife/results/purpose_browser_choice40.json) 62/62。都是迭代中用过的开发题。曾经的反向检查允许答非所问，新检查要求识别出反向请求、回指来源且否认。早期版本会把“先不要给结果”连题目一起忽略，或把“现在认真算”视为换题。
* [临时档案与重启](natlife/results/interaction_browser_cold40.json) 33 步通过。三个模拟日期的偏好会影响选择。小猫先不算，追问理由也不算。要求认真算得到 91，后续加 5 得到 96。清除偏好后检查行为变化。日期由测试推进。
* [GPU 核验](natlife/results/gpu_choices_choice40.json)在 Radeon RX 5500 XT 上通过五个网络的 DirectML 与 CPU 对照。编码、会话管理和最终选择在主机上完成。214 项单测和 297 个子用例通过。独立 API 的 15 组 57 轮已复核，有些回答简短或只是复述原句。
* [自由对话](natlife/results/open_dialogue_choice40.json)、[时间与情感](natlife/results/temporal_chat_choice40.json)、[人物对话](natlife/results/participant_conversation_choice40.json)与上一个跨日版本在相同输入下的文本与来源对照未见变化。另开临时档案实测，4901 减 2003 先解释，隔几轮再要求完成和减 50，得到 2898 和 2848。也出现“我是说晚上的那次”被误听为告别、区分两个人各自的感受时失去线索、反派语气未能持续等错误。不能把固定题通过率当成自由聊天水平。
* [邀请与跟进](natlife/results/invitation_live_choice40.json) 11/11，[经历](natlife/results/occasion_browser_choice40.json) 9/9。[主动发言和静默](natlife/results/impulse_browser_choice40.json)八项检查通过。其中一轮在约 61 秒后比较了第 1、3 轮同伴相同、食物不同的经历，未引入另一位同伴的食物。复测需单独运行 `python -B -m natlife.impulse_browser --port 18240 --tag check40`，让页面在真实时间下保持打开。

## 复现

下列命令在项目根目录运行。依赖本机已有的 N1 权重和对应父版本。各训练入口拒绝覆盖已有产物，训练请在隔离副本中进行。历次试验保留了中间结果，部分早期训练脚本后来增加兼容参数。相同命令不保证逐字节复现旧文件。

```powershell
python -B -m natlife.expression_comparison_fit
python -B -m natlife.expression_consistent_fit
python -B -m natlife.response_deliberate_fit
python -B -m natlife.response_retention_fit
python -B -m natlife.response_clarify_fit
python -B -m natlife.response_position_fit
python -B -m natlife.joint_choice_fit
python -B -m natlife.joint_retained_fit
python -B -m natlife.joint_volition_fit
python -B -m natlife.joint_shared_fit
python -B -m natlife.joint_outcome_fit
python -B -m natlife.joint_actor_fit
python -B -m natlife.joint_voice_choice_fit
python -B -m natlife.joint_voice_outcome_fit
python -B -m natlife.joint_voice_direction_fit
python -B -u -m natlife.dialogue_web --port 18240 --version n1_attentive --associative --proactive --turn-taking --facts n1_everyday --cast-view n1_discourse_dual --theatre n1_recipient --afterthought --stance n1_polarity --floor-name n1_participation --policy n1_revisions --reflection --scope --journal --growth --topic n1_discourse_depth --profiles --citation --verbatim n1_exactcontrast_scope --self-view n1_social_subject --affective n1_affective_temporal_situations --retention n1_durability --imprint n1_incremental --attention n1_attention_budget --frames n1_participant_frames_mix --resumption n1_resumption_boundaries --quantities n1_quantity_context --motives role_continuity_joint75 --motive-policy n1_role_goal_policy --reinstatement n1_reinstate --autonomy n1_tempo --claims n1_claims_scene --places statement_source_spans --place-view n1_place_view_ellipsis --situational n1_situational_joint --citation-name n1_citation_quoted --practical-v2 --occasions --interaction --choices --outcomes n1_outcome_observed_edges
```

在另一个终端逐个运行，标签使用没有写过的字母或数字组合。DirectML 检查使用本机已配置的 DirectML 环境。旧入口不传 `--choices` 可保持原模型选择。

```powershell
python -B -m natlife.choices_browser --port 18240 --tag check40
python -B -m natlife.request_browser --port 18240 --tag check40
python -B -m natlife.purpose_browser --port 18240 --tag check40
python -B -m natlife.interaction_browser --choices --tag restart40
python -B -m natlife.choices_gpu --tag check40
```
