# N1 能分清是谁在说、喜欢谁吗

[本机试聊](http://127.0.0.1:18245/) · [上一个实验](N1_CHOICES.md) · [长期目标](HANDOVER_PLAN.md)

## 从“自己”开始

上一版把“你爱你自己吗”理解为用户在问恋爱。新版在隔离网页上的连续实测见[十段对话与检查结果](natlife/results/reference_browser_ref45.json)。

| 用户的话 | 页面显示或模型的回应 | 依据 |
| --- | --- | --- |
| 问候后问“你爱你自己吗” | 顶部显示“我理解你在问我怎么看待自己。”回答提到接纳局限，想不明白时能说不知道 | 仅第 2 轮 |
| 先问“你爱我吗”，再说“我问的是你自己” | 把感受对象转回模型自身，接着能回答“为什么”、改写、说短一点 | 纠正时用第 1、2 轮 |
| 接着问“那我呢” | 询问指的是模型对用户，还是用户对自己 | 保留歧义，等待澄清 |
| 两次提到不喜欢自己，换个问题，再问之前说过什么 | 引用两次本人陈述。改口说最近很喜欢自己，再问同一件事就只用新的陈述 | 先用第 1、2 轮，改口后用第 6 轮 |
| 先介绍名字，再改口说是另一人不喜欢自己 | 纠正感受的归属，保留用户原来的名字 | 感受更正不改姓名记录 |

“你喜欢自己做饭吗”和“你喜欢我自己做的饭吗”分别指下厨和食物。转述、要求复述和假设也要分别处理。“别闹了”和“别演了”最初都被当成调整语气，导致下一句仍用反派身份回答。补训后，前者调整语气，后者结束角色。测试还检查了下一次回答的身份和来源。

## 学到了什么

[关系模型](natlife/relationship.py)从当前一句读出话语类型、感受者、对象和倾向。第二个网络把这些信息同上一轮激活的关系结合，选择回答方向和是否引用。比如“自己”可以回指不同人，也可以修饰动作。最后一阶段有 624,885 个可训练参数，用 431,842 个本地合成样本继续训练。[同分布留出检查](natlife/results/train_n1_relationship_activity.json)的九项预测全对 4,097/4,102，达到采用阈值的正类中绑定正确 2,559/2,559。仅对这一批留出样本成立。父权重学习过相似样本，开发题也用来定位过错误。不能据此估计任意聊天的准确率。

[短时证据](natlife/relationship_session.py)保留关系和来源编号。明确追问自己的感受时，可以跨过短暂换题，回查同一日、同一角色下最近六轮且未满四分钟的本人陈述。较新冲突、改口、撤回都会影响可用范围。问句不会延长证据寿命。转述和假设不能用来推断用户一定这么想。面板按选中的语义和来源生成可核查摘要。

[角色](natlife/results/n1_role_entry_intent_train.json)、[语气](natlife/results/train_n1_response_stage.json)和[改题](natlife/results/train_n1_expression_edit_context.json)也做了对照训练。读出算式后可以暂缓、拒绝、回答或澄清。用户先不让算，把 20×3 改成 20÷5，要求在答案上加 5 时，模型指出还没有结果。明确要求计算才得到 4，接着除以 5 得到 0.8。直接从 20×3 的已知结果接着除以 5，则得到 12。

本轮用的是 N1 自研小网络和本地合成语料，没改 Adhara2 主干。回答使用有限的训练类别、角色表达和解码器。证据筛选、算式执行和核验仍有程序参与。能谈论自身状态和根据经验改变行为，不能证明存在主观感受。

## 实测与反例

* [关系与任务](natlife/results/reference_browser_ref45.json) 62/62，[理解和选择](natlife/results/choices_browser_ref45.json) 36/36，[请求](natlife/results/requests_browser_ref45.json) 29/29，[用意](natlife/results/purpose_browser_ref45.json) 62/62，[邀请](natlife/results/invitation_live_ref45.json) 11/11，[经历](natlife/results/occasion_browser_ref45.json) 9/9。复测时使用上一步真实输出，隔离浏览器会话和个人档案。
* [固定位置的活动与主动发言](natlife/results/impulse_browser_ref45.json)八项检查通过。关闭发言的会话仍有 75 次活动更新，要求安静和完成算术的会话均未自行开口。另一个会话约 61 秒后主动比较第 1、3 轮和同一人吃过的炒面与煎饼，排除了第 2 轮另一位同伴的豆花。属于一次真实计时观察。
* [重启与反馈](natlife/results/interaction_browser_cold45.json) 33 步通过。模拟三个不同日期的明确反馈，重启服务后改变选择，清零和反向干预会改变结果。这个实验沿用[跨日学习](N1_INTERACTION.md)，本轮新增的自我评价没有写进长期偏好。
* [GPU](natlife/results/gpu_choices_ref45.json)对照八个网络在 Radeon RX 5500 XT 上的 DirectML 前向与 CPU 决策。最大绝对差约 0.00021，受测离散选择一致。会话状态、编码和执行在主机上。316 项单测、297 个子用例通过。另一路旧 API 的 15 组 57 轮已逐段复核，有时把相关原话直接引作回答。
* [自由对话](natlife/results/open_dialogue_ref45.json)、[多人物](natlife/results/participant_conversation_ref45.json)和[时间情绪](natlife/results/temporal_chat_ref45.json)共 93 轮，相同输入下的文本与来源和上版相同。另开隔离页自由追问，发现把题改过后问“原题是什么”会答成改后题，部分角色切换和代词歧义仍需研究。高难编程的独立新结构成绩仍为 0/20。

## 复现

以下为提交 `e8fd9c7` 使用的入口。在项目根目录运行，需要上版已有的本机权重和依赖。训练生成新文件，建议使用隔离副本。部分早期脚本后来增加了兼容参数，历史文件以报告的校验值为准。已有训练产物可以直接启动末行。

```powershell
python -B -m natlife.expression_edit_fit
python -B -m natlife.expression_edit_context
python -B -m natlife.role_entry_intent
python -B -m natlife.joint_chronology_fit
python -B -m natlife.joint_aspect_fit
python -B -m natlife.joint_register_fit
python -B -m natlife.joint_voice_reference_fit
python -B -m natlife.joint_voice_relation_fit
python -B -m natlife.joint_voice_witness_fit
python -B -m natlife.response_aspect_fit
python -B -m natlife.response_register_fit
python -B -m natlife.response_floor_fit
python -B -m natlife.response_stage_fit
python -B -m natlife.relationship_fit
python -B -m natlife.relationship_scope_fit
python -B -m natlife.relationship_witness_fit
python -B -m natlife.relationship_affect_fit
python -B -m natlife.relationship_activity_fit
python -B -u -m natlife.dialogue_web --port 18245 --version n1_attentive --associative --proactive --turn-taking --facts n1_everyday --cast-view n1_discourse_dual --theatre n1_recipient --afterthought --stance n1_polarity --floor-name n1_participation --policy n1_revisions --reflection --scope --journal --growth --topic n1_discourse_depth --profiles --citation --verbatim n1_exactcontrast_scope --self-view n1_social_subject --affective n1_affective_temporal_situations --retention n1_durability --imprint n1_incremental --attention n1_attention_budget --frames n1_participant_frames_mix --resumption n1_resumption_boundaries --quantities n1_quantity_context --motives role_continuity_joint75 --motive-policy n1_role_goal_policy --reinstatement n1_reinstate --autonomy n1_tempo --claims n1_claims_scene --places statement_source_spans --place-view n1_place_view_ellipsis --situational n1_situational_joint --citation-name n1_citation_quoted --practical-v2 --occasions --interaction --choices --reference --outcomes n1_outcome_observed_edges
```

在另一个终端使用未占用的字母数字标签。静置检查独立运行约三分钟。最后一条依赖 DirectML 环境。

```powershell
python -B -m natlife.reference_browser --port 18245 --tag check45
python -B -m natlife.choices_browser --port 18245 --tag check45
python -B -m natlife.purpose_browser --port 18245 --tag check45
python -B -m natlife.request_browser --port 18245 --tag check45
python -B -m natlife.impulse_browser --port 18245 --tag check45
python -B -m natlife.interaction_browser --choices --reference --tag restart45
python -B -m natlife.choices_gpu --reference --tag check45
```
