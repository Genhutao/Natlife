# 听懂请求、决定做什么、记得为什么

用一条没有计算结果的请求，能区分三件容易混在一起的事。

1. 用户说了什么，以及他亲口说明的用意。题意和理由可以出现在同一句里。
2. 模型如何回应。可以只说听到的题意，也可以开玩笑、先不答或尝试执行。
3. 是否得到经过检查的结果。只有执行并验证过的结果才能当作下一次运算的起点。

## 证据

短时记录按话题、角色、对话轮次和时间隔离。它保存操作数编码和来源编号。猜测、条件假设、转述和已否认的解释分别保存。只有当事人的明确说明，或对紧邻候选的明确确认，才允许填入原因。撤回可以使它重新变成未知。被否认的理由也可以单独回忆。主动发言与空闲复查没有确认资格。这里不产生长期人格权重。

## 训练记录

先分别运行 `python -m natlife.purpose_fit`、`python -m natlife.purpose_joint_fit`、`python -m natlife.purpose_subject_fit`。三次独立留出同一批短句，后续轮次继续复习原课程。运行 `python -m natlife.purpose_audit --name <权重名>` 核对开发题。评测检查了整句是否与课程重合。已看过误差并据此改进课程，这些分数只作为开发记录。

| 权重 | 74 条手写题三项全对 | 错认或错记成肯定说明 |
|---|---:|---:|
| n1_purpose | 62 | 0 |
| n1_purpose_joint | 68 | 1 |
| n1_purpose_subject | 72 | 0 |

`python -m natlife.purpose_voice_fit` 单独学习带角色的受限表达和候选排序。表达来自少量示范和显式的证据槽，无法据此证明开放域生成水平，也不能用这些结果证明存在主观体验。

## 用什么来概括一段话

当前的 N1 用同一组卷积和注意力特征预测四项内容，包括说话动作、明确说明的理由、排除掉的理由和证据属于哪一类。当前句、概括过的事件状态提供输入。角色绑定、任务提议和已经核实的运算值分开存。比如同一句介绍双方时，两个读头各找到一人，只有分句独立复核了两个名字，才补齐两条地址。引用、疑问和无法分清当事人的分句不通过这个补写过程。

话题记录只有类别、强度、时间、角色、心情、是否更正和来源等字段。每条记录能指向多个前因。最近 14 轮之内且未满 12 分钟的同日、同角色记录参与话题选择。小网络用显著性、相互重合程度和共同来源挑出最多三个概念，按发生顺序表达。需要讲到名字、经历和算式时再读相应的证据。这个短时概括不会被当作新经历，以免模型听多了自己的转述，反而把猜测记实。

[话题排序](natlife/results/train_n1_gist.json)在 2,400 组留出场景里有 2,371 组首选符合合成目标。170,441 对的重合判断未观察到错误。这里检验的是已定义的话题与线索关系。原句没读懂时，排序模型也不能据此猜出真正的意思。网页每条输入仍限 94 个字符。

## 本机复测

| 场景 | 实际观察 |
| --- | --- |
| 同一个角色，同一道加法 | 普通小猫直接答 229。调皮的小猫先指出 182+47 是加法，不执行。追问动机、确认和回忆都没有产生计算结果。用户要求认真算后答 229，再加三答 232。 |
| 复述和更正 | 用户说明没考记性，想看有没有用心听。模型能分别答出肯定和排除的理由。撤回解释后，保留被排除的理由，肯定解释恢复未知。 |
| 叫法 | 一句话分别给双方命名，分别追问时都指向第 1 轮。尚无名字时不应报出另一个人的名字。 |
| 缺失信息 | 前面能找到一起喝汤的人，问天气时说明没有提过。经历编号只表明找到了那次经历，天气本身没有来源。 |
| 跨话题概括 | 能合并“文字聊天”和“一起聊天”。仍有过泛的概括，例如对缺失天气的追问可能被笼统说成聊了“记忆和遗忘”。 |

[首轮 50/62](natlife/results/purpose_browser_scope21.json)包括 1 次检查器把“缺失字段、核验未知”的正确回答标错。修复了读数转换，保留天气来源为空、经历编号和界面说明三项约束。随后补充了带算式的动机、听懂与听见、更正和双方称呼的对照训练。自由对话还暴露过把“好奇我的身份”答成“不记得心情”，增加了提问、知情与好奇的对照。复测[62/62](natlife/results/purpose_browser_scope23.json)，另有[任务选择 29/29](natlife/results/requests_browser_scope23.json)、[接话 11/11](natlife/results/invitation_live_scope23.json)和[经历 9/9](natlife/results/occasion_browser_scope23.json)。这些是反复开发过的检查，包含语义标签、可见文字片段和来源等条件。不能换算成开放聊天准确率。

分别比较了[开放对话](natlife/results/open_dialogue_scope23.json)、[情绪变化](natlife/results/temporal_chat_scope23.json)和[多方指代](natlife/results/participant_conversation_scope23.json)共 93 轮与此前的回复和来源，未见差异。独立 API 的 15 组 57 轮也已重跑并逐段阅读，自动检查通过。该 API 路径仍会生硬地引用原句或日期。174 个相关测试和 297 个子项通过。[显卡复测](natlife/results/gpu_joint.json)比较了 6 组网络在 RX 5500 XT 与 CPU 上的前向结果，含 16 步生成。对话编排、输入编码和最后选择仍由主机处理。

[实际空闲测试](natlife/results/impulse_browser_scope23.json)的八项检查通过。关掉主动发言或用户提出安静需求时没有主动消息。同一段对话中允许连续发出不同的消息。涉及同一个人的两次用餐经历也能在后台同时激活来源 1 和 3。页面展示可核对的活动摘要，无法据此推断主观体验。

## 复现

在现有 [N1 启动前提](N1_REQUESTS.md)上先做上面的动机和表达训练，然后完成[经历核验训练](N1_OCCASION_VERIFY.md)。接着依次运行下列命令。训练脚本保护已有产物，复现请使用独立目录。公开仓库提供代码、合成测试和统计，本机权重和个人对话留在本机。

```powershell
python -B -m natlife.joint_turn_fit
python -B -m natlife.joint_turn_tune
python -B -m natlife.joint_turn_roles
python -B -m natlife.joint_turn_binding
python -B -m natlife.joint_turn_identity
python -B -m natlife.joint_voice_fit
python -B -m natlife.gist_fit
python -B -u -m natlife.dialogue_web --port 18224 --version n1_attentive --associative --proactive --turn-taking --facts n1_everyday --cast-view n1_discourse_dual --theatre n1_recipient --afterthought --stance n1_polarity --floor-name n1_participation --policy n1_revisions --reflection --scope --journal --growth --topic n1_discourse_depth --profiles --citation --verbatim n1_exactcontrast_scope --self-view n1_social_subject --affective n1_affective_temporal_situations --retention n1_durability --imprint n1_incremental --attention n1_attention_budget --frames n1_participant_frames_mix --resumption n1_resumption_boundaries --quantities n1_quantity_context --motives role_continuity_joint75 --motive-policy n1_role_goal_policy --reinstatement n1_reinstate --autonomy n1_tempo --claims n1_claims_scene --places statement_source_spans --place-view n1_place_view_ellipsis --situational n1_situational_joint --citation-name n1_citation_quoted --practical-v2 --occasions --outcomes n1_outcome_observed_edges
```

[最终读头](natlife/results/train_n1_joint_identity.json)有 577,039 个参数，八路训练流合计 719,729 个样本位置，包含不同阶段和相近改写。八路开发检查四项同时正确 19,765/19,927。语料由本地合成，不能算作新增的外部教师对话。表达用 [动机网络](natlife/results/train_n1_purpose_voice.json)与[对话网络](natlife/results/train_n1_joint_voice.json)，仍有受限词表和槽位。理解、是否作答、说话方式是可分开检验的学习任务。一次拒绝只能说明策略在这个情境选择了拒绝。

启动第二份测试服务时，更换端口并去掉 `--journal` 和 `--profiles`。用 `python -B -m natlife.purpose_browser --port 18223 --tag mycheck` 在隔离页面验证。另用相同参数分别运行 `request_browser`、`invitation_browser`、`occasion_browser` 与 `impulse_browser`。最后一项应单独运行以核对真实空闲时序。显卡环境下执行 `python -B -m natlife.purpose_gpu`。
