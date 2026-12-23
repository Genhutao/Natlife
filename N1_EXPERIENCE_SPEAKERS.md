# Galaxy N1 的多轮情绪、角色和发言时机

## 复现网页

先准备已有的 N1 模块和本机 DirectML 环境。在没有相应新权重的工作区依次运行下列训练。训练摘要和合成对话公开，本机权重、真实会话、私有档案和接口凭据不进仓库。增加的启动项均需显式指定，默认模型不变。

```powershell
python -B -m natlife.affective_delta_fit
python -B -m natlife.affective_shift_fit
python -B -m natlife.affective_span_tune
python -B -m natlife.social_subject_train
python -B -m natlife.social_subject_say
python -B -m natlife.affective_indirect_fit
python -B -m natlife.affective_situations_fit
python -B -m natlife.affective_floor_fit
python -B -m natlife.social_subject_cast
python -B -m natlife.native_binding_fit
python -B -u -m natlife.dialogue_web --port 18189 --version n1_attentive --associative --proactive --turn-taking --facts n1_everyday --cast-view n1_discourse_dual --theatre n1_recipient --afterthought --stance n1_polarity --floor-name n1_participation --policy n1_revisions --reflection --scope --journal --growth --topic n1_discourse_depth --profiles --citation --verbatim n1_exactcontrast_scope --self-view n1_social_subject --affective n1_affective_temporal_situations --retention n1_durability --imprint n1_incremental --attention n1_attention_budget --frames n1_participant_frames_mix --resumption n1_resumption_boundaries --quantities n1_quantity_context --motives role_continuity_joint75 --motive-policy n1_role_goal_policy --reinstatement n1_reinstate --autonomy n1_tempo --claims n1_claims_scene --places statement_source_spans --place-view n1_place_view_ellipsis --situational n1_situational_joint --citation-name n1_citation_quoted --outcomes n1_outcome_observed_edges
```

## 机制和局限

* [情绪轨迹](natlife/affective_temporal.py)分开保存用户和对方的当前感受、最近一次变化和原始轮次。模型为明确的人名定位边界，用 16 字节标识做同一性检查。换人、歧义、跨日和过期会影响读取。只能同时跟踪一位对方，罕见人名和转述仍可能错绑。
* [提问对象](natlife/social_subject.py)从当前句、上一轮实际说出的话题和情绪状态中读取线索。上一轮话题只保留一个分类、一项日期和轮号。训练有 144,263 种合成输入。观察者的身体状态、用户状态、引用和角色扮演分开训练。新增的短句表达器只训练了 19 种动作、每种 4 种表达，缺乏开放域生成能力。它也不能证明主观感受。
* [角色感知](natlife/social_subject_cast.py)继续训练 N1 的人物与身份读取器，覆盖同一句里的角色名、职业、用户姓名、代词和引语。网页上的判断摘要使用已接受的分类和可重跑的移除线索对照。它不展示私有推理记录。
* [发言时机](natlife/affective_floor_fit.py)保留已有的循环状态空间，训练等待中的语句分类器。继续讲述时仍能更新短期情绪，明确交还发言权时可以回答新的问题。第一轮候选把许多仍需暂存的提问当成了插话许可，已弃用。

|[独立时机对照](natlife/resumption_audit.py)|原模型|[弃用](natlife/results/resumption_audit_n1_resumption_discourse.json)|[本次](natlife/results/resumption_audit_n1_resumption_boundaries.json)|
|---|---:|---:|---:|
|回答当前问题|39/48|14/48|38/48|
|恢复原问题|27/36|10/36|30/36|
|转述|27/30|9/30|27/30|
|未来条件|27/30|8/30|27/30|
|撤回许可|30/30|10/30|30/30|
|总计|150/174|51/174|152/174|

这些场景共享前缀，不能视为 174 次相互独立的试验。新模型在另一套 38 组旧序列上全部通过。当前问题少过一个，后续仍需排查。

## 实测

```powershell
python -B -m natlife.resumption_audit --name n1_resumption_boundaries
python -B -m natlife.participant_conversation --port 18189 --tag repeat1
python -B -m natlife.affective_temporal_browser --port 18189 --tag repeat1
python -B -m natlife.open_dialogue_audit --port 18189 --tag repeat1 --seed 946137
python -B -m natlife.dialogue_chain --tag current
python -B -u -m natlife.reactivation_gpu --quantity n1_quantity_context --tempo n1_tempo --reverie n1_reverie_trace --claims n1_claims_scene --places statement_source_spans --place-view n1_place_view_ellipsis --situational n1_situational_joint --citation n1_citation_quoted --tag social_boundaries --cast-view n1_discourse_dual --binding n1_native_binding --resumption n1_resumption_boundaries --self-view n1_social_subject --affective n1_affective_temporal_situations --motives role_continuity_joint75 --outcomes n1_outcome_observed_edges --frames n1_participant_frames_mix
```

[网页 25 轮](natlife/results/temporal_chat_social89.json)中，模型记住了自己扮演的邮递员姓名，并在退出后恢复身份。杨帆那组答对了对方从疲惫转为委屈，用户本人仍然开心。在先要求听完、接着讲述情况、随后邀请比较的场景，回复引用第 1、3 轮。普通寒暄翻译失败，角色切换为反派后仍没追问计划。

[另外 30 轮](natlife/results/participant_conversation_social89.json)中，传话人更正后采用了第 1、4 轮，用户紧张改成开心后能指出前后差别。另一次拒绝后没有给出新答复。[开放 38 轮](natlife/results/open_dialogue_social89.json)里，位置更新能跨两个物体追溯，假设中的生日没有当成事实。只用一只手提东西的约束没有转化成实际建议，对调教学角色后也没给出具体做法。这 93 轮检查了真实页面渲染、隔离和引用范围，语义结果按实际回答复核，不能合并为全通过率。

本机 API 的旧对话链通过 15 组 57 轮，位置与偏好更新仍偏向引用原句。它使用另一条推理路径，不能代替网页手测。[DirectML 对照](natlife/results/gpu_social_boundaries.json)覆盖 Radeon RX 5500 XT 上 31 个模块的指定前向样本，要求决策一致、最大绝对误差小于 0.01。它没有覆盖完整服务吞吐、训练或所有输入。记忆绑定器在此仅做模块测试，尚未作为聊天页的持久记忆。
