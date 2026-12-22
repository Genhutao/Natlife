# N1 如何区分亲历、转述、假设和他人的看法

这轮先验证三件事。能否记住同一物品的不同说法，能否只改一条信息就改变回答，能否说明哪些消息支持这个答案。本机测试页为 [18178](http://127.0.0.1:18178/)。需要本地模型、词表及各项权重。公开仓库只提交代码、合成测试及其结果。

## 从新的一句话到一次可复核的决定

- [当前事件编码器](natlife/claims.py)预测问题类型、对象、属性和字符区间。另一个[来源模型](natlife/statement_source.py)预测直接陈述、传闻、假设、否认、核实、更正和信念，并追踪谁引述谁。两者只接收当前输入。
- [时间模型](natlife/claims_dynamics.py)在同一概念的证据间学习有方向的替换关系。信息有时间顺序，人物和地点只用相等关系参与这个判断。[读取头](natlife/place_evidence.py)再按提问角色、证据身份、持有人和传话链选择支持。一个线索可以同时关联多个人和多条来源。
- [短时记录](natlife/claims_runtime.py)最多保留 24 条，跨天或超出 24 轮失效，省略对象的专注位置最多延续 3 轮。它记录了结构化的短字段，仍会记错、截断人名，无法据此证明基座自动学到了长期知识。
- [概念关联](natlife/place_bridge.py)在需要时重新读取已经成立的位置路径。移动盒子会改变下一次找到的地点。派生地点只给这一轮和异步核对使用。新获核实的位置通过分支验收后可作为一次观察写回原概念图。提问、复述、假设和单纯重复传闻均不算新的亲历证据。跨日固化另见[逐次学习](N1_INCREMENTAL.md)。
- [任务记忆](natlife/situational.py)最多保持 4 件事，按焦点、次序、目标线索或空地址选择，支持修改、附加、解除限制和取消目标。当日超过 12 轮没有相关更新就会失效。它只验证读取目标与限制，如何据此提出可行方案仍有缺口。
- 界面能在同一条回复内同步显示核对，也能异步显示后续检查。展示内容来自实际读到的证据、矛盾和操作结果。用户可分别暂停发言或调节后台注意力。[语言头](natlife/place_voice.py)用有限的表达和复制位置生成答复，存在人工定义的状态类型与投影规则。实验不证明开放语言已经掌握这些语义，也不证明有主观体验。

## 同材料对照

|实验|结果|能说明的范围|
|---|---|---|
|[顺序干预](natlife/results/train_n1_commitments.json)|每组 26 条记录的 960 组全对。去顺序 3 组全对，去取值 637 组，去证据类型 0 组|匿名合成事件。排除了语句解析误差|
|[角色读取](natlife/results/train_n1_evidence_role.json)|48,000 个匿名候选全部正确。去掉提问意图后为 33,231 个|只检验已编码证据与意图的组合|
|[来源标注](natlife/results/audit_ellipsis.json)|同一批 704 条历史诊断上，角色与字符边界全部正确从 520 升到 571|长链仍有断点。这批样本已经用于观察问题|
|[旧问题编码器](natlife/results/audit_places.json)和[省略式问题编码器](natlife/results/audit_ellipsis.json)|使用同一新版来源模型，严格从 543/720 提到 677/720，完整对话从 82/200 提到 175/200。应变化的 160 对有 153 对两边都正确且答案不同|开发集。严格要求状态、指定片段、排除片段和来源集合一致。图中初始边由实验提供|
|[消融](natlife/results/audit_ellipsis.json)|完整 677，去短时状态 0，去证据身份 445，去提问意图 480，去概念图 563。图关联子集从 114/120 降到 0/120|同期对照。另有 32 句无关问话中的 1 句被误接管|
|[任务条件](natlife/results/situational_final.json)|653/768。去记忆 81，去焦点 276，去目标线索 579。替换约束的 48 对中 43 对两边都对。336 轮干扰没有误写或误答|按训练签名排除重合，计分包含取消和缺失条件|

## 独立改写与失败

[换问法后](natlife/results/evidence_shift.json)，位置、观点与转述从 137/336 提到 239/336，仍有 79 个问题未接住。询问依据时，加入引语对照后由 64/80 升至 65/80。漏判从 7 降到 0，误判从 9 升到 15。不能仅凭把正例都接住就判断进步。

同一份改写里，旧属性模型把 48 个活动地点传闻中的 12 个判成事实。因此这部分转作开发集，再训练相同事件、不同来源的成对句子。第一次补训截走了 300 条普通位置描述中的 13 条，网页里也出现保管人所在的位置没有进入物品图的错误。补充人物、物品与活动场地的对比后，[另一批 60 段新对话](natlife/results/claim_shift.json)结果如下。它们共享少量句型，不能外推到任意对话。

|模型|严格通过|整段正确|误接普通地点|原 810 轮开发检查|
|---|---:|---:|---:|---:|
|[第四版](natlife/results/claims_audit_n1_claims_v4_988821.json)|57/180|8/60|0/300|704|
|[按来源配对](natlife/results/claims_audit_n1_claims_pairs_988821.json)|128/180|31/60|13/300|724|
|[场地对照](natlife/results/claims_audit_n1_claims_scene_988821.json)|132/180|36/60|0/300|685|

网页实验选场地对照版，优先保留已有的多路径记忆。代价是原题回退和 27/180 次没有答案。新题里三版都没有把未确认当成确定。

[隔离浏览器实测](natlife/evidence_browser.py)先让模型记住发卡、纸盒和画室，再加入人物的错误看法。移动纸盒后，位置从第 1、2 轮变为第 1、6 轮，比较观点时加入第 3 轮。馆长查过后，新的地点及核实人都回到第 9 轮。第二组分清了两位传话者和看法的主人，第三组重复传闻也没有写入事实图。第四组能在换话题后取回墙上不能钉钉子的限制，但先前问它如何改方案时它做了自我介绍。

[新的 38 轮网页记录](natlife/results/open_dialogue_latest78.json)中，铜哨、布包和茶水间的解释、更换房间、生日假设和情绪改口都能保持来源。请求换传话人的口吻、骑士遭拒后的接戏、口语里的着急和早市拎菜的限制仍有答非所问。固定 57 轮对话链测试的是原 Galaxy 接口，不能把它的分数当成这个网页的成绩。

[DirectML](natlife/results/gpu_scene_reader.json)在 Radeon RX 5500 XT 比较 17 个实际训练模块的前向结果，所有记录的离散决定与 CPU 一致，最大绝对误差约 0.0000763。输入构造、部分离散特征和解码仍在主机，整段对话没有测量 GPU 加速比。

## 复现

下列训练命令供干净的本地权重目录使用。已有同名输出时请从评估开始或另用隔离目录。旧版复现需要原有的 N1 组件和先前保存的本地教师配对快照，权重与快照均不随仓库分发。

```powershell
python -B -m natlife.claims_train
python -B -m natlife.claims_train --base n1_claims --name n1_claims_v2 --seed 89623 --rate .00072 --steps 3300 --vary
python -B -m natlife.claims_train --base n1_claims_v2 --name n1_claims_v3 --seed 833734 --rate .00044 --steps 2450 --follow
python -B -m natlife.claims_train --base n1_claims_v3 --name n1_claims_v4 --seed 897315 --rate .00065 --steps 5700 --wide
python -B -m natlife.claims_dynamics_train
python -B -m natlife.claims_voice_train
python -B -m natlife.claims_voice_train --place --name n1_claims_voice_place
python -B -m natlife.statement_source_train
python -B -m natlife.statement_source_refine
python -B -m natlife.statement_source_composed
python -B -m natlife.statement_source_spans
python -B -m natlife.place_evidence_train
python -B -m natlife.place_view_train
python -B -m natlife.place_view_train --transfer
python -B -m natlife.place_view_ellipsis
python -B -m natlife.citation_quoted
python -B -m natlife.situational_train
python -B -m natlife.situational_refine
python -B -m natlife.situational_audit
python -B -m natlife.situational_contrast
python -B -m natlife.situational_joint
python -B -m natlife.situational_final
python -B -m natlife.perspective_audit --lens n1_place_view_ellipsis --tag ellipsis
python -B -m natlife.evidence_shift
python -B -m natlife.claims_pairs
python -B -m natlife.claims_scene
python -B -m natlife.claim_shift
python -B -m natlife.claims_audit --name n1_claims_scene
```

在一个终端启动本机服务，另开终端做隔离实测。新的组件组合带有独立的档案签名，测试使用临时会话。

```powershell
python -B -u -m natlife.dialogue_web --port 18178 --version n1_attentive --associative --proactive --turn-taking --facts n1_everyday --theatre n1_recipient --afterthought --stance n1_polarity --floor-name n1_participation --policy n1_revisions --reflection --scope --journal --growth --topic n1_discourse_depth --profiles --citation --verbatim n1_exactcontrast_scope --affective n1_affective_v2 --retention n1_durability --imprint n1_incremental --attention n1_attention_budget --frames n1_participant_frames_v3 --resumption n1_resumption --quantities n1_quantity_context --motives n1_role_goal_general --motive-policy n1_role_goal_policy --reinstatement n1_reinstate --autonomy n1_tempo --claims n1_claims_scene --places statement_source_spans --place-view n1_place_view_ellipsis --situational n1_situational_joint --citation-name n1_citation_quoted
```

```powershell
python -B -m pytest -q tests/test_statement_source.py tests/test_claims.py tests/test_place_runtime.py tests/test_situational.py
python -B -m natlife.evidence_browser --port 18178 --tag evidence
python -B -m natlife.activity_browser --port 18178
python -B -m natlife.reactivation_browser --port 18178 --tag recall
python -B -m natlife.autonomy_browser --port 18178 --tag pace
python -B -m natlife.open_dialogue_audit --port 18178 --seed 815376 --tag new_review
```

在安装相容 Torch 和 DirectML 的环境里运行设备对照。

```powershell
python -B -m natlife.reactivation_gpu --quantity n1_quantity_context --tempo n1_tempo --reverie n1_reverie_trace --claims n1_claims_scene --places statement_source_spans --place-view n1_place_view_ellipsis --situational n1_situational_joint --citation n1_citation_quoted --tag scene_review
```
