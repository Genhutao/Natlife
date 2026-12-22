# 一句话中的多项线索

「齐遥请江木给晚晴带个口信，我把备用钥匙放在楼梯口了」既有人物关系，也有一个未经证实的地点。在[第一次网页回放](natlife/results/participant_conversation_joined82.json)里，地点读取器取得发言权后，后面五句都没有接住传话关系。[第二次回放](natlife/results/participant_conversation_joined83.json)中，同一轮可以形成两个不同的概念记录。外层保留消息来源及其可信程度，内层保留发起者、传话者、收件人和原话。第二次读取只允许写入完整新事件，不能借此替换旧记录、进行查询或证实地点。每轮只产生一次对外回答。

这一步仍有运行时协调。读者选择和人物地址由模型学习，是否允许两条记录同时写入由程序检查。新角色和经历模块各有本地权重，还没有并入单一语言基座。

## 谁在说话

[新增训练](natlife/participant_frame_footing.py)在引语、间接转述、开场语和更新对象的语境下变化叙述视角。只用新权重会丢失部分旧能力。[选择网络](natlife/participant_mixture.py)复用原模型的冻结字向量，额外训练 24,785 个参数。训练时比较两位读取器与角色标注，推断时每个事件只进入其中一位读取器的后续层。两套权重均需常驻内存。

|比较|原 v3|补训|选择网络|
|---|---:|---:|---:|
|[同分布开发句](natlife/results/participant_mix_n1_participant_frames_mix.json)，含边界及置信要求|1258/1728|1666/1728|1682/1728|
|[原诊断对话](natlife/results/participant_frame_audit_n1_participant_frames_mix.json)，视角、内容与引用均正确|349/456|332/456|349/456|
|[不同问法](natlife/results/participant_frame_transfer_n1_participant_frames_mix.json)，48 组各三种人物|110/144|106/144|113/144|

同分布的 1,728 句里有 594 句选择补训模型。若能预知哪个读对，最多正确 1,687 句。换问法后净增 3 例，差距小且存在关联样本。表中各项独立测量人物模块，不能估算任意用户对话正确率。

## 同一套网页的实测

* 更正收件人之后，江木转述时叫了陈野，保留原话并引用第 1、4 轮。追问引语中的「我」时指向齐遥，只引用第 1 轮。第一句的楼梯口仍标为未核实。
* [剧情专家](N1_ROLE_CONTINUITY.md)让骑士在吊桥断裂时向船夫借船。假设拒绝、实际拒绝、改口同意分别引用第 1、2、3 轮，第 1、2、4 轮和第 1、2、5 轮。不过开场错把船夫叫成了殿下，另一段退出假设时也出现了漏答。结束青禾的角色后，问能否提问仍错误地收到了旧名字。
* [多日经历](N1_OUTCOME_OBSERVED.md)使用隔离档案，在三个模拟日期分开反馈 12 次，覆盖四种方法。重载后选择随目标与实际结果变化，暂时置零 1,280 个选择参数后原建议消失。这些是按经历更新的局部权重，不代表基座普遍学会了新技能。更陌生的活动和问法下仍有 0/64 的开放题，见独立报告。
* 上一条地点和转述实测属于开发回放。另读了[八段共 38 轮](natlife/results/open_dialogue_joined83.json)和上述五段共 30 轮的网页文字。表现不稳定的地方还包括区分紧张和缓解、追踪两个人的情绪变化、给出切合场景的日常建议。调用成功、轮次正确或来源没有越界都不算作语义正确。
* 本机 API 的原对话链 15 段共 57 轮通过并逐段阅读。否认后撤回推断、地点变化、喜欢与不再喜欢、听人倾诉、要求留出空间和退出角色基本符合要求。回忆个人偏好时仍带有生硬的日期清单。该 API 与上述 N1 网页分别验证。
* [RX 5500 XT 上的 DirectML](natlife/results/gpu_participant_role.json)比较了 24 个神经模块与 CPU 前向输出，最大绝对差约 0.0000763。输入为合成张量，特征构造和解码留在主机，未测整页 GPU 生成速度。

## 本地复查

需要既有本机权重。原始会话、密钥和模型二进制不随报告发布。训练使用独立的新输出目录或尚无同名产物的环境。

```powershell
python -B -m natlife.participant_frame_train --name n1_participant_frames_footing --steps 2250 --base n1_participant_frames_v3 --seed 352713 --size 32 --rate 0.00049 --curriculum footing
python -B -m natlife.participant_mixture
python -B -m natlife.participant_frame_audit --name n1_participant_frames_mix
python -B -m natlife.participant_frame_transfer --name n1_participant_frames_mix
python -B -u -m natlife.dialogue_web --port 18183 --version n1_attentive --associative --proactive --turn-taking --facts n1_everyday --theatre n1_recipient --afterthought --stance n1_polarity --floor-name n1_participation --policy n1_revisions --reflection --scope --journal --growth --topic n1_discourse_depth --profiles --citation --verbatim n1_exactcontrast_scope --affective n1_affective_v2 --retention n1_durability --imprint n1_incremental --attention n1_attention_budget --frames n1_participant_frames_mix --resumption n1_resumption --quantities n1_quantity_context --motives role_continuity_joint75 --motive-policy n1_role_goal_policy --reinstatement n1_reinstate --autonomy n1_tempo --claims n1_claims_scene --places statement_source_spans --place-view n1_place_view_ellipsis --situational n1_situational_joint --citation-name n1_citation_quoted --outcomes n1_outcome_observed_edges
```

另开终端运行，网页使用隔离会话。对话链依赖本机原 API。

```powershell
python -B -m natlife.participant_conversation --port 18183 --tag repeat83
python -B -m natlife.open_dialogue_audit --port 18183 --seed 193857 --tag repeat83
python -B -m natlife.dialogue_chain --tag current
```

GPU 复核使用本机安装的 PyTorch 2.4.1 和 DirectML 环境。

```powershell
python -B -u -m natlife.reactivation_gpu --quantity n1_quantity_context --tempo n1_tempo --reverie n1_reverie_trace --claims n1_claims_scene --places statement_source_spans --place-view n1_place_view_ellipsis --situational n1_situational_joint --citation n1_citation_quoted --tag participant_role --motives role_continuity_joint75 --outcomes n1_outcome_observed_edges --frames n1_participant_frames_mix
```
