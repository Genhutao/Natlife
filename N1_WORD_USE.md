# N1 如何区分说过的话、做过的事和追问的内容

[本机试聊](http://127.0.0.1:18258/) · [57 步浏览器测试](natlife/results/word_use_browser_axis57.json) · [79 步原有能力回归](natlife/results/moment_browser_axis57.json)

本轮验证了有限的口语任务。比如「你也喵！」是要求学叫，「我叫喵喵」是告诉对方自己的名字，「复述：我叫雨天」只要求复述。称呼有争议时，只有被否定的值与当前值一致，才提出撤销。是否写入由实际采纳的动作决定。来历不明的名字不会临时编造出处。

连续两次模仿后，用户先问动物，再问「第一次呢」，模型回查首次动作的种类。前一句换成次数，同样的追问回查首次动作的次数。两者都列出实际动作、上一问和本轮的来源。引用的文本没有完成动作的效力，追问不会延长动作的寿命。对算式也分开记录题面和是否执行，允许只看题、辨认数字或回忆前两道题。

## 能力边界

这里用 N1 的字符编码器、可训练的动作与位置读出、主题关系模型和有限的表达模型。上一轮选中的属性会影响省略问句的读出。记录和调用仍依赖主机侧的短期状态与选择逻辑。没有把这组实验当作 Adhara2 的自由生成、长期巩固、自我意识或通用语言理解成绩。跨日读写另见[原生权重实验](ADHARA_NATIVE_VISIT.md)与[替代线索](ADHARA_NATIVE_METRIC.md)。

| 开发测试 | 数量 | 测量口径 |
| --- | ---: | --- |
| [称呼、指令与否定](natlife/results/train_n1_word_carry.json) | 392/406 | 意图和抽取片段，含不同前情 |
| [已发生动作的追问](natlife/results/train_n1_word_episode_subject.json) | 538/548 | 137 个问法各配四组线索，前版 521/548 |
| [省略与焦点](natlife/results/train_n1_word_axis.json) | 306/321 | 计入置信度不足时放弃的错误 |
| [称呼与关联 GPU](natlife/results/gpu_word_focus_carry55.json) | 7423/7423 | CPU 与 DirectML 的输出选择一致 |
| [动作 GPU](natlife/results/gpu_word_episode_ep56.json)及[焦点 GPU](natlife/results/gpu_word_axis_axis56.json) | 2664/2664 和 642/642 | 包括表达的逐步决策，不能换算为答对的问题数 |

开发集参与迭代，合成输入包括重放与同一句的上下文变体。浏览器使用隔离档案。初次测试把「嗨，很高兴和你聊天！」误判为漏答，现同时核对问候类意图、实际问候语和没有触发模仿。独立旧 API 的 15 组 57 步已逐段阅读，偏好变化和位置更新会复述原话，表达仍较生硬。

额外八组自由对话有成功也有失败。先学狗再换鸭，可以比较动作、次数，并回查最早的动物。先复述拟声词再要求实际模仿，会误答情感话题。「你学的声音是啥」有时会错当成比较两次动作。猫角色切换到非现有角色、残缺算式和插入偏好后再要求模仿仍不稳。不能用固定回归的通过率推断自由聊天也全部通过。

## 复现

需先有[上一阶段](N1_MOMENTS.md)的本地模型和环境。训练脚本依次用下列模块名执行 `python -B -m natlife.<模块名>`。训练输出不覆盖旧权重，已有的报告应在独立工作目录中复现。

```text
word_use_fit
word_pairs_fit
word_binding_fit
word_scope_fit
word_focus_fit
word_focus_carry
word_episode_fit
word_episode_subject
word_axis_fit
```

```powershell
python -B -u -m natlife.dialogue_web --port 18258 --version n1_attentive --associative --proactive --turn-taking --facts n1_everyday --cast-view n1_discourse_dual --theatre n1_recipient --afterthought --stance n1_polarity --floor-name n1_participation --policy n1_revisions --reflection --scope --journal --growth --topic n1_discourse_depth --profiles --citation --verbatim n1_exactcontrast_scope --self-view n1_social_subject --affective n1_affective_temporal_situations --retention n1_durability --imprint n1_incremental --attention n1_attention_budget --frames n1_participant_frames_mix --resumption n1_resumption_boundaries --quantities n1_quantity_context --motives role_continuity_joint75 --motive-policy n1_role_goal_policy --reinstatement n1_reinstate --autonomy n1_tempo --claims n1_claims_scene --places statement_source_spans --place-view n1_place_view_ellipsis --situational n1_situational_joint --citation-name n1_citation_quoted --practical-v2 --occasions --interaction --choices --reference --moments --word-use --outcomes n1_outcome_observed_edges
```

另开终端，用未使用过的标签保存评测。

```powershell
python -B -m natlife.word_use_browser --port 18258 --tag local1
python -B -m natlife.moment_browser --port 18258 --tag local1
python -B -m natlife.word_focus_gpu --name n1_word_carry --tag local1
python -B -m natlife.word_episode_gpu --name n1_word_episode_subject --tag local1
python -B -m natlife.word_axis_gpu --name n1_word_axis --tag local1
```
