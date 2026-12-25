# N1 的角色描述和分工

这条可选分支解决两类问题。把“很欣赏我的同桌”解析为特征和身份，避免把修饰语当作姓名。相同的“我呢”在明确分工之后可以指向另一方，离开表演后交还日常对话。入口为 [dialogue_web](natlife/dialogue_web.py) 的 `--role-description`，需启用 reference 与 theatre。

## 学习与状态

[读取网络](natlife/role_description.py)沿用 N1 的字符嵌入和局部卷积。注意力汇总与当前是否有表演、对方身份和旧角色三个信号共同预测事件。另有六对起止位置和语气分类。两个参数指向重叠的字时，优先保留最可信的区间，在剩下的字上寻找仍优于空位置的连续区间。[训练](natlife/role_description_fit.py)将完全相同的短句放在无表演、只有一方、有双方身份三种状态下。角色、被替换的人、性格、名字、动作分别监督。评测原句去标点后排除，但同类句式和角色可能重合。

一轮的原始分工、后续交换、最新追问可以有三个不同来源。换回旧角色保留原来的别名与特征。跨日或超过十轮未更新时不再使用这段短时设定。成功进入传统角色会清除描述角色。反向切换时结束原有角色绑定。剧中身份不进入长期用户偏好。复述模式、静默、待续和任务分支仍可先于角色回答。页面顶部展示已采纳的行为和来源摘要。

这项实验仍包含显式短时状态转移和有限的表达集合。角色响应由受监督的并行字符解码器生成，再代入已抽取的片段。训练覆盖 672 组表达组合，不能把复现这些组合算作自由创作。也没有把虚构角色转化成自我意识或长期经验。

## 复核

[训练报告](natlife/results/train_n1_role_description_g.json)对应 6,250 步，每批 40 条，201,001 种文本。旧场景 64/64，保护集 16/16。角色事件及指定参数在开发组为 31/31，在迁移组为 16/16。这两组经过多轮查看，按回归看待。报告 demo 的第二列 block 表示阻止旧姓名写入，第三列是新分支的实际回复。

在本机候选网页用隔离会话运行 13 组、72 轮，比较移动和桌面宽度。互换主编与摄影师后，问“我呢”答“你的角色是摄影师”，同时引用分工、互换和追问。画框店店员与修复师交换、给店长起名字、复述包含角色指令的句子后保持身份、退出后更新顶部摘要均有实际成功例。也出现了未命中。已有姓名的双方一起询问名字可能触发静默，恢复说话可能被当成告别，提到朋友的毕业展再追问为什么难过只得到情绪复述。尚不适合作为默认版本。

本机的 15 组 57 轮 dialogue_chain 测试走原服务，不能代替候选网页的实际对话。训练和启动都需要未随仓库发布的本机 N1 权重。训练标签拒绝覆盖已有产物，已训练可直接用最后一行启动。

```powershell
python -B -m natlife.role_description_fit --save n1_role_description_g --steps 6250 --seed 181453
python -B -m pytest -q tests/test_role_description.py
python -B -u -m natlife.dialogue_web --port 18299 --version n1_attentive --associative --proactive --turn-taking --facts n1_everyday --cast-view n1_discourse_dual --theatre n1_recipient --afterthought --stance n1_polarity --floor-name n1_voice_coupled --policy n1_revisions --reflection --scope --growth --topic n1_discourse_depth --citation --verbatim n1_exactcontrast_scope --self-view n1_social_subject --affective n1_affective_temporal_situations --retention n1_durability --imprint n1_incremental --attention n1_attention_budget --frames n1_participant_frames_mix --resumption n1_resumption_boundaries --quantities n1_quantity_context --motives role_continuity_joint75 --motive-policy n1_role_goal_policy --reinstatement n1_reinstate --autonomy n1_tempo --claims n1_claims_scene --places statement_source_spans --place-view n1_place_view_ellipsis --situational n1_situational_joint --citation-name n1_citation_quoted --practical-v2 --occasions --interaction --choices --reference --moments --word-use --exchange --gesture --contrast --adjustment --reception --sharing --role-description n1_role_description_g --role-follow --turn-link n1_turn_link_final --outcomes n1_outcome_observed_edges
```
