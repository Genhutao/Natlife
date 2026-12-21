# Galaxy N1 经验与对话实验

## 使用

在仓库根目录、已生成本地权重的 Python 环境执行以下命令。测试网页请使用浏览器打开 http://127.0.0.1:18146/ 。在地址末尾加 ?transient 可以用无档案、无聊天日志的隔离页面。

```powershell
python -B -m natlife.dialogue_web --port 18146 --version n1_attentive --associative --proactive --turn-taking --facts n1_everyday --theatre n1_recipient --afterthought --stance n1_polarity --floor-name n1_participation --policy n1_revisions --reflection --scope --journal --growth --topic n1_meaning --profiles
python -B -m natlife.chat_journal --list
python -B -m natlife.chat_journal --tail 12 --detail
```

权重、用户日志和个人档案都只在本机。公开仓库提供训练程序与合成测试报告。日志包含对话原文，存放在 natlife/adapters/chat_reviews。档案保留部分概念编码、日期、习惯、反馈和数值参数，能还原一些内容，应按个人数据管理。档案和日志是两套存储，删除一个不会清理另一个。跨标签页写入会核对版本。重连不恢复上次扮演的角色、短时专注或等待说出的消息。

## 线索如何影响回答

1. GrowthEncoder 同时抽取对象、关系、目标和显著性。实体跨度来自原句。短时专注允许代词引用最近对象，跟踪提问和更正。缺失关系、缺少指代或证据过期时，应保持不确定。
2. 快速区保留 128 条关系，压缩区最多 2048 条。检索从当前对象出发，可同时沿多条关系传播。Cursor 给出候选结论，Spread 单独学习并行路径。网页把支持路径、指代来源、被更正记录、冲突和旁支分开。相邻关系不能单凭相关性被当作支持证据。
3. 一个对象重复出现不等于多个独立样本。经验更新器通过跨对象、跨日的分类和属性观察学习稀疏权重。纠正或改类后重算受影响行。权重维数可以随本地经验增长或缩小。模型自己的推测不回写成事实。它目前学习特定关系和偏好，聊天不会自动重训共享基座。
4. 语义、语气、角色、听说时机和关注对象各有训练目标。输入和静置都可触发候选行为。界面显示可观测决策与证据。可观察的自我描述、情绪状态与主动发言不足以证明主观意识。
5. n1_meaning 扩展施教方向、情绪变化、概念举例与简答。形态策略在 489984 个已定义状态组合上复核一致。字符解码器从有限示范学习表达，这一组合表成绩不代表开放中文问答能力。

## 复验入口与限制

```powershell
python -B -m pytest -q tests
python -B -m natlife.dialogue_chain --tag current
python -B -m natlife.cast_browser --port 18146 --tag n1_meaning
python -B -m natlife.narrative_browser --port 18146 --tag n1_meaning
python -B -m natlife.experience_pressure --encoder n1_sprout --tag archive
```

- 历史服务 18081 的多轮回归是 15 组 57 轮。它与上面的 N1 实验页面分开计分。
- results/audit_n1_pressure_archive.json 中，结构化关系的答案与依据一致 189/198，简短中文 175/198，自然口语 0/198。后者仅 1 题值正确，不能据此宣称长对话理解达标。分支校验 12/12。口语对照后续作为开发集保留，另测未见表达。
- results/experience_n1_plastic.json 和 results/induction_n1_sprout_n1_conflicts.json 包含跨日迁移、去掉更新以及抹掉权重等对照。这里的日期由测试推进。合成迁移与长期真实用户效果需分开评价。
- results/gpu_n1_growth.json 是 DirectML 数值比较，覆盖训练到 n1_redirect 的组件，不覆盖后续新增权重。硬件一致性不衡量语义正确率。
- 训练顺序可查每个 train_n1_*.json 的父权重和参数。关系系列按 growth_encode_train、sprout_train、sprout_wide、growth_train、growth_conflicts、plasticity_train、spreading_train 组成。语义扩展依次运行 redirect_train、meaning_train、exchange_form_train 和 concept_voice，情感扩展运行 reappraise_train 和 polarity_train。复用基础训练器时保留旧结果，旧记录的源码散列对应训练时版本。
- 代码生成独立性与实测分数见 [CODE_JUDGE.md](CODE_JUDGE.md)。不把训练程序重合、生成语法正确或解码器模仿成功计作独立解题。
