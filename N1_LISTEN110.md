# listen110 情绪与关系训练分支

2026-12-29。`listen110` 覆盖序号 9,600–10,799、教师种子 27138、封闭 accepted rowid 上界 162,563。它继续生成同一倾诉者在投入与结果不同的两个对照场景，并由同一教师独立复核事件分类、末句意图和回复好坏。原始私聊只在本机，不进入 Git。

## 教师验收后数据

训练批最终 2,432 个请求，其中 2,400 个生成或复核有效。将生成与复核配对后：

- 744 对进入训练。
- 75 对进入开发。
- 92 对进入保留测试。
- 训练监督为 2,570 条关键标注，开发／测试表面从训练保留，共 934 条。
- 封闭视图哈希为 `04e52659a7be60bab4071c910389a86f530c15a6c1518a4ac9e5dfa7234e9432`。

这里只使用生成和复核两臂都一致且事件／意图／好回复判断全对的场景。公开脱敏汇总见 [listening110_teacher.json](natlife/results/listening110_teacher.json)。

## 实际权重训练

正确模型为 `n1_listen_listen110new.pt`，使用 `listening_fit` 的 `--corpus 27138`，从独立编码器训练 3,900 步、宽度 32，加 1,600 步关系链接预热，训练损失最后为 0.07876，报告参数 289,788。权重与 [训练报告](natlife/results/train_n1_listen_listen110new.json) 的 SHA 一致。

一次辅助运行曾遗漏 `--corpus`，误用默认教师种子 936021；其 `n1_listen_listen110.pt` 只保留作旧数据对照，不被视为 listen110 候选或成果。

## 同评测对照

新头与先前 `n1_listen_balanced` 在作者编写的倾听对照／拒答集上比较：

| 组 | 新头 | balanced |
|---|---:|---:|
| 事件 | 57/96 | 24/96 |
| 纠正 | 20/24 | 9/24 |
| 撤回 | 24/24 | 24/24 |
| 空输入 | 24/24 | 24/24 |
| 无关输入 | 21/24 | 22/24 |

新头自然开发集 150 个关键标注通过 121，双方完全正确 52 对。投入和感受两组在普通 `listening_fit` 头中均未训练，计为 0，不能宣称已学会共情；完整分层倾听仍由现有 `n1_listening_attending` 等头承载。

虽然从头头的事件识别和纠正显著改善，但无关输入拒答从 22 降为 21，且这只是普通倾听头，不是线上分层 floor 模型，因此从头头不作为首选。

## 从 balanced 续训的无回退候选

进一步从旧 `balanced` 父头用 listen110 新语料续训 2,200 步、宽度 32，得到 `n1_listen_listen110pa.pt`。报告参数 237,009，最终损失 0.0787，权重 SHA 与 [训练报告](natlife/results/train_n1_listen_listen110pa.json) 一致。同评测结果为：

| 组 | balanced 父头 | listen110pa |
|---|---:|---:|
| 事件 | 24/96 | 43/96 |
| 纠正 | 9/24 | 17/24 |
| 撤回 | 24/24 | 24/24 |
| 空输入 | 24/24 | 24/24 |
| 无关输入 | 22/24 | 22/24 |

事件和纠正继续提升，撤回、空输入和无关拒答没有回退；自然开发集为 118/150、双方完全正确 49 对。相比从头候选的 121/150，它牺牲少量自然集通过数来恢复无关拒答护栏，因此选为下一轮联合／floor 训练的优先父候选。它仍没有接入线上 `n1_listening_attending` 分层状态机，本轮 **不替换默认权重**。公开汇总见 [listening110_candidate_summary.json](natlife/results/listening110_candidate_summary.json) 与三份 `listening_eval_*` 报告。


## floor 候选未晋升

把 listen110 封闭视图接到现有 floor 观察头续训 2,200 步、宽度 48，从 `n1_listen_editsb1`（SHA `3d6c9c9690993f9779d14c443dd5c9558e0157486da6b9e6cd111d2487e2d10a`）得到 `n1_listen_editslisten110floor.pt`。报告参数 277,966，最终训练损失 0.088599；教师封闭视图为 4,057 行、训练／开发／测试 744／75／92 对，哈希 `a2acacec8a32959ab53ea195db154c51e6e7e7d4b802e3342bd3d640d907c677`。权重 SHA 与 [训练报告](natlife/results/train_n1_listen_editslisten110floor.json) 一致。

同报告使用 `--observation n1_listen_editslisten110floor` 做候选对照，不替换默认头。与线上 `floor1` 的同评估比较如下（两组的自然开发 cohort 不同，130/150 与 405/480 不能直接当作同一通过率比较）：

| 指标 | floor1 | listen110floor 候选 | 结论 |
|---|---:|---:|---|
| hold | 8/16 | 8/16 | 持平 |
| keep_open | 14/16 | 14/16 | 持平 |
| release | 8/8 | 8/8 | 持平 |
| continue | 7/8 | 8/8 | +1 |
| event | 64/96 | 64/96 | 持平 |
| investment | 32/48 | 32/48 | 持平 |
| feeling | 64/96 | 48/96 | -16，回退 |
| correction | 19/24 | 18/24 | -1，回退 |
| withdraw | 24/24 | 24/24 | 持平 |
| empty | 24/24 | 24/24 | 持平 |
| unrelated | 22/24 | 21/24 | -1，回退 |

候选在 `feeling`、`correction` 和 `unrelated` 上触发无回退门控失败，因此只保留为实验记录，**不晋升线上默认观察头**。公开报告见 [listening_floor_listen110floor.json](natlife/results/listening_floor_listen110floor.json)。
