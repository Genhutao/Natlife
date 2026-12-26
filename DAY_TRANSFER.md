# 跨日经验的撤回、保留和引用

2026-12-26，实验读头 days15、days16。只训练事件外层的言语行为。问题是同一件事在被叙述、被撤回、被要求保留、作为引语、假设和否认时，模型能否改变写入意图。此处不根据词表改写用户消息。

## 读数

[原始审计](natlife/results/speech_audit_a103.json)用于发现不足。[再次审计](natlife/results/speech_audit_b104.json)把 40 件事各写为 6 种语境，每种语境同时检查有日期和无日期的输入。每列满分 40，两个版本都正确才计一分。第一轮结果已知，这组属于回归。新增训练排除了所有 480 个归一化表面形式。这里没有证明语义独立。

| 模型 | 叙述 | 撤回 | 保留 | 引语 | 假设 | 否认 | 六项全对 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| days12 | 40 | 0 | 0 | 14 | 37 | 30 | 0 |
| days15 | 40 | 30 | 20 | 23 | 37 | 40 | 0 |
| days16 | 40 | 40 | 34 | 30 | 37 | 40 | 21 |

三者的原有地址与内容参数摘要一致。外层分类正确仍可能因低置信度、对象定位失败、删除目标错误或生成失败而无法作答。days16 的常规开发行完整正确 2621/2721，低于上轮的 2626。当前最大缺口之一是长引语边界。

## 端到端核对

- studio224 和同一组读写条件下，days15 与 days16 在[撤回与引用](natlife/results/scope_eval_s101v16.json)均通过 23/24 组。找回位置 12/12，食物 11/12，一组在初始写入就出错。
- 旧盲测题作为回归，days12、days15、days16 的[封存对照](natlife/results/pattern_blind_v89q.json)均为 73/80，成对正确 35/40。days16 的[竞争线索](natlife/results/pattern_compete_r99q.json) 69/80，[固定回放](natlife/results/pattern_eval_v89q.json) 104/120。没有观察到整体回忆率提升。
- 固定回放首次检查为 120/120 空，跨到第 24 日为 104/120 正确，第 180 日为 120/120 空。这是模拟时钟下的读出测试，不能推断真实日历中的自然遗忘。
- 日常网页还有别的解释、角色与表达模块。一条问句出现引用标签，并不证明事件靠模型权重独立恢复。仍需联测多话题、强干扰、跨人物及改口。

## 复现

在有本机 studio224、narrative2400、days12 及相应依赖的环境中运行。使用新标签避免覆盖旧试验。生成盲测答案后的比较沿用同一批输入，记为回归。

```powershell
python -B -m natlife.day_speech_fit --tag days15 --gated --seed 719961 --steps 2700
python -B -m natlife.day_transfer --tag days16
python -B -m natlife.day_speech_audit --tag b104 days12 days15 days16
python -B -m natlife.day_scope_eval --reader days16 --tag s101v16
python -B -m natlife.native_pattern_blind seal --name studio224 --reader days16 --gate d1 --threads 1 --tag v89q
python -B -m natlife.native_pattern_compete --name studio224 --reader days16 --threads 1 --tag r99q
python -B -m natlife.native_pattern_eval --name studio224 --reader days16 --gate d1 --threads 1 --tag v89q
python -B -m natlife.native_pattern_blind compare v89p v89o v89q
```

训练摘要见 [days15](natlife/results/pattern_fit_days15.json) 与 [days16](natlife/results/pattern_fit_days16.json)。不随代码提交对话日志或本机权重。
