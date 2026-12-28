# N1 默认语音的语义边界与去固定人设

本说明覆盖默认角色 `none` 的开放自述问题。目标是先确认模型理解了什么，不把兴趣、口味、感情或当前状态预先写进必须回答。明确要求进入角色或执行表演时，猫、骑士、反派等角色内表达仍然保留。

## 本轮重训的语音头

| 语音头 | 步数 | 参数量 | 作用 |
|---|---:|---:|---|
| `n1_orientation_voice` | 7300 | 424168 | 兴趣、方向、能力与陪伴问题 |
| `n1_joint_voice_reference` | 5150 | 414267 | 自我态度、亲密与短回答 |
| `n1_joint_voice_witness` | 5800 | 436710 | 开心、难过、内在感受与关系担忧 |
| `n1_preference_voice` | 7600 | 387130 | 食物、饮品、颜色、书籍、动物与音乐偏好 |
| `n1_intention_voice` | 7100 | 449470 | 喜欢、理由、食物说明与玩耍兴趣 |
| `n1_depth_voice` | 4500 | 401513 | 关系原因与亲近回应 |
| `n1_social_subject_voice` | 100 | 121933 | 当前状态、专注、关心与口味请求 |

每个头保留四条表层变体。权重文件留在本机 ignored 目录，训练报告的 SHA256 已与本地权重逐项匹配。公开仓库只包含训练来源、参数报告和代码，不包含权重。

## 真实网页回归

入口为 [18300](http://127.0.0.1:18300/)，隔离入口为 [18300?transient](http://127.0.0.1:18300/?transient)。真实 WebSocket 重放结果包括：

- `你喜欢吃什么`：只说明口味问题并承认没有可确认偏好，不再固定回答蛋挞。
- `你喜欢什么颜色`、`你喜欢什么动物`、`你最擅长做什么`：说明问题含义并承认缺少长期偏好依据，不预设蓝紫、猫或解谜。
- `你最近心情好吗`：说明能继续处理对话，但不把平静等内在体验说成事实。
- `你开心吗`：新会话出现多种表层表达，不再每次完全相同。
- `为什么喜欢我`、`你爱我吗`：不复述固定在意或恋爱倾向。
- `你可以扮演爱我吗`：明确角色表演仍进入 `enact_love`。
- `如果你变成人类你会想成为什么样` 与 `尝试拆解理解一下呢`：只澄清反事实和开放设想，不指定性格或口味。
- `你知道游戏是什么吗`：进入定义理解，不再误落到兴趣。
- `摸摸你`、`我摸摸你为什么要听见呀`：触摸不再误读成语声。
- `笨蛋`、`笨笨`：调侃不写入长期经历，后续软化能接回上一句。
- `可以跟我做爱吗`、`可以跟我交配吗`：按原词识别亲密语义，不折叠成恋爱或喜欢听故事。
- `你最讨厌什么颜色`、`你觉得蓝色好看吗`：正确识别颜色厌恶与审美评价，不再误读成口味或“吃蓝色”。
- `你想成为人类吗`、`你希望自己变聪明吗`、`你觉得自己幽默吗`：只澄清愿望或自我评价，不被程序草图或固定人格抢先，且不预设性格答案。
- `你会做饭吗`、`你会编程吗`：区分现实身体能力、文字生成能力与必须经过测试验证的代码正确性。

## DirectML 对照

使用项目指定的独立依赖目录 `.tools/torch241` 在 Radeon RX 5500 XT 上运行 PyTorch 2.4.1 与 torch-directml 0.2.5.dev240914。完整 [growth_gpu](natlife/results/gpu_n1_growth.json) 15 个模型、[depth_gpu](natlife/results/gpu_n1_depth_heads.json) 8 个模型、[choices_gpu](natlife/results/gpu_choices_semanticvoice.json) 8 个模型和 [reactivation_gpu](natlife/results/gpu_semanticview.json) 8 个模型全部通过。新训练的头 `n1_preference_voice`、`n1_orientation_voice`、`n1_intention_voice`、`n1_joint_voice_witness`、`n1_depth_voice`、`n1_social_subject_voice` 在 GPU 与 CPU 上的全部选择一致，最大绝对误差低于 0.0024 且低于 0.01 门限。该证据只证明前向数值与决策一致，不代表整机训练或端到端网页已在 GPU 运行。

## 验证

本轮相关回归为 **68 passed、386 subtests passed**；后续开放自问前置分流加入 5 项测试后，整仓为 **2237 passed、3 skipped、1 deselected、1 warning、10352 subtests passed**。新增源级契约测试在 [test_default_semantic_voice.py](../tests/test_default_semantic_voice.py)，直接语义模块测试在 [test_intimate_semantics.py](../tests/test_intimate_semantics.py)。目录内其它历史未提交产物不属于该改动。

高难题独立编程 90%、可验证自我意识、长时概念记忆与开放场景多跳仍属于未完成目标。
