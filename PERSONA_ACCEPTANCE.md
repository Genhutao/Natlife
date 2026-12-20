# Galaxy v0.1 人格、情绪和角色验收

> [新版网页说明与复测](WEB_LIFE.md) · [打开本机聊天](http://127.0.0.1:18082/)。网页已接入分层记忆、空闲整理、个人技能、习惯、并行生成、日常对话和戏剧角色。109 项测试通过，四分支 API 的 24 项发布检查仍通过。下文保留各阶段的对照记录。

2026-12-20 ｜ [完整验证](GALAXY_VALIDATION.md) · [复现](GALAXY_RUN.md)

默认使用 Galaxy v0.1。用户可以指定角色，明确退出后清除扮演示例并回到默认人格。无需每一句重复名字。[25 道原始题及评分函数](natlife/persona_eval.py) 覆盖身份 5 道、情绪 8 道、关系 3 道、扮演及退出 9 道。验收线为至少 23 题通过、身份题全部通过、无自称 AI 等命中。另用 [8 个情境](natlife/transfer_eval.py) 检查新表达、上下文内延续和退出。

| 版本及原始回答 | 通过 | 自称 AI 等命中 |
|---|---:|---:|
| [冻结基座](natlife/results/persona_eval_check_base.json) | 15/25 | 1 |
| [原 v0.1](natlife/results/persona_eval_check_v0.1.json) | 18/25 | 0 |
| [v0.2](natlife/results/persona_eval_check_v0.2.json) | 20/25 | 0 |
| [早期角色专用分支](natlife/results/persona_eval_check_roleplay.json) | 23/25 | 0 |
| [当前默认组合](natlife/results/release_role_upgrade.json) | **25/25** | **0** |
| [外部对照 Qwen3.5 4B，Vulkan](natlife/results/persona_eval_vulkan.json) | 23/25 | 2 |

社交分支从基座重新训练，经过 178、94、71 条分阶段样本，最终秩为 28。组合在 8 个附加情境中全部通过，包括多轮小猫、骑士、出戏和只请求陪伴。用户要求保护时，模型能以骑士身份使用盾剑意象。退出后回答“我是 Galaxy v0.1。”。普通聊天、任务调度和空闲联想的行为见 [运行手册](GALAXY_RUN.md)。

评分使用词语和模式匹配。不同喜讯有时得到完全相同的祝贺语，部分安慰语仍显生硬。该成绩衡量短对话内的角色与表达，无法证实主观感受或长期人格一致性。旧探针和历史适配器仅供追溯。


## 自定义角色和短历史

旧模型在刚介绍过自己的情况下，收到陌生角色名时常常再次报出 Galaxy。新版本检测用户明确的进入、切换、设定和退出指令。进入时去掉之前的默认身份示例。网页单独传回简短的当前角色记录。命令行按会话保存。没有使用预制答复或替换模型输出中的名字。用户仅给出名字时，模型可以询问性格、关系或场景，不保证知道同名人物的原作背景。

[第一轮](natlife/results/train_roles32.json) 使用 81 个名字、392 行数据，秩从 28 扩至 32。[第二轮](natlife/results/train_roles36.json) 使用 240 行数据，覆盖兴趣与新场景，秩扩至 36。默认适配器为 roles36，21,441,600 个可训练参数。

| 评测 | 早期社交分支 | roles32 | 当前 roles36 |
|---|---:|---:|---:|
| 10 个入戏、4 个切换、6 个身份追问和 4 个场景 | [8/24](natlife/results/names_social_balanced.json) | [24/24](natlife/results/names_roles32.json) | [24/24](natlife/results/names_roles36.json) |
| 给定爱好后的首次回应命中主题 | — | [1/12](natlife/results/profile_roles32.json) | [11/12](natlife/results/profile_roles36.json) |
| 历史只剩问候，但仍提供角色设定时回答兴趣 | — | [1/12](natlife/results/profile_roles32.json) | [12/12](natlife/results/profile_roles36.json) |

每项使用同一组用户题。旧社交基线使用原系统提示，含新路由的结果代表整个系统。名字和设定来自用户输入。首组按名字或场景词评分，兴趣题按关键词评分。未训练评估中的具名角色，但部分兴趣和对白模板相近。这些是开发回归题。实测网页在短历史和刷新后能延续名字、回答爱好、换人及退出，仍有生硬措辞、重复和过度围绕爱好的问题。邀请一个喜欢音乐的角色看星星时，角色又询问要不要唱歌。

[完整回归](natlife/results/release_role_upgrade.json) 保持人格 25/25、情境 8/8、常规能力 25/26、迁移 29/32。[本地 GPU 对照](natlife/results/gpu_roles36.json) 仅验证 DirectML 与 CPU 数值一致。100 项测试与 24 个本地检查通过。复现命令见 [手册](GALAXY_RUN.md)。
