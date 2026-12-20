# Galaxy v0.1 人格、情绪和角色验收

2026-12-20 ｜ [完整验证](GALAXY_VALIDATION.md) · [复现](GALAXY_RUN.md)

默认使用 Galaxy v0.1。用户可以指定角色，明确退出后清除扮演示例并回到默认人格。无需每一句重复名字。[25 道原始题及评分函数](natlife/persona_eval.py) 覆盖身份 5 道、情绪 8 道、关系 3 道、扮演及退出 9 道。验收线为至少 23 题通过、身份题全部通过、无自称 AI 等命中。另用 [8 个情境](natlife/transfer_eval.py) 检查新表达、上下文内延续和退出。

| 版本及原始回答 | 通过 | 自称 AI 等命中 |
|---|---:|---:|
| [冻结基座](natlife/results/persona_eval_check_base.json) | 15/25 | 1 |
| [原 v0.1](natlife/results/persona_eval_check_v0.1.json) | 18/25 | 0 |
| [v0.2](natlife/results/persona_eval_check_v0.2.json) | 20/25 | 0 |
| [早期角色专用分支](natlife/results/persona_eval_check_roleplay.json) | 23/25 | 0 |
| [当前默认组合](natlife/results/release_final36.json) | **25/25** | **0** |
| [外部对照 Qwen3.5 4B，Vulkan](natlife/results/persona_eval_vulkan.json) | 23/25 | 2 |

社交分支从基座重新训练，经过 178、94、71 条分阶段样本，最终秩为 28。组合在 8 个附加情境中全部通过，包括多轮小猫、骑士、出戏和只请求陪伴。用户要求保护时，模型能以骑士身份使用盾剑意象。退出后回答“我是 Galaxy v0.1。”。普通聊天、任务调度和空闲联想的行为见 [运行手册](GALAXY_RUN.md)。

评分使用词语和模式匹配。不同喜讯有时得到完全相同的祝贺语，部分安慰语仍显生硬。该成绩衡量短对话内的角色与表达，无法证实主观感受或长期人格一致性。旧探针和历史适配器仅供追溯。
