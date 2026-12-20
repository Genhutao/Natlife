# Galaxy v0.1 多轮接续和记忆验收

2026-12-20 ｜ [完整验证报告](GALAXY_VALIDATION.md) · [运行与复现](GALAXY_RUN.md)

从相同的 Adhara2 0.3B 出发，使用可进入角色的统一系统提示重测。原始记录包含逐题回答、预算更正检查、4 种历史策略和模型状态摘要。[测试驱动](natlife/context_matrix.py) 复用 [星桥](natlife/context_eval.py) 和 [云桥](natlife/context_eval_v2.py) 的脚本、提问和评分。表中三项依次是 4 题接续通过率、最远距离的 4 个事实召回率和 5 题概念通过率。目标分别为至少 0.80、至少 0.75 和 1.00。

| 使用 PatchMemory 的模型 | 星桥，间隔 24 轮 | 云桥，间隔 48 轮 |
|---|---|---|
| Adhara2 冻结基座 | [0.50 / 1.00 / 0.60](natlife/results/context_star_base.json) | [0.25 / 0.25 / 0.40](natlife/results/context_cloud_base.json) |
| 原 v0.1 适配器 | [1.00 / 0.50 / 1.00](natlife/results/context_star_v0.1.json) | [0.50 / 1.00 / 1.00](natlife/results/context_cloud_v0.1.json) |
| v0.2，秩 16 | [0.75 / 0.75 / 1.00](natlife/results/context_star_v0.2.json) | [0.75 / 0.75 / 1.00](natlife/results/context_cloud_v0.2.json) |
| **当前 Galaxy，galaxy24** | [**1.00 / 1.00 / 1.00**](natlife/results/context_star_galaxy24.json) | [**1.00 / 1.00 / 1.00**](natlife/results/context_cloud_galaxy24.json) |
| 外部对照 Qwen3.5 4B，Vulkan | [1.00 / 1.00 / 1.00](natlife/results/context_eval_vulkan.json) | [1.00 / 1.00 / 1.00](natlife/results/context_eval_v2_vulkan.json) |

新口径下 v0.2 在星桥漏答负责人，回到云桥时漏答评审日。当前分支分别同时答出周宁和下周五、顾行和下周四，更正后的预算分别为 131,200 和 152,300 元，未带出旧值。40 个训练项目中排除了两个评估项目。

## 记忆方式对结果的影响

下表给出当前分支在各距离的事实召回率。星桥按 0、4、8、16、24 轮排列，云桥按 0、8、16、24、32、48 轮排列。

| 策略 | 星桥 | 云桥 |
|---|---|---|
| 滑动窗口 | 1 / 0 / 0 / 0 / 0 | 1 / 0 / 0 / 0 / 0 / 0 |
| 受限全历史 | 1 / 1 / 0 / 0 / 0 | 1 / 0 / 0 / 0 / 0 / 0 |
| 全历史 | 1 / 1 / .75 / 1 / .75 | 1 / .75 / 1 / .75 / .75 / 0 |
| 片状记忆 | 1 / 1 / 1 / 1 / 1 | 1 / 1 / 1 / 1 / 1 / 1 |

两套测试均由脚本将项目事实、线索和概念写入记忆。运行时可用 `/remember` 手动写入并替换同名来源。结果依赖检索与提示构造，未证明自由对话能自动抽取所有事实、任意长度上下文或跨会话永久记忆。批量评测延迟含共享计算。默认推理在 CPU 上运行，原生 GPU 对照见 [DirectML 记录](natlife/results/gpu_galaxy24.json)。
