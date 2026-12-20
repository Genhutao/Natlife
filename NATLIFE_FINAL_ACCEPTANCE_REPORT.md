# Natlife 最终验收报告（原型范围）

> 日期：2026-12-19  
> 范围：**N0–N1b / Round 1–6 个人原型验收**；资源门槛项 R1/R3 不在本轮“已验收”范围，未宣称完成。  
> **范围修正（用户明确指示）**：Natlife 是**通用聊天模型**，**不做安全限制/拒答/权限门控**；原 A7 安全外部门控与 R2 属于越界，已从代码、测试、验收与真实模型评测中移除（`natlife/safety.py`、`tests/test_natlife_safety.py` 已删除；`blocked/permission_ok/refusal` 逻辑与用例已移除）。记忆删除/冲突/核验/澄清是数据正确性与对话质量行为，不是内容安全限制。  
> 仓库：<https://github.com/Genhutao/Natlife>（私有）；纯自研栈，以 Adhara2 工程为底座（git submodule），不使用 Qwen 等外部基座。  
> 2026-12-20 更新。完整记录见 [Galaxy 验证](GALAXY_VALIDATION.md) 与 [运行手册](GALAXY_RUN.md)。

## 1. 验收结论

**在“N0–N1b 个人原型”范围内，A0–A6、A8、A9 达到验收标准（A7 已按用户指示移除）。** 这表示：

- 架构、稀疏容量/有界激活、层级路由/分页、习惯与深思仲裁、状态/情感/片状记忆接口、离线巩固/成长、受控合成行为训练/评测、成本指标与文档/GitHub 均有**可运行代码、自动化测试、可复现探针与诚实边界**；
- 不等于已经拥有一个通用、强能力、可生产的个人 AI：真实大规模预训练、自由对话/人格生成、真实设备分页/能耗仍属 R1/R3。

## 2. 验收矩阵（摘要）

| ID | 能力 | 状态 | 关键证据 |
|---|---|---|---|
| A0 | 仓库与可复现 | ✅ Done | 96 项测试通过，基座和适配器保留本地 |
| A1 | 纯自研架构/工程底座 | ✅ Done | [NATLIFE_ARCHITECTURE.md](NATLIFE_ARCHITECTURE.md)、[ADHARA2_ARCHITECTURE_AUDIT.md](ADHARA2_ARCHITECTURE_AUDIT.md) |
| A2 | 稀疏容量与有界激活 | ✅ Done（原型级） | 惰性出生/晋升回滚/Top-k；层级路由每层 miss ≤8 行（flat 16）；LRU 热集分页 + 磁盘冷存储；[hierarchical_probe.json](natlife/results/hierarchical_probe.json) |
| A3 | 习惯/路径与深思仲裁 | ✅ Done（原型级） | SQLite 习惯库、重复核验成功才激活、冲突/HCE/不确定/低 P/A 切 verify/deliberate、失败降级/退休、回滚/过期/重置；[habit_probe.json](natlife/results/habit_probe.json) |
| A4 | 状态/情感/片状记忆接口 | ✅ Done（原型级） | 片状记忆 gist/detail/冲突/删除/背书；一个情感核心 + 四通道/表达头；StateAdapter 零初始化出生安全；PatchMemoryBridge；6 项适配器测试；[natlife/personal_state.py](natlife/personal_state.py) 接入 Anchor/结构化自我模型（目标栈/能力边界/偏好/置信度）与有界上下文；3 项测试 |
| A5 | 离线巩固与成长 | ✅ Done（原型级） | 记忆/习惯巩固；adapter held-out 验证门控与回滚、基座冻结；专家候选晋升/回滚；JSONL 审计/版本；[consolidation_probe.json](natlife/results/consolidation_probe.json) |
| A6 | 行为、情感、习惯与真实生成 | ✅ Done（原型级） | [受控行为](natlife/results/behavior_probe.json) 留出 0.95，生成成绩见下文 |
| A8 | 设备与成本指标 | ✅ Done（原型级） | tiny 实测 forward mean 3.85ms/P50 4.14/P95 5.28ms、RSS≈0.298GB、能量代理 0.305/0.914mJ（15W/45W 假设）；personal-v0 解析：initial 228.6M / capacity 833.4M / active 52.0M（capacity 占比 6.24%）；[cost_probe.json](natlife/results/cost_probe.json) |
| A9 | 文档与同步 | ✅ Done | 运行手册、验收矩阵与逐题输出 |
| A10 | 上下文 | ✅ Done | [两套上下文](CONTEXT_ACCEPTANCE.md) |
| A11 | 人格、情绪与角色 | ✅ Done | [25 题及补充情境](PERSONA_ACCEPTANCE.md) |

## 3. 关键实测（CPU tiny/受控合成环境）

| 项 | 结果 | 诚实边界 |
|---|---|---|
| 稀疏核心 N0 | 4→8→16 惰性专家：总参数增长，active expert 参数不变；出生 logits 0 变化 | toy FFN，非语言模型 |
| N1 接线 | 4→8→16 总专家：总参数 2.26M→2.56M；active expert 66,432、router 上界 520 不变；出生 0.0；晋升后变化 0.478、回滚 0.0；habit 命中读 2 行、logits 差 ~1e-7 | tiny 2 层 d=64；32K 词表占比大；无能力结论 |
| 层级路由 | 16 promoted：每层读行 8（flat 16）；active router 上界 1,040 vs 2,080；active 总量不随容量内 promoted 增长 | 容量固定 G·S=16；超容量需新层级 |
| 分页 | 热集 ≤ max_hot；选中专家必为热；分页/无分页输出一致；磁盘冷存储可重载 | 原型机制；真实设备 offload/量化 R3 |
| 习惯/仲裁 | 2 次核验成功成习惯；快路由/冲突 verify/失败回退/回滚均 1.0 | 非完整深思规划器；信号外部传入；无安全/拒答门控 |
| 离线巩固 | adapter held-out Δ−0.1572 接受、基座 digest 不变；失败恢复快照；专家受控验证 good 接受/bad 回滚；审计 6 类 | adapter 为机制验证；专家门控用受控指标 |
| 行为/情感 | 动作 held-out 0.95（train 1.0）；情感/行为 held-out 1.0；记忆/习惯 1.0 | 合成关键词模板、小样本、过拟合；非自由生成/真实人格 |
| 成本 | tiny RSS≈0.30GB；A6 训练≈18.8s、eval≈41ms；habit 命中延迟无可测收益（2.657 vs 2.656ms） | 能量为代理估计；目标规模为解析估算 |

## 3.5 Galaxy 真实模型复核

Galaxy v0.1 在同一 Adhara2 0.3B 上按任务选择项目、社交或通用 LoRA。数据覆盖 40 个项目，分阶段去重得 1,587 条完整输入。v0.2 的秩 16 有 9.53M 个可训练参数，本轮 220 个模块上最高秩 36，达 21.44M。启用冻结权重的 96 项测试全部通过。

[上下文](CONTEXT_ACCEPTANCE.md) 的星桥 24 轮与云桥 48 轮都召回全部 4 个事实，接续与概念题全过。依赖结构化片状记忆。[人格和角色](PERSONA_ACCEPTANCE.md) 从原 v0.1 的 18/25、v0.2 的 20/25 和角色专用版的 23/25 提高到 25/25。常规能力从 15/26、18/26 提高到 25/26，迁移题 29/32，能力分支另测新题 16/20。成对改变条件后仍会出错，详见 [评分与失败样例](GALAXY_VALIDATION.md)。

[异步任务](natlife/autonomy.py) 以学习得到的分类头在继续想、继续执行、并行或结束之间决策。两路生成实测重叠 2.157 秒，空闲时可回顾最近任务并自由联想。[个人学习](natlife/experience.py) 用核验后的纠错训练隔离副本。模拟派单实验从秩 36 增至 40，重载后同类新实体从 0/8 到 8/8。跨领域长期进步、主观情感和可靠的开放任务执行仍无证据。

RX 5500 XT 上三份适配器共 9 项 DirectML 贪心序列与 CPU 一致。另测 Vulkan 教师。

## 4. 未完成/资源门槛项（不宣称）

| ID | 项 | 说明 |
|---|---|---|
| R1 | N2+ 大规模预训练与真实助手能力 | 见 [成对测试和错题](GALAXY_VALIDATION.md)。当前仍有基本计算和方向判断错误 |
| R3 | 真实设备专家分页/量化、峰值内存/能耗 | 当前仅机制与 tiny 测量；目标 personal-v0 为解析估算 |

> 安全/拒答/权限门控不在本项目范围（用户明确：通用聊天模型，不做安全限制）；原 A7 与 R2 已移除。

## 5. 复现

```bash
# 有本地 Adhara2 权重时启用冻结模型测试
FUSION_TEST_FROZEN=1 python -m pytest tests -q
python -m natlife.benchmark
python -m natlife.model_benchmark
python -m natlife.hierarchical_benchmark
python -m natlife.habit_benchmark
python -m natlife.consolidation_benchmark
python -m natlife.behavior_benchmark
python -m natlife.cost_benchmark
# 需要本地基座、适配器及评测记录，复现步骤见 GALAXY_RUN.md
python -m natlife.verify_release final36
python -m natlife.galaxy_runtime
```

## 6. 结论

本次结论限于 Natlife 原型及上述 Galaxy 实测。R1、R3 未完成。
