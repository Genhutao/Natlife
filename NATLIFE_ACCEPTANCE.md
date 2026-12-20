# Natlife 验收清单（Acceptance Matrix）

> 目标：把 [NATLIFE_ARCHITECTURE.md](NATLIFE_ARCHITECTURE.md) 的能力逐项做成**可运行、可测试、可复现**的验收证据；未达标项保持 `Partial`/`Planned`，不以探针或文档代替能力。
>
> 验收口径：**当前阶段为 N0–N1b 个人原型验收**（单机 CPU、可复现测试、接口/闭环/小规模行为训练与评测）；N2+ 大规模预训练与生产级部署需算力/数据决策，单独列为资源门槛项，不混入本轮“已验收”结论。
>
> 每项验收必须同时具备：① 可运行代码/接口；② 自动化测试；③ 可复现命令与结果；④ 文档/限制说明。
>
> **范围修正（用户明确指示）**：Natlife 是**通用聊天模型**，**不做安全限制/拒答/权限门控**；此前 A7 安全外部门控属于越界，已从代码、测试、验收与真实模型评测中移除（`natlife/safety.py`、`tests/test_natlife_safety.py` 已删除）。记忆删除/冲突/核验/澄清属于数据正确性与对话质量行为，不是内容安全限制。

## 1. 验收项

| ID | 能力 | 验收标准（Definition of Done） | 当前状态 | 证据/缺口 |
|---|---|---|---|---|
| A0 | 仓库与可复现 | 说明复现步骤并通过全套测试，权重和密钥留在本地 | ✅ Done | [运行手册](GALAXY_RUN.md)，96 项通过 |
| A1 | 纯自研架构与工程底座 | 新核心架构文档；纯自研、无外部基座；Adhara2 作为工程 submodule；明确复用/替换边界 | ✅ Done | [NATLIFE_ARCHITECTURE.md](NATLIFE_ARCHITECTURE.md)、[ADHARA2_ARCHITECTURE_AUDIT.md](ADHARA2_ARCHITECTURE_AUDIT.md)、`.gitmodules` |
| A2 | 稀疏容量与有界激活 | 真 Top-k 稀疏；惰性出生零扰动；总专家增长而 active expert 参数不变；习惯快路径只读 k 行；**miss 路径有界/层级路由**；晋升/回滚；专家分页/按需加载 | ✅ Done（原型级） | [natlife/hierarchical.py](natlife/hierarchical.py)（G=4/S=4/top_groups=1 每层 miss ≤8 行，flat 16 行；active 上界不变；7 项测试 + [hierarchical_probe.json](natlife/results/hierarchical_probe.json)）；[natlife/paging.py](natlife/paging.py)：LRU 热集 + 磁盘冷存储 + 可选 FFN 集成（选中专家必为热、热集≤max_hot、输出与无分页一致；3 项测试）；容量固定 G·S，超容量需新层级；真实设备 offload/量化属 R3 |
| A3 | 习惯/路径与深思仲裁 | 习惯/路径库（情境签名、P/A、版本、过期）；从重复成功轨迹离线形成；快路由命中；不确定/冲突/低 P/A 切深思；失效/回滚 | ✅ Done（原型级） | [natlife/habits.py](natlife/habits.py)、[natlife/runtime.py](natlife/runtime.py)、[tests/test_natlife_habits.py](tests/test_natlife_habits.py) 4 项 + [habit_probe.json](natlife/results/habit_probe.json)：重复核验成功才 active；冲突→verify、HCE/困惑→verify、不确定/新异/情境切换/低 P/A→deliberate、同分歧义→clarify；失败降级/退休、版本回滚、过期/重置；habit 路径 route_hint 生效。边界：不是完整深思规划器；P/A/HCE/困惑为外部信号；无安全/拒答门控；真实习惯获得曲线待 A6 |
| A4 | 状态/情感/片状记忆接口 | 片状记忆接口（gist/detail、冲突、删除、自测）；一个情感核心 + 四通道/表达头，内部状态驱动表达/行为；StateAdapter 将个人状态/情感/证据注入 NatlifeModel；零初始化出生安全；不模拟激素 | ✅ Done（原型级） | 片状记忆 7 测试；[natlife/emotion.py](natlife/emotion.py) + [natlife/adapters.py](natlife/adapters.py)；6 项适配器测试（情感映射可学习、状态出生安全、训练后状态改变输出、记忆删除改变状态/输出）；A6 受控合成情感/行为 held-out（四通道 1.0、行为 argmax 1.0）；真实个人情感/状态效果仍属 R1 资源门槛 |
| A5 | 离线巩固与成长 | 记忆摘要/去重/冲突/删除传播；背书/自测；习惯固化；适配器/专家仅在验证通过后晋升；版本化、回滚；个人数据不进共享基座 | ✅ Done（原型级） | [natlife/consolidation.py](natlife/consolidation.py)、[tests/test_natlife_consolidation.py](tests/test_natlife_consolidation.py) 4 项 + [consolidation_probe.json](natlife/results/consolidation_probe.json)：记忆 consolidate/冲突/背书/删除；习惯固化/过期；adapter held-out 验证通过才接受（Δ−0.1572，base_unchanged=true），失败恢复快照；专家候选受控验证 good 接受/bad 拒绝回滚；JSONL 审计/版本；基座冻结。边界：tiny 未训练模型；专家门控用受控指标；真实能力提升/专家训练属 A6 |
| A6 | 行为、情感与实际生成 | 同时报受控训练与真实模型结果 | ✅ Done（原型级） | [受控合成](natlife/results/behavior_probe.json) 留出 0.95。[真实生成](GALAXY_VALIDATION.md) 常规 25/26，迁移 29/32。R1 未完成 |
| A8 | 设备与成本指标 | 定义目标配置；测 active 参数/峰值 RSS/延迟/能耗估计；习惯快路径相对普通路由的收益；容量增长下 active 峰值不升；给出诚实边界 | ✅ Done（原型级） | [natlife/cost_benchmark.py](natlife/cost_benchmark.py)、[cost_probe.json](natlife/results/cost_probe.json)：tiny 实测 forward mean 3.85ms/P50 4.14/P95 5.28ms、RSS≈0.298GB、能量代理 0.305/0.914mJ（15W/45W 假设，非硬件实测）；habit 命中只读 2 行但 tiny 延迟无可测收益（2.657 vs 2.656ms）；personal-v0 解析估算：initial 228.6M、capacity 833.4M、active 52.0M（capacity 占比 6.24%）、fp32 capacity 3.33GB/active 0.21GB；A6 训练≈18.8s、eval≈41ms；真实设备峰值/能耗/规模属 R3/R1 |
| A9 | 文档/验收/同步 | 验收矩阵、测试命令、结果 JSON、限制说明；GitHub 同步 | ✅ Done | 本文件 + [NATLIFE_FINAL_ACCEPTANCE_REPORT.md](NATLIFE_FINAL_ACCEPTANCE_REPORT.md) + [NATLIFE_VISION_COVERAGE.md](NATLIFE_VISION_COVERAGE.md) + [CONTEXT_ACCEPTANCE.md](CONTEXT_ACCEPTANCE.md) + README + 架构文档 + 各 probe JSON；GitHub `Genhutao/Natlife` 同步 |
| A10 | 上下文 | 两场景接续至少 0.8，最远召回至少 0.75，概念满分 | ✅ Done | [24 与 48 轮结果](CONTEXT_ACCEPTANCE.md)，三项均 1.00，依赖 PatchMemory |
| A11 | 人格与情感 | 至少 23/25、身份题全过、无自称 AI 等命中 | ✅ Done | [角色与情绪](PERSONA_ACCEPTANCE.md) 25/25，附加情境全部通过 |

## 2. 资源门槛项（不混入本轮原型验收）

| ID | 项 | 说明 |
|---|---|---|
| R1 | N2+ 大规模 Natlife 预训练/继续训练 | 需 GPU/NPU、语料与训练预算；当前机器无 CUDA；不能声称已完成或已具备强语言/助手能力 |
| R3 | 设备端专家分页/量化实测 | 需目标设备与真实模型规模；原型只验证机制与计数 |

> 安全/拒答/权限门控不在本项目范围（用户明确：通用聊天模型，不做安全限制）；原 A7 与 R2 已移除。

## 3. 本轮目标（Round 1）

- [x] A0 仓库初始化并 push
- [x] A4（接口/接线）：EmotionCore + 四通道/表达头、StateAdapter、PatchMemory 状态桥接接入 NatlifeModel；零初始化出生安全；测试（`tests/test_natlife_adapters.py` 6 项）
- [x] A9：验收矩阵、README、架构文档更新；GitHub push
- 下一轮：A2 miss 路径/层级路由与专家分页；A3 习惯/深思仲裁闭环；A5 离线巩固闭环；A6 行为训练/评测；A8 成本指标

Galaxy v0.1 在同一 Adhara2 0.3B 上按任务选择项目、社交或通用 LoRA。数据覆盖 40 个项目，分阶段去重得 1,587 条完整输入。v0.2 的秩 16 有 9.53M 个可训练参数，本轮 220 个模块上最高秩 36，达 21.44M。启用冻结权重的 96 项测试全部通过。

[上下文](CONTEXT_ACCEPTANCE.md) 的星桥 24 轮与云桥 48 轮都召回全部 4 个事实，接续与概念题全过。依赖结构化片状记忆。[人格和角色](PERSONA_ACCEPTANCE.md) 从原 v0.1 的 18/25、v0.2 的 20/25 和角色专用版的 23/25 提高到 25/25。常规能力从 15/26、18/26 提高到 25/26，迁移题 29/32，能力分支另测新题 16/20。成对改变条件后仍会出错，详见 [评分与失败样例](GALAXY_VALIDATION.md)。

[异步任务](natlife/autonomy.py) 以学习得到的分类头在继续想、继续执行、并行或结束之间决策。两路生成实测重叠 2.157 秒，空闲时可回顾最近任务并自由联想。[个人学习](natlife/experience.py) 用核验后的纠错训练隔离副本。模拟派单实验从秩 36 增至 40，重载后同类新实体从 0/8 到 8/8。跨领域长期进步、主观情感和可靠的开放任务执行仍无证据。

## 4. 进度日志

- **Round 1（完成）**：验收矩阵；N1b 情感核心/四通道/表达头、StateAdapter、PatchMemoryBridge 接入；6 项适配器测试；GitHub 同步。
- **Round 2（完成首轮）**：A2 层级分组路由 `router_mode="hierarchical"`，容量 16 内 miss 每层 ≤8 行、active 上界不随 promoted 增长；习惯命中只读 k 行；成本/RSS 探针；7 项测试；GitHub 同步。剩余：专家分页/超容量层级、A3/A5/A6 闭环。
- **Round 3（完成）**：A3 习惯库/仲裁/运行时闭环；持久化、形成、快路由、冲突/HCE/不确定/低 P/A 切深思/核验、失败降级/退休、版本回滚、过期/重置；4 项测试 + habit_probe；GitHub 同步。
- **Round 4（完成）**：A5 离线巩固/成长闭环：记忆 consolidate/冲突/背书/删除；习惯固化/过期；adapter 验证门控/回滚/基座冻结；专家候选晋升/回滚；审计/版本；4 项测试 + consolidation_probe；GitHub 同步。
- **Round 5（完成）**：A6 受控合成小规模训练/评测：状态→动作 held-out **0.95 vs 0.25**（移除 blocked 类后）；模板 response-plan rubric 0.95；情感四通道/行为倾向；记忆接地 5 主题；习惯 5 模式；成本；4 项测试 + behavior_probe；GitHub 同步。
- **Round 6（完成，后按用户指示移除安全部分）**：A8 成本/设备探针（tiny 实测 + personal-v0 解析 + 能量代理）；A2 专家热集分页原型；A4/A2/A8/A9 收尾；最终验收报告；GitHub 同步。
- **Vision closure（完成）**：[natlife/personal_state.py](natlife/personal_state.py) 把 Anchor + 结构化自我模型（目标栈/能力边界/偏好/置信度）+ 情感 + 片状记忆组成状态向量，并提供有界、始终保留用户请求的上下文构建；3 项测试；[NATLIFE_VISION_COVERAGE.md](NATLIFE_VISION_COVERAGE.md) 逐条核对架构设想；R1/R3 与经验主张仍列为未宣称。
- A7 和 R2 已按项目要求移除。GPU 实机证据和当前真实能力见 [Galaxy 验证](GALAXY_VALIDATION.md)。
- **后续资源门槛项（未宣称完成）**：R1 N2+ 大规模预训练与真实助手能力；R3 真实设备专家分页/量化与峰值能耗实测。

## 5. 复现命令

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

> 变更能力后需同步更新矩阵与对应实测证据。R1、R3 仍未完成。
