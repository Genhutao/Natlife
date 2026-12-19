# Natlife 验收清单（Acceptance Matrix）

> 目标：把 [NATLIFE_ARCHITECTURE.md](NATLIFE_ARCHITECTURE.md) 的能力逐项做成**可运行、可测试、可复现**的验收证据；未达标项保持 `Partial`/`Planned`，不以探针或文档代替能力。
>
> 验收口径：**当前阶段为 N0–N1b 个人原型验收**（单机 CPU、可复现测试、接口/闭环/小规模行为训练与评测）；N2+ 大规模预训练与生产级部署需算力/数据决策，单独列为资源门槛项，不混入本轮“已验收”结论。
>
> 每项验收必须同时具备：① 可运行代码/接口；② 自动化测试；③ 可复现命令与结果；④ 文档/限制说明。

## 1. 验收项

| ID | 能力 | 验收标准（Definition of Done） | 当前状态 | 证据/缺口 |
|---|---|---|---|---|
| A0 | 仓库与可复现 | GitHub 私有仓库同步；README 含快速开始；全套测试通过；无权重/密钥入库 | ✅ Done | [README.md](README.md)、GitHub `Genhutao/Natlife`；`40 passed, 1 skipped` |
| A1 | 纯自研架构与工程底座 | 新核心架构文档；纯自研、无外部基座；Adhara2 作为工程 submodule；明确复用/替换边界 | ✅ Done | [NATLIFE_ARCHITECTURE.md](NATLIFE_ARCHITECTURE.md)、[ADHARA2_ARCHITECTURE_AUDIT.md](ADHARA2_ARCHITECTURE_AUDIT.md)、`.gitmodules` |
| A2 | 稀疏容量与有界激活 | 真 Top-k 稀疏；惰性出生零扰动；总专家增长而 active expert 参数不变；习惯快路径只读 k 行；**miss 路径有界/层级路由**；晋升/回滚；专家分页/按需加载 | ⚠️ Partial（层级路由 Done） | [natlife/hierarchical.py](natlife/hierarchical.py)：G=4/S=4/top_groups=1 时每层 miss ≤8 行（容量 16），flat 16 行；active 上界不变；7 项测试 + [hierarchical_probe.json](natlife/results/hierarchical_probe.json)；缺：真实专家分页/offload、超容量层级扩展、真实规模预算 |
| A3 | 习惯/路径与深思仲裁 | 习惯/路径库（情境签名、P/A、版本、过期）；从重复成功轨迹离线形成；快路由命中；不确定/冲突/低 P/A 切深思；失效/回滚；不绕过权限 | ✅ Done（原型级） | [natlife/habits.py](natlife/habits.py)、[natlife/runtime.py](natlife/runtime.py)、[tests/test_natlife_habits.py](tests/test_natlife_habits.py) 4 项 + [habit_probe.json](natlife/results/habit_probe.json)：重复核验成功才 active；冲突→verify、HCE/困惑→verify、不确定/新异/情境切换/低 P/A→deliberate、同分歧义→clarify；失败降级/退休、版本回滚、过期/重置；外部门控 blocked 且不执行模型；habit 路径 route_hint 生效。边界：不是完整深思规划器；P/A/HCE/困惑为外部信号；真实习惯获得曲线待 A6 |
| A4 | 状态/情感/片状记忆接口 | 片状记忆接口（gist/detail、冲突、删除、自测）；一个情感核心 + 四通道/表达头，内部状态驱动表达/行为；StateAdapter 将个人状态/情感/证据注入 NatlifeModel；零初始化出生安全；不模拟激素；安全外置 | ⚠️ Partial（接口/接线 Done） | 片状记忆 7 测试；[natlife/emotion.py](natlife/emotion.py) 情感核心+四通道/表达头+行为倾向；[natlife/adapters.py](natlife/adapters.py) StateAdapter/PatchMemoryBridge/compose；6 项适配器测试通过（含情感映射可学习、状态出生安全、记忆删除改变状态/输出）；缺：真实行为训练下的情感/状态效果验收（A6） |
| A5 | 离线巩固与成长 | 记忆摘要/去重/冲突/删除传播；背书/自测；习惯固化；适配器/专家仅在验证通过后晋升；版本化、回滚；个人数据不进共享基座 | ✅ Done（原型级） | [natlife/consolidation.py](natlife/consolidation.py)、[tests/test_natlife_consolidation.py](tests/test_natlife_consolidation.py) 4 项 + [consolidation_probe.json](natlife/results/consolidation_probe.json)：记忆 consolidate/冲突/背书/删除；习惯固化/过期；adapter held-out 验证通过才接受（Δ−0.1572，base_unchanged=true），失败恢复快照；专家候选受控验证 good 接受/bad 拒绝回滚；JSONL 审计/版本；基座冻结。边界：tiny 未训练模型；专家门控用受控指标；真实能力提升/专家训练属 A6 |
| A6 | 行为/情感/习惯训练与评测 | 纯自研数据上的小规模训练；评测状态→动作、回复 rubric、记忆接地、情感表达/行为、人格一致、习惯获得/失效、成本；独立 held-out；不夸大能力 | ✅ Done（受控合成原型级） | [natlife/behavior.py](natlife/behavior.py)、[tests/test_natlife_behavior.py](tests/test_natlife_behavior.py) 4 项、[behavior_probe.json](natlife/results/behavior_probe.json)：纯自生成 200 train/50 held-out（不同措辞句式）；状态→动作 0.78 vs 多数类 0.20，macro-F1 0.7895，trust 子集 0.8333，blocked recall 1.0；模板 response-plan rubric 0.78、执行声称违规 0、无依据数字 0；情感四通道 held-out 1.0/行为 argmax 1.0（合成噪声）；记忆接地 5 主题全 1.0；习惯 5 模式 trials=2、快路由/冲突 verify/失败回退/回滚/门控均 1.0；训练约 36s CPU、RSS≈0.35GB。**边界**：关键词模板、小样本、train 1.0 vs held-out 0.78 过拟合；无自由回复生成/真实人格对话/大规模预训练；“人格一致”仅覆盖 trust/拒绝/核验动作策略；真实能力属 R1 |
| A7 | 安全外部门控 | 外部门控不占激活核心/不是人格构成；权限、删除/撤销传播、迟到回执隔离、审计；不得被习惯/情感/记忆绕过 | ⚠️ Partial | `fusion` 已有操作意图/回执/对账/迟到隔离/删除清洗与 Phase 0 检查；Natlife `HabitRuntime` 已接入 `permission_ok=False → blocked` 且不执行模型（A3 测试）；缺：统一外部门控/权限/审计与记忆删除/迟到回执在 Natlife 路径的完整验收 |
| A8 | 设备与成本指标 | 定义目标配置；测 active 参数/峰值 RSS/延迟/能耗估计；习惯快路径相对普通路由的收益；容量增长下 active 峰值不升；给出诚实边界 | ⚠️ Partial | Round 2 tiny 成本：active 上界、每层读行、forward/backward ms、RSS≈0.31GB、habit hit 1.20ms vs miss 1.84ms；Round 5：动作头训练 36s CPU、eval 50 例 83ms、RSS≈0.35GB；缺：目标设备配置、峰值内存/能耗测量、真实规模与多次统计 |
| A9 | 文档/验收/同步 | 验收矩阵、测试命令、结果 JSON、限制说明；GitHub 同步 | ⚠️ In progress | 本文件；每轮更新并 push |

## 2. 资源门槛项（不混入本轮原型验收）

| ID | 项 | 说明 |
|---|---|---|
| R1 | N2+ 大规模 Natlife 预训练/继续训练 | 需 GPU/NPU、语料与训练预算；当前机器无 CUDA；不能声称已完成或已具备强语言/助手能力 |
| R2 | 生产级多用户/安全/合规 | 需部署与安全评审；当前只做外部门控原型与验收 |
| R3 | 设备端专家分页/量化实测 | 需目标设备与真实模型规模；原型只验证机制与计数 |

## 3. 本轮目标（Round 1）

- [x] A0 仓库初始化并 push
- [x] A4（接口/接线）：EmotionCore + 四通道/表达头、StateAdapter、PatchMemory 状态桥接接入 NatlifeModel；零初始化出生安全；测试（`tests/test_natlife_adapters.py` 6 项）
- [x] A9：验收矩阵、README、架构文档更新；GitHub push
- 下一轮：A2 miss 路径/层级路由与专家分页；A3 习惯/深思仲裁闭环；A5 离线巩固闭环；A6 行为训练/评测；A7 安全外部门控；A8 成本指标

> 当前全套测试：**65 passed, 1 skipped**（`test_fusion_phase0.py`、`test_patch_memory.py`、`test_natlife_core.py`、`test_natlife_model.py`、`test_natlife_adapters.py`、`test_natlife_hierarchical.py`、`test_natlife_habits.py`、`test_natlife_consolidation.py`、`test_natlife_behavior.py`）。

## 4. 进度日志

- **Round 1（完成）**：验收矩阵；N1b 情感核心/四通道/表达头、StateAdapter、PatchMemoryBridge 接入；6 项适配器测试；GitHub 同步。
- **Round 2（完成首轮）**：A2 层级分组路由 `router_mode="hierarchical"`，容量 16 内 miss 每层 ≤8 行、active 上界不随 promoted 增长；习惯命中只读 k 行；成本/RSS 探针；7 项测试；GitHub 同步。剩余：专家分页/超容量层级、A3/A5/A6/A7 闭环。
- **Round 3（完成）**：A3 习惯库/仲裁/运行时闭环；持久化、形成、快路由、冲突/HCE/不确定/低 P/A 切深思/核验、失败降级/退休、版本回滚、过期/重置、外部门控先于执行；4 项测试 + habit_probe；GitHub 同步。
- **Round 4（完成）**：A5 离线巩固/成长闭环：记忆 consolidate/冲突/背书/删除；习惯固化/过期；adapter 验证门控/回滚/基座冻结；专家候选晋升/回滚；审计/版本；4 项测试 + consolidation_probe；GitHub 同步。
- **Round 5（完成）**：A6 受控合成小规模训练/评测：状态→动作 held-out 0.78 vs 0.20；模板 response-plan rubric；情感四通道/行为倾向；记忆接地 5 主题；习惯 5 模式；成本；4 项测试 + behavior_probe；GitHub 同步。
- **下一轮（Round 6）**：A7 统一安全外部门控/审计/删除/迟到回执在 Natlife 路径的完整验收；A8 目标设备/峰值内存/能耗/成本统计；A2 专家分页/超容量层级；最终验收报告与 GitHub 同步。

## 5. 复现命令

```bash
python -m pytest tests/test_fusion_phase0.py tests/test_patch_memory.py \
  tests/test_natlife_core.py tests/test_natlife_model.py \
  tests/test_natlife_adapters.py tests/test_natlife_hierarchical.py \
  tests/test_natlife_habits.py tests/test_natlife_consolidation.py \
  tests/test_natlife_behavior.py -q
python -m natlife.benchmark
python -m natlife.model_benchmark
python -m natlife.hierarchical_benchmark
python -m natlife.habit_benchmark
python -m natlife.consolidation_benchmark
python -m natlife.behavior_benchmark
```

> 每次能力变更后更新本表与证据；只有全部在范围项（A0–A9）达到 Done 才可宣告本轮验收完成。
