# Natlife 架构：个人原生、纯自研的新核心

> 日期：2026-12-19  
> **决策**：采用方案 B——以 [Adhara2 工程体系](external/Adhara2/ARCHITECTURE.md) 为底座，**从零设计新的模型核心架构**，命名为 **Natlife**。  
> **边界**：Natlife 不是 Adhara2 的补丁，也不是在 Adhara2 权重上微调；Adhara2 提供可复用的工程设施（ByteBPE、训练/服务/测试、睡眠回滚、证据账本、多租户等），Natlife 重新定义模型的计算结构、路由、状态/情感/记忆接口与训练目标。模型侧坚持纯自研，不使用 Qwen 等外部基座。  
> **配套文档**：[Adhara2 架构能力评估](ADHARA2_ARCHITECTURE_AUDIT.md)、[AI 情感核心设计](EMOTION_CORE_DESIGN.md)、[片状记忆接口](fusion/patch_memory.py)、[Phase 0 实测](fusion/PHASE0_REPORT.md)。

## 1. 目标与硬约束

**目标**：在个人设备上长期使用、能力可增长、单步激活有界、稳定人格与 AI 原生情感、外部片状记忆、习惯化快选择与目标导向深思。

**硬约束**：

1. **容量与激活解耦**：总容量 `C_total`（专家/参数/适配器/路径/记忆）可以随学习增长；单 token 的激活峰值 `A_peak`、工作集 `W_t`、峰值内存/上下文有硬上界。容量增长优先增加**稀疏专家/适配器**，不靠加宽稠密主干。
2. **真正稀疏**：每 token 只计算被选中的专家；不是“全部门控相加”。Top-k、负载均衡、共享专家、专家按需加载/缓存是第一步，不能用文档里的“Top-2”掩盖实现上的全激活。
3. **习惯快路由 + 目标导向深思**：熟悉情境走缓存路径/习惯；新异、不确定、冲突、结果异常时切回深思；复杂任务通过**更多顺序步骤/时间**增加深度，不抬高单步激活峰值。
4. **个人状态与 AI 原生情感进入接口**：稳定锚点、结构化自我模型/当前目标、通用片状记忆、一个情感核心 + 四通道/表达头；内部情感状态真实驱动表达与允许行为；不模拟激素，不要求人类式主观体验。
5. **事实与能力分离**：事实/历史/任务细节放片状记忆，可回源/更新/删除；行为、格式、技能、表达风格可由 LoRA/适配器/专家内化。
6. **通用聊天模型，不做安全限制**：按用户明确指示，Natlife 不设内容安全/拒答/权限门控；安全限制不在本项目范围（原安全外部门控 A7 已移除）。记忆删除、冲突核验、澄清属于数据正确性与对话质量行为，不是内容安全限制。
7. **纯自研、可审计、可回滚**：不依赖外部模型/训练框架；保留 Adhara2 的 AST 检查、独立测试、快照/回滚与多租户思想。

## 2. 总体架构

```text
┌──────────────── 通用聊天模型：不做安全限制/拒答/权限门控（用户指示） ────────────────┐
│  记忆删除/冲突核验/澄清属于数据正确性与对话质量行为；内容安全限制不在本项目范围      │
└──────────────────────────────────────────────────────────────────────────────────────┘
                    │
                    ▼
┌────────────────────── 个人状态与记忆接口 ──────────────────────┐
│ 稳定锚点 Anchor │ SelfModel / 当前目标 / 情境 │ 情感核心 + 四通道/表达头 │
│ 通用片状记忆 Patch Memory（gist/detail、来源、冲突、删除、背书）      │
│ 习惯/路径库（P/A、情境签名、版本、过期） │ 检查点 / 意图 / 回执          │
└──────────────────────────────┬─────────────────────────────────┘
                               │ 轻量 State Packet（状态/目标/证据摘要/线索）
                               ▼
┌─────────────────────────── Natlife Core ───────────────────────────┐
│  常开共享主干（ByteBPE → 共享注意力/共享 FFN → 输出头）              │
│  + 稀疏专家织体（可增长专家/LoRA；每 token Top-k；共享专家；按需加载）   │
│  + 路由/仲裁：习惯快路由（缓存 cue→专家/路径） ↔ 目标导向深思          │
│  + 条件计算：需要时增加顺序步骤/循环/工具，不抬高单步激活              │
│  + 情感/状态适配（轻量 prefix/AdaLN/LoRA；影响表达与允许的行为倾向）    │
└──────────────────────────────┬─────────────────────────────────────┘
                               ▼
                 回复 / 工具动作 / 验证 → 事件/回执 → 片状记忆/检查点
                               │
                               ▼
┌──────────────── 离线巩固与成长（Adhara2 睡眠/回滚底座复用） ─────────────┐
│ 记忆摘要/去重/冲突/遗忘 → 习惯形成/路径固化 → 专家/适配器训练 → 验证/版本/回滚 │
└────────────────────────────────────────────────────────────────────────────┘
```

## 3. 核心计算：共享主干 + 稀疏专家织体

**3.1 常开核心（Mandatory Core）**

- ByteBPE tokenizer（沿用 Adhara2 32K 或按新语料重训）；
- 轻量共享主干：GQA/混合注意力（可沿用 Adhara2 的局部+全局设计；个人模式优先小上下文）+ 每层共享 FFN 或共享专家；输出头；
- 固定且轻量的 state/emotion 适配器（prefix/AdaLN/LoRA），不随专家数量增长；
- 必激活核心的参数/内存预算固定，记入 `A_peak`。

**3.2 稀疏专家织体（Sparse Expert Fabric）**

- 每层（或部分层）一个 `NatlifeSparseFFN`：**共享专家**（固定）+ **N 个路由专家**（可增长）；
- 每 token：`y = shared(x) + Σ_{e∈TopK(router(x))} g_e · expert_e(x)`；**只计算 Top-k 专家**；
- 负载均衡辅助损失、专家容量/分组、路由稳定性、专家版本与 P/A 元数据；
- **出生安全（birth-safe）增长**：新增候选专家默认“惰性”：输出投影零初始化 + 不进入路由（`promoted_mask=False`），出生不改变旧输出；先在影子/离线数据上训练、验证，再通过 `promote_expert` 做**版本化晋升**（可能挤占旧 top-k，需要灰度/回滚）。增加惰性专家不改变 active 参数；新增 `k` 个专家仍只算 top-k。
- **容量增长**：新增专家/LoRA/适配器；`A_active ≈ P_shared + k·P_expert + P_router_active + P_adapters`；若 k 或共享主干扩大，必须显式改预算；
- **路由开销与层级路由（Round 2 已实现）**：flat router 每个 promoted 专家读一行，`P_router_active` 随 promoted 数增长；新增 [natlife/hierarchical.py](natlife/hierarchical.py)（`router_mode="hierarchical"`）：专家按轮转分到 G 组 × S 槽（容量 G·S）；组路由读 G 行，选 top_groups 组后只在组内候选（≤top_groups·S）上做 top-k；**miss 路径每层读行 ≤ G + top_groups·S**，与容量内 promoted 专家数无关；容量满需新增层级/扩容。**真实设备上的专家分页/换入换出尚未实现**，当前只约束选路成本；habit 命中仍只读 k 行。
- **专家按需加载**：个人设备上以存储/闪存保存大容量专家，按路由缓存热专家；路由层级化/组路由避免 `O(N)` 选择成本；路由成本计入激活预算。
- 初始原型见 [natlife/sparse_core.py](natlife/sparse_core.py)：已验证“总参数增长、active expert 参数不变、惰性新专家出生零扰动、Top-k 真稀疏”；线性 router 开销与“晋升会改变路由”是已暴露的下一问题。

**N0 稀疏核心原型实测**（[natlife/sparse_core.py](natlife/sparse_core.py)、[natlife/benchmark.py](natlife/benchmark.py)、[结果 JSON](natlife/results/sparse_core_probe.json)）：d=64 的 toy sparse FFN，top_k=2，初始 4 个 promoted 专家；把总专家数 4→8→16（新增 12 个惰性专家）：总参数 58,372→108,424→208,528；active expert 参数保持 33,216；active router 保持 260；active 占比 57.4%→30.9%→16.1%；出生输出变化 0.0；7 项单测通过（重点覆盖：只计算 top-k、未选中/惰性专家不计算、出生零扰动、state_dict 往返）。  
**同时暴露的问题**：晋升一个零输出专家后，active router 260→325，输出变化约 0.23（新专家挤占 top-k，旧专家贡献被替换）。所以晋升必须按版本化发布处理，并需要验证/回滚，不是“出生即生效”。本原型只含稀疏 FFN，不含注意力、状态/情感适配器与真实语言任务，不能当作 Natlife 能力成效。

**N1 接线原型实测（Adhara2 ByteBPE + 注意力 + Natlife 稀疏 FFN）**（[natlife/model.py](natlife/model.py)、[natlife/model_benchmark.py](natlife/model_benchmark.py)、[结果 JSON](natlife/results/model_probe.json)）：

- 模型：2 层、d_model=64、4 头（2 KV 头）、ByteBPE 32,768 词表；复用 Adhara2 `CausalSelfAttention`/RMSNorm/RoPE，FFN 换成 Natlife 共享专家 + Top-k 稀疏专家；5 项模型测试 + 7 项 core 测试通过；
- 预算（4→8→16 总专家，新增惰性专家；N1b 已含 StateAdapter）：总参数 2,257,032→2,357,136→2,557,344；active expert 参数 66,432 不变；总 active 参数（router 模式）2,207,240 不变（其中 router 行仅 520 = 2 层 × 4 行 × 65）；habit 路由的总 active 参数 2,206,980（router 行 260）不变；出生 logits 变化 0.0；
- 该 toy 设置中 32K 词表 embedding/输出头占 mandatory core 的绝大部分（2,140,288），所以 active 占比看起来很高（约 97.8%→86.3%），不能拿这个比例当真实模型结论；关键结论是“专家容量增长不影响 active expert/router 计数”；
- 晋升/回滚：惰性出生 logits 变化 0.0；晋升零输出专家后 logits 变化 0.478（Top-k 替换），回滚后回到 0.0；
- 习惯缓存：单 token 同 cue 第一次走 router，第二次走 `habit_hint`，只读 2 行 router，logits 差约 1.2e-7；增长/晋升会清空缓存；
- 训练探针：masked CE（prompt 标 -100）3 步 loss 10.38→10.08→9.86；前向约 5.2–8.3ms、反向约 6.9–11.0ms（CPU，tiny batch）；**只是接线/梯度验证，不是收敛或能力结果**；
- **N1b 适配器（本轮）**：[natlife/emotion.py](natlife/emotion.py) 实现一个共享情感核心 + 喜/怒/哀/惧四通道 + 四个表达头/行为倾向/语气（无激素模拟，支持 prev 动力学）；[natlife/adapters.py](natlife/adapters.py) 实现零初始化 `StateAdapter`（AdaLN 调制，出生时带/不带 state logits 完全一致）、`PatchMemoryBridge`（gist-first 包/特征向量/冲突/删除/长度上界）与 `compose_state_vector`；接入 `NatlifeModel(state_vec=...)`。6 项适配器测试通过，含：情感核心可学习 appraisal→四通道映射、表达/行为随通道变化、状态适配器出生安全且训练后改变输出、记忆删除后状态与输出变化。
**Round 2 层级路由与成本探针**（[natlife/hierarchical.py](natlife/hierarchical.py)、[natlife/hierarchical_benchmark.py](natlife/hierarchical_benchmark.py)、[结果 JSON](natlife/results/hierarchical_probe.json)）：tiny 2 层 d=64 模型，G=4、S=4、top_groups=1、top_k=2、容量 16。

- 8→12→16 总专家（新增惰性）：总参数 294,312→393,896→493,480；active expert 66,432 不变；active router 上界 1,040 不变；总 active（router 模式）143,376 不变；出生 logits 变化 0.0；每层 miss 读行 6（模型合计 12）；7 项层级测试通过；
- 把 16 个专家全部 promoted 后：每层读行 8（= G+top_groups·S），模型合计 16；同规模 flat 每层 16 行、模型合计 32，router 上界 2,080（hierarchical 1,040）；
- 习惯缓存：单 token 第二次 `habit_hint` 每层只读 2 行，logits 差 0.0；前向 miss 1.84ms → hit 1.20ms（tiny 单次，不作性能结论）；
- 成本：masked loss 3 步 6.17→5.78（仅梯度/接线）；进程 RSS 约 0.31GB；**未测设备峰值/能耗/真实规模**；
- 仍未完成：真实设备专家分页/offload、超过 G·S 的层级扩展、真实行为/情感/习惯训练与评测；不做安全限制/拒答门控（用户明确）。

**3.3 深度与条件计算**

- 单步宽度有界（Top-k、共享核心、工作集）；
- 复杂任务通过更多**顺序步骤/循环轮次/工具调用/检索**增加 `D`；时间/总能耗增加，但单步激活峰值仍受预算约束；
- 停止/继续由预算、收益估计与不确定性/HCE 决定；朴素递归/证据累加已失败，必须学习停止策略；
- 后续可选条件深度/早退，但先不做未经证实的复杂化。

## 4. 习惯、路径与深思仲裁

- **习惯/路径单元**：`情境签名 + 组块/专家子集/路径 + 预期结果 + P/A/价值 + 覆盖条件 + 版本/过期`；
- **习惯形成**：重复、稳定、经核验的成功轨迹离线固化；新情境/新任务先走目标导向深思；
- **快路由**：熟悉线索 → 缓存路径/专家选择；低延迟、低工作记忆、少步骤；
- **仲裁**：不确定性、HCE、困惑、来源冲突、情境切换、结果异常、低 P/A → 切回深思/验证/检索/澄清/换路径；
- **覆盖与遗忘**：习惯是情境特异的，会失灵；支持过期、版本、回滚、用户重置；不能绕过事实核验/版本规则；
- **P/A/HCE/困惑**：从“独立模块”变成路由/深思/更新信号；P 从核验结果慢更新，A 受当前情境与负原型影响；HCE/困惑触发核验或深思，不直接惩罚能力。

**Round 3 已实现（A3 原型闭环）**：[natlife/habits.py](natlife/habits.py) + [natlife/runtime.py](natlife/runtime.py)。

- `HabitLibrary`（SQLite）：情境 cues/context_signature、expert 子集/路径、成功/失败计数、P/A、版本历史、过期、事件；只有**重复且已核验**的成功轨迹才能从 candidate 升为 active；未核验/单次成功不激活；
- `HabitArbiter`：默认走 habit；冲突 → verify；HCE/困惑超阈值 → verify；不确定/新异/情境切换/结果异常/低 P/A → deliberate；两个同分不同路径习惯 → clarify；无习惯 → deliberate；**无安全/拒答/权限门控**；
- 反馈：仅 habit 路径的核验结果更新 P/A；一次失败把 active 降为 candidate 并停止快路由，两次失败 retired；`rollback(version)` 恢复历史 active/P；`expire_due`、`reset_scope` 支持过期与用户重置；
- 与模型联动：`HabitRuntime.act` 在 habit 模式把 habit 的 `expert_ids` 作为 `route_hint` 传给 `NatlifeModel`（`route_info` 显示 `habit_hint`）；verify/deliberate 不强制 habit 路由；
- 实测（[habit_probe.json](natlife/results/habit_probe.json)，tiny 模型）：未核验忽略；1 次成功 candidate；2 次成功 active；habit 路径模型两层均 `habit_hint`、active experts `[0,1]`；P 0.75→0.80（成功）→0.6667（一次失败降 candidate）；冲突 `verify` 且模型回退 `router`；回滚恢复 active/P=0.75 并重新命中 habit；过期前 habit、过期后 deliberate；4 项测试通过。  
  **边界**：这是仲裁/习惯库/运行时的原型闭环，不是完整深思规划器；HCE/困惑/P/A 由外部信号传入；真实任务中的习惯获得曲线与效果属 A6 训练/评测。

## 5. 个人状态、情感与片状记忆

- **Anchor**：稳定人格/价值观/交互约定，情感与任务切换不改写；
- **SelfModel / CurrentTaskState**：从权威事件重建的目标栈、能力边界、偏好、进度、置信度；不作为第二事实源；以轻量 state token/prefix/适配器进入模型；
- **Patch Memory**：通用片状记忆管理；gist 优先、detail 按需展开；来源、冲突、删除、背书；工作集是激活视图，不是独立模块；见 [EMOTION_CORE_DESIGN.md §5.1](EMOTION_CORE_DESIGN.md) 与 [fusion/patch_memory.py](fusion/patch_memory.py)；
- **Emotion Core**：一个共享情感核心 + 喜/怒/哀/惧四通道/表达头；内部状态真实驱动表达与行为倾向；可选额外潜维度；情绪记忆与关系记忆；不改事实/核验/P-A；不引入激素/稳态机制；见 [EMOTION_CORE_DESIGN.md](EMOTION_CORE_DESIGN.md)；
- **事实 vs 程序**：事实/历史/偏好引用放片状记忆；技能/格式/表达/习惯由专家、路径、适配器承载；避免把个人事实烤进共享权重。

## 6. 离线巩固与成长

复用 Adhara2 的 guarded sleep（快照/探针/原子回滚）作为验证/回滚执行底座，但个人模式聚焦：

1. 片状记忆：摘要/去重/冲突/时效/遗忘/删除传播；“背书”自测不改权重；
2. 习惯/路径：成功轨迹压缩为组块，P/A/价值更新，失效退休；
3. 适配器/专家：仅在重复核验的技能缺口上离线训练 LoRA/专家；验证后版本化、灰度、可回滚；
4. 不自动改共享慢权重/人格锚点；个人数据不进入共享基座；离线更新须验证、版本化、可回滚；
5. 成长必须有独立验证与能力曲线：**容量增长/步骤减少/成功率提升/激活峰值不升**；否则不加。

**Round 4 已实现（A5 原型闭环）**：[natlife/consolidation.py](natlife/consolidation.py)。

- `OfflineConsolidator.consolidate_memory`：调用片状记忆 consolidate / 冲突检测 / 背书自测，不改权重；`delete_source` 做来源删除并写审计；
- `consolidate_habits`：批量回放核验轨迹形成/更新习惯，处理过期；未核验不激活；
- `validate_and_update_adapter`：冻结全部基座参数，只训练 `StateAdapter`；在独立 validation probes 上比较前后 loss，满足 `delta ≤ -min_delta` 且单探针回归 ≤ `max_regression` 才接受并递增版本；否则恢复 adapter 快照；验证基座参数 digest 不变；
- `validate_expert_candidate`：惰性候选先 promoted 做验证；仅当验证改善且无回归才保留晋升，否则 demote 回滚；记录版本/审计；基座参数不变；
- `AuditLog`：JSONL 事件（memory_consolidated / habits_consolidated / adapter_update / expert_promotion / source_deleted），含版本与指标；
- 实测（[consolidation_probe.json](natlife/results/consolidation_probe.json)，tiny 模型）：记忆 1 concept、1 conflict、3 条背书；习惯 2 条有效轨迹→1 active（未核验忽略）；adapter 更新 baseline 6.2504→6.0932（Δ−0.1572，held-out 最后 token probes），base_unchanged=true，accepted/version 1；专家门控（受控验证指标）good 1.0→0.5 接受、bad 1.0→1.2 拒绝回滚，base_unchanged=true；删除来源 1 patch；审计事件齐全；4 项测试通过。  
  **边界**：tiny 未训练模型；adapter 更新只验证“验证门控/回滚/基座冻结”机制，不代表真实能力提升；专家门控使用受控验证指标（真实专家能力训练属 A6）；单 scope 原型，不是生产调度器；个人 adapter/专家不写共享基座。

## 7. 训练、数据与评估

- **训练阶段**：
  - 基座预训练：从零或新核心从头；ByteBPE + 语料；先小规模验证架构，再扩大数据/参数；
  - 行为阶段：状态/目标/约束/证据 → 动作/回复；中断恢复、澄清、拒绝、对账；独立验证；
  - 情感阶段：情感核心、表达头、情感记忆、行为倾向；不破坏事实/核验；
  - 习惯阶段：重复成功轨迹 → 路径/路由；离线巩固；保持能力不回归；
  - 可选 LoRA/适配器：行为/格式/技能；事实仍外部。
- **评估**：任务成功率、检索命中、人格一致、记忆污染、单任务 token；激活参数/峰值内存/延迟/能耗；习惯获得曲线与情境失效；容量增长—能力曲线；对照稠密 Adhara2、更大模型/长上下文。
- **资源现实**：当前机器无 CUDA；从零预训练需 GPU/NPU 与语料/周期计划；先用小规模核心原型+LoRA/行为适配验证，再决定扩展。

**Round 5 已实现（A6 受控合成小规模训练/评测）**：[natlife/behavior.py](natlife/behavior.py)、[natlife/behavior_benchmark.py](natlife/behavior_benchmark.py)、[behavior_probe.json](natlife/results/behavior_probe.json)。

- **数据**：纯自生成中文状态描述（无外部模型/教师），优先级标签 `verify > clarify > deliberate > continue`；**无安全/拒答/权限限制**；训练/held-out 使用**不同措辞与句式**（160 train / 40 held-out，每类 40/10），held-out 不参与训练或选型；
- **状态→动作**：冻结 Natlife tiny 模型（2 层 d=64，flat 稀疏专家）+ 4,420 参数 `ActionHead`；80 步 AdamW（约 18.8s CPU）；**held-out 准确率 0.95 vs 多数类基线 0.25**，macro-F1 0.9499；trust 子集（verify/clarify）1.0；分类别：continue 0.9 / verify 1.0 / clarify 1.0 / deliberate 0.9；train acc 1.0 → **存在过拟合/模板偏置**；评测 40 例约 41ms；
- **回复 rubric（模板化，不是自由生成）**：由预测动作选择固定 response plan；rubric 合规率 0.95，执行声称违规 0，无依据数字 0；不得把此结果当成自由对话/回复生成能力；
- **情感**：`EmotionCore` 在 160 条带噪 appraisal 上训练，40 条 held-out：四通道 argmax 准确率 1.0、MAE 0.0136；表达头在行为倾向上 argmax 1.0、MAE 0.0094（合成噪声任务；不代表真实情感理解/主观体验）；
- **记忆接地**：5 个主题：gist 命中 1.0、detail-on-demand 1.0、按需展开 1.0、冲突检出 true、删除传播 true（并修复了无匹配查询误召回问题）；
- **习惯获得/失效**：5 个模式：平均 2 次核验成功成习惯、快路由 1.0、冲突→verify 1.0、失败→深思 1.0、回滚 1.0；
- **成本**：训练约 18.8s CPU、RSS≈0.35GB；未测真实设备/能耗/规模；
- **诚实边界**：这是受控合成任务上的机制/训练/评测 harness，不是通用助手能力；关键词模板、样本小、训练集拟合（1.0）与 held-out（0.95）有差距；无自由回复生成、无真实人格对话、无大规模预训练；A6 验收为“原型级”，真实能力属 R1 资源门槛项；**安全/拒答限制不在范围**。

## 8. 与 Adhara2 的迁移关系

| Adhara2 组件 | Natlife 处理 |
|---|---|
| ByteBPE、结构 token、训练/评测/测试设施、AST 检查 | **复用**（tokenizer 可按新语料重训/对照） |
| 多租户/服务/证据账本/写入闸门 | **复用**（适配 Natlife 状态/记忆接口） |
| guarded sleep 快照/探针/原子回滚 | **复用**为离线巩固/适配器/专家更新的验证/回滚门禁 |
| GQA/局部+全局注意力/混合上下文 | **可复用**；个人模式优先小上下文，长上下文非核心 |
| 全激活微专家（`SwiGLUMicroExpert`）/软门控 | **替换**为严格 Top-k 稀疏专家 + 共享专家；旧实现仅作对照 |
| 稠密层/宽度生长 | **退居次要**；容量增长以专家/适配器为主 |
| Titans 快权重作为事实记忆 | **降级/不作为事实源**；事实放片状记忆；快权重仅研究项 |
| 16D 潜态/AffectEncoder/Homeostasis | **扩展/替换**为 Natlife Emotion Core + 四通道/表达头；旧 latent 可作特征 |
| 0.3B 权重 | 可作小规模预训练/初始化/对照；**不等于 Natlife 能力**；新核心/训练需重新验证 |
| “Top-2 稀疏”文档表述 | **纠正**：代码必须真正 Top-k 才可宣称稀疏；旧文档与实现不一致处不再沿用 |

## 9. 阶段路线

- **N0（已完成首轮）**：架构规格与接口合同；片状记忆接口（7 测试通过）、情感核心设计、自定义 LoRA 可行性（Adhara2，CPU ~0.3s/步探针）、稀疏核心原型（7 测试通过：惰性专家、Top-k 真稀疏、出生零扰动、active expert 参数恒定；见 §3.2 实测）。
- **N1（接线原型已完成首轮）**：Natlife 稀疏核心已接入 Adhara2 ByteBPE + GQA 注意力/RMSNorm，形成 `NatlifeModel`；验证出生惰性、active 预算、晋升/回滚、习惯缓存与 masked loss（12 项 Natlife 测试通过，见 §3.2 实测）。
- **N1b（首轮已完成）**：情感核心 + 四通道/表达头、StateAdapter、PatchMemoryBridge 已接入 NatlifeModel（零初始化出生安全、删除/冲突传播、状态影响输出）；6 项适配器测试通过（见 §3.2）。
- **Round 2（已完成首轮）**：层级分组路由（miss 每层 ≤ G+top_groups·S，容量内与 promoted 数无关）、习惯命中、成本/RSS 探针；7 项测试通过（见 §3.2）。
- **Round 3（已完成首轮）**：A3 习惯库/仲裁/运行时闭环：重复核验成功才形成、习惯快路由 route_hint、冲突/HCE/不确定/低 P/A 切深思或核验、失败降级/退休、版本回滚、过期/重置；4 项测试 + habit_probe 通过（见 §4）。
- **Round 4（已完成首轮）**：A5 离线巩固/成长闭环：记忆 consolidate/冲突/背书/删除；习惯固化/过期；adapter 验证门控/回滚/基座冻结；专家候选晋升/回滚；审计与版本；4 项测试 + consolidation_probe 通过（见 §6）。
- **Round 5（已完成首轮）**：A6 受控合成小规模训练/评测：状态→动作 held-out **0.95 vs 基线 0.25**；模板 response-plan rubric 0.95；情感四通道/行为倾向 held-out；记忆接地 5 主题；习惯获得/失效 5 模式；成本；4 项测试 + behavior_probe 通过（见 §7）。
- **Round 6（完成，后按用户指示移除安全部分）**：A8 成本探针（[cost_benchmark.py](natlife/cost_benchmark.py)、[cost_probe.json](natlife/results/cost_probe.json)）；A2 专家热集分页原型（[natlife/paging.py](natlife/paging.py)）；A4/A2/A8/A9 收尾；最终验收报告见 [NATLIFE_FINAL_ACCEPTANCE_REPORT.md](NATLIFE_FINAL_ACCEPTANCE_REPORT.md)。  
  **原型范围 A0–A6、A8、A9 Done（原型级）；A7 安全外部门控按用户指示移除；R1/R3 为资源门槛项，未宣称完成。**
- **Vision closure（已完成）**：[natlife/personal_state.py](natlife/personal_state.py) 将只读 Anchor、结构化自我模型（目标栈/能力边界/偏好/置信度）、情感与片状记忆组成状态向量，并提供有界且保留用户请求的上下文；3 项测试；[NATLIFE_VISION_COVERAGE.md](NATLIFE_VISION_COVERAGE.md) 对 15 项适用架构设想逐条核对（全部有代码/测试/证据，无完全缺失支柱；安全限制不适用/已移除）；全套 72 passed, 1 skipped；最终报告 [NATLIFE_FINAL_ACCEPTANCE_REPORT.md](NATLIFE_FINAL_ACCEPTANCE_REPORT.md)。
- **真实模型能力测评（已运行）**：[natlife/real_model_eval.py](natlife/real_model_eval.py) 在 Adhara2 0.3B 冻结模型上 **14 条**真实探针 **8/14（57.1%）**（动作/诚实/澄清/冲突 0；**无安全/拒答/权限用例**）；慢/快权重 digest 未变；Natlife 新核心无训练 checkpoint。结果见 [real_model_eval.json](natlife/results/real_model_eval.json)；真实能力弱，R1 未达成，不能宣称强个人 AI。
- **上下文/人格验收与蒸馏（RX 5500 XT + Galaxy v0.1，A10/A11）**：[natlife/context_eval.py](natlife/context_eval.py)、[persona_eval.py](natlife/persona_eval.py)、[distill.py](natlife/distill.py)、[CONTEXT_ACCEPTANCE.md](CONTEXT_ACCEPTANCE.md)、[PERSONA_ACCEPTANCE.md](PERSONA_ACCEPTANCE.md)、[gpu_bench.json](natlife/results/gpu_bench.json)：Vulkan GPU（RX 5500 XT，llama.cpp b13516）上 Qwen3.5-4B/0.8B、Gemma3-4B + 自研 **Galaxy v0.1**（Adhara2 0.3B + DeepSeek `deepseek-flash` 蒸馏 LoRA 合并；教师 key 不入库；2.61M 可训练参数；SVD rank-8 合并可复现）。4 种上下文策略 × 接续/24 轮遗忘/概念上下文：GPU 三模型与 Galaxy v0.1 在 patch_memory 下接续 1.00、N=24 遗忘 1.00、概念 1.00（Galaxy 约 173 tok vs 全历史 361）；滑动窗口 N=4 全丢；低上下文全历史 N=8–16 丢；**Galaxy v0.1 纯全历史模式仍弱（0.50/0.40），依赖宿主 PatchMemory**。人格/情绪：Galaxy v0.1 8/8 探针、0 次自我 AI/助手/虚拟身份提及（未蒸馏 3/8）；训练过滤 AI/助手/虚拟/没有感情身份，不写安全限制；名字 Galaxy v0.1（“徐”为笔误已清除）。真实通用能力仍 8/14（R1 未达成）。
- **N2**：小规模 Natlife 模型预训练/继续训练（先小参数，验证语言与路由）；准备数据/算力。
- **N3**：状态/情感/片状记忆接口接入；行为/情感/习惯训练；Phase 0 与新增评测；个人设备峰值/能耗测量。
- **N4**：习惯路由、离线巩固与成长闭环；专家分页/量化/设备部署；再决定规模与是否全面替换 Adhara2 基座。

## 10. 未决问题

1. 目标设备与激活预算（如 RAM、活跃参数、延迟、能耗）；
2. N1 规模（tiny/0.3B）与是否用 Adhara2 权重初始化共享部分；
3. 训练算力/数据来源（纯自产语料 vs 自建合成/标注管道；不用外部模型基座）；
4. 专家粒度（每层/隔层、专家大小、共享专家大小、k/组路由）；
5. 情感核心与状态适配器放模型内还是宿主侧：建议先宿主→轻量适配→训练内化；
6. 通用聊天模型不做安全限制/拒答/权限门控（用户明确指示）；相关安全/权限能力不在本项目范围。
