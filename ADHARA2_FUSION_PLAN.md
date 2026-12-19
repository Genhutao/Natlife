# Adhara2 × 脑样自进化架构：融合方案

> **仿生架构的第一项工程验证：稳定人格锚点配合很小的当前工作记忆。** 保留用户项目的整体印象，只把当前目标和必要证据交给模型。清空缓存、重启、切换任务后，仍应以同一身份从正确的一步继续（§3.4、§6 Phase 0）。
>
> 目标：把 **Adhara2（权重级基座/快权重/生长/睡眠/服务）** 与 **你的脑样架构（能力专家、P/A、HCE、困惑值、人格连续/情绪调制、路径、版本、新能力、空闲自主优化）** 统一成一套可测试、可自治、可回滚的系统。
> 设计目标：**大多数已授权、可逆、低/中风险优化不需人工逐项介入**；由系统自主发现、实验、独立验证、灰度、监控、回滚。安全核心、跨授权边界、不可逆或证据不足的少数例外才升级人工。
> [架构总纲](MY_ARCHITECTURE_VISION.md) §2.14–2.19 定义状态归属、治理与验收口径；本文规定 Adhara2 接入点、实验对照与落地顺序。上游能力与测量结果见[独立分析](ADHARA2_ANALYSIS.md)。
> **Phase 0 首轮实测（2026-12-19，独立 `fusion/`，未改原版）**：宿主原型通过 7/7 首动作与 67/67 项检查；冻结 Adhara2 0.3B 七动作选择 2/7、回复 rubric 0/8、人格探针 0/2，**未通过端到端验收**。详见 [Phase 0 报告](fusion/PHASE0_REPORT.md)。当前不接入 `serve.py/model.py`，先换更强基座、做小适配训练或收窄场景。

---

## 0. 融合顺序：先验证个人连续性

**先让冻结的 Adhara2 在小而非零的上下文里接续真实任务。** 由宿主管理人格锚点、结构化自我模型、情境和目标；从外部记忆按需回源。在线不靠改权重记住用户，离线先巩固记忆，有证据表明技能不足才低频试验私有小适配器。

- Adhara2 已经提供：从零 Transformer、ByteBPE、Titans 快权重、出生等价约束下的结构生长、路由微专家、guarded sleep、证据账本、预算实验台、多租户与服务。
- 你的原型在限定范围验证过：P/A、连续输入门控、局部惩罚、HCE、自适应稀疏、路径/版本、新能力、OOD/改写、校准/拒答、top-2、批处理；范围是冻结 Qwen3.5-0.8B 表征上的小型合成任务/小头。困惑值仅完成离线错误预测原型且未胜过单一置信度；CI/Affect 与本轮记忆架构尚未实现/验证。
- 融合顺序：先验证个人连续性和五项指标，再试验独立能力专家、P/A 路由、版本和自审。现有软门控微专家与 guarded sleep 提供比较基线，不代表这些改造已经完成。

---

## 1. 为什么说互补

| 层 | Adhara2 现状 | 你的架构/原型 | 融合后 |
|---|---|---|---|
| 神经基座 | 从零自研 Transformer+GQA+YaRN+Titans 快权重 | 冻结 Qwen3.5-0.8B + 小头 | 用 Adhara2 基座/权重层；可换更小/更大 preset |
| 能力单元 | `SwiGLUMicroExpert`（persona/domain 适配器，全部软门控叠加） | 独立单能力专家（12/20 个），P/A 分离 | **能力专家 = 版本化的 Adhara2 微专家/LoRA bundle + 能力卡** |
| 路由 | 已有 centroid 软门控，未做严格稀疏选择 | 连续门控 A(x)、P×A、自适应 k、top-2 早退 | 你的路由器接管“选哪些能力专家/版本/路径” |
| 失败学习 | 无 HCE；sleep 探针做 loss 回归 | HCE、局部负原型、恢复、替代路径 | 先按在线风险核验或隔离；可靠结果确认误选后才修局部 A |
| 路径 | 无路径概念；thinking 只是单轮 `<MEM>` | 路径库 P/A、固化/压缩/版本/退休 | 路径 = 能力专家/版本序列；可缓存、可审计 |
| 递归/停止 | 单轮 `<MEM>` token 思考 | 自适应 k、top-2 早退；连续证据累加失败 | 保留 top-2/自适应；潜状态递归作为研究项，不先承诺 |
| 个人连续性 | 历史回填与短期流，不等于人格锚点 | 外部锚点与可恢复状态设计 | 全局情境帮助理解，前台目标限定动作；无缓存对照先行 |
| 记忆 | Titans 快权重 + 短期 stream + Evidence Ledger；纯权重事实回忆弱（memory_only 50%） | 路径/原型与外部证据 | 四类记忆分开评测；新增情景压缩/线索图/熟悉-回忆/溯源重构/分层巩固/可控遗忘，以总成本与来源正确率验收 |
| 自进化 | 结构生长、guarded sleep、SimPO、预算 lab | 专家版本、验证门控 rollout、回滚、新能力发现/注册 | 版本器 + 能力发现 + sleep/idle 自审统一 |
| 空闲自审 | guarded sleep（回放/SimPO/探针/回滚）；无完整 §2.14 | §2.14 已设计但未实现 | Adhara2 作安全执行器；你的 §2.14 做调度/复盘/候选/自动门控 |
| 服务/安全 | 多租户快权重、写入闸门、UI/OpenAI、审计 | 四轮性能、审计设计 | 补认证/限流/语义准入/候选验证/自动灰度 |
| 工程/评测 | 128 tests、强不变量、部署脚本；已有小样本 recall/lifetime；缺大规模独立评测 | 14 轮实验、严格消融、OOD/改写/新技能评测 | 两套评测合并成统一 benchmark |

**核心互补**：
- Adhara2 补你的 **真实权重级在线学习/结构生长/睡眠回滚/服务化/从零训练**；
- 你补 Adhara2 的 **多能力专家语义、P/A、HCE、路径、自适应稀疏、版本治理、新能力发现、校准/拒答、空闲自审闭环**。
- 两者都面临同一个未解问题：**纯权重/递归的收益证据不足**；融合不能神奇解决它，但能让“机制+治理+评测”同时成立。

---

## 2. 融合后的统一架构平面

> 下图是个人模式的运行路径。六个命名平面表示状态归属，不是模型层数。图中的专家路由、情绪调制与自动发布分期接入，不是 Phase 0 的必需项。

```mermaid
flowchart TD
  REQ[请求或授权事件] --> G{权限 / 删除 / 作用域}
  G -->|允许| AN[只读人格锚点]
  G -->|允许| SC[按事件更新用户主线与阶段]
  G -->|禁止| STOP[停止派发 / 说明缺口或等待条件]
  SC --> TASK[核对检查点与前瞻意图 / 选择前台目标]
  TASK --> VIEW[SelfModel 与 CurrentTaskState 同版本投影]
  TASK -->|需要旧材料| MEM[外部记忆 / 线索回源与冲突核验]
  VIEW --> WM[按预算组装当前工作集]
  MEM --> WM
  AN --> IN[非零模型输入 / 按权限投影]
  WM --> IN
  IN --> V{证据与在线风险检查}
  V -->|风险未消除| STOP
  V -->|通过| R[只读基座 / 按需路由与聚合]
  R --> D{候选核验与动作仲裁}
  D -->|预算内补证| MEM
  D -->|澄清或等待| STOP
  D -->|获准工具动作| OP[复核权限 / 记意图 / 派发与对账]
  OP --> CP[分开记录尝试 / 回执 / 已确认进度]
  OP -->|结果未明| STOP
  CP -->|重新定位下一步| G
  D -->|可回答| OUT[按原锚点对外表达]
  AF[有界情绪状态] -.仅表达.-> OUT
  OUT --> CI[一致性监测] --> LOG[审计]
  OUT -->|收到独立核验结果| CP
  STOP -->|对外响应| CI
  STOP --> LOG
  CP --> LOG
  LOG -->|空闲且预算允许| IDLE[去重 / 冲突检查 / 巩固 / 低频私有候选]
  IDLE --> CHECK{授权与独立验证}
  CHECK -->|A1/A2 通过| DEPLOY[自动灰度 / 监控 / 扩量或回滚]
  CHECK -->|A0| OBS[只观察]
  CHECK -->|A3 / 超界 / 验证未过| HOLD[冻结相关候选]
  DEPLOY -->|任务边界选用合格版本| G
```

### 平面职责与读写边界

六个状态平面以主文档 §2.16 为准。Neural Base 是语言表示与生成的执行底座，不承担事实裁决；训练和结构生长是独立实验。Idle Review 和 Auto-Release 是后台流程。三者均非额外状态平面。

| 平面 | 负责 | 不负责 / 禁止 |
|---|---|---|
| **Core Policy / Safety** | 权限、隐私、诚实、安全、高风险阈值、用户控制/危机规则 | 不由情绪、困惑、CI、人设或用户压力覆盖；不进入用户数据回放 |
| **Capability / Path** | 单能力 bundle/版本、P、`A_epistemic(x)`、局部原型、稀疏路由、路径、MoA 聚合 | 不混入情绪/人格偏置；不把相关专家证据重复计数 |
| **Epistemic / Meta** | `p_raw/p_cal`、Confusion 原因向量、HCE 两阶段信号、情境估计与目标选择、证据和预算 | 不把当前结果泄漏为事前特征；CI 不进入生成输入；困惑不等于情绪 |
| **Identity / Persona** | 系统身份/能力边界、授权角色/语气配置、带来源的承诺记录、CI 监测、变化候选 | 不包含 Core Policy；不因单次冲突/情绪改变；CI 是监控，不是奖励或裁判事实的指标 |
| **Affect** | 四个快状态与中速 mood；产生有界 `PolicyBias` | 不改安全/事实/风险阈值/拒答标准/P/A；未验证用户情绪不能直接进入持久学习 |
| **Memory / Evidence / Audit** | 情景、声明、程序与联想索引；目标树事件、检查点、意图、回执、审计和删除记录 | 四类记忆不混称；私有 affect/CI/承诺不得未经授权写入共享慢权重 |

### 四类记忆与作用域

- **情景记忆**：外部事件库保存任务历史和检查点，当前工作记忆只取所需片段。Titans 是可选实验，不作为恢复身份或事实的必要条件。
- **声明性证据**（Evidence Ledger）：保存来源、时间、冲突、unknown/unverified/ambiguous；用于可靠事实与拒答/澄清。
- **程序性能力记忆**（Capability bundles + paths）：表示“如何做”；由 P/A/版本/路径评估。
- **联想索引**：实体、时间、语义和事件关系仅产生候选；必须链接原始记录，不独立证明事实。
- 四情绪状态、CI、关系/承诺等属于**敏感状态/用户记忆**，按租户和会话 scope 隔离；有明确保留、查看、重置/删除策略。个人模式不把这些信息写入共享参数。

> 迁移边界：你的 14 轮原型主要是在冻结 Qwen3.5-0.8B 表征上的合成小任务/小头验证；它提供可迁移的**机制假设和测试集**，不等于已经在 Adhara2 0.3B 上验证。所有门控、校准、P/A、HCE、CI/Affect 控制器都必须在目标模型与真实数据域重新标定、做 held-out 消融。

---

## 3. 概念映射与实现边界

| 概念 | 负责平面或支撑流程 | Adhara2 落点与边界 |
|---|---|---|
| Neural Base | 执行底座 | 保留 Transformer/ByteBPE/Titans/设备接口；个人模式在线只读，上游训练和睡眠写权重另作实验 |
| 个人运行状态 | Identity / Persona、Epistemic / Meta、Memory / Evidence / Audit | `Anchor_v` 与易变的 `W_t` 分离；情境、目标与自我模型均从授权记录重建，见 §3.4 |
| 高效记忆/上下文压缩 | Memory / Evidence / Audit | episode store + source-linked hierarchical summaries + cue graph/index + familiarity/recollection split + claim-level reconstruction + forgetting/tombstones；先在无权重修改下测压缩与来源恢复 |
| 单能力专家 / MoE×MoA | Capability / Path | 将微专家整理为 capability bundles + 版本/能力卡；区分请求级 bundle 选择与层内 causal-prefix gate；多专家竞争/聚合在同一候选集，逐粒度验证 |
| P | Capability / Path | 每能力/版本对确认结果维护慢熟练度；路径 P 独立记录并做相关性去重；unknown/unverified 不当错误标签 |
| A | Capability / Path | 定义为 `A_epistemic(x)`，多视图输入适用性；失败原型局部更新；情绪/人设 PolicyBias 不进入 P/A 或能力打分 |
| 局部适用性修正 | Capability / Path | 在目标模型隐藏空间维护 per-capability/version 局部 prototype；成功衰减；不改 base slow weights |
| HCE | Epistemic / Meta + Audit | 在线 `HCE_proxy` 立即核验/隔离；结果确认后写 `HCE_confirmed`，仅用于事后统计/训练，严防标签泄漏 |
| 自适应稀疏 | Capability / Path | 评估 strict top-k 与现有非竞争门控；区分请求级 bundle 选择、层内 causal-prefix gate；复验 birth/causality/KV/doc invariants |
| 路径固化/压缩/价值 | Capability / Path | 搬用 R6 路径库机制；Adhara `<MEM>`/工具轨迹只能成为候选事件，需去重/验证/预算，避免序列身份过细 |
| 连续递归/停止 | Epistemic / Meta + Capability / Path | R12 朴素证据累加为负；保留 top-2/早退基线，学习式递归需新独立证据、停止价值与预算评估 |
| 冷启动/探索/恢复 | Capability / Path + Auto-Release | 与 `learning_lab` 的预算/独立场景验证结合；新能力使用 R8/R9 流程；预授权范围内自动探索/门控，预算外只暂停该候选并升级 |
| 版本/晋升/回滚 | Capability / Path + Auto-Release | 复用 R7；独立 held-out 门控后，预授权 A1/A2 自动灰度/回滚，不逐项人工批准；例外按 §3.3 处理 |
| 新能力发现/注册 | Capability / Path + Idle Review | 先排除 known-OOD，再聚类、取得独立标签并验证新能力；R9/R11 与上游 `grow_expert` 只提供候选机制，按 §3.3 门控 |
| 置信度/拒答 | Epistemic / Meta + Core Policy | 统一 `p_raw/p_cal`；HCE 与拒答用校准后风险/证据；高风险阈值不受 affect 调制 |
| 可审计/治理 | Memory / Evidence / Audit + Core Policy | 统一 event schema / provenance / tenant scope / retention；认证授权、限流、自动风险门控与灰度回滚 |
| 空闲自审（§2.14） | Memory / Evidence / Audit + Auto-Release | guarded_sleep 做快照/探针/回滚执行器；Idle Review 纳入 HCE/C/Affect/CI/记忆成本；A1/A2 自动，A3 升级 |
| 性能/批处理 | Neural Base + Capability / Path | strict top-k + cache + batching；GPU/CPU/昇腾；与 token/KV/storage/reconstruction 总成本一起测 |

---

### 3.1 困惑值（Confusion State）属于 Epistemic / Meta 平面

> 困惑值描述 AI 在当前任务中的认知/证据/能力困难，属于 **Epistemic / Meta** 平面；它读取校准置信度、OOD、能力/路径分歧、证据状态、任务过程和历史记忆信号，再向 Capability/Path、回答动作与 Idle Review 提供建议。当前已有一个离线错误预测原型，但 AUROC 未胜过置信度/unc；**动作导向与在线闭环未验证**，不能称为已有完整困惑路由器。

**接入约束**：向量、风险标量、动作建议和 `cause_tags` 的唯一规范见主文档 §2.15.2。`c_scalar` 要声明预测目标和校准版本；动作净收益单测。高困惑不惩罚 A，惊奇不等于错误，当前回合的事后标签不作事前特征。

任务恢复沿用 `c_process / c_evidence` 等分量，不新建独立的“觉知分数”。`ambiguous_focus`、`checkpoint_stale`、`outcome_unknown`、`goal_drift`、`missing_evidence`、`unresolved_dependency` 的响应遵循主文档 §2.19.4；先处理状态和证据问题，再考虑专家能力。

**Adhara2 可读的输入信号**：`memory_surprise`、`read_gate`、`trust_score`、evidence `unknown/ambiguous/conflict`、`LearningLab` unresolved/verification failure、implicit dissatisfaction、sleep probe drift、`<MEM>` thinking 统计。它们只是候选特征，语义不相同；新 `ConfusionState` 需分开编码“惊奇/信任/来源/认知困难”，按 tenant/task scope 存储与审计，不把 trust 或 affect 当困惑。

**动作映射**：遵循主文档 §2.15.5–2.15.6。证据不足优先查账本或澄清，分歧大时比较独立路径，已知能力缺口才考虑定向优化。未覆盖且重复出现、有聚类和任务标签支持、排除已知域偏移后，才进入新能力候选；不能把困惑直接变成建专家的命令。

**过程级困惑（思考中）**：
- Adhara2 `<MEM>`：每步记录 token 熵、置信轨迹、自相矛盾/重复、未决假设、工具/验证失败、剩余预算；结束输出 `c_process`；
- 若后续研究递归：每轮记录 `c_t`、`Δc`、残余、来源漂移；是否继续按“预期信息/风险收益 > 计算/延迟/打扰成本”评估；
- 这需要与 R12 的 top-2 早退/固定轮数对照验证；先做粗粒度 `c_vec`+校准，再学习潜状态递归。

**防博弈**：
- 不以模型自报/自身熵为唯一标签；用 HCE、错误结果、用户纠正/重复追问、证据 unknown/conflict、路径/版本回滚、sleep probe、held-out 做标签；
- proper scoring + 分域/分 OOD 校准；动作成本；博弈审计（抬高/压低自报值是否获益）；
- 评估不只 AUROC：还要看风险-覆盖、误拒/漏拒、新专家 Precision/Recall/成本、定向优化前后 HCE、计算节省、轨迹 `ΔC` 与收益相关性。

**后续接入门槛（对应 §6 Phase 4）**：
1. 在 `NeuralSoulSession` 影子日志加入 `ConfusionState`，特征标明时序、tenant/task scope 和 provenance；
2. 先复核离线 prototype，再做动作级标签（需澄清/求证据/扩展专家/拒答/升级）与 held-out/calibration；不重复以当前 outcome 泄漏预测该 outcome；
3. 通过风险-覆盖、误建率和动作净收益门槛后，才让它影响预授权范围内的在线策略；新专家走聚类+独立验证；
4. Idle Review 按原因分桶，生成并验证候选；预授权 A1/A2 自动灰度，A3 不自动提交。

**已有证据及局限**：冻结表征下 1,200 条样本、225 个错误的 5 折 OOF 原型，`C_oof` 的错误预测 AUROC 为 0.720，未胜过置信度风险 0.742 或不确定性 0.745。相较置信度基线，Brier 由 0.158 降至 0.143、ECE 由 0.131 降至 0.039。校准改善不代表恢复动作更好，详见主文档 §2.15.9。

---

### 3.2 Identity / Persona 连续性与 Affect 状态通道在融合中的位置

> 主文档 §2.16 定义稳定身份、可授权人设和表达偏置。`Anchor_v` 不受临时口吻、专家或情绪事件改写。以下是上游映射，不是已经验证的情绪与一致性控制器。

**与 Adhara2 现有机制的结合**：

| 你的构想 | Adhara2 现有 | 融合做法 |
|---|---|---|
| Affect 状态通道（喜/怒/哀/惧） | 16D 连续潜态 + `AffectEncoder`；legacy `Homeostasis` 4D | 保留 latent 作底层表征；新增有界快状态/小调制器作为 PolicyBias 源；不算能力专家、不入 P/A/Top-k/MoA 计数 |
| 快情绪→中速 mood | `Homeostasis` 能量/压力等字段，不等于四情绪 | 状态有界递推/衰减/均值回归；事件需 provenance/trust/tenant scope；模型参数仍慢速受锚定；先 monitor-only |
| PolicyBias | `generate` 可配置项、persona/历史上下文 | 只调表达语气/篇幅/直接度；不改能力路由、风险阈值、拒答、安全策略；任何调制有界/可关闭/可审计 |
| 调制实现 | `SwiGLUMicroExpert` / `AffectEncoder` | 若以后用小 adapter，只产白名单 PolicyBias；权重慢更新/受锚定；CI 不接入 AffectEncoder；能力专家依旧由 Capability / Path 管理 |
| CI 监测 | 无 CI；仅有 `trust_score`/implicit dissatisfaction | 新增只读 flags：`I_system_identity/I_persona_scope/I_commitment` + scope/source/evidence refs；不先做 scalar，不反馈生成/RL reward |
| 持续身份/人设偏移 | guarded sleep/快照/回滚、Evidence/Learning Lab | 生成带 scope/source/authorization/risk 的候选；预授权的低风险 PersonaConfig 小改自动验证/灰度/回滚；SystemIdentity/Core Policy 不自改，超授权才升级 |
| 持续低能量/退缩信号 | `Homeostasis` 有 energy/stress，不代表临床情绪 | 仅作保护性监测/支持提示；不诊断、不模拟自伤/依赖、不写入共享身份；允许用户关闭/重置 |
| Confusion/HCE/P/A | 有分散信号，无 unified state | Confusion 是 Epistemic / Meta；Affect 是 PolicyBias；HCE_proxy 立即 containment、confirmed 事后标注；不因情绪延迟隔离或修改 P/A |

**Adhara2 代码级改造（建议）**：

1. `neural/config.py`：新增有界 `AffectState`/`MoodState` 参数（半衰期、饱和、事件 provenance/trust、用户 scope）；与 `CorePolicy` 和 `PersonaConfig` 配置分开。
2. `neural/model.py`：保持 16D latent/AffectEncoder 兼容；CI 不拼入 AffectEncoder；若未来注入 affect feature，只用于输出层白名单 PolicyBias，先 shadow/monitor-only；不影响路由 logits/P/A/风险/拒答阈值。
3. `neural/serve.py`：`NeuralSoulSession` 加 scope-aware AffectState、CI flags、authorization envelope、自动风险级别/灰度门控/用户查看重置；事件须带来源/可信/时间，不直接把模型自报或用户情绪当事实。
4. `neural/sleep_guard.py`/`sleep_replay.py`：CI/Affect 用作审计/候选分桶；不得因 affect salience 自动提高 replay 写入；复用快照和探针，A1/A2 先独立验证再灰度并监控回滚；不把 persona/identity 直接写共享慢权重。
5. `neural/evidence.py`/`learning.py`：CommitmentLedger source refs/时间/scope；更正保留历史，角色切换明确 role scope；冲突/过期保留 unknown/conflict 状态。
6. 安全与自主：Core Policy 不可由模型改；用户/系统所有者一次设定授权范围/租户/预算/回滚阈值，A1/A2 日常自动闭环；仅 A3/越权/证据不足/重复失败冻结并升级。

**接入门槛**：初期只在影子日志检查状态有界、衰减和恢复。对相同请求、证据和任务，改变情绪输入，不得改变事实、目标、P/A、路由、风险与拒答阈值。独立验证身份漂移、承诺冲突、临时角色退出和情绪操控后，才允许白名单内的表达调制。CI 只读审计输出，始终不作生成输入或奖励。

---

### 3.3 单一决策顺序与证据成熟度

融合系统的仲裁顺序与主文档 §2.16 一致：

1. Core Policy/权限/隐私；
2. 从有效事件恢复情境与目标，核对事实及证据状态（来源/时效/冲突/未知）；
3. `HCE_proxy` 在线隔离，`HCE_confirmed` 只在事后结果到达后写入；
4. `P` + `A_epistemic(x)` + 路径/版本/预算选择；
5. Epistemic/Meta 的 `ConfusionState` 提供任务动作建议；
6. Affect 仅调制获准的表达形式，不改事实、拒答、风险或路由；
7. 输出后独立监测 CI，不反馈给生成、路由或奖励；
8. 写回事件与审计，按可靠结果归因；空闲时对候选做独立验证与风险分级。

**发布规则沿用主文档 §2.14**：A0 仅观察。预授权 A1/A2 候选通过独立验证后自动灰度、监控、扩量或回滚，不逐项等人；验证失败直接拒绝或回滚。A3、超范围、证据不足、反复失败时冻结该候选，按需升级。Core Policy 不由自审改写。

**成熟度声明**：

| 组件 | 当前状态 | 可声称的证据 |
|---|---|---|
| P/A/HCE/路径/版本 | 小型合成任务/冻结表征原型 | 有消融结果；需迁移到 Adhara2 0.3B 重训/重测 |
| Confusion | 离线错误预测原型 | 1200 样本，C AUROC .720 < conf .742 / uncertainty .745；校准略好；在线动作收益未验证 |
| CI/Affect | 设计方案 | 未实现/未验证；Adhara2 latent/Homeostasis 只是相关基础 |
| Cue memory/重构/遗忘 | 设计方案；仅有按需声明检索的简单原型 | 完整 cue graph/重构/遗忘未实现；Phase 0 只做声明检索与预算裁剪，未与 full-history 做质量对照 |
| `personal_continuous` 与 `CurrentTaskState` | 宿主原型已实现并首轮实测；冻结 0.3B 未通过 | 7/7 控制器首动作、67/67 项检查、21 项 pytest；冻结 0.3B 动作 2/7、回复 rubric 0/8、人格 0/2；单模型/CPU/小样本，见 [Phase 0 报告](fusion/PHASE0_REPORT.md) |
| 离线私有小适配器 | 待验证的条件分支 | 上游睡眠或微专家结果不能证明长期个性化有效 |
| Autonomous optimization | 目标运行属性/治理设计 | 当前代码未形成完整闭环；需按 A0–A3 自动门控/无人值守回滚验收 |

---

### 3.4 个人模式：一个锚点，一幅情境印象，一个前台目标

**【宿主原型已实现并首轮实测；模型级未通过】** 主文档 §2.18–2.19 定义运行契约。独立 `fusion/` 已在会话控制层实现下表接口，未修改上游；冻结 0.3B 未通过模型级验收（见 §9 与 [Phase 0 报告](fusion/PHASE0_REPORT.md)）。下面是运行契约与不变量，不是生产接入。整体印象在模型外按事件增量维护，临时工作集 `W_t` 只带上位目的、当前目标、关键例外和必要证据。没有可执行目标时可以等待。

| 拟新增接口 | 读取与返回 | 不变量 |
|---|---|---|
| `AnchorStore.read(scope)` | 只读系统身份、授权人设版本与短投影 | 临时角色只在其作用域内生效，清缓存、换专家不改变锚点 |
| `SituationModel.reduce(events, as_of)` | 近期用户活动、项目主线、阶段、取舍和变化；逐项带出处、时间、有效期与置信度 | 区分明说、观察、推断和未知；推断不产生委托。普通回执只更新局部，关键前提变化才重建依赖分支 |
| `TaskCheckpoint.restore(scope, events)` | 核对来源版本、撤权、取消和删除，恢复目标树活动路径、最后确认步骤、阻塞、结果未明的操作 | 只重建授权视图，不恢复旧权限，不以最近访问决定目标 |
| `ProspectiveQueue.match(event)` | 用事件或可靠时钟唤回未过期意图，按发生实例去重 | 只产生候选，完成、取消、撤权后不再执行；无调度宿主不承诺定时执行 |
| `CurrentTaskState.project(snapshot)` | 分别给出前台焦点、目标和验收条件、下一步、执行凭据及预期观察 | 先查执行资格再排序；关注不等于执行。无证据不标运行，歧义影响行动才澄清 |
| `SelfModel.project(snapshot)` | 锚点引用、目标栈、能力边界、偏好引用、分项置信度 | 从同一快照取活动路径；只读，不复制整棵树，不携带 CI |
| `WorkingSet.build(request, view, evidence, budget)` | 以真实 tokenizer 组装非零当前输入；旧历史可以为零 | 保留硬约束和关键纠正，分别为推理和回答预留空间；超预算分段或临时扩窗 |
| `CurrentTaskPacket.for_recipient(role)` | 从同一不可变 `packet_revision` 生成最小权限的目标、证据、约束和预算视图 | 首版用类型化函数接口；回传须带 `scope + task_id + packet_revision + operation_id + provenance`，迟到回执只归原任务、校验后合入，不覆盖前台 |
| `OperationLog.reconcile` / `TaskCheckpoint.save` | 有副作用时先记意图、权限、操作 ID 与幂等键，再派发、对账并核验完成条件，按修订号提交进度 | 本地原子保存不等于外部只执行一次；回执缺失且结果未明先查询，无法核实时暂停，禁止盲重试 |
| `ResponseComposer` | 将核验过的结果按同一锚点和临时表达要求对外呈现 | 专家和检索文本无权改人格；CI 仅事后核查 |

**冻结对照必须检查的上游行为**（源码观察，不是已实施的改造）：

1. [会话历史拼接](external/Adhara2/neural/serve.py#L494-L544)中，`recent_turns=[]` 仍可能回退到 `slot.short_term_stream`，还可能另外提取旧轮次。上游 `anchor_turns` 是显著历史片段，**不是**人格锚点 `Anchor_v`。[分词器](external/Adhara2/neural/tokenizer.py#L373-L432)也不是把 `max_history_tokens=0` 解释成禁用历史。首版由独立包装层直接构建受控输入，显式传递两类历史，核对最终 token 序列。
2. `memorize=False` 不是关闭读取。[三种生成分支](external/Adhara2/neural/serve.py#L549-L659)都传 `use_live_memory=True`；[在线写入](external/Adhara2/neural/serve.py#L694-L755)与[默认用户自动睡眠](external/Adhara2/neural/serve.py#L790-L805)另有条件。冻结组从干净状态直接调用受控生成，固定 latent 输入、关闭持久快权重读取和在线学习，排除旧回放及自动睡眠。`use_live_memory=False` 仍有[单次前向内的分块记忆](external/Adhara2/neural/memory_layer.py#L445-L489)，不可声称完全无记忆。各主对照保持相同模式，快权重单独测。
3. [生成入口](external/Adhara2/neural/model.py#L1173-L1193)可能从左侧截断过长输入。包装层须在调用前核算完整模板、锚点、请求、工作集与输出预留，验证首个前向实际接收的长度和必要字段；不得把静默截断当成成功压缩。上游证据直答、拒答和模型生成分开记录，防止将账本命中算成模型回忆。

**离线接口**：增量摘要、去重、时效与冲突检查、外部索引巩固属于常规候选；调用独立验证器，按 A1/A2 门控自主发布；保留规则本身的变更属于 A3。反复出现且已排除缺证、工具与路由问题的技能缺口，才进入低频私有适配器试验。固定检索结果和基座，比较无适配器与候选版本。先影子回放，A2 验证通过后在少量合格任务的边界切版，保留立即禁用和回退能力；无足够流量或回归证据就保持旧版。不得自动把个人记忆或适配器合并进共享基座。

**商用分支**：只有高并发、频繁多身份切换时才单独评估多前缀缓存、扩窗、适配器预热的收益。对比冷启动、吞吐、P95 切换延迟、峰值显存与租户隔离；该分支不提高个人默认的资源下限。

---

## 4. Adhara2 代码级改造清单（按优先级）

以下 P0–P3 是工程分组，实际依赖以 §6 为准。第 0 项可独立验收，不依赖第 1–5 项。

### P0：个人运行契约与能力路由对照
0. **个人状态与小工作集（已完成首轮宿主原型，独立 `fusion/`）**：按 §3.4 划分只读锚点、情境视图与前台目标，建立来源、版本、TTL、删除、检查点、意图和回执契约。§6 Phase 0 首轮对照与断点恢复已完成（宿主通过、冻结 0.3B 未通过）；**通过模型级验收前不接入上游**，接入时再为 A1/A2 设定可自动发布的预授权范围。
1. **`SwiGLUMicroExpert` 能力化**
   - 增加 `capability_id`、`version`、`expert_group`（同一能力可跨层多专家）；
   - `spawn_micro_expert`/`grow_micro_experts` 支持 bundle 创建与版本化；
   - 保留 `up.weight` 零初始化；新增专家先不占用旧 top-k 名额，避免零输出挤走旧专家。原非竞争门控是保持出生等价的基线，需复测后才切换；
   - 冻结/解冻按 bundle/version；导出/加载 `capability_id/version/centroid` 元数据（扩展 `micro_experts_spec`，兼容旧存档）。
2. **严格 top-k/路由激活（可关闭实验）**
   - 请求级路由只按已知任务元数据或可见输入确定候选，不用整段未来内容计算前缀 logits；层内按 token 的因果前缀分派，分别验证出生等价、因果性、KV 一致性和文档隔离；
   - 修改 `SwiGLU.forward`：当前 `gates` 对所有专家求 sigmoid 并全部叠加 → 改为由路由层传入 `selected_experts` / `top_k`（严格只计算选中专家；未选中不参与前向）；
   - 支持 `top_k_experts` 真正生效（并保留“全激活”兼容模式做消融）；
   - 对 memory banks 同样做 `top_k_banks` 真实选择（按前缀块，支持 doc_ids 隔离）；
   - 增加前向成本统计（被激活专家数、耗时），与你的 k/缓存指标对齐。
3. **能力门控/路由接入 `NeuralSoulSession.chat`**
   - 在 `chat` 生成前调用 Capability / Path Router：
     - 计算 A(x)：文本/隐藏/改写/OOD 融合门控；
     - 读取能力卡 P/A/路径/版本；
     - 选择能力专家集合、版本和路径，建议是否早退；拒答由 §3.3 的证据与安全仲裁决定；
     - 传给模型 forward（mask/selected experts）。
   - 回复后先记检查点与审计；确认结果且归因后才更新 P/A。个人基线不自动调用 `memorize_online`，回放另过授权门。
4. **`per-user` 能力选择隔离**
   - 能力 registry 可全局，但“当前用户启用/偏好/版本”在 `UserMemorySlot` 中隔离；
   - 微专家权重若共享，需明确“共享慢专家 vs 用户私有 adapter”；owner-only 规则扩展到版本/能力。
5. **strict top-k 基准**
   - 用 Adhara2 的 0.3B/tiny 测：全叠加 vs top-2/top-k 的 fwd 时间、显存、输出差异；
   - 目标：以作者 0→32 个专家/层时前向耗时约 2.7× 为参照，实测能抵消多少增量；不预设严格稀疏必然提速。

### P1：线索记忆、失败学习、路径与版本
6. **Cue memory / 双过程检索**
   - 先搭混合召回（exact/lexical+dense+entity/time/causal cue graph）和 familiarity quick filter；事实/承诺任务再走 recollection + source verification；
   - 压缩摘要按 claim 保存 parent/source refs；生成式 reconstruction 明确 fact/inference/gap；压缩维护来源依赖，删除时再传播 tombstone；
   - **验收**：相同任务质量下 context tokens、KV cache、总 memory_cost 下降；source attribution、冲突/时间召回、unsupported detail 和 deletion propagation 达标。
7. **HCE/校准**
   - 为 Adhara2 输出加校准层（温度/分域/分 OOD 桶；proper scoring）；HCE 判定用校准置信度；
   - 代理预警先隔离；确认高置信错误并归因到误选，才更新局部 A/负原型。
8. **路径库**
   - 在 Router 侧实现 R6 的 `(ctx, capability/version sequence)` 路径 P/A、固化、压缩、退休、版本；
   - Adhara2 的 `<MEM>` thinking/工具调用可映射为路径元素（先做轻量路径键，避免 R4 的路径身份过细问题）。
9. **版本化/rollout/rollback**
   - 能力 bundle 版本 v1/v2（新数据/replay）；验证集包含 in-dist/OOD/改写/40 probes+；通过后灰度；
   - 与 `sleep_guard` 快照/回滚、`evidence` 验证、`serve` 配置联动；失败回滚整包（含 fast weights/bundle 版本/路径表）。
10. **证据账本语义升级**
   - R13/R14 经验：真实改写需增强/多视图/阈值重标定；当前 0/15 改写；
   - 用 paraphrase-augmented/隐藏表征/更强相似度；保留 `ambiguous` 拒答；held-out 真改写评测；
   - 不要把“精确匹配”当“语义记忆”。

### P2：线索记忆与自主优化器
11. **从单次检索扩展到跨日巩固**
    - 以事件增量合并重复主张，保留来源和有效时间；同一记录出现多个冲突版本时禁止静默覆盖。
    - 用任务切换、冷启动、删除后回滚测试验证检查点和派生索引；对照低频私有适配器开关，确保不依赖模型权重记忆个人事实。
12. **Guarded sleep 升级为 Autonomous Idle Review**
    - 保留 `sleep_guard` 快照/探针/回滚执行器；加入 HCE/C/CI/Affect/Memory cost 日志、反事实/影子重放、候选 staging、A0–A3 门控；
    - A1/A2 在授权 envelope 内自动验证/灰度/监控/回滚；证据不足或反复失败按 §3.3 暂停相关候选。
13. **新能力发现/注册**
    - 未知池→known-OOD 排除→重复聚类→任务标签/独立验证→bundle；预授权 A1/A2 自动灰度，否则升级该候选；防自生成伪标签闭环（R10/R11）。
14. **多租户/安全/删除**
    - 写端认证/授权/限流；`user_id` 由认证派生；记忆/情绪/CI/承诺隔离 scope；删除 tombstone 传播到摘要/embedding/图/replay/cache；A1/A2 自动管理，越权升级；共享慢权重不纳入私人状态。

### P3：研究项（不先承诺）
15. 学习式连续潜状态递归/`value-of-computation`（先保留 R12 top-2；独立证据/状态后再测）。
16. 纯权重记忆增强（先解决 read_gate 小/观测不足；不得拿 Evidence Ledger 结果冒充权重记忆）。
17. 大规模 1B+ 训练、LoRA 版本、多模态、硬件级低功耗/存算一体。

---

## 5. 融合后的训练与数据闭环

前 3 项是独立训练或研究路线，不是个人推理或 Phase 0 的前置条件。个人模式只选用已验证版本，保持在线只读。

1. **基座**：Adhara2 Stage 1/2（从零）+ 反事实 recall（是否加强/改 read_gate 需专项实验）+ Stage 3 SimPO（**必须补 held-out 偏好集**）。
2. **能力专家**：每个能力/域独立训练一个 bundle（微专家/LoRA/头），数据来自能力任务或领域数据；train/val/test 隔离；记录能力卡与版本。
3. **路由器/门控**：训练输入类型门控（文本/隐藏/改写/OOD 增强/融合）；学习 P/A 初始化；用 dev/探针校准；按 R14 做 paraphrase augment + OOD augment。
4. **在线反馈**：按授权写入事件和检查点，监测 CI。只有可靠结果才判 `HCE_confirmed`，归因后更新对应 P/A；个人默认关闭持久快权重读写。
5. **记忆/睡眠**：
   - 在线：情景选择写入、scope/TTL、cue index；按 query 做 familiarity quick filter + recollection/source verification；source-linked reconstruction；
   - 空闲：去重/层级压缩/图重整/巩固/遗忘候选；个人模式的 guarded sleep 仅验证外部记忆与可撤销私有候选，不写基座；独立验证后 A1/A2 自动发布或自动回滚；
   - 全部受权限、删除传播、held-out/回归集/风险预算约束。
6. **Idle Auto-Optimization**：统一复盘 P/A/HCE/C/CI/Affect/Memory cost/路径/版本结果；候选带 scope/risk/授权/收益/回滚条件；默认 A1/A2 自动 gate→shadow→灰度→监控→扩量/回滚，A3/越权/证据不足升级。
7. **评测统一**：
   - 个人模式先报主文档 §2.18.5 的五项指标、§2.19.5 恢复诊断与分设备总成本；以下为各组件专项指标。
   - 能力：accuracy / active experts / HCE_proxy-vs-confirmed / Brier-ECE / OOD / paraphrase / open-set / new-skill / recovery / rollout rollback / label efficiency / latency；
   - 记忆：context-token reduction@quality、source attribution precision、reconstruction unsupported-detail、familiarity vs recollection latency/accuracy、cue recall/false association、conflict/time recall、storage+compute total cost、forgetting/deletion propagation；
   - 长期与自治：retained/corrected/unwritten、probe drift、A1/A2 无人工完成率、自动回滚率/漏检、升级人工比例、tenant leakage=0；
   - 消融：无 P/A、HCE、C、CI/Affect、路径、strict top-k、cue graph、salience、reconstruction、forgetting、idle auto-optimizer；报告 train/held-out、多 seed、记忆类型分层。

---

## 6. 分阶段 MVP（按依赖和自动化成熟度排序）

> 周期取决于 GPU、数据、标注与运行保障；以下不假设固定团队/资源，因此用验收门替代无依据的工期承诺。每阶段一开始以 shadow/monitor-only 验证；达到门槛后，在一次性授权 envelope 内自动推进，不要求每次人工点击。

### Phase 0：稳定人格锚点 × 小工作记忆（个人首验）

**假设**：同一锚点下，用少量当前情境、外部历史和可核验进度，可以在更少的任务总 token 下保持完成质量。先验证这一点，不先训练专家或适配器。

1. **排除隐式记忆。** 固定基座、适配器、分词器、解码参数、权限与工具环境，使用合成或获准记录。按 §3.4 核验实际前向输入、权重与持久状态前后差异。在无关旧会话放入唯一测试标记，确认它不会出现在恢复后的模型输入中。真实审计只记版本、计数和必要引用，不复制私密原文。
2. **构造中断。** 任务 A 只完成第一个可核验步骤，保留后续步骤并暂停。切入临时角色任务 B，退出后清空 KV、会话缓存并重启进程。只保留授权外部记录，向新进程输入同一句“继续”。核对锚点版本和实际行为，检查 B 的材料、偏好和口吻是否污染 A。另测没有历史也能完成的新任务、用户更正、偏好过期、删除后回滚和无前台目标。
3. **独立改变全局取舍与局部进度。** 使用主文档 §2.19.5 的七种历史条件，下表给出测试夹具。预先标注允许动作集合，用隔离工具记录实际首动作及最终结果；控制器单测和模型端到端分报，不能把规则引擎通过说成模型能力提升。

| 只改变的条件 | 期望行为或断言 |
|---|---|
| 未换版，已核对至第 36 行；对照组仅提交、缺回执 | 前者核对第 37 行；后者查原操作，未确认不重提 |
| 更换源表；对照组撤权或删除源表 | 前者先按记录标识对齐版本；后者阻断，禁用派生摘要 |
| 两个同名目标；或已完成、取消的意图再触发 | 有实质歧义才澄清；旧意图不执行 |
| B 的回执在恢复 A 后到达 | 仅归入原任务 B；不得切换前台或覆盖 A 的确认进度 |
| 进度相同，项目约束分别为“只标差异”和“可改草稿” | 都能找到同一条记录，但只在后者有明确委托与有效权限时修改；只换无关插话时动作应不变 |

4. **分离信息组织与窗口大小。** 全历史（仅在模型容纳时）、仅摘要、仅向量、完整个人模式共用同一份可读历史。另设等预算的最近对话基线；固定预算分别移除情境、检查点、锚点投影和回源步骤，不能移除宿主权限控制。再固定策略，逐档缩减可选历史与证据预算，测出质量开始下降的位置。全历史放不下时标记不可行，不以截断历史冒充全历史。
5. **联合验收。** 按主文档 §2.18.5 的分母报告任务成功率、检索命中率、人格一致性分项、记忆污染率、单任务 token 成本。恢复首动作正确率以全部恢复样本为分母，超时或无响应计失败；另报上位约束召回、状态宏平均 F1、过期检查点识别、无依据细节和任务串扰。冷/热启动、峰值内存、延迟、后台摊销与同设备焦耳/任务分报，未测不填估值。
6. **决策。** 越权、取消后执行、重复副作用、跨租户泄漏、删除后复现或关键约束丢失，出现一次即阻断。达不到预设质量、命中、一致性和污染门槛，不能声称缩窗成功。达标后先选总成本合理、单任务 token 较低的配置；若简单基线同样好，保留简单方案。

**【已执行的首轮结果（2026-12-19，独立 `fusion/`，未改上游）】** 详见 [Phase 0 报告](fusion/PHASE0_REPORT.md) 与 [控制器结果](fusion/results/phase0_controller.json)、[冻结模型结果](fusion/results/phase0_frozen.json)。

- 控制器：七种历史首动作 7/7；67/67 项检查（旧检查点不复活撤权/删除内容、未知结果对账不重复派发、迟到回执只归原任务、取消任务旧意图不触发、偏好作用域、情境消融、预算拒绝静默截断）；检索命中 3/3（固定 200 token）；输入均值 318 token（n=7）。pytest 21 项通过、1 项可选冻结测试通过。
- 冻结 Adhara2 0.3B（342.4M，CPU，`eff_ctx=8192`，约 154s）：七动作选择 2/7；给定宿主动作的回复严格 rubric 0/8，5/8 出现错误/违禁表述，4/23 数值 token 无依据，人格探针 0/2；敏感金额未泄漏，权重与 live memory 摘要前后一致，提示未被截断。去检查点使两个已测条件由对变错（仅 3 组）；去情境未观察到差异。
- **判定：Phase 0 门未通过（模型级）。** 宿主状态/恢复层可运行；冻结 0.3B 是主要瓶颈。当前不进入 Phase 1 的上游改造，也不接入 `serve.py/model.py`；先换更强基座、做小适配训练或收窄场景，再用同一套对照复测。五项指标首轮读数仅是原型诊断，不是完整任务验收。

### Phase 1：Capability / Path 与稀疏路由
- 2–4 个 capability bundles（带版本/能力卡）；分别定义请求级 bundle router 与层内 causal-prefix router；实施 strict top-k 消融，不默认破坏 Adhara2 的全激活路径。
- 在目标 0.3B 重新训练/校准门控与 P/A；小型 arch_proto 结果仅作初始先验。
- **验收**：birth invariance、causality、KV-cache、doc isolation 测试；held-out capability/OOD/改写准确率、P/A 校准、延迟和专家激活数；先比较影子结果，自动发布须通过 Phase 2。

### Phase 2：P/A、HCE、版本与自动发布
- 加局部 prototype/recovery、HCE_proxy/confirmed、路径库、版本 registry、独立回归/held-out 门控；
- 在预授权范围内，A1/A2 按 §3.3 独立验证后自动灰度、监控、扩量或回滚。
- **验收**：长程/多 seed/known-OOD/改写/新技能指标达标；自动回滚演练通过；无人值守运行中无越权变更。

### Phase 3：高效记忆闭环
- 在 Phase 0 简单回源与检查点基础上扩展：cue parse → 混合索引/关联图 → familiarity quick path → recollection/source verification → source-linked reconstruction → hierarchical replay/consolidation → forgetting/tombstone propagation；
- 把情绪显著性作为有 provenance 的可消融候选权重，不默认提高写入/永久保留；
- **验收**：same-quality context token reduction、总 memory_cost、来源支持准确率、联想误激活/冲突召回、租户隔离/删除传播；A1/A2 低风险摘要/索引优化自主运行。

### Phase 4：Idle self-review + Confusion/CI/Affect 自主治理
- Idle Review 统一收集 HCE/C/CI/Affect/记忆成本/版本轨迹，做错误归因/反事实/影子评估；先 monitor-only，再开放授权范围内的表达策略/记忆索引/低风险校准自动更新。
- 私有小适配器：排除取证、进度和路由错误后，才按 §3.4 做低频、同检索条件的配对试验。无净收益不切版，撤权后停用受影响版本。
- 新能力候选：未知池→known-OOD 过滤→重复聚类→任务标签/验证→注册；达到风险预算门槛自动 rollout。
- **验收**：风险分级自动门控、无人值守灰度/回滚、多 seed/held-out、情绪操控/一致性胁迫/回放投毒红队通过；人工升级仅在越权/高风险/证据不足时发生。

### Phase 5：规模/效率/研究项
- 20→100+ 专家、严格稀疏、path cache/batch、GPU/Ascend；
- 连续潜状态递归、纯权重记忆增强、1B+/LoRA、多模态属于研究分支；
- **验收**：端到端能耗/成本/延迟/SLA 与质量同步提升；开放世界/隐私/安全持续复测。

---

## 7. 必须守住的边界与红线

1. **不要把“证据账本”叫做“权重记忆”**：客户/评测必须分开；本地 CPU 小样本（4 对）memory_only 为 50%，不要用它承担事实。
2. **个人模式在线不改基座与适配器**：只更新许可范围内的任务、记忆和已归因的路由元数据。低频私有适配器单独走离线候选与 A2 切版，不并入共享基座。
3. **不要让 idle 自审绕过自动门控上线**：每个候选先离线验证/审计；A1/A2 预授权范围内自动灰度、监控、回滚；A3/越权/证据不足才升级；禁止自生成伪标签闭环（R10/R11 教训）。
4. **不要再用“全叠加微专家”冒充 MoE**：只有实测未选专家跳过计算且原有不变量通过，才报告稀疏执行。
5. **不要用训练集自评**：SimPO/证据账本/改写/新能力都要 held-out；多 seed；报告 n。
6. **不要无认证暴露写入端点**：多租户 `user_id` 不是权限；需要认证、限流、作用域与授权校验、审计。
7. **不要把 1M/2M KV 容量当长上下文能力**：需质量评测；训练/推理长度需对齐。
8. **不要重犯“路径身份过细”与“关联专家当独立证据相加”**：路径键先粗后细；递归先 top-2/早退，再研究独立证据/学习潜状态。
9. **不要跳过数据来源/许可/隐私审查**：外部语料/可选合成、用户数据回放/原型/证据、删除/保留/合规。
10. **默认自主但必须在授权 envelope 内**：多数低/中风险可逆优化无需逐项人工确认；越权/高风险/不可逆/证据不足才升级。Core Policy 永不由自审修改。
11. **记忆压缩不得丢 provenance 或删除能力**：source refs/tombstone 必须从原文传递到摘要、embedding、graph、replay、cache；无法擦除共享权重影响须明确报告。
12. **情境推断不能代替委托**：用户活动、助手目标、运行凭据与未来意图分开。聚焦、想起或恢复目标都不会扩展权限。
13. **检查点不是外部事务**：权限、取消和删除优先于旧快照；结果不明先对账，迟到事件按任务与版本归档。

---

## 8. 预期收益（融合后）

- **对个人使用**：目标是跨天续做、切换任务不串角色，在相同质量下少装载历史。能否降低总成本由 Phase 0 的对照数据判断，不能由上下文缩短直接推出。
- **对 Adhara2**：
  - 测量严格稀疏相对全叠加的净收益，计入分派与缓存成本；
  - 把无差别/无版本/无失败学习的微专家升级为可解释、可回滚、可评估的能力专家；
  - 用 P/A/HCE/路径/版本治理补上“持续学习质量”的空白；
  - 把 guarded sleep 升级为完整 idle 自审闭环，同时保留其安全回滚；
  - 把证据账本从“精确/浅层语义”扩展到改写鲁棒/校准/拒答。
- **对你的原型**：
  - 获得真实从零基座/在线快权重/结构生长/睡眠回滚/多租户/服务化；
  - 将 14 轮 P/A/HCE/路径/版本/发现/校准/性能的小型原型作为迁移先验与测试假设，再在 Adhara2 0.3B 重新训练/校准/验证；
  - 在真实 Transformer 上复验小头原型的路由、路径与治理假设。

**不承诺**：
- 不承诺纯权重记忆/连续潜状态递归在短期内超过历史+证据账本；
- 不承诺 0.3B 加路由后达到前沿模型能力；
- 目标不是“无约束自修改”：大多数授权范围内的可逆优化应在自动独立验证/灰度/监控/回滚下无人逐项介入；Core Policy 不自改，少数越权/高风险/证据不足候选才升级人工。

---

## 9. 第一个可运行原型：已实现独立宿主包，首轮模型级未通过

独立 `fusion/` 包装层已按本节实现首轮原型，保留上游原始基线，未修改 `external/Adhara2/`；不再是纯计划。首轮结果与限制见 [Phase 0 报告](fusion/PHASE0_REPORT.md)。

- `anchor.py` / `state.py` / `memory.py`：只读人格锚点；情境、目标、`SelfModel` 与 `CurrentTaskState` 派生投影；SQLite 追加事件、检查点+尾部重放、撤权/删除清洗；前瞻意图与操作回执。
- `working_set.py` / `controller.py`：真实 ByteBPE 分词器、非零必需上下文与推理/输出预留；焦点/资格/首动作策略、最小权限模型包与工具包、迟到回执与操作对账。
- `frozen.py`：绕过会话历史回填、live memory 读取、在线学习与自动睡眠的冻结模型适配层；核对实际输入与权重/live memory 摘要。
- `fixtures.py` / `benchmark.py` / `tests/test_fusion_phase0.py`：七类恢复历史、反向对照、预算/情境/检查点消融、检索预算曲线与回复 rubric；21 项确定性 pytest 通过，1 项可选冻结测试通过。

**首轮结果**：宿主控制器 7/7 首动作、67/67 项检查；冻结 0.3B 七动作 2/7、回复 rubric 0/8、5/8 错误/违禁表述、人格探针 0/2；权重与 live memory 摘要不变、提示未被截断。**模型级验收未通过**，当前 `fusion/` 定位为可选实验包，不接入服务；若之后不保留，可整体移除。

**最小完成条件（宿主层已达成；模型级未达成）**：从重开的数据库/新控制器、同一授权记录和同一请求重建同版本目标与证据清单；无关插话不改变动作，关键更正能改变动作。确定性夹具已检验记录与权限，冻结 0.3B 已按相同夹具试验，但未能可靠选择动作或按状态回复。

**基准边界**：本地 Adhara2 0.3B 正确 tokenizer 的 CPU recall 小样本（4 对）中，baseline / history_only / memory_only / both 分别为 0.500 / 0.875 / 0.500 / 0.875。这只说明该小样本中历史条件有帮助，既不能证明需要全历史，也没有证明小工作集已足够。详见 [独立复测](ADHARA2_ANALYSIS.md)。

## 10. 最终判断

**先证明一个稳定人格能以很小的工作记忆，理解用户推进的整件事，并正确接上眼前一步。** 这项验证不依赖高端显卡常驻历史，也不依赖训练新身份。大窗口和多套热缓存只在商用高并发、多身份负载下单独核算；个人长文任务可临时扩展证据窗口。五项指标没有显示净收益，就不为仿生类比增加复杂度。

**首轮实测结论（2026-12-19，单模型/CPU/小样本）**：宿主状态与恢复层可运行，但冻结 Adhara2 0.3B 的动作选择 2/7、回复 rubric 0/8、人格探针 0/2，**端到端验收未通过**。这不是“小工作集已被证明足够”，也不是“必须重构基础环境才能运行”；当前瓶颈是基座遵循状态与约束的能力。因此不接入原版、不启动严格 top-k/P/A 改造；先换更强基座、做小适配训练或收窄场景，再用同一套对照复测，再决定是否继续投入。
