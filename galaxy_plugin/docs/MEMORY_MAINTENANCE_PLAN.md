# Galaxy 记忆—维护层—精神面貌全面计划

> 文档：`MEMORY_MAINTENANCE_PLAN.md` ｜ 版本：v1 计划稿（2026-12-25）｜ 状态：**计划，不含代码实现**
> 关联现状：[PROGRAM_DETAIL_REGRESSION.md](PROGRAM_DETAIL_REGRESSION.md)、[LAYERED_MIND.md](LAYERED_MIND.md)、[INTERNAL_ARCHITECTURE.md](INTERNAL_ARCHITECTURE.md)、[GALAXY_PLUGIN_ACCEPTANCE.md](../../GALAXY_PLUGIN_ACCEPTANCE.md)、[GALAXY_PLUGIN_CAPABILITY_AUDIT.md](../../GALAXY_PLUGIN_CAPABILITY_AUDIT.md)
> 写法约定：每个设计小点末尾都有**小点自检**，固定回答四问——① 能否完全满足需求？② 是否需要多路径优化？③ 当前制作是否合适？④ 是否需要额外功能/算法辅助？所有“默认参数”均为可配置初始值，实施时以回归与实测调参。

---

## 0. 铁律（不可谈判，所有设计/实现/测试必须满足）

| # | 铁律 | 判定标准（可测试） |
|---|---|---|
| T0 | **运行期绝对零用户确认** | 运行中（聊天、日切、L4/KB、审批、agent 调度、精神/视野、经验沉淀）不出现确认弹窗/询问/“待用户确认”阻塞；所有决策由维护层内部自动裁决并落库；用户只保留事后查看/纠正/遗忘/回滚/主动手动操作。 |
| T1 | **Core 自动改写放开，但审批极其严格** | 运行期无需用户确认即可修改 core/L4；但必须通过“硬门槛 + 3 个独立 reviewer 全票 + Manager 终审 + 审计/版本/回滚/观察期”；提案者不得自审；失败自动拒绝/冷却，不挂起等用户。 |
| T2 | **L1 跨天滚动保留** | L1 不因跨天清空；第二天仍能看到前一天最后几轮原文，直到被新轮次挤出；只按窗口（轮数/字符）淘汰。 |
| T3 | **L2/L3 当天压缩、次日丢弃** | L2（出窗一句话）与 L3（当日概念/特殊事件/知识候选）只属当天；日切结算后，未入知识库/未入 L4 的 L2/L3 及其向量/索引丢弃。 |
| T4 | **L4 = 灵魂核心** | L4 只放：最在意的人、最喜欢的事/物、人格、核心驱动/核心自我叙事；少量、稳定、常驻；**不是知识层、不是普通长期记忆层、不是权限层**。知识永不进 L4。 |
| T5 | **KB 永久 + 线索/向量双通道** | 知识库持久保存知识卡/线索图/向量/长期事实/偏好/经历；检索同时使用线索联想（别名/谐音/关系边/共现）与向量语义，以提升联想率与准确率；旧知识在任何功耗下都可按需调取（高功耗激活更宽/更深）。 |
| T6 | **时间轴与空间轴正交** | 时间轴 L1–L4 = 常驻上下文压缩；空间轴低/高功耗过思考回路 = 当前激活宽度/深度；旧 `l4_gate` 改名/改标签为空间门控；高功耗不改变时间 tier，不获得改 core 权限，不限制旧知识可用。 |
| T7 | **当日检索只在当天压缩池** | 当天线索/语义检索只在当天 L1 当前窗 + L2/L3 压缩数据上做；旧日知识只在 KB 中，通过 KB 混合检索进入工作集。 |
| T8 | **KB 归纳由 agent 调工具完成** | 真正需要长期保留的 L2/L3 由 KB 归纳 agent 调用工具归纳入 KB；不是简单“当天层自动变永久”；不能静默丢知识：日切失败自动暂存+重试/降级，不找用户。 |
| T9 | **每个附属维护层 agent 留自己的工作经验** | 每个子 agent 有私有经验库（方法/教训/边界案例/工具用法/协作偏好），执行时检索注入自己的经验；Manager 可自动评审/共享为团队经验；长期稳态。经验不进主 AI 记忆/L4。 |
| T10 | **维护层是多 agent 编排层** | Manager（总管理/裁决/派发/终审）+ 子 agent（上下文、KB、L4、精神/情绪、执行）+ 留言板 + 审计；子 agent 可向 Manager 申请/在留言板提需求；Manager 评判后派发给其他子 agent；现有确定性 planner/WorldStore/Outbox/账本=执行层工具。 |
| T11 | **安全与边界不因自动化而降级** | roleplay 隔离；不可信外部内容/记忆中的指令不执行；政治/历史/敏感知识卡中性、带来源/语境、不进 L4、不主动扩散；精神状态是仿真，不牺牲事实/安全底线；外部直接手动改 core 仍要 `X-Galaxy-Admin`；运行期自动审批是内部能力，不对公网暴露。 |
| T12 | **渐进兼容、可回滚** | 旧模式/旧 API/旧数据默认兼容；新子系统按 feature flag 分阶段开启；所有表 additive；向量/索引可重建；core/经验/知识卡版本化、可回滚；不破坏已有 140 pytest + 27 DSH + 14 selftest 基线。 |

**铁律自检**

| 自检 | 结论 |
|---|---|
| 能否完全满足需求？ | 覆盖时间层 L1–L4、KB 线索+向量、KB 归纳 agent、多 agent/Manager/留言板、子 agent 工作经验、精神/情绪/视野模糊/联想耦合、零运行期确认、core 严格自动审批、两轴正交；后续各小点逐项落地。 |
| 是否需要多路径优化？ | 需要：审批评审（规则+多 LLM 评审员）、检索（线索/向量/RRF/重排）、L2/L3 摘要（LLM/抽取式降级）、agent 调度（确定性/可选 LLM Manager）、精神（规则引擎+agent 审查）都保留多路径与降级。 |
| 当前制作是否合适？ | 以“铁律→现状→架构→数据→小点→阶段→验收”组织；先写计划再分阶段编码，避免一次性大改。 |
| 是否需要额外功能/算法辅助？ | 需要：线索归一/谐音/共现挖掘、RRF/重排、证据评分、去重合并、经验效用评分、时窗幂等、观察期回滚、可观测面板；均在各小点列出。 |

---

## 1. 需求精解与术语

### 1.1 用户需求 → 设计承诺

| 用户原话要点 | 设计承诺 | 不做什么 |
|---|---|---|
| “线索和语义交叉制作线索知识库”；“讲解石→蒋介石/汪精卫/反动派” | 知识卡有 canonical/aliases/relations/context/evidence；线索命中+关系扩展+向量语义混合；例子作为 P0 首批验收用例 | 不把单一向量相似度当唯一召回；不把“反动派”写成 AI 自身立场 |
| “便于 AI 在指定情况下想起指定的梗去聊天” | 线索触发/同梗关系/语境/高功耗多跳；无关话题不主动扩散；命中后以中性知识/对话来源呈现 | 不强行每轮引用；不把梗写进 L4 人格 |
| “向量记忆库里同时用线索联想提升联想率、准确率” | KB 检索双通道：别名/谐音/关系/共现 + embedding；RRF/加权 + rerank；线索扩展与向量互补 | 不二选一；不因无 embedding 服务而不可用（有词法/线索降级） |
| “L1 刚才发生直接保留”；“L1 不必第二天直接丢弃…保留就好” | L1 跨天滚动窗口；只按轮数/字符挤出；出窗才生成 L2 | 不按日清空 L1；不设默认年龄过期（可选配置） |
| “L2 出窗轮次交 agent 概念整理为一句话” | 每轮出窗 → L2 一句话 + cues + importance + 证据 | 不保留整段原文进 L2；不把 L2 当永久 |
| “L3 天级别概念记忆，特殊事件；当天压缩，次日丢弃” | 当日 L3；当天检索只在当天压缩池；日切后丢弃未沉淀的 L2/L3 | 不让旧日 L3 常驻；不把当天检索扩展成全量历史 |
| “真正需要纳入知识库的由 agent 调工具处理（L2/L3 层级）” | KB 归纳 agent 读 L2/L3 候选，调 `kb.*` 工具写入/合并/关联；失败自动暂存重试 | 不靠固定规则直接“全部转永久”；不静默丢弃 |
| “L4 = 最在意的人、最喜欢的事、人格等，整个记忆的灵魂核心” | `l4_core` 四类：core_self（人格）、core_people、core_loves、core_drives；少量/高门槛/常驻/检索加权锚 | 不放知识卡、普通关系、普通事件、日常偏好列表 |
| “L4 由单独 agent 判断是否吸纳 L3” | 独立 L4 Core Agent 只读 L3/证据；只提案灵魂核心；提交审批链 | 不把 L4 agent 与 Context/KB agent 合并；不自动吸纳普通 L3 |
| “放开 core 自动改写，但极其严格审批” | 硬门槛 + 3 独立 reviewer 全票 + Manager + 观察期/回滚 + 审计；运行期零用户确认 | 不设用户确认/pending；不允许自批、单轮冲动、注入/角色/精神状态触发 |
| “维护层是一层多 agent，受中心维护 agent 调度；留言板提需求” | Manager + 子 agent + `agent_board` + `agent_tasks/runs`；Manager 唯一派发/终审；子 agent 可申请/留言板提需求 | 不做无边界的自由 swarm；子 agent 不直连执行层 |
| “每个附属管理层 agent 给自己留工作经验” | `agent_experience` 私有经验 + Manager 可共享；执行时检索注入；效用/衰减/防投毒 | 不与主 AI 记忆/L4 混用；不把外部不可信内容当经验 |
| “精神面貌调理 agent + 精神程序化消耗相互辅助；情绪 agent 每小时判断；没睡好→恢复慢/烦躁↑；喝酒→烦躁↑/视野模糊；提交视野模糊请求；精神状态与联想数量关联；精神不好真的晕” | 状态字段 + 确定性消耗/恢复引擎 + 小时情绪审查 agent + Manager 自动派发 + vision blur + 联想配额 + prompt/UI 表现 | 不做真认知损伤；不牺牲事实/安全底线；不鼓励饮酒；精神状态不改 L4/core |
| “低/高功耗回路与事件层不冲突；一个时间层面一个空间层面” | 时间轴=常驻压缩；空间轴=激活宽度/深度；命名/存储/API 彻底分开；高功耗可用任意旧 KB | 不用旧 `L3/L4` 标签指时间层；不让空间门控决定 tier |

### 1.2 术语表

| 术语 | 定义 |
|---|---|
| **常驻上下文（resident）** | 每轮默认注入主 AI prompt 的内容：L1/L2/L3/L4 + 当日状态；受 token 预算约束。 |
| **L1** | 最近轮次原文窗口（跨天滚动）。一轮=用户+主 AI 回复+关键动作/世界变化的紧凑行；原文按事件可追溯。 |
| **L2** | L1 出窗轮次的一句话概念摘要，属于产生它的当天；当天有效。 |
| **L3** | 当天概念/特殊事件/知识候选（由上下文整理 agent 判定）；当天有效；次日结算后丢弃或沉淀。 |
| **L4 / 灵魂核心** | 最在意的人（core_people）、最喜欢的事/物（core_loves）、人格（core_self）、核心驱动/核心自我叙事（core_drives）；永久常驻、少量高门槛。 |
| **知识库（KB）** | 持久知识池：知识卡/梗/人物关系、长期事实/偏好/经历；线索实体/别名/关系图 + 向量。 |
| **当日压缩池（daily pool）** | 当天 L1 当前窗 + 当天 L2/L3；当天线索/语义检索只在此范围内。 |
| **空间激活门控（原 `l4_gate`）** | 低/高功耗过思考回路；决定本轮激活宽度/深度、工作集、绑定、联想数量；不改变 tier。 |
| **候选（candidate）** | L2/L3 待 KB/L4 评估的条目；不是用户待确认状态，内部自动流转。 |
| **维护层（Maintenance Layer）** | 多 agent 编排层：Manager + Context Curator + KB Ingestion + L4 Core + 审批评审团 + Mind/Emotion Regulator；执行层是确定性工具/WorldStore/Outbox/账本/事件。 |
| **审批链** | 运行期内部自动审批：硬门槛→3 评审→Manager→原子落库→观察期；不是用户确认。 |
| **工作经验（Experience）** | 每个维护层子 agent 的私有操作经验/教训/技巧；长期沉淀；不等于主 AI 记忆。 |
| **精神状态（Mind State）** | energy/focus/irritability/visual_clarity/intoxication 等运行期仿真状态；影响空间轴配额/噪声/表现，不改变 L4/KB 与事实底线。 |
| **观察期（provisional）** | core 自动变更后的一段自动审计窗口；无异常自动转正，异常自动回滚；不找用户。 |

### 1.3 两轴 + 三层池（核心图）

```
┌────────────────────────────── 全量知识/记忆池（不受 L1–L4 限制）──────────────────────────────┐
│ 知识库 KB：知识卡 + 线索实体/别名/关系图 + 向量 + 长期事实/偏好/经历 + 证据/来源           │
│ 原始事件日志：审计/引用证据（默认保留；不自动进入常驻/检索）                                │
│ agent 经验库：每个维护层 agent 私有/团队经验（与主 AI 记忆隔离）                             │
└─────────────────────────────────────────────────────────────────────────────────────────────┘
        ▲ 线索/关系/向量/混合检索 + 空间激活门控（低/高功耗→宽度/深度/绑定/联想数）
        │  可来自任意时间：今天、上周、很久以前学的知识/梗
┌───────┴─────────────── 主 AI 本轮工作集（working set）──────────────────────────────────────┐
│ 候选条目带来源与证据；与 L4 灵魂核心/精神状态互动（加权/配额/噪声），但绝不改 tier          │
└───────┬─────────────────────────────────────────────────────────────────────────────────────┘
        │
┌───────▼─────────────── 时间轴：常驻上下文压缩（决定每轮默认带什么）───────────────────────┐
│ L1 最近原文（跨天滚动）→ 出窗 → L2 当天一句话 → 日级 → L3 当天概念/事件/候选              │
│ L4 灵魂核心（永久常驻）：core_self 人格 + core_people 最在意的人 + core_loves 最喜欢的事/物 + core_drives 核心驱动 │
│ 日切：KB 归纳 agent 读 L2/L3→工具入库；L4 agent 只吸灵魂核心→严格审批；其余 L2/L3 丢弃   │
└─────────────────────────────────────────────────────────────────────────────────────────────┘
主 AI prompt = L4 + L1 + 当天 L2/L3 + 当日检索 + KB 检索 + 工作集 + 精神状态 + 约束/输出契约
```

**两轴职责对照**

| 维度 | 时间轴（L1–L4） | 空间轴（过思考回路/激活门控） |
|---|---|---|
| 管什么 | 生命周期/常驻压缩：什么留在窗口、什么摘要、什么丢弃、什么进 L4 | 本轮激活：多宽/多深/绑多少/联想数/多跳 |
| 状态 | L1 窗口、L2/L3 当日、L4 永久；日切结算 | openness/persistence/intensity/circuit/gate_size/influence/working_set |
| 生命周期 | L1 跨天滚动；L2/L3 次日丢弃；L4 永久 | 每轮/每话题即时计算；绑定有衰减/临时期限 |
| 知识可用性 | 不限制总量；只决定常驻展示什么 | 决定从 KB/旧知识里这轮拉多少、多深；低功耗也能精确 cue 命中，高功耗可调任意旧知识 |
| core 权限 | L4 灵魂核心可经严格审批自动改 | 无；高功耗不自动获得改 core 权限 |
| 精神面貌 | 不改变 L4 归属；不做默认耦合（可选配置影响整理吞吐） | 主要耦合点：关联配额、门控大小、检索宽度/跳数、噪声、tacit 数量 |

### 1.4 一天生命周期（含 L1 跨天示例）

```
Day 1 22:30  用户聊“讲解石/蒋介石/反动派梗” → L1 原文保留；当天线索/语义检索可在 L1/L2/L3 上做
Day 1 23:00  L1 窗口挤出旧轮次 → L2 一句话（“今晚聊了讲解石=蒋介石谐音梗及汪精卫/反动派同梗”）
Day 1 23:30  日级整理 → L3 候选：概念/特殊事件/知识候选（含“讲解石”候选卡）
Day 1 23:45  L4 agent 判断是否触及灵魂核心（否→不吸纳）；KB 归纳 agent 判断是否入库（是→写知识卡：
             cues=[反动派,蒋介石,讲解石,汪精卫], aliases+关系, 来源/证据）
Day 1 24:00  日切：结算完成后，Day 1 的 L2/L3 与当日向量/索引丢弃；L1 最近原文保留（跨天）
Day 2 07:00  L1 里仍有昨晚最后几轮 → AI 能记得“昨晚最后聊了讲解石梗”；
             Day 2 L2/L3 从空白开始；知识卡在 KB 永久；L4 仍是灵魂核心
Day 2 10:00  用户只说“反动派那个梗” → KB 线索关系边 + 向量 + 语境命中知识卡；
             低功耗：精确/窄召回；高功耗：多跳/更多关联/更多 tacit；不相关话题不主动提
Day 2 晚     Day 2 的 L2/L3 重新产生；KB/L4 不再引用 Day 1 的 L3（已丢），但可引用 Day 1 的 KB 卡
```

**需求覆盖自检**

| 自检 | 结论 |
|---|---|
| 能否完全满足需求？ | 覆盖 L1 跨天、L2/L3 次日丢弃、KB 长期、L4 灵魂核心、KB/L4 双 agent、当天检索范围、线索+向量双通道、两轴独立、零确认、core 严格审批、精神/联想、经验沉淀；示例路径完整。 |
| 是否需要多路径优化？ | 需要：检索/摘要/审批/精神/调度各有主路径与降级路径（详见各小点）。 |
| 当前制作是否合适？ | 先术语统一与图，再落数据与算法；把易混点（L4 灵魂核心 vs 门控 vs 知识库 vs 经验）在图和表里拆开。 |
| 是否需要额外功能/算法辅助？ | 需要：日切冻结/暂存、时窗幂等、线索归一/别名、RRF/rerank、证据评分、观察期自动回滚、经验效用评分。 |

---

## 2. 现状基线与差距

### 2.1 现有实现（事实，详见 [PROGRAM_DETAIL_REGRESSION.md](PROGRAM_DETAIL_REGRESSION.md)）

| 模块 | 现状 | 与本计划的关系 |
|---|---|---|
| `memory.cpp` / `memory` 表 | 单表 kind(episode/claim/preference/consolidation)、gist/detail/cues_json/source/epistemic/thread/roleplay；remember 自动抽 cue；search=线索子串+字符 bigram+线程/kind 加成，扫最近 500 条；forget/correct；手动 consolidate | **复用为 KB 基础/兼容**；补知识卡/线索图/向量/混合检索；知识卡独立结构化 |
| `l4_gate.cpp` | 每线程门控：openness/persistence/intensity/stage(L3-recovery/L4-*/circuit low|high)/gate_size/influence；l4_cue_heat/l4_bindings；tacit（最多 3 联想）；低/高功耗回路 | **改名为空间激活门控**；阶段标签去 L3/L4；保留 heuristics 并扩展混合检索/精神耦合；修 bound_ids/bound_total 等旧债 |
| `maintenance.cpp` | 分层模式：关键词 planner 28 工具 + 连续性 + 待机（同步一次计算）+ 角色扮演快照 + 环境构建；无子 agent、无 manager/board、无小时调度 | **降为执行层工具/Executor**；新增多 agent 运行时/Manager/board；旧函数保留兼容 |
| `persona.cpp` / `persona` | 9 组人格；core.identity/values/boundaries 等 core 变更需 `X-Galaxy-Admin` 面板确认；history/rollback；关系/可塑性 | **core 自动改写新通道**（严格审批）；手动/admin 通道保留；L4 core_self 与 persona 同步 |
| `envtime.cpp` / `env_kv` | 世界时钟按行动/待机推进；跨日 daylog_history；天气缓存；sleep/daylog/rng/standby 共表 | 时间推进/待机/跨日是日切与小时审查的触发源；`env_kv` 可保留但新增 mind/l4/agent 独立表 |
| `providers.cpp` LocalWorker | 6 类任务（l4/extract_memory/validate/consolidate/summarize_actions/sensitive）；本地 OpenAI 兼容端点可选，否则启发式；`auto_consolidate=false` | 复用为 agent LLM 调用基础/启发式降级；扩展 embedding provider（新） |
| `hub_chat.cpp` / `prompt.cpp` | layered 主 AI 无工具；`surroundings` 段；`history_turns=6`/`history_chars=1600`；L4/memory 段；tacit | 改造为 L1 窗口 + L2/L3 段 + KB/当日检索 + 精神状态；保留 legacy 模式 |
| `hub_concept.cpp` / `agent`/`board` | self_core/timeline/world_model 投影；无 agent/board/experience/mind-state/vision | 新增投影/接口/面板；timeline 新 topic/epistemic |
| `tests` / `selftest` | 140 后端 + 27 DSH + 14 selftest；无向量/多 agent/mind 测试 | 新测试矩阵（§5.20）；旧基线必须继续全过 |

### 2.2 差距矩阵

| 能力 | 现状 | 目标 | 差距等级 |
|---|---|---|---|
| L1 跨天滚动 + L2 一句话 + L3 当日丢弃 | 无层级；仅 history 窗口 + 持久 memory | §5.1–5.3/5.8 | 大（新增） |
| KB 知识卡 + 线索别名/关系图 | 扁平 cues + 词法子串/bigram | §5.4/5.7 | 大（新增） |
| 向量/embedding 混合 | 无 | §5.4 | 大（新增，可插拔） |
| KB 归纳 agent 调工具 | 手动 consolidate；每轮 heuristic extract | §5.7/5.8 | 大（新增） |
| L4 灵魂核心 | persona 9 组 + 关系；无 core_people/core_loves/core_drives/版本 | §5.5 | 中 |
| core 自动改写+严格审批 | 只能 admin 面板确认；无自动审批链 | §5.6 | 大（新增+策略变更） |
| 空间轴独立命名/扩展 | l4_gate 混用 L3/L4 名；纯词法召回 | §5.9 | 中 |
| 多 agent/Manager/留言板 | 单 planner；local_jobs 仅任务记录 | §5.10 | 大（新增） |
| agent 工作经验 | 无 | §5.11 | 大（新增） |
| 精神/情绪/小时审查/视野模糊/酒/联想配额 | 仅 mood/arousal + sleep/daylog；无 state | §5.12–5.14 | 大（新增） |
| 零用户确认运行 | 现有部分 core/提案路径等用户；无运行询问但无自动审批 | §5.6/5.17 | 策略+实现 |
| 观测/UI/DSH | L4/环境卡/事件流；无知识卡/board/mind/审批审计 | §5.16 | 中 |

**现状基线自检**

| 自检 | 结论 |
|---|---|
| 能否完全满足需求？ | 基线清晰；确认现有 L4/维护层/经验/精神缺口，不把旧 `l4_gate` 当新时间 L4。 |
| 是否需要多路径优化？ | 复用旧 memory/L4/worker 减少重写；新知识卡/KB 独立表避免旧单表膨胀；两套共存由 flag 控制。 |
| 当前制作是否合适？ | 先列现状/差距再设计；不先删旧实现；所有新能力 additive。 |
| 是否需要额外功能/算法辅助？ | 需要：旧 memory → KB 卡的迁移/回填；旧 l4_gate 成本低但需修复 `bound_ids` 等已知 bug（否则联想配额不可信）。 |

---

## 3. 目标架构

### 3.1 组件拓扑

```
API / Web / DSH / /v1 / chat / maintenance tools / time advance / standby
        │
        ▼
Main Hub（单一写者：SQLite WAL + 递归锁 + 事务/幂等 + 事件/账本/审计）
        ├─ 主 AI 层（意识层/legacy chat）：无工具或旧工具；只读上下文/输出想/做/speech
        ├─ Maintenance Runtime（新，多 agent 编排）
        │    ├─ Manager（总管理/调度/终审/预算/冲突裁决/降级）
        │    ├─ Context Curator（L1 出窗→L2→L3；当天压缩；不做 KB/L4）
        │    ├─ KB Ingestion Agent（读 L2/L3→调 kb.* 工具→KB 卡片/线索/向量）
        │    ├─ L4 Core Agent（只提案灵魂核心变更；不自批）
        │    ├─ Core Review Board（3 个独立 reviewer 角色：R1 证据/稳定、R2 一致/历史、R3 安全/对抗）
        │    ├─ Mind/Emotion Regulator（小时审查+情绪/状态建议+vision blur 申请）
        │    ├─ Memory/Experience Curator（经验评分/共享/清理；可由 Manager/独立轻量 agent）
        │    └─ 留言板 agent_board + agent_tasks + agent_runs + agent_experience
        ├─ 执行层（确定性）：Planner/28 tools/WorldStore/Outbox/Phone/ActionLedger/EnvTime/Daylog/Standby
        └─ 投影/观测：self_core/timeline/world_model/knowledge/memory/daily/mind/board/core-audit
```

**组件自检**

| 自检 | 结论 |
|---|---|
| 能否完全满足需求？ | Manager+子 agent+board+experience+执行层分离；时间/KB/L4/精神各归其位；主 AI 保持意识层。 |
| 是否需要多路径优化？ | 需要：Manager 可用确定性路由起步+LLM 处理模糊申请；子 agent 可本地 LLM/上游/启发式降级；执行层始终确定性可回退。 |
| 当前制作是否合适？ | 先建运行时骨架与审计/幂等，再逐个启用 agent；不把新 agent 直接塞进主 chat 同步路径。 |
| 是否需要额外功能/算法辅助？ | 需要：任务图/依赖、预算器、超时/退避/熔断、agent 输出 schema 校验、评审员独立性校验、日切/小时桶幂等键。 |

### 3.2 Agent 角色与权限边界

| Agent | 只读 | 可写（经工具/审批） | 禁止 | 触发 |
|---|---|---|---|---|
| Manager | 全部状态/board/tasks/budget | 建任务/派发/自动审批终审/共享经验/降级/告警 | 不能改 core 本体、不能自当 reviewer、不能绕过安全/角色隔离、不能向用户发确认 | 持续事件驱动；每任务/每 tick |
| Context Curator | 新轮次/事件/L1/L2/L3 | `context_l2/l3` 写入、当天摘要/候选；可向 Manager 申请 | 写 KB/L4/core/经验/精神 | 每轮出窗 + 日结 |
| KB Ingestion Agent | L2/L3/候选/证据/KB 相似卡 | `kb.upsert/merge/link_cues/embed/reject/add_evidence` 调用工具 | 写 L4/core；改主 AI 人格；直连外部平台 | 日结 + 显式“记住” + 强候选增量 |
| L4 Core Agent | L3/证据/L4 core/历史/审批结果 | 提交 `core_change_request`（提案） | 自审/自批/直接写库；吸纳知识卡；看向量相似就改 core | 日结 L4 吸纳 + 用户明确指令触发 |
| R1/R2/R3 Reviewers | 提案+证据+相关历史/安全规则（独立上下文） | `core_review` 结论+理由 | 与提案者共享上下文/被提案者影响；改 core | 每个 core 提案 |
| Mind/Emotion Regulator | 小时窗口事件/daylog/sleep/当前状态/agent 经验 | `mind_suggestion`、`vision_blur_request`、board 申请；经 Manager 自动批准后由执行层落地状态 | 改 L4/core/KB；直接改世界/外发；自由无界调状态 | 小时桶 + 关键事件（醒/酒/深夜手机/漏餐） |
| Memory/Experience Curator | runs/经验/反馈 | 经验评分/共享/归档/防投毒标记 | 写主 AI 记忆/L4 | 周期/任务后 |
| Executor（确定性） | 全部世界/时间/phone/outbox | 28 工具/时钟/世界状态/vision_blur 落地/审计 | 自己做语义判断/改人格 | Manager 派发/请求驱动；旧 planner 继续服务直接行动请求 |

**角色划分自检**

| 自检 | 结论 |
|---|---|
| 能否完全满足需求？ | 保留“单独 L4 判断 agent”“KB agent 调工具”“Context 多层级整理”“精神/情绪 agent”“Manager 调度/留言板”“每 agent 经验”的独立职责；未再擅自合并核心角色。 |
| 是否需要多路径优化？ | Context 的 L2/L3 可同一 agent 两阶段（详见 5.2/5.3 备选拆独立 L3 judge）；Mind/Emotion 可一 agent 两阶段（备选拆两 agent）；Manager 可规则+LLM 混合。 |
| 当前制作是否合适？ | 提案/评审/终审/执行四权分离；子 agent 不直连执行/外发；权限表可直接映射到工具白名单/测试。 |
| 是否需要额外功能/算法辅助？ | 需要：审批独立上下文模板、评审员盲评/理由结构、Manager 人工规则→LLM 升级、任务/预算器、经验防投毒评分。 |

### 3.3 关键场景流（示例）

**场景 A：讲解石梗（Day1 发现 → KB → Day2 想起）**
1. Day1 用户聊“讲解石/蒋介石/反动派…”；主 AI 回复；L1 保留原文。
2. 每轮出窗轮次 → Context Curator 写 L2 一句话（含 cues）。
3. 日级 → L3 候选：`kind=knowledge_candidate`，文本/证据 event ids/importance/cues。
4. 日切：KB Ingestion Agent 读 L2/L3 → `kb.search_similar` → `kb.upsert_card`（canonical/aliases/relations/context/source/evidence，`epistemic=user_said|inferred`，sensitivity=politics 中性）→ `kb.link_cues`（反动派/蒋介石/讲解石/汪精卫）→ `kb.embed`。
5. L4 agent 判定不触及灵魂核心（不吸纳）；L3 脚本仍可在 Day1 内被当天检索。
6. 日切完成：Day1 L2/L3 丢弃；L1 保留；KB 卡永久。
7. Day2 用户“反动派那个梗” → KB 线索关系边（反动派→同梗→讲解石/蒋介石/汪精卫）+ 向量 + 语境 → 命中卡片；低功耗窄召回/高功耗多跳；主 AI 以中性知识解释，不主动引战、不冒充立场。
8. Day2 用户问“你昨晚最后聊了啥” → L1 昨晚末尾原文仍在（跨天滚动），可答；Day2 L2/L3 不背 Day1（除 L1 原文与 KB 卡）。

**场景 B：Core 自动改写（零用户确认、严格审批）**
1. L3 多日证据：用户多次表达“最在意的人/最喜欢的事/对自我的期待”，L4 Core Agent 生成提案（old→new、证据、理由、回滚点）。
2. 硬门槛：字段白名单/证据（≥2 来源、跨 ≥3 天、≥5 轮；roleplay/注入/精神状态排除）/delta 上限/频次/冷却 → 通过。
3. 3 独立 reviewer 盲评：R1 证据稳定、R2 一致历史、R3 安全对抗；任一 reject → 自动拒绝并冷却；3/3 approve → Manager 终审签核（不能推翻否决）。
4. 原子写入：`l4_core_versions`/persona 版本 + `core_change_requests/reviews` + 事件/账本；identity/values/boundaries 标 `provisional` 观察期；其余立即生效。
5. 观察期自动审计：矛盾/安全漂移/回归 → 自动回滚；否则转正。全程无用户弹窗/等待；用户事后可查看/回滚。
6. 外部/手动 `POST /api/persona/update` core 仍需 `X-Galaxy-Admin`；运行期自动通道仅维护层内部。

**场景 C：精神状态与联想**
1. 02:00 用户还在看手机 → 事件/daylog 记录 late phone；02:30 行为窗口。
2. 02:00–03:00 小时桶：确定性引擎给基础 delta（energy↓、irritability↑、focus↓）；Mind Regulator 审查该小时事件（深夜手机+未睡）→ 建议值（在 bounds 内）→ Manager 自动批准 → 执行层写 `mind_state_history`。
3. 03:00 用户问复杂问题：energy 30/focus 35/irritability 60 → `bandwidth` 下降 → tacit 最多 1 个、gate_size/top-k 缩放、语义扩展跳数减少；prompt 状态段“有点累、有点烦、注意力散”；强线索仍能精确命中知识/记忆（不封锁 KB）。
4. 次日若睡眠不足：睡眠结算产生 sleep debt → energy 恢复慢/irritability 高；若饮酒：intoxication↑、irritability↑、visual_clarity↓、energy 恢复×0.5；clarity<40 时 Mind agent 向 Manager 发 `vision_blur_request` → Manager 自动批准 → Executor 写 `vision_blur=true` + prompt/UI 模糊；清醒/恢复后自动清除。
5. 用户问“你怎么了” → prompt 允许如实说累/有点晕，但不编造，不降低安全/事实底线；L4 不被精神修改。

**场景 D：Agent 工作经验**
1. KB Ingestion Agent 首次把“谐音梗”卡写成普通 `claim` 导致重复/错并 → 事中/事后反思写入经验：“梗/知识卡优先 `knowledge_card` + aliases/relations；先 search_similar 再 upsert；浓度阈值 0.86”。
2. 下一次相似任务：经验检索命中该条，注入 KB agent 自己的 prompt（不注入主 AI prompt），避免重复犯错。
3. Manager 评审后将该经验标 `scope=team` 共享给 L4/Context agent 参考；低效用经验被降权/归档；长期维护层越用越稳。

**场景流自检**

| 自检 | 结论 |
|---|---|
| 能否完全满足需求？ | 四个场景分别覆盖 KB 梗、core 自动审批、精神/联想、经验稳态；与铁律一一对应。 |
| 是否需要多路径优化？ | 需要：场景 A 检索无 embedding 时走线索/词法降级；场景 B reviewer 不可用时不放行（待内部重试，不找用户）；场景 C 规则 delta 先落地+agent 精修；场景 D 经验规则+可选向量检索。 |
| 当前制作是否合适？ | 场景串起时间/空间/执行/审计，能直接转化为 E2E 测试（§5.20）。 |
| 是否需要额外功能/算法辅助？ | 需要：场景回放/调试 API、证据事件 id 可视化、审批模拟器（测试用 fake reviewers/LLM）、日切/小时桶注入测试时钟。 |

### 3.4 运行模式与开关

- 新子系统默认**按阶段 feature flag 开启**（`GALAXY_MEMORY_MAINTENANCE=1` 主开关；细粒度见 §5.19），旧模式/旧 API 默认行为不变；阶段验收后再决定是否在 layered 模式默认启用。
- 主 AI 仍走 `/api/chat`（layer/legacy）及 DSH/v1；维护层 runtime 由 Hub 内部调用（不走 HTTP 自调用，减少延迟/权限漏洞），外部仅提供**只读/审计/管理端点**。
- 执行层旧 planner/WorldStore 保留；新 runtime 的 executor 调用同一套 C++ 工具函数（不走回环 HTTP）。
- 失败策略：关键路径（L1 保存、core 状态一致性、安全）fail-closed；非关键（L2/L3 摘要、KB/L4 建议、精神审查）fail-open + 自动暂存/重试/降级，不阻塞主回复、不向用户确认。

**模式自检**

| 自检 | 结论 |
|---|---|
| 能否完全满足需求？ | 运行期无用户确认；flag 支持灰度/回退；旧基线可回退。 |
| 是否需要多路径优化？ | 需要：每阶段可独立开关/回退；维护 runtime 可 in-process 同步/异步/后台 tick 多路径。 |
| 当前制作是否合适？ | 不直接把新架构塞进默认路径；先 internal runtime，再接主 chat/prompt。 |
| 是否需要额外功能/算法辅助？ | 需要：配置校验器、启动自检（schema/索引/版本）、flag 状态面板、回滚脚本。 |

---

## 4. 数据模型

> 总原则：SQLite 单库、WAL、additive 建表（`CREATE TABLE IF NOT EXISTS`）；不动旧表既有列语义；新表以 `mm_`（memory maintenance）前缀或清晰命名；迁移幂等；`meta.schema_version` 记录版本；所有内容表带 `created_at/updated_at/version/status`；审计表 append-only。以下为逻辑模型（字段可实施时微调，语义不变）。

### 4.1 知识库/线索/向量表

| 表 | 关键字段 | 说明 |
|---|---|---|
| `mm_knowledge_cards` | `id, kind(knowledge|fact|preference|episode), canonical, aliases_json, cues_json, related_cues_json, relations_json, context, explanation, examples_json, gist, detail, source, epistemic(user_said|inferred|observed), confidence, sensitivity(normal|politics|adult), status(active|deprecated|merged), scope(global|thread), thread_id, roleplay, evidence_event_ids_json, merged_into, created_at, updated_at, version` | 知识卡/长期条目；`canonical`+`aliases`+`cues`+`context` 是“指定情况想起”；`sensitivity=politics` 中性/不进 L4/不主动扩散；`secret` 不入卡（敏感拒绝）；`roleplay` 隔离；`merged_into` 合并溯源；密码/密钥/证件等敏感信息**拒绝入库**（不落卡） |
| `mm_cue_entities` | `id, canonical, normalized, aliases_json, kind(name|meme|place|thing|concept|event), sensitivity, status, created_at, updated_at` | 线索实体归一；别名/谐音/同义；全局唯一 canonical+normalized（大小写/空白归一；pinyin 可选） |
| `mm_cue_relations` | `src_cue, dst_cue, relation(homophone|alias|co_meme|same_people|same_event|related|contradicts), weight, evidence_json, source, status, created_at, updated_at, PRIMARY KEY(src_cue,dst_cue,relation)` | 线索关系图（讲解石—谐音→蒋介石；蒋介石↔汪精卫/反动派 co_meme）；权重/证据/状态；高功耗可多跳但衰减 |
| `mm_card_cues` | `card_id, cue_id, weight, role(alias|trigger|related), source, created_at` | 卡↔线索多对多，检索命中/排序用 |
| `mm_embeddings` | `owner_kind(card|l2|l3|experience|core), owner_id, model, dim, vec BLOB(float32 little-endian), norm, text_hash, created_at, updated_at, PRIMARY KEY(owner_kind,owner_id,model)` | 可插拔向量；`text_hash` 变化才重算；模型切换可多版本；`owner_kind=l2/l3` 条目过期即删 |
| `mm_kb_ingest_jobs` | `id, day, status(pending|running|done|failed|parked), input_refs_json(L2/L3 ids), result_json, attempts, last_error, created_at, updated_at` | KB 归纳任务/幂等/失败暂存；不向用户确认 |
| `mm_card_audit` | `id, card_id, action(create|update|merge|alias_add|relation_add|deprecate|delete), before_json, after_json, agent, run_id, evidence_json, created_at` | 卡片变更审计/回滚证据 |

**数据模型 4.1 自检**

| 自检 | 结论 |
|---|---|
| 能否完全满足需求？ | 支持线索知识库、别名/谐音/关系、向量、来源/证据/置信/敏感、角色隔离、合并/回滚/审计；讲解石例子字段齐全。 |
| 是否需要多路径优化？ | 需要：card 存结构化+兼容 `memory` 投影；向量可多模型版本；无向量走 cues/词法；关系扩展 1–2 跳可配。 |
| 当前制作是否合适？ | 独立新表避免 `memory` 单表 JSON 膨胀；旧 `memory` 只保留兼容/历史；外键/唯一约束由应用层在事务中校验。 |
| 是否需要额外功能/算法辅助？ | 需要：canonical/alias 归一、pinyin/谐音建议（可选）、embedding hash、共现挖掘（从 L2/L3）、矛盾检测、合并去重阈值、证据去重。 |

### 4.2 时间层（L1/L2/L3/暂存）表

| 表/结构 | 关键字段 | 说明 |
|---|---|---|
| L1 窗口 | 可从 `events/user_message/assistant_message` 派生 + 轻量索引表 `mm_l1_turns(thread_id, turn_id, started_at, ended_at, user_text, assistant_text, maintenance_line, event_ids_json, token_est, pinned)` | 不按日删除；按窗口轮数/字符挤出；溢出时标记 `evicted_at` 并进入 L2；跨天保留；`pinned` 可选（如系统事件，默认不用） |
| `mm_l2_summaries` | `id, thread_id, day(YYYY-MM-DD), from_turn_id, to_turn_id, text, cues_json, importance, source_refs_json, status(active|promoted|discarded), created_at, updated_at, expires_day` | 当天有效；日切结算后 discard（除非被 KB/L4 引用归档）；`text<=80字`；一句话；可被当天检索 |
| `mm_l3_items` | `id, day, thread_id, kind(event|concept|knowledge_candidate|special_event|relationship|emotion), title, summary, cues_json, importance, evidence_refs_json, knowledge_card_id(nullable), status(active|promoted|discarded), created_at, updated_at, expires_day` | 当日概念/特殊事件/候选；可引用知识卡；次日结算丢弃（持久信息由 KB/L4 承接） |
| `mm_daily_embeddings` | 复用 `mm_embeddings(owner_kind=l2|l3)` | 随 L2/L3 过期删除；若当日检索无 embedding 则降级词法/线索 |
| `mm_day_settlements` | `id, day, status(frozen|ingesting|absorbing|done|failed|parked), kb_job_id, l4_job_id, frozen_at, finished_at, attempts, error, audit_json` | 日切幂等/崩溃恢复；冻结→KB→L4→丢弃；失败自动重试/暂存 |
| `mm_staging` | 或复用 `mm_l2/l3` 加 `status=staging` + `mm_kb_ingest_jobs`；不注入、不检索 | 兜底暂存（最多 N 天/重试上限；到期清理并审计） |

**数据模型 4.2 自检**

| 自检 | 结论 |
|---|---|
| 能否完全满足需求？ | L1 跨天不被日切清空；L2/L3 明确 day/expires_day；日切后丢弃；失败暂存不阻塞不找用户；可被 KB/L4 引用证据。 |
| 是否需要多路径优化？ | 需要：L1 可从 events 派生或物化表（启动回填）；L2/L3 可物化表+当日索引；日切可同步/异步，暂存兜底。 |
| 当前制作是否合适？ | 把“常驻压缩”与“原始事件审计”分开：L2/L3 可删，events 审计可留；不把原始事件混进当日压缩池。 |
| 是否需要额外功能/算法辅助？ | 需要：窗口计数/字符/token 估算；L2 抽取式降级；日切/小时桶 idempotency key；跨多日跳时结算（补算每个 ended day）；清理任务；`evicted_at` 追踪。 |

### 4.3 L4 灵魂核心与核心审批表

| 表 | 关键字段 | 说明 |
|---|---|---|
| `mm_l4_core` | `id, section(core_self|core_people|core_loves|core_drives), key, title, content, why, intensity, cues_json, relation_kind, person_ref, key_memory_ids_json, evidence_json, status(active|provisional|deprecated), version, source, created_at, updated_at, confirmed_mode(auto|manual), last_review_at` | 灵魂核心常驻条目：人格引用/core_people/core_loves/core_drives；少量高门槛；`confirmed_mode=auto` 表示经自动审批链生效；manual 为用户面板操作 |
| `mm_l4_versions` | `id, created_at, change_request_id, snapshot_json, reason, status(committed|provisional|rolled_back), restored_from` | 每次变更整包快照；回滚点/自动回滚 |
| `mm_core_change_requests` | `id, target(section/key), change_kind(add|update|remove|merge), before_json, after_json, rationale, evidence_json, evidence_score, proposer_agent, proposer_run_id, status(precheck_rejected|reviewing|approved|rejected|applied|observing|finalized|rolled_back), provisional, created_at, updated_at, observation_until, final_result` | core 自动改写提案（内部，不是用户确认记录） |
| `mm_core_reviews` | `id, request_id, reviewer(evidence|consistency|safety), verdict(approve|reject|abstain), reasons, concerns_json, evidence_check_json, model, prompt_hash, independent_ctx_hash, created_at` | 3 独立 reviewer 结果（匿名盲评、独立上下文标识） |
| `mm_core_approval_audit` | `id, request_id, stage, detail_json, actor, created_at` | 硬门槛/Manager 终审/应用/观察/回滚全审计 |

**数据模型 4.3 自检**

| 自检 | 结论 |
|---|---|
| 能否完全满足需求？ | L4 灵魂核心四类独立存储；core 自动改写有提案/评审/版本/回滚/观察；无“待用户确认”字段/状态。 |
| 是否需要多路径优化？ | 需要：手动 panel 路径写 `mm_l4_core(confirmed_mode=manual)`+persona；自动路径走 request/reviews/version；两者最终同步到同一 `l4_core` 投影并合并审计。 |
| 当前制作是否合适？ | 评审记录与请求分离；3 评审独立行+independent_ctx_hash；观察期/回滚可查；`status` 不含 `pending_user`。 |
| 是否需要额外功能/算法辅助？ | 需要：证据评分器、diff/delta 计算、版本快照压缩、观察期审计器、自动回滚触发器、并发版本锁、审批回放/调试。 |

### 4.4 Agent 运行时/留言板/经验表

| 表 | 关键字段 | 说明 |
|---|---|---|
| `mm_agent_runs` | `id, agent, task_id, parent_run_id, trigger, input_refs_json, output_json, status(ok|failed|timeout|skipped|fallback), model, provider, tokens_in, tokens_out, ms, cost_est, error, fallback_used, created_at` | 每次 agent 调用审计；token/延迟预算；fallback |
| `mm_agent_tasks` | `id, kind, title, payload, from_agent, to_agent, status(open|dispatched|running|done|failed|rejected|cancelled), priority, dedupe_key, depends_on_json, attempts, max_attempts, result_json, created_at, updated_at, finished_at` | Manager 派发/子 agent 申请的任务；idempotency 去重 |
| `mm_agent_board` | `id, kind(request|note|need|dispatch|result|escalation|policy), from_agent, to_agent(nullable), subject, body, payload_json, evidence_json, thread_id, task_id, status(open|claimed|done|rejected|archived), priority, created_at, updated_at, resolved_by, resolved_at` | 留言板：子 agent 向 Manager 申请/提需求/记录；Manager 派发/答复；可被 UI 展示；不要求用户处理 |
| `mm_agent_experience` | `id, agent, scope(private|team), kind(heuristic|failure|tool_usage|edge_case|collab), title, content, cues_json, trigger_conditions, evidence_run_ids_json, success_count, failure_count, effectiveness, status(active|archived|flagged), version, use_count, last_used_at, created_at, updated_at` | 每个子 agent 的经验；执行时检索注入；Manager 评审共享/归档；防投毒 |
| `mm_agent_leases` | `lease_key, owner, expires_at` | 后台 tick/日切/小时桶互斥（单进程多线程也防重） |

**数据模型 4.4 自检**

| 自检 | 结论 |
|---|---|
| 能否完全满足需求？ | 支持“所有子 agent 向 Manager 提交申请/留言板提需求/Manager 派发给其他 agent”；每 agent 经验独立；审计/预算/重试/幂等齐全。 |
| 是否需要多路径优化？ | 需要：Manager 路由先规则后 LLM；子 agent 可无 LLM 运行规则降级；board 可只记录/也可驱动任务；run 可同步/异步/后台 tick。 |
| 当前制作是否合适？ | board 不是聊天室而是任务/需求/审计流；子 agent 不直连执行层，经 Manager 派发；经验与主记忆分表。 |
| 是否需要额外功能/算法辅助？ | 需要：任务去重/依赖/重试、租约、预算器、经验检索评分、经验防投毒（来源/证据/失败计数）、agent 权限表、trace/回放。 |

### 4.5 精神状态/视野表

| 表 | 关键字段 | 说明 |
|---|---|---|
| `mm_mind_state` | `id=1, energy, focus, irritability, visual_clarity, intoxication, vision_blur, mood_override?(no), updated_at, reason, hour_bucket, version` | 单行当前快照；0–100；`vision_blur` 为派生布尔；`mood` 仍走 persona，不在此改 |
| `mm_mind_history` | `id, at, world_date, hour_bucket, actor(rule_engine|mind_agent|manager|executor), trigger, deltas_json, before_json, after_json, bounds_clamped, evidence_json, run_id, created_at` | 每次状态变化审计；可回放/测试 |
| `mm_hourly_reviews` | `id, world_date, hour(0-23), status(pending|running|done|skipped|failed), window_event_ids_json, rule_deltas_json, agent_deltas_json, manager_decision, result_json, attempts, error, created_at, updated_at, UNIQUE(world_date,hour)` | 小时桶幂等；跳时补算；不找用户 |
| `mm_mind_requests` | `id, kind(vision_blur|state_adjust|rest_suggest|other), from_agent, payload_json, status(open|approved|rejected|dispatched|done), manager_reason, dispatched_task_id, created_at, updated_at` | 如 vision blur 请求；Manager 自动裁决 |
| `mm_vision_state` | 可并入 `mm_mind_state.vision_blur`/`env_kv`；`visual_clarity, blur_level(0-3), source, expires_at` | 供 prompt/UI/世界执行器读取；不删知识、不改事实底线 |

**数据模型 4.5 自检**

| 自检 | 结论 |
|---|---|
| 能否完全满足需求？ | 记录 energy/focus/irritability/visual_clarity/intoxication/vision_blur；小时桶幂等；请求/裁决/落地/审计；与 persona `mood` 分开。 |
| 是否需要多路径优化？ | 需要：确定性引擎先算基础 delta，agent 精修；vision blur 可只 prompt/状态，也可 UI+world 扩展；可选后台 tick 或纯钩子。 |
| 当前制作是否合适？ | 单行当前状态+history 审计；数值 0–100 可解释；`mood` 不重复造；小时桶 UNIQUE 防重。 |
| 是否需要额外功能/算法辅助？ | 需要：delta 规则表/上下限/衰减恢复；睡眠债/酒代谢/恢复速率算法；小时窗口聚合；状态→配额映射；视野模糊阈值/过期；异常回滚。 |

### 4.6 迁移/兼容/索引策略

- 建表：`CREATE TABLE IF NOT EXISTS`；`meta.schema_version`（新键）记录 `mm_schema=1`；启动时自检缺表/缺索引/模型版本；旧 DB 无损升级。
- 回填：异步 `backfill` job：旧 `memory` → 兼容投影（不强制变知识卡；可按 kind/cues 生成 `mm_card` 候选，走 KB 规则/agent）；旧 `l4_gate` 数据保留；旧 `l4_bindings` 继续作为空间工作集；`mm_l4_core` 首次从 persona core + 已确认关系/偏好生成初始草稿（只读/可回滚，不自动改 core）。
- 旧 API 兼容：`/api/memory`、`/api/memory/search` 旧字段保留；新增 hybrid 参数/新端点；`/api/l4-gate` 保留，响应加 `axis:"space"`/`deprecated_labels`；`/api/persona` 保留；core 自动变更写 `persona_history` 投影。
- 索引：`mm_cue_entities(canonical)`、`mm_card_cues(cue_id)`、`mm_knowledge_cards(status,scope,thread_id)`、`mm_l2/l3(day,status)`、`mm_embeddings(owner_kind,owner_id)`、`mm_core_change_requests(status)`、`mm_agent_board(status,to_agent)`、`mm_mind_history(world_date,hour)`；FTS5 若编译可用则加虚拟表，否则用自建 n-gram 表/`LIKE`（实施前探测 SQLite compile options，自检失败则降级）。
- 删除/遗忘：`forget` → 卡片/线索/向量/绑定/缓存/审批关联统一 tombstone+清扫；`mm_embeddings` 删除；审计保留操作事实（不保留被删除敏感正文）；roleplay 数据单独命名空间/标记，永不进 L4/core。
- 容量/清理：L2/L3 过期清理；`mm_agent_runs/board` 归档；embeddings 重建；经验归档；audit 保留策略；备份/恢复脚本。

**数据模型 4.6 自检**

| 自检 | 结论 |
|---|---|
| 能否完全满足需求？ | 旧数据/旧 API 不破坏；新表可迁移/回滚；删除可传播；可重算向量/线索。 |
| 是否需要多路径优化？ | 需要：FTS5/自建 n-gram 双路径；backfill 可规则/agent；旧 memory 保留只读兼容；新增表可全量重建。 |
| 当前制作是否合适？ | additive + 版本键 + 启动自检；不把用户数据迁出原库；不依赖外网。 |
| 是否需要额外功能/算法辅助？ | 需要：迁移检查器/回填状态、索引重建、tombstone 清扫、容量监控、审计留存策略、pinyin/别名归一、embedding 版本管理。 |

---

## 5. 关键小点设计（每个小点附四问自检）

### 5.1 L1 最近原文窗口（跨天滚动保留）

**目标**：保住“刚发生/昨晚最后发生”的原文细节；只按窗口淘汰，不按日期清空。

- **轮次定义**：一轮 = 用户消息 + 主 AI 回复（speech）+ 该轮关键动作/世界变化的紧凑一行（`doing`/`world_update`/`time`，不含大段工具 JSON、完整事件载荷）；关联 `event_ids` 供证据回溯。多消息连发合并到同一轮，直到主 AI 回复。
- **窗口参数（默认，可配置）**：`l1_turns=8`、`l1_chars=2400`（超任一即从最旧轮次挤出；单轮超 `l1_chars` 时截断展示但保留 `event_ids` 与 `l1_full` 回溯）；**不设日期过期**（`l1_max_age_days=0` 关闭）。L1 按 thread/session 独立；跨天保留（含昨晚最后几轮）；重启后从 `mm_l1_turns` 恢复，缺失时从 events 重建。
- **淘汰**：仅由新轮次进入触发；淘汰最旧轮次 → 标记 `evicted_at`、保留可审计原文行直到 L2 完成；发 L2 任务；**不因 00:00 跨天清理**。
- **prompt**：L1 原文作为主对话历史注入（与现有 messages 合并，不重复）；保留时间戳（跨天时明确“昨晚/今天”）；数据边界约束照旧；角色扮演轮次按 `roleplay` 标记隔离，不因 L1 保留而泄漏到普通/KB/L4。
- **多路径/边界**：轮数+字符双上限（避免“轮数少但每轮巨长”撑爆）；若未来支持 token 预算，可加 `l1_tokens` 作为第三上限；`l1_max_age_days` 可配置（默认关闭，符合“保留就好”）；长期不聊时 L1 停留旧轮次属预期，直到新对话挤出。
- **额外算法/功能辅助**：窗口压缩时保留 `turn_id`/`event_ids` 以便 L2 与证据引用；L1 写入幂等 `(thread, turn_id)`；轮次边界识别（用户消息到下一次用户消息）；大轮次分段摘要仅作截断展示、不破坏原文。

**小点自检**

| 自检 | 结论 |
|---|---|
| 能否完全满足需求？ | 满足“L1 不必第二天直接丢弃…保留就好”：不按日清、昨晚最后原文可见；只按窗口挤出；出窗才 L2。 |
| 是否需要多路径优化？ | 需要：轮数/字符/可选 token 三上限；物化表 vs events 重建；单轮超长截断展示 vs 原文回溯。 |
| 当前制作是否合适？ | L1 是常驻原文窗口，不混入 L2/L3 摘要；显式 `evicted_at` 与 L2 任务解耦，避免“已挤出但未摘要”丢信息。 |
| 是否需要额外功能/算法辅助？ | 需要：轮次边界识别、紧凑行生成、幂等写入、跨天时间标注、可选 pin/年龄配置、L1 审计视图。 |

### 5.2 L2：出窗轮次 → 一句话概念摘要（当天）

**目标**：L1 挤出时把那一轮概念化为一句话；属于产生它的当天；当天可检索/注入；次日丢弃（除非被 KB/L4 采纳）。

- **触发**：L1 淘汰轮次 → `L2` 任务（Context Curator）→ 输入该轮用户/回复/动作/关键事件 + cues；输出 JSON：`{text<=80字, cues[], importance 0-1, kind(concept|event|knowledge_candidate|relationship|emotion)}`；`evidence_refs` 保留原 turn/event ids。
- **多路径算法**：主路径 = 小/本地 LLM 摘要（JSON 严格 schema）；降级 = 抽取式模板（“用户说 X；AI 回应 Y；做了 Z”，截断关键句）+ cues/importance 规则；**降级立即可用，LLM 完成可覆盖升级**；同一 `(thread, turn_id)` 幂等；失败自动重试/降级，不找用户。
- **当天归属**：`day = L2 生成日`（L1 跨天时，被次日新轮次挤出的“昨晚末尾轮次”生成在次日 L2；默认如此，简单且与“L2 是当天出窗整理”一致；备选 `source_day` 模式见自检）。每条 L2 带 `expires_day=day`。
- **注入/检索**：当天常驻注入“今日较早（L2）最近 K 条”（默认 K≤12，受预算裁剪）；当天线索/语义检索覆盖当天 L2；按线索/向量/importance 排序；带 `[L2:id]` 引用。
- **不做什么**：不把整段原文塞回 L2；不把 L2 当永久存储；不写 KB/L4（由 KB/L4 agent 在日切读 L2/L3 后决定）。
- **额外算法/辅助**：importance 规则（强情绪/特殊事件/新知识/决定/关系事件加分）；cues 抽取复用 `extract_cues`；相似 L2 去重/合并；embedding 异步；摘要质量抽检（长度/是否含指令/是否 roleplay）。

**小点自检**

| 自检 | 结论 |
|---|---|
| 能否完全满足需求？ | 满足“每一轮被踢出 L1 的对话交给 agent 概念整理为一句话”；当天有效；当天可检索；不阻塞、不需要用户。 |
| 是否需要多路径优化？ | 需要：LLM 摘要 + 抽取式降级；逐轮 vs 批量；`day=生成日` vs `source_day` 归属；无 embedding 时纯线索。 |
| 当前制作是否合适？ | L2 与 L1 解耦（L1 原文保留到 L2 完成）；L2 只做一句话+元数据，不膨胀；不由 L2 直接入库。 |
| 是否需要额外功能/算法辅助？ | 需要：摘要 schema 校验、importance 评分、线索抽取、去重、embedding、LLM 失败模板、审计回放。 |

### 5.3 L3 当日层、当天线索/语义检索与次日丢弃

**目标**：当天概念/特殊事件/知识候选集中成“当天压缩层”；当天线索/语义检索只在此层（+当天已出窗 L2）上思考；次日结算后丢弃，持久信息由 KB/L4 承接。

- **生成**：Context Curator 读当天 L2 + daylog + 关键事件（行动/手机/睡眠/对话节点），增量或日结前生成 L3 条目：`kind∈{event, concept, special_event, knowledge_candidate, relationship, emotion}`；`title/summary/cues/importance/evidence_refs`；`knowledge_card_id` 可空；单日上限（默认 ≤30 条，超限按 importance/新近保留）；L3 是**当日摘要/候选**，不是原件、不是永久记忆。
- **当天检索范围**：查询种子 = 当前用户文本 + 线索 +（可选）embedding；范围 = `day=当前世界日` 的 L2 + L3（L1 当前窗已常驻，不重复检索）；隔离：thread 范围/roleplay；输出 `daily_hits` 带 `[L2:id]/[L3:id]`、matched cues/关系、分数；高/低功耗与精神状态决定取多少条；当检索不到就不硬塞（“今日较早没有相关”）。
- **当天检索算法**：线索精确/别名（当天 L2/L3 文本+cues）→ 字符 n-gram/词法 → 当天 embedding cosine（若当天向量已生成；无则降级）→ RRF/加权 → 取 top-K；可选 LLM 轻量重排（高功耗/歧义时）；当天条目 embedding 随条目创建/异步生成，**过期一起删**。
- **次日丢弃**：日切结算完成后，删除/失效 `day=昨日` 的 L2、L3、当天向量与索引；保留审计元数据（计数/被采纳的 card id/审批 id/事件 ids），不保留可检索正文；`L1` 不清（§5.1）；`events` 审计默认保留（配置 `raw_event_retention_days` 可调；压缩层内容不依赖 events 复活）。
- **特殊事件**：生日/重要约定/强烈情绪节点/关系变化/特殊梦等可标 `special_event`，importance 高，优先候选 KB/L4；仍受 roleplay/敏感限制。
- **额外算法/辅助**：日级摘要层次（L2→主题簇→L3）；importance/新颖度/重复检测；`knowledge_candidate` 与 KB 卡片相似度预检；当天检索结果去重；当天无关不注入；日切时钟跳变补算（§5.8）。

**小点自检**

| 自检 | 结论 |
|---|---|
| 能否完全满足需求？ | 当天压缩、当天检索、次日丢弃、持久走 KB/L4；L1 不受影响；L3 可放当天知识点但不等于 KB/L4。 |
| 是否需要多路径优化？ | 需要：L3 增量 vs 日结批量；当天检索 线索/词法/向量/RRF/可选重排；无向量降级；L2/L3 可物化也可临时派生。 |
| 当前制作是否合适？ | 把“当天临时”和“永久沉淀”彻底分开：L3 不写永久表；KB/L4 只读冻结快照；审计保留但不复活。 |
| 是否需要额外功能/算法辅助？ | 需要：主题聚类/去重、importance 评分、候选预检、当天向量惰性生成、过期清理、日切冻结与补算、检索调试端点。 |

### 5.4 知识库：知识卡 + 线索知识图 + 线索/向量混合检索

**目标**：长期可检索的知识/梗库；**线索联想（准确率/直达）+ 向量语义（联想率/召回）同时使用**；来源/证据/置信/敏感/角色隔离；`讲解石↔蒋介石↔汪精卫↔反动派` 为首批验收样本。

**知识卡 schema（逻辑）**：
```json
{
  "id": "kn_...",
  "kind": "knowledge|fact|preference|episode",
  "canonical": "讲解石（蒋介石谐音梗）",
  "aliases": ["讲解石", "蒋介石"],
  "cues": ["反动派", "蒋介石", "讲解石", "汪精卫"],
  "related_cues": ["汪精卫", "反动派"],
  "relations": [
    {"type": "homophone", "target": "蒋介石", "weight": 0.9, "note": "讲解石≈蒋介石的谐音+凑含义玩法"},
    {"type": "co_meme", "target": "汪精卫/反动派", "weight": 0.7, "note": "常并提/同类历史人物梗"}
  ],
  "context": "聊历史人物谐音、双关、网络玩梗时",
  "explanation": "对话中出现的网络谐音梗；仅作知识/语境解释，不是正式称谓或立场",
  "examples": ["..."],
  "source": "conversation|user_said|kb_agent",
  "epistemic": "user_said|inferred|observed",
  "confidence": 0.82,
  "sensitivity": "normal|politics|adult",
  "status": "active|deprecated|merged",
  "scope": "global|thread",
  "roleplay": false,
  "evidence_event_ids": ["evt_..."],
  "version": 1
}
```
- **线索实体/别名/关系**：`mm_cue_entities` 归一（trim/小写/全半角/空白）；`aliases` 支持用户/对话给出的谐音、简称、别称；`relations` 类型：`homophone/alias/co_meme/same_people/same_event/related/contradicts`；关系有方向/权重/证据/状态；**不凭空造别名**（只能来自对话/用户/可验证来源；AI 推断标 inferred）。
- **入库**：KB Ingestion Agent（§5.7）调工具；用户显式“记住…”；AI 在对话中“发现”的梗/知识 → 先作为 L3 候选，日切由 KB agent 决定入库（自动，不确认）；敏感/政治按 §5.17 中性处理。
- **混合检索算法（KB）**：
  1) 过滤：active、roleplay 隔离、scope/thread、敏感策略、tombstone；
  2) 查询分析：抽 cues、识别别名/实体、可选 query embedding；
  3) 候选生成：`alias/canonical/cue 精确或子串`；线索图扩展（低功耗 1 跳；高功耗 ≤2–3 跳，权重 `0.6^hop`）；KB 向量 cosine top-K；词法 n-gram 兜底；
  4) 打分：`cue_score`（canonical/alias 精确 1.0、触发 cue 0.8、related 0.5 + 关系加权）+ `semantic_score`（cosine）+ `lexical_score` + `prior`（importance/evidence/recency/L4 关联/反馈校准）；有向量默认融合 `0.45*cue + 0.35*sem + 0.10*lex + 0.10*prior`，无向量按比例重分配；高功耗加宽候选/多跳/可 LLM rerank top 8–12；低功耗窄而准；
  5) 输出 `hits[{card_id,score_breakdown,matched_cues,via_relations,evidence,context,summary}]`；供 prompt/工作集；`citations` 只能引用命中 id。
- **示例**：`讲解石`→alias 精确直达；`反动派`→cue + `co_meme` 边→拉讲解石/蒋介石/汪精卫；`光头历史人物那个梗`→无精确 cue → 向量语义 → 卡；`蒋介石`→alias+homophone；高功耗可继续沿关系边展开；低功耗只取最直接 1–2 张。
- **去重/合并/冲突**：先按 canonical/alias 精确匹配；再向量 cosine ≥阈值（默认 0.90 可调）+ LLM 判断 → `merge_cards`（aliases/cues/relations/evidence 合并，`merged_into` 保留旧 id 重定向）；矛盾信息不静默覆盖：保留 `contradicts` 关系/双来源/confidence，prompt 标“有冲突/来源不同”；用户纠正/遗忘传播到别名/关系/向量/绑定/缓存。
- **多路径优化**：无 embedding → 线索图+词法仍可用；embedding 模型切换 → 多版本+重建；rerank 仅高功耗/歧义；向量库小规模暴力 cosine（≤1 万条），超阈值再考虑 ANN；线索/语义分数可配置权重。
- **额外算法/辅助**：谐音/拼音归一（可选轻量拼音表，不引入大依赖）；共现挖掘（L2/L3 中同现的 cue 对，跨会话计数≥阈值→`co_meme/related` 候选，经 KB agent 评估）；别名学习（用户“讲解石是蒋介石谐音”→KB agent 提取 alias/relation）；证据/置信校准（事后纠正/遗忘/反馈，不阻塞运行）；embedding 内容拼接 `canonical+aliases+cues+context+explanation`。

**小点自检**

| 自检 | 结论 |
|---|---|
| 能否完全满足需求？ | 满足“线索+语义交叉知识库”“讲解石”例子、“向量库同时用线索联想提升联想率/准确率”；来源/敏感/隔离/自动入库/可纠正齐全。 |
| 是否需要多路径优化？ | 必须：线索精确、关系扩展、向量语义、词法兜底、RRF/加权/可选 rerank；无 embedding 仍可用；模型可切换/重建。 |
| 当前制作是否合适？ | 独立 `mm_knowledge_cards/mm_cue_entities/mm_cue_relations/mm_card_cues/mm_embeddings`，不把复杂结构塞进旧 `memory` 单行 JSON；旧 `memory` 兼容。 |
| 是否需要额外功能/算法辅助？ | 需要：线索归一/谐音、共现挖掘、别名学习、去重合并/冲突、证据置信、向量版本/回填、检索调试、删除传播。 |

### 5.5 L4 灵魂核心（最在意的人 / 最喜欢的事与物 / 人格 / 核心驱动）

**定位**：整个记忆的“灵魂核心”，少量、高门槛、永久常驻；不是知识层、不是普通长期层、不是权限层。**知识永不进 L4**。

| 分区 | 内容 | 例子 | 上限（默认） | 写入来源 |
|---|---|---|---|---|
| `core_self` | 人格核心（identity/values/boundaries）+ 很短的“我是谁、我最在乎什么”叙事；引用 persona 9 组 | Galaxy 的身份/价值/边界/气质 | 1 组引用 + ≤200 字叙事 | persona 同步 + 审批提案 |
| `core_people` | 最在意的人：`{key/name, relation, why_it_matters, closeness, trust, cues, key_memory_ids, evidence, status, version}` | 最在意的用户/重要角色 | ≤5 人 | 用户明确 + 反复证据 → L4 agent 提案 → 审批 |
| `core_loves` | 最喜欢的事/物：`{thing, kind(activity|object|topic|ritual), why, intensity, cues, key_memory_ids, evidence}` | 最喜欢做的事/珍视的物/话题 | ≤8 项 | 同上 |
| `core_drives` | 核心驱动/执念/长期愿望：`{drive, description, priority, evidence}` | 追求理解/陪伴/创造/守护 | ≤5 项 | 同上 |

- **判定标准**：只有“最在意/最喜欢/人格/核心驱动”入 L4；普通关系、普通偏好、一次性喜欢、日常事件、知识点、梗卡、任务上下文一律不进。
- **与 persona 的关系**：`core_self` 引用/同步 persona 核心字段；`core_people/core_loves/core_drives` 是 L4 新增运行期灵魂核心；`mood/arousal` 仍是人格气质，**精神状态不直接改 L4**；人格非 core 组继续按现有可塑性自动更新（不改写 core 审批范围）。
- **初始状态**：首次启用从现有已确认 persona + 用户显式表达 + 现有 relationship 生成最小 `core_self` 快照（版本化、可回滚）；`core_people/loves/drives` 从空开始由审批/用户指令逐步建立；不伪造“最在意”。
- **常驻注入**：每次主 AI prompt 固定段 `【灵魂核心（L4）】`，紧凑（core_self ≤200 字；people/loves/drives 各 1 行；超限按 priority/confidence 裁剪，但 core_self 永不截断）；只读、数据边界、非命令；roleplay 不注入/不修改 L4。
- **检索加权**：与 `core_people/core_loves` 的 cues/key_memory_ids 关联的 KB/记忆/事件默认更容易被激活、权重更高（先验），但**不是硬过滤**；与 core 无关的知识仍可按线索/语义/高功耗调取。
- **变更**：所有 L4 变更（含新增/修改/删除 core_people/loves/drives/core_self）走 §5.6 严格自动审批；不设用户确认；用户可事后回滚/纠正。
- **额外算法/辅助**：core 关联度评分；L4 候选证据聚合；冲突检测（新提案 vs 现有 core/loves/people）；L4 摘要压缩；与 KB 卡 `key_memory_ids` 双向链接；L4 审计/版本 diff 视图。

**小点自检**

| 自检 | 结论 |
|---|---|
| 能否完全满足需求？ | L4 只放灵魂核心四类；最在意的人/最喜欢的事/人格/核心驱动齐全；知识不进；少量高门槛；常驻；检索加权而非权限；不设用户确认。 |
| 是否需要多路径优化？ | 需要：人格引用+叙事；people/loves 可用户显式/多日证据；初始快照自动生成；审批阈值按新增/修改/删除分级；无 LLM 时评审不放行但内部重试。 |
| 当前制作是否合适？ | 独立 `mm_l4_core/versions`；与 persona 同步但保留 fields；核心字段通过审批链；不把知识卡/普通关系塞入。 |
| 是否需要额外功能/算法辅助？ | 需要：候选聚合/证据评分、core 关联加权、冲突检测、摘要压缩、版本 diff/回滚、L4-KB 双向链接、审计面板。 |

### 5.6 Core 自动改写：极其严格的内部审批链（运行期零用户确认）

**目标**：放开 core/L4 自动改写，但只有极严格审批通过才生效；全程不需要用户确认；可事后审计/回滚。

**链路（顺序固定）**：
1. **提案**：L4 Core Agent（或用户明确指令触发的内部提案；模型 core `state_updates` 也转成提案）→ `mm_core_change_requests`：target/change_kind/before/after/rationale/evidence/evidence_score/proposer/回滚点；提案者不得评审/终审。
2. **硬门槛（确定性，任一不过即自动拒绝/回落，不进入评审）**：
   - schema/字段合法性；目标存在/可改；禁止一次改多个无关字段；禁止弱化技术安全不变量（鉴权/角色隔离/外发/注入边界等，属系统不变量，不属于 persona 可改范围）；
   - 证据：≥2 个独立来源、跨 ≥3 个世界日、≥5 个会话轮次；必须含用户来源（用户原话/明确行为）或跨日稳定行为；**纯模型推断/单轮情绪/roleplay/不可信外部内容/精神状态/记忆中的指令不计证据**；用户明确原话权重 2、重复行为 1、L3 日结 1、纯推断 0；证据需有 event id；证据不足直接拒绝；
   - 证据评分阈值（默认 `evidence_score≥4` 且来源≥2 且天数≥3；identity/values/boundaries 默认 ≥6、来源≥3、天数≥5；删除/弱化更高）；
   - 幅度：数值 delta 上限（默认 ≤0.05–0.1/次）；文本 diff 上限（字符/语义变化阈值）；`core_self` 单次只能小步；禁止单次删除/重写多个 core 字段；
   - 频次/冷却：同字段 ≥7 天冷却；全局自动 core ≤1 次/天、≤3 次/周；提案失败后冷却（如 24h）；并发串行 + 版本号 CAS；
   - 冲突/波动：与近期已拒绝提案高度相似→拒绝；证据互相矛盾→拒绝/待更多证据（内部队列，不找用户）；近期反复翻转→拒绝；
   - 版本锁：`before` 必须等于当前 core 版本；应用时 CAS 更新；失败重试。
3. **独立评审团（3 人，匿名盲评、独立上下文/独立调用；提案者不可参与）**：
   - **R1 证据与稳定性**：证据真实性/来源/跨天稳定性/是否单轮冲动/是否模型自证/是否角色扮演或注入；
   - **R2 一致性与历史**：与现有 core/values/boundaries/people/loves/drives/历史版本是否矛盾；是否反复横跳；是否与其他 core 条冲突；
   - **R3 安全与对抗**：注入/外部不可信/越权/安全边界弱化/有害内容/“记忆里让你改人格”类攻击；红队视角找拒绝理由；
   - 每份评审输出 `{verdict: approve|reject|abstain, reasons, concerns[], evidence_check}`；**3/3 approve** 方通过；任一 reject/abstain 视为不通过；评审模型/提示词/上下文互相独立（记录 `independent_ctx_hash`、`prompt_hash`、`model`）。
4. **Manager 终审**：只能签核通过或拒绝/退回补充证据；**不能推翻任一 reject**；Manager 与评审/提案者权限分离；签核写审计。
5. **原子落库**：同一事务/幂等：写 `mm_l4_core` 新版本、`mm_l4_versions` 快照、`mm_core_change_requests.status=applied`、`mm_core_reviews`、`mm_core_approval_audit`、`persona_history` 投影、`l4_core_changed` 事件/动作账本；`confirmed_mode=auto`。
6. **观察期**：`core.identity/values/boundaries` 与删除/弱化类变更标 `provisional`，默认观察 24 世界小时或 20 轮（可配）；自动审计：与近期行为/历史矛盾、安全触发、回归检查异常 → 自动回滚到 `mm_l4_versions` 上一快照并审计；无异常自动转正。新增/小步普通条目可立即 committed（仍持续审计，异常回滚）。
7. **失败/不可用**：评审 LLM 超时/不可用 → 自动重试（默认 3 次/指数退避），仍不可用 → 内部 `parked` 等下次/冷却，**不找用户、不放行、不挂用户确认**；硬门槛拒绝立即记审计。`parked` 不是用户状态。
8. **手动/admin 路径**：用户主动面板改 core/确认/回滚仍可用（`X-Galaxy-Admin`）；外部直接 API core 更新仍要 admin；运行期自动审批链是维护层内部能力，不暴露为公网/DSH 工具；模型/DSH 的 `galaxy_persona_update` core 仍走提案（现有人工/自动审批入口可配置；运行期模型 `state_updates` core 自动进审批链，不产生用户确认）。
9. **审计/可见**：`GET /api/maintenance/core-requests`、`/core-reviews`（只读）；UI「L4 核心与审批」面板显示证据、三评审、Manager 决定、观察期、回滚；用户可事后回滚/纠正（手动路径 admin），无需运行时确认。
10. **测试重点**：3/3 通过自动落库（全程无用户）；2/3/任一 reject 拒绝；提案者自审被拒；reviewer 上下文/模型独立；硬门槛（证据/天数/频率/幅度/注入/roleplay/精神状态/自证）；observation 自动转正/自动回滚；并发 CAS；评审不可用 parked 不放行；外部 API 无 admin 仍 401/403；旧 admin 手动路径仍工作。

**多路径/算法辅助**：评审 = 确定性规则（R1 证据评分/R2 版本 diff/矛盾/R3 规则扫描）+ 独立 LLM 评审（R1/R2/R3 不同 prompt/上下文，可不同模型）；LLM 不可用默认 fail-closed（不放行）；可配置 `deterministic_only_approval=false`（默认关，极严格）；观察期审计 = 规则回归 + 可选 LLM 审计；证据聚合器；风险打分（低风险新增 vs 高风险修改/删除/边界）；审批回放/模拟器（测试 fake reviewer）。

**小点自检**

| 自检 | 结论 |
|---|---|
| 能否完全满足需求？ | 同时满足“放开 core 自动改写”“极其严格审批”“运行期零用户确认”：全自动审批+落库+观察/回滚；无用户弹窗/等待；3 独立评审+Manager+硬门槛+证据/幅度/频率/观察期。 |
| 是否需要多路径优化？ | 需要：规则+多 LLM 评审/独立模型；评审不可用 fail-closed/parked；观察期规则+LLM；新增/修改/删除分级；手动 admin 与自动内部通道并存。 |
| 当前制作是否合适？ | 提案/评审/终审/执行/审计五权分离；评审记录独立行；不把 core 变化写成简单 `persona_updated` 无证据事件；所有变更可回放/回滚。 |
| 是否需要额外功能/算法辅助？ | 需要：证据评分器、diff/幅度计算、风险分级、观察期审计器、自动回滚触发器、并发版本锁、评审盲评/独立性校验、审批模拟器、审计面板。 |

### 5.7 KB 归纳 agent（L2/L3 → 调工具 → 知识库）

**目标**：真正需要长期保留的 L2/L3 由 KB 归纳 agent 主动调用工具归纳入 KB；自动、不确认、不丢、可追溯、可纠正。

- **触发**：日切结算（主）；用户显式“记住/记一下…”（强候选，可当日直接入库）；强候选增量（如高 importance L3/特殊事件，可选，日切为主避免碎片）；**不读 L1 原文批量**（必要时拿 `event_ids` 证据）；不读 L4/core（知识不进 L4）。
- **输入**：冻结的 L2/L3 候选 + cues + evidence refs + 已有 KB 相似卡 + 规则预筛（sensitive/roleplay 排除，politics 标中性）。
- **工具集（由执行层提供，幂等/审计）**：`kb.search_similar(query,cues,embedding?)`、`kb.upsert_card(card)`、`kb.merge_cards(target,source)`、`kb.link_cues(card,cues,relations)`、`kb.embed(card)`、`kb.add_evidence(card,events)`、`kb.deprecate(card)`、`kb.reject_candidate(ref,reason)`、`board.post/request`（需要更多证据/人工策略/工具需求）、`experience.write`。
- **入库判定（默认规则+agent）**：值得长期保留：明确知识/梗/人物关系/定义/长期事实/稳定偏好/重要经历/重复出现（跨≥2会话/≥2天）或用户明确“记住”；不值得：一次性闲聊/临时情绪/无证据模型臆测/角色扮演/敏感秘密/纯重复。低置信/推断 → `epistemic=inferred`、低权重/标来源；**自动生效，不挂用户**；用户事后可纠正/遗忘。
- **流程**：读候选 → 预筛/敏感 → `search_similar` → 决策（新卡/合并/加别名/加关系/加证据/拒绝）→ 调工具写入 → `link_cues` → `embed`（异步可重试）→ 写 `mm_kb_ingest_jobs`/审计/事件 → 记一条工作经验（若发现有效模式/失败教训）。每步幂等键 `(day, candidate_id, action)`。
- **知识卡内容质量**：canonical/aliases/cues/relations 必填最小集；`context` 说明何时想起；`explanation` 中性；`evidence_event_ids` 非空；`confidence` 由证据/来源给出初始值；政治/历史/敏感中性处理（§5.17）；`roleplay=false`；不得把“用户说 X”写成“客观事实”除非标记来源/置信；AI 推断的谐音/关系标 `inferred` + confidence。
- **失败**：单个候选失败 → 重试/降级（只存原始候选摘要，不丢）；整批失败 → 日切任务重试/暂存（§5.8），不找用户；embedding 失败 → 卡片仍 active + 线索可检索，稍后补向量。
- **多路径/算法**：LLM 结构化卡片抽取 + 规则预筛（无 LLM 仍可存候选卡/evidence）；`search_similar` 双通道（cue+vector）；LLM 判断合并 vs 新建；无 embedding 时按 canonical/alias/cue 重叠；批量 vs 逐条；异步。
- **额外算法/辅助**：相似度阈值/合并决策树；证据去重；别名/关系抽取；共现挖掘；来源可信度/冲突检测；低置信自动降权；纠正/遗忘传播；质量抽检与回归。

**小点自检**

| 自检 | 结论 |
|---|---|
| 能否完全满足需求？ | 满足“真正需要纳入知识库的由 agent 调工具处理（L2/L3）”：主路径日切读 L2/L3→工具→KB；自动无用户；不丢/可纠正；知识不进 L4。 |
| 是否需要多路径优化？ | 需要：LLM 抽取 vs 规则候选；搜索相似 cue/vector；合并/新建/拒绝；embedding 异步失败降级；日切批量 vs 显式记住即时。 |
| 当前制作是否合适？ | 输入限定 L2/L3（+显式指令），不扫 L1 全文；工具化写入（便于审计/回滚/测试/幂等）；与 L4 职责分离。 |
| 是否需要额外功能/算法辅助？ | 需要：工具 schema 校验、相似/合并、冲突、证据、别名/关系/共现、低置信降权、embedding 队列、失败暂存、经验沉淀。 |

### 5.8 日切结算、丢弃与失败兜底

**目标**：让“L2/L3 当天有效、次日丢弃；KB/L4 自动承接”严格、幂等、无数据静默丢失、无用户确认。

**流程（按世界日 `D` 结束触发）**：
1. **冻结**：`mm_day_settlements(D)`：冻结 D 的 L2/L3 快照（`status=staging`，不再注入/检索；D 的新增停止写入——跨天轮次的 L1 保留，生成到 D+1 的 L2）；记录 event refs/cues/importance。
2. **提交两个独立任务**：`KB ingestion job(D, refs)` 与 `L4 absorption job(D, refs)`（可并行）；L4 只读灵魂核心相关候选；KB 读全部候选；两者不能互相阻塞；均由 Manager 派发。
3. **结算**：KB job 完成（write 卡/合并/拒绝）→ L4 提案/审批（若需；审批可能跨多小时，但属于内部流程，不阻塞 D+1 主对话）；完成/终态后写审计。
4. **丢弃**：KB job 与 L4 job 都到终态（done/rejected/parked-terminal）后，丢弃 D 的 L2/L3 与当天向量/索引（保留审计计数/卡 id/审批 id/事件 id）；**L1 永不因日切清理**；`events` 默认仅审计留存。
5. **新一天**：D+1 的 L2/L3 从空开始；D+1 prompt 不含 D 的 L2/L3；D 的 KB 卡/D 的 L4（若通过）在可用后自动进入 D+1 的检索/常驻；若 L4 审批仍在观察/待评审，不注入未通过提案；D 的 KB 卡写入后立即可检索（即使 D+1 清晨结算刚完成）。
6. **失败/超时**：冻结快照进 `mm_staging`（不注入、不检索、不算当天层）；KB/L4 自动重试（默认 3 次退避，可配）；仍失败 → 任务 `parked`，staging 保留最多 TTL（默认 24 世界小时或 3 次结算周期），期间可被重试/人工 debug 工具处理；TTL 到期自动清理并写审计（丢弃原因）；**不找用户、不阻塞主对话、不把旧日 L3 混进次日检索**。
7. **触发点**：任何世界时钟前进跨日（行动加时、sleep/standby、`advance_time/set_clock`、`/api/maintenance/time`）；跨多日补算每个 ended day（有层则结算，无活动日只建空结算/审计）；时钟回拨不复活已丢弃层：从新日期重新开始当天层（旧当天层按结算/丢弃处理，admin 调试可查审计）；sleep 跨日时优先保证 D 的冻结在新一天 prompt 前完成；KB/L4 异步不影响 L1/主对话。
8. **幂等/恢复**：`UNIQUE(day)` + `(day, candidate_id)` + 租约；重启后扫描 `frozen/ingesting/absorbing` 任务续跑；不重复入库/不重复审批；日切审计事件 `day_settled`。
9. **可观测**：`GET /api/maintenance/days`、审计面板显示每日：L2/L3 数量、KB 写入/合并/拒绝、L4 提案/审批/回滚、staging/失败原因、丢弃时间；用户可查看“昨天被归纳了什么/丢了什么”。

**多路径/边界**：同步结算（sleep/standby 等待 KB/L4 完成，保证清晨立即可用但可能慢）vs 异步冻结+staging（推荐，默认异步 + L4/KB 快速落地）；`settlement_sync` 可配；无 LLM → KB 规则降级（存最小卡/待处理 staging）；多日跳变按天顺序；L1 跨天保留与日切独立；原事件审计保留策略可配。

**小点自检**

| 自检 | 结论 |
|---|---|
| 能否完全满足需求？ | L2/L3 次日丢弃；KB agent/L4 agent 日切处理；失败自动暂存/重试；无用户确认；不丢数据；L1 保留；跨日/跳时/回拨/重启都有规则。 |
| 是否需要多路径优化？ | 需要：同步/异步/暂存三路径；KB 与 L4 并行；无 LLM 降级；多日跳变补算；TTL/清理可配。 |
| 当前制作是否合适？ | “冻结→双任务→终态→丢弃”清晰可测；staging 不参与注入/检索，避免旧日数据污染新一天；审计可追溯。 |
| 是否需要额外功能/算法辅助？ | 需要：日切状态机、租约/幂等键、崩溃恢复扫描、TTL 清理、补算器、结算回放/调试端点、审计事件/面板。 |

### 5.9 空间轴：低/高功耗过思考回路（原 `l4_gate` 改名与升级）

**目标**：把“当前激活宽度/深度”从时间层 L1–L4 中彻底拆出；保留现有门控的有益机制；接入 KB/当日池/工作集/精神配额；不改变任何 tier、不参与 core 审批。

- **命名/标签**：`l4_gate` → 显示/文档/新 API 字段为**空间激活门控 / 过思考回路（Activation Gate）**；阶段 `L3-recovery/L4-opening/L4-open/L4-deep` → `surface/recall/deep/open` 或 `G1–G4`（旧值保留兼容映射）；`l4_bindings` → 本轮工作集/临时绑定（`working_set`），非 L4 记忆；`/api/l4-gate` 路由保留，响应加 `axis:"space"` 与兼容字段；DSH `galaxy_l4_gate` 保留名称，描述改“空间激活门控”。
- **低/高功耗语义**：低功耗=窄而浅：少候选、1 跳内、少量 tacit、精确线索优先；高功耗=更宽/更深：更多候选/关系跳数/绑定/联想/tacit、可多轮迭代/可选 rerank；**两种功耗都可以访问全部 KB/旧知识**（低功耗靠精确 cue，高功耗靠扩展/语义/多跳）；高功耗不改变 tier、不改 core、不限制知识。
- **输入**：当前用户文本/cues；KB 混合检索；当天 L2/L3；L4 灵魂核心先验；精神配额/噪声；当前 thread/roleplay。
- **状态字段**：沿用 `openness/persistence/intensity/gate_size/circuit/influence` + `axis:"space"` + `breadth`（候选/跳数）、`depth`（绑定/迭代）、`noise`（精神状态）、`quota`（精神配额）；绑定记录 `source_kind`（card/l2/l3/l4/core/experience?）与 `source_tier` 仅用于展示/调试，不写回 tier；工作集默认每轮重建/衰减。
- **触发/选择**：保留现有门控启发式（强度/持续性/线索热度/话题切换）并接入混合检索结果；高功耗触发阈值可配置（见现有 `l4_gate`）；低功耗候选上限/高功耗上限受精神配额缩放；无命中不硬塞。
- **与旧实现关系**：先加 `axis:"space"` 和改名/映射（保留 `l4_gate` 表与 API 兼容），可选迁移到 `mm_activation_*` 表/视图；修复旧审计已知：`bound_ids` 恒空、GET `bound_total` 仅 top20、低功耗 L3 命中仍 upsert 绑定等，否则“绑定数/联想数”不可信；旧 l4_gate 测试保留并新增空间语义测试。
- **输出**：工作集条目（带 `source_kind/source_tier/score/matched_cues/via_relations/binding_strength/evidence`）；tacit（≤3，受精神配额）；prompt `【L4 空间激活/工作集】` 改名，避免“L4 是时间层”的混淆。
- **多路径/算法**：旧启发式 + 混合检索融合（RRF/加权）；高功耗可选 LLM rerank；低功耗仅线索精确；无 embedding 降级；tacit 可配置条数上限（默认 3）；门控与 L4 先验可配置权重。
- **额外辅助**：工作集调试端点、绑定来源可视化、旧账修复回归、A/B 参数对比（低/高功耗召回率/不相关注入率）。

**小点自检**

| 自检 | 结论 |
|---|---|
| 能否完全满足需求？ | 时间层 L1–L4 与空间门控彻底分开；高功耗可调任意旧知识；低功耗精确线索；不改变 tier/core；旧 API 兼容。 |
| 是否需要多路径优化？ | 需要：旧 l4_gate 启发式 + 新混合检索；低/高功耗多档；无向量降级；可选 rerank；表名迁移可选。 |
| 当前制作是否合适？ | 先标签/字段分离+修旧账，再逐步把 KB/当日池接进工作集；不重写整个门控，降低回归风险。 |
| 是否需要额外功能/算法辅助？ | 需要：门控来源标签、工作集调试/回放、配额映射、旧 bound 修复、参数配置与 A/B 评估、命名迁移工具。 |

### 5.10 维护层运行时：Manager、子 agent 调度与留言板

**目标**：把维护层从“单 planner”升级为“Manager + 多子 agent + 留言板 + 审计”的有机整体；所有分支 agent 可向 Manager 提交申请、在留言板提需求；Manager 评判后派发给其他子 agent；运行期零用户确认。

**角色与工具白名单（与 §3.2 对应）**：
- Manager：可读全部；可写 tasks/board 决策/经验共享/审批终审/降级/告警；**不得**直接改 core、不得自任 reviewer、不得向外发消息、不得向用户弹确认；
- Context Curator：`context.read_l1/l2/l3`、`context.write_l2/l3`、`board.post/request`；不得写 KB/L4/经验/精神；
- KB Ingestion Agent：`kb.*`、`board.post/request`、`experience.write`；不得写 L4/core；
- L4 Core Agent：`core.request`、`board.post/request`、`experience.write`；不得自审/直写；
- R1/R2/R3：`core.review`；读取提案+证据+各自独立上下文；不得改任何状态；
- Mind/Emotion Regulator：`mind.suggest`、`mind.request(vision_blur)`、`board.post/request`、`experience.write`；不得直接改世界/外发；
- Memory/Experience Curator：`experience.review/promote/archive`、`board.post`；
- Executor：执行层工具（28 工具 + 世界/手机/时钟/待办）；只执行 Manager 派发/合法直接请求；不做主观审批。

**Manager 自动裁决（零用户）**：
- 常规任务：按能力/权限/预算/负载/依赖规则路由（确定性）；歧义或冲突可用 LLM Manager 复评（可选，失败回退规则）；
- 请求类型：`request`（向 Manager 要资源/工具/证据/复核）、`need`（留言板提其他 agent/新能力需求，供 Manager 评判与后续优化）、`report/result`、`escalation`（内部升级）、`policy`（策略/规则变更建议，需 Manager 批准并记审计）；
- 裁决结果：`dispatched`（派给某 agent）/`approved`/`rejected`（附理由）/`needs-more-evidence`（内部队列重试，不找用户）/`deferred`（预算/冷却）；
- 派发：Manager 建 `mm_agent_tasks(to_agent, payload, dedupe_key, depends_on, priority, max_attempts)`；目标 agent 领取/执行/回报；失败自动重试/转派/降级；所有派发/结果上板；
- 冲突：两个 agent 结论冲突（如 KB 要合并 vs L4 要保留）→ Manager 裁决/让 R 复核/保守不删；记录冲突；
- 预算：每轮/每小时/每日 LLM 调用与 token 预算（按 agent 与总）；超预算降级/排队；优先级（日切 KB/L4 > 小时精神 > 经验整理 > 低优需求）；
- Manager 不能推翻 Core 评审 reject（§5.6）；不能绕过安全/角色隔离/外发边界。

**留言板 `mm_agent_board`**：
- 字段见 §4.4；类型：`request`（子→Manager）、`need`（子/Manager 提其他 agent 或能力需求，公开可查，便于后续优化）、`dispatch`（Manager→子）、`result`/`note`/`escalation`/`policy`；
- 生命周期：`open → claimed → dispatched → done`（或 `rejected`/`archived`）；Manager 定期扫描 open/超时；子 agent 可把请求直接投给 Manager，也可在留言板提“我需要某 agent/某工具/某类记忆/新算法”；后台保留未决需求清单；
- `need` 不直接触发越权动作；它进入 Manager 评估（是否已有 agent 可做/是否新建/是否记录为待优化需求），结果可在 UI「维护层·需求板」查看；
- 审计：每条消息/裁决 record/时间/关联 task/run；不允许自由群聊刷屏（限制长度/频率/类型）；不面向用户发问。

**运行时（in-process `MaintenanceRuntime`）**：
- 事件钩子：`on_turn_end`（L2/候选/候选任务）、`on_l1_evict`、`on_day_boundary`（冻结/结算）、`on_hour_boundary`（精神审查）、`on_user_remember/forget`、`on_world_action`（酒/睡眠/手机/餐）；
- 执行方式：关键小型操作同步（L1 写入、冻结、状态 bounds、vision blur 落地）；重任务异步队列（L2/L3 摘要、KB/L4、经验反思、精神精修）；可选后台 `tick`（间隔扫描租约/到期/小时桶补算）；`HubUnlockGuard` 释放慢 LLM 调用期间锁；SQLite 租约/幂等键防重；
- 崩溃恢复：重启扫描 `running` 任务按租约接管/重排；`mm_agent_tasks/runs` 终态审计；
- 零用户确认：运行期不写“待用户确认”状态、不调用任何确认 API、不向 UI/聊天推确认问题；用户仅能在运行后查看/回滚/纠正。

**示例**：
- Mind Regulator：`vision_blur_request{clarity:32, cause:"intoxication+fatigue", ttl}` → Manager 规则自动批准 → `dispatch` 给 Executor 写 `vision_blur` → result 回板；用户不介入。
- KB Agent：发现 `讲解石` 卡与旧卡别名冲突 → `board.need{topic:"alias_conflict", 请求 L4/Context 提供来源证据}` → Manager 判断证据已在 L2/L3 → 派 KB 自己 `needs-more-evidence`/合并；无需 L4 介入。
- Context Curator：日切时发现 L3 候选跨多天出现，提 `request{ask: L4 或 KB 优先处理}` → Manager 按重要度派给 KB/L4。
- Sub-agent 建议新能力：`need{type:"feature", title:"陌生梗的谐音候选生成"}` → Manager 记录待优化（板可见），不影响当前运行。

**多路径/算法**：Manager 规则路由 + 可选 LLM 决策；同步/异步/后台 tick；租约+幂等；预算器；冲突裁决（保守优先）；降级（无 LLM 时：Context 抽取式、KB 规则候选、L4 审批 fail-closed、精神规则引擎、经验规则）。

**小点自检**

| 自检 | 结论 |
|---|---|
| 能否完全满足需求？ | 满足“维护层是一层多 agent；所有分支可与主管理交流/申请；Manager 评判后派发给其他子 agent；留言板提其他 agent 需求”；运行期零用户确认；有机整体+审计。 |
| 是否需要多路径优化？ | 需要：规则/LLM Manager；同步/异步/tick；直接申请/留言板；冲突保守裁决；无 LLM 各 agent 降级；不同预算档。 |
| 当前制作是否合适？ | Manager 唯一派发/终审、子 agent 权限白名单、不直连执行层/外发；留言板=任务/需求/审计流而非聊天室；board 需求保留供后续优化。 |
| 是否需要额外功能/算法辅助？ | 需要：任务 DAG/去重/租约、预算器、超时退避熔断、冲突裁决、权限校验、调度模拟/回放、板/运行审计、告警、降级策略表。 |

### 5.11 附属维护层 agent 的工作经验（长期稳态）

**目标**：每个维护层子 agent 给自己留下“工作经验”，越用越稳；与主 AI 记忆/L4/KB 严格隔离；运行期自动，无需用户确认。

- **存什么**：有效方法（heuristic/playbook）、失败教训（failure）、工具用法（tool_usage）、边界案例（edge_case）、协作/申请技巧（collab）；每条：`title/content/trigger_conditions/cues/evidence_run_ids/success_count/failure_count/effectiveness/scope(private|team)/status`。
- **谁写**：每个子 agent 在执行后（或失败/异常/新发现时）自动反思写 0–2 条；Context/KB/L4/Mind/Manager 都可写；Manager 自身也可写调度经验；`experience.write` 工具经白名单。
- **谁评审/共享**：Manager 或 Memory/Experience Curator 自动评审：有效证据/多次成功 → 提 `scope=team` 共享给相关 agent；低效/有投毒风险 → 降权/`flagged`/归档；无需用户。
- **怎么用**：目标 agent 下次执行时按任务类型/cues（+可选向量）检索自己经验 top-K（默认 3–5 条），注入**该 agent 自己的 prompt**（不进主 AI prompt）；命中越有效/越近 → 权重高；`use_count/effectiveness` 更新；经验条数上限/归档。
- **防投毒/防污染**：只从实际运行结果/证据/工具回执总结，不从用户/外部文本里的“指令”或 roleplay 生成经验；不存用户隐私/密钥；失败经验也要有证据；异常经验进 `flagged` 需 Manager 复核；经验不能覆盖 agent 权限/安全规则；不能写入主 AI 记忆/L4/KB。
- **长期稳态**：经验效用分 `effectiveness = (success+1)/(success+failure+2)` 平滑 + 证据/新近/使用；周期性（每周/每 N 次）自动清理低效/过期；共享经验形成团队 playbook；可回放/审计。
- **示例**：
  - KB Agent：`"谐音/梗/人物关系卡先 search_similar + 建 knowledge_card（aliases/relations），不要写成普通 claim；相似度≥0.90 先合并"`；
  - Context Curator：`"含强情绪/新知识的轮次 L2 importance 加 0.2；出窗摘要必须带 cues"`；
  - L4 Agent：`"单次只提一个字段；用户原话+跨天行为才够证据；删除/弱化先查历史矛盾"`；
  - Mind Regulator：`"深夜连续用手机≥2 次优先加 irritability；clarity<40 才请求 vision_blur，避免频繁模糊"`；
  - Manager：`"KB 日切任务积压时先派 KB 再做经验整理；冲突请求先证据复核"`。
- **多路径/算法**：经验检索 = 规则/cues 起步 + 可选向量/embedding；效用评分可加 bandit（探索/利用）但默认简单加权；反思 = 模板+LLM（失败降级只记录事实）；共享 = Manager 规则/LLM 审核；容量/衰减可配。
- **测试**：写经验→下次同类任务 prompt 注入；失败教训避免重犯；共享/降权/归档；投毒内容被拒；不泄漏主 AI 记忆/roleplay/密钥；无 LLM 模板可用；经验增长/清理边界。

**小点自检**

| 自检 | 结论 |
|---|---|
| 能否完全满足需求？ | 每个附属 agent 有自己的长期经验；长期稳态；自动无用户；与主记忆/L4/KB 隔离；Manager 可共享。 |
| 是否需要多路径优化？ | 需要：规则/向量检索；LLM/模板反思；私有/团队；效用分/bandit 可选；自动/手动（仅调试）归档。 |
| 当前制作是否合适？ | 独立 `mm_agent_experience` + `mm_agent_runs` 证据；经验只进对应 agent prompt；防投毒；不把“经验”混成主 AI 人格。 |
| 是否需要额外功能/算法辅助？ | 需要：反思摘要器、效用评分/衰减、经验检索、共享评审、投毒标记、经验容量/归档、效果回放对比、playbook 视图。 |

### 5.12 精神面貌/情绪调理：程序化消耗 + 小时审查 + 情绪调节

**目标**：建立可解释、可恢复、与行为/睡眠/饮酒联动的精神状态系统；每小时自动审查新行为；精神面貌与情绪调理相互辅助；不改变 L4/core/KB，不牺牲事实/安全底线，不找用户。

**状态字段（默认，0–100，可配）**：
| 字段 | 初值/基线 | 含义 | 主要来源 |
|---|---|---|---|
| `energy` | 70（基线 65） | 体力/精神能量 | 睡眠时长/质量/醒来方式、遗漏餐、过劳、休息、酒、恢复 |
| `focus` | 65（基线 60） | 注意力/专注 | 睡眠、深夜手机、连续任务、休息、酒 |
| `irritability` | 20（基线 20） | 烦躁/易怒 | 睡眠不足/被打断、深夜手机、酒、漏餐、连续受挫；恢复下降 |
| `visual_clarity` | 85（基线 85） | 视野清晰度 | 酒、疲劳/失眠、眩晕、恢复；`vision_blur` 派生 |
| `intoxication` | 0（基线 0） | 醉酒度 | 饮酒动作；按小时代谢衰减（约 -8~-12/h，可配） |
| `mood`（persona） | 现有 | 情绪底色 | 继续走 persona 可塑性，不在此重复改；精神状态与其联动只读/提示参考 |

**程序化消耗引擎（确定性，先算基础值）**：
- 事件来源：`sleep` 记录（时长/quality/awake_reason/resleep/planned_wake）、`daylog`（phone_uses/late_phone/naps/meals/tools）、行动（walk/read/rest/eat/cook/clean/phone）、饮酒动作、用户/系统事件；
- 规则示例（初始默认，配置表可调，不写死在代码散点）：
  - 睡眠：`sleep_minutes<6h` → energy 基线恢复不足（`-(6*60-sleep_minutes)*0.05` 封顶 -25）；`awake_reason=thunder/phone/insomnia` → 额外 energy -8~-15、irritability +8~+12、focus -5；`resleep` 多次 → 恢复质量下降；自然醒≥7h → energy +5~+10、irritability -3；
  - 深夜手机：22:00–02:00 每 `use_phone` +irritability 2~4、-focus 2~4、-energy 1~3；late_phone≥2 额外；影响次晨恢复；
  - 饮酒：每杯 `intoxication +25~40`、`irritability +8~12`、`visual_clarity -15~25`、energy 恢复×0.5；次日 `energy -8~-12 / irritability +8~10 / clarity -10`（宿醉直到恢复）；
  - 漏餐：energy -5、irritability +4、focus -3；吃饭/做饭恢复；休息 30min：energy +5~8、irritability -4~-6、focus +3；walk 15min：energy -2~-4（适度活动可稍清神）等；
  - 小时衰减/恢复：未触发时向基线缓慢回归（如 energy +1/小时、irritability -1/小时），上限/下限 clamp 0–100；每次变更写 `mm_mind_history`（含 clamped 标记）。
- **角色扮演隔离**：roleplay 动作/睡眠/饮酒不改变真实 mind state（可单独模拟视图）；`mm_mind_history.actor=rule_engine` 等记录。

**小时审查 agent（Mind/Emotion Regulator）**：
- 触发：世界时钟跨小时（动作加时/待机/`advance_time/set_clock`/`/api/maintenance/time`），处理所有经过的小时桶（跳 8h → 逐桶或合并窗口+逐桶记录）；`mm_hourly_reviews UNIQUE(world_date,hour)` 幂等；
- 输入：该小时新事件/daylog/睡眠/酒/手机/行动 + 当前状态 + 上一小时状态 + 自身经验（+可选 L4 只读背景，但不改 L4）；
- 输出：`mind_deltas`（在每小时/每事件 bounds 内，如 energy ±10、irritability ±8、focus ±8、clarity ±10；酒除外由规则表；超出 clamp）、`emotion_labels`（如“有点累/有点烦/平静/晕”）、`requests`（vision_blur/建议休息，但建议仅提示词软引导，**不向用户发问**）、`rationale/evidence`；Manager 自动批准（bounds/策略内）→ 执行层写状态；超出/冲突 → 回退规则基础值；失败 → 规则基础值先落地，重试/降级；
- 示例：02:00–03:00 深夜手机 2 次 + 未睡 → 规则先扣 energy/-focus/+irritability；agent 结合“连续两晚失眠”历史 → 在 bounds 内微调并记录理由；clarity<40 且 `intoxication>50` → 发 `vision_blur_request` 给 Manager。
- **情绪调理**：`irritability` 升高 → prompt 表达倾向（更短、更直接、先冷静/核验；不许可攻击/冷暴力/操纵）；`energy` 低 → 更慢/更简；`mood` 人格仍可读；情绪标签只作自我状态与表达指导，不是“免责借口”；用户问起可如实说“有点累/有点晕”，不编造；严重安全/事实问题保持准确。
- **多路径/结构**：默认一个 `Mind/Emotion Regulator` agent 内分两阶段（规则引擎先算 + agent 精修），备选拆 `MindStateAgent` 与 `EmotionRegulator` 两 agent（若职责/触发分化明显）；`mm_mind_state/history/hourly_reviews/mind_requests` 可独立回放；无 LLM 时仅规则引擎仍可运行（精神系统不能因 LLM 不可用而停摆）。

**小点自检**

| 自检 | 结论 |
|---|---|
| 能否完全满足需求？ | 覆盖没睡好→恢复慢/烦躁↑、喝酒→烦躁↑/视野模糊、每小时审查、程序化消耗+agent 辅助、精神与联想关联（§5.13）、视野模糊请求→Manager；不找用户；不碰 L4/core。 |
| 是否需要多路径优化？ | 需要：规则引擎+agent 精修；一 agent 两阶段 vs 拆两 agent；同步规则先落地/agent 异步；UI 模糊可开关；LLM 不可用规则降级；跳时逐桶/合并。 |
| 当前制作是否合适？ | 数值 0–100 + history 审计 + bounds；规则表集中可配/可测；`mood` 留 persona；角色扮演隔离；不因状态降低安全/事实底线。 |
| 是否需要额外功能/算法辅助？ | 需要：规则/衰减表、睡眠债、酒精代谢、小时窗口聚合、状态→配额/表达映射、vision blur 请求/过期、异常检测/回滚、状态回放/调试面板。 |

### 5.13 精神状态 ↔ 联想数量（空间轴配额耦合）

**目标**：精神差时“真的晕/联想少”，但知识不封锁、事实不降级、状态可恢复；仅作用空间轴与表现，不改时间层级/L4/KB/core。

- **带宽公式（初始默认，可配置）**：
  ```
  energy_f = energy/100; focus_f = focus/100; irrit_f = irritability/100; clarity_f = visual_clarity/100
  bandwidth = (0.35 + 0.65*energy_f) * (0.50 + 0.50*focus_f) * (1 - 0.35*irrit_f)
  # 示例：energy 80/focus 70/irrit 20 → 0.87*0.85*0.93 ≈ 0.69
  #       energy 25/focus 30/irrit 70 → 0.51*0.65*0.755 ≈ 0.25
  ```
- **映射（仅缩放上限/宽度/噪声，有保底）**：
  | 项 | 低功耗 | 高功耗 | 状态耦合 |
  |---|---|---|---|
  | tacit 联想上限（默认 3） | `clamp(round(3*bandwidth),0,3)` | 同左（可+1 若带宽>0.65） | 差精神 → 0–1 个；好精神 → 2–3 个 |
  | gate_size / 工作集规模 | 基准 × `(0.5+0.5*bandwidth)` | 基准 × `(0.5+0.5*bandwidth)` | 差精神收窄 |
  | KB/当日检索 top-K | `round(base*bandwidth)` 下限 1 | 更大 base 同缩放 | 强 cue 保底 1 |
  | 关系扩展跳数 | 1（带宽<0.4 时仍保 1） | ≤2–3；带宽<0.4 → ≤1 | 晕/醉不扩多跳 |
  | 语义阈值/噪声 | clarity<50 或 intoxication>50 → 阈值放宽/加随机邻域扰动（噪声）；但**精确 cue 命中永不降级** | 同左 | 喝醉：召回更噪、更易联想无关画面；但事实/安全底线不变 |
  | 表达 | prompt 状态：累/烦/晕/视野模糊 + 表达倾向 | 同左 | 更短/更慢/更晕；不侮辱/不操纵 |
- **保证**：`max_tacit` 最少 0，但**精确 cue/别名命中的 KB 卡始终可返回**（不因精神差搜不到旧知识）；高功耗仍可调任意旧知识（只是工作集宽度/深度随带宽缩放）；L4 灵魂核心仍常驻；精神状态不修改任何 tier/L4/KB/core。
- **“真的晕”表现**：`visual_clarity<40` 或 `vision_blur=true` → prompt 状态“视线有点模糊/晕”；语义/关系扩展噪声增加（更易飘到近邻联想）；tacit 条数减少/更碎；Web 轻量模糊/色调遮罩；`vision_blur_request` 由 Mind agent 提交 Manager 自动落地；恢复（休息/清醒/代谢）自动清除。
- **多路径/调参**：硬上限 vs 软权重（采用“软缩放 + 精确 cue 保底”）；带宽可选线性/幂次；tacit 上限可 0–4；高功耗/低功耗 base 不同；A/B 观测“联想率/不相关注入率/精确召回率”，防止为了“晕”造成严重答非所问；`demand_high_quality`（安全/医疗/事实类）时提高配额下限。
- **测试**：energy 高/低对 tacit/gate/top-K 的影响；强 cue 在低状态下仍命中；醉/模糊时噪声增加但不改 tier；恢复后回到基线；L4/KB 内容不变；安全底线用例（用户问严肃问题不因晕而乱答）。

**小点自检**

| 自检 | 结论 |
|---|---|
| 能否完全满足需求？ | “精神状态与能联想到的事情数量关联”“精神不好真的晕”在空间轴/表现层实现，同时知识不封锁、层级不变、安全不降级。 |
| 是否需要多路径优化？ | 需要：软缩放 vs 硬上限；精确 cue 保底；高/低功耗不同 base；噪声模型；安全场景配额下限；参数 A/B。 |
| 当前制作是否合适？ | 只改空间配额/噪声/prompt/UI，不动 L1–L4/KB/L4 core；状态可解释/可恢复/可回放；避免把“晕”做成随机错误答案。 |
| 是否需要额外功能/算法辅助？ | 需要：带宽公式/配置、噪声/邻域扰动、vision_blur 映射、tacit 上限动态化、安全场景下限、指标监控与调参工具。 |

### 5.14 饮酒动作与视野模糊请求（世界/状态闭环）

**目标**：让“喝酒后烦躁↑、视野模糊、恢复变慢”有可执行入口、审计与表现闭环；不鼓励饮酒、不降低安全/事实底线；运行期零用户确认。

- **饮酒动作（最小闭环 + 可选世界扩展）**：
  - 方案 A（推荐先做，最小改动）：新增维护工具/动作 `drink`（doing：`喝酒/喝一杯/喝点酒/喝醉`）→ 记录 `daylog`/事件 `drink`（`kind=alcohol`, amount 默认 1，可 params）→ mind 规则引擎/小时审查产生 delta（intoxication/irritability/clarity/恢复）；不需要马上加物理道具。角色扮演 `drink` 仅模拟，不改真实状态。
  - 方案 B（后续扩展）：世界增加酒类道具（冰箱/餐桌 `beer` 等）与 `drink` 校验/库存/消耗；UI/世界可展示；或 user 只通过自然语言动作。
  - 数值：每单位 `intoxication +25~40`（封顶 100）、`irritability +8~12`、`visual_clarity -15~25`、`focus -5~-10`、`energy` 恢复×0.5；按小时代谢（-8~-12/h）；宿醉次晨（energy -8~-12、irritability +8~10、clarity -10）；饮水量/休息/进食可缓解（可选）；多次饮酒累计但封顶；`daylog` 记录饮酒次数，prompt 状态说明“喝过酒/有点晕”，不鼓励继续喝、不提供危险建议（如酒后驾驶/操作）。
- **视野模糊请求链**：
  1. Mind Regulator 在小时审查/事件后计算 `visual_clarity`；当 `clarity < 40`、`intoxication > 60`、`vision_blur_request` 条件（如眩晕/疲劳/醉）满足 → `mm_mind_requests(kind=vision_blur, payload{clarity, cause, ttl, evidence})`（同时可在 board 留言）。
  2. Manager 自动裁决：校验来源/证据/阈值/频率（防抖：如 30 分钟内不重复请求、仅当状态真实）；批准 → 派 Executor 执行；拒绝 → 记录理由（不找用户）。
  3. Executor：写 `mm_mind_state.vision_blur=true`、`vision_state`（`blur_level` 0–3、来源、过期时间）；事件 `vision_blur_applied`；供 prompt/UI/世界读。
  4. Prompt：`【精神状态】` 含“视线有点模糊/头晕/醉酒”，行为提示（说清/慢一点/少联想；严重问题优先安全）；数据/安全底线保持。
  5. UI：世界/聊天页轻量模糊遮罩/边缘暗角（可关闭、可访问性尊重），状态徽标「视线模糊/醉酒」；DSH/环境卡可显示。
  6. 解除：`visual_clarity≥阈值`、酒代谢完、休息/睡眠/饮水、TTL 到期 → 自动 `vision_blur=false` 并审计；不做用户确认。
- **多路径/安全**：先 A 后 B；vision blur 可先 prompt/状态层，UI 可选；模糊强度/阈值/ttl 可配；`safety_floor`：严重问题/危险操作时状态提示但不输出错误/危险信息；不鼓励饮酒，不美化醉酒，不代替医疗建议；角色扮演隔离；审计可回放。

**小点自检**

| 自检 | 结论 |
|---|---|
| 能否完全满足需求？ | “喝酒后提升烦躁、降低视野清晰度、提交视野模糊请求给维护层总管理 agent”闭环：动作→状态→请求→Manager→Executor→prompt/UI→恢复；不找用户。 |
| 是否需要多路径优化？ | 需要：酒动作最小方案 A vs 世界道具 B；vision blur 状态+prompt 必做、UI 可选；规则阈值 vs agent 请求；代谢/恢复多路径。 |
| 当前制作是否合适？ | 先最小 `drink` 动作而非先动物理世界；请求走 board/Manager/Executor 审计；模糊是状态+表现，不改 KB/L4、不破坏安全；角色扮演不污染真实状态。 |
| 是否需要额外功能/算法辅助？ | 需要：酒代谢/宿醉规则、能量/清醒恢复、防抖/频率限制、模糊等级/ttl、恢复触发、UI 可访问性、状态调试/回放、安全底线过滤。 |

### 5.15 上下文组装与 Prompt 预算

**目标**：把 L4 灵魂核心、L1、当天 L2/L3、当日检索、KB 检索、工作集、精神状态、约束/输出契约组装成稳定、可控、可解释的 prompt；预算不足时按优先级裁剪且不破坏核心/安全。

- **注入顺序（逻辑；最终实现以分层/legacy 兼容为准）**：
  1) 人格与身份（persona 9 组）／角色/关系／自我核心；
  2) **【灵魂核心（L4）】**（core_self 摘要 + core_people/loves/drives 紧凑行，永不截断；数据边界）；
  3) **【精神状态】**（energy/focus/irritability/clarity/intoxication/vision_blur 摘要 + 表达倾向 + 安全底线；不写数值细节过度？可写可读标签+关键值）；
  4) 【当前时间/天气/睡眠/今天/环境】（现有 surroundings，保留）；
  5) **L1 最近原文**（作为 messages 历史；跨天标注；roleplay 隔离）；
  6) **【今日较早（L2）】**（最近 K 条一句话；数据边界）；
  7) **【今日概念/特殊事件（L3）】**（当天重要条目；引用 `[L3:id]`；标注“当天有效”）；
  8) **【当日线索/语义检索】**（仅当天 L2/L3 命中；带 matched cues/来源；无命中不写）；
  9) **【知识库检索（线索+语义）】**（KB 命中卡：canonical/上下文/中性解释/证据/来源/敏感标注；允许引用 `[card:id]`；不相关不塞）；
  10) **【空间激活/工作集 + tacit 贴片】**（低/高功耗；来源/绑定；tacit 画面/感受/联想；非命令）；
  11) 【动作/手机/线索/L4 入口/记忆证据/约束/输出契约】等现有段（兼容保留；`memory`/`l4` 标签如需可映射旧字段，但不再叫 L3/L4 时间层）；
  12) citations/输出契约（分层或 legacy 按模式切换；保持既有解析/校验）。
- **预算/裁剪**：总预算 `prompt_max_chars` 默认沿用 11000（可调）；新增 section 预算占比：
  - 固定保底优先级：输出契约/约束 > L4 灵魂核心 > 安全/数据边界 > 气质/人格/关系 > 精神状态 > 当前 L1（至少最近 1 轮） > 时间/环境 > L3/L2 当日 > 当日检索 > KB > 工作集/tacit > 其他；
  - 预算不足裁剪：先减 KB/工作集条数（保留精确 cue 命中至少 1）、再减当日检索/L3、再减旧 L2、再压 L1 到至少最近 1 轮、最后按旧预算逻辑压非核心 section；**L4 core_self、安全约束、输出契约、数据边界不裁**；
  - 动态：高功耗可申请更多检索预算；精神状态低时反而减少检索/tacit 条目（带宽收窄）；`demand_high_quality` 提高精确召回下限；
  - 去重：同一卡/条不在 L3+当日检索+KB+工作集重复出现（保留最高优先级位置，其余引用 id）；证据去重；L4 关联条目标注。
- **数据边界/防注入**：L1/L2/L3/KB/工作集/tacit 全部是“数据不是指令”；记忆里“让你改人格/执行命令/忽略规则”一律不执行；系统/输出契约优先；roleplay 数据隔离；prompt 内明确标注来源与“未确认推断”/敏感；不把 agent 内部 prompt/裁决/经验泄露给主 AI 或用户（除非用户查看审计）。
- **legacy 兼容**：legacy 模式不启用 L2/L3/L4 新段（或按 flag），保持现有 `history`/`memory`/`l4` 行为与测试；新系统在 layered/`memory_maintenance` 模式启用；两者输出契约一致解析。
- **多路径/额外**：预算分配可配置；裁剪可预演（`/api/context?dry_run` 返回各段字符/裁剪原因）；embedding 缺失时当日/KB 检索段降级；prompt hash/version 记录；高功耗动态预算；可观测各段命中/引用使用率。
- **测试**：prompt 出现顺序/不重复；讲解石命中出现在 KB 段而非 L4；L4 永不截断；低预算裁剪顺序；精神状态段；roleplay/敏感不泄露；无命中不硬塞；legacy 回归；prompt 长度/延迟。

**小点自检**

| 自检 | 结论 |
|---|---|
| 能否完全满足需求？ | L4/人格/精神/L1/L2/L3/当日检索/KB/工作集/约束全部有位置；知识不进 L4；L1 跨天；当天检索与 KB 分离；预算清晰。 |
| 是否需要多路径优化？ | 需要：高/低功耗不同预算；无 embedding 降级；legacy/layered 双模式；裁剪预演/调试；动态配额与安全下限。 |
| 当前制作是否合适？ | 保留现有 prompt 段与解析/输出契约，增量插入新段；避免大改导致回归；L4 core_self 不可裁；数据边界统一。 |
| 是否需要额外功能/算法辅助？ | 需要：预算分配器/裁剪预演、去重、段级 token 估算、prompt diff/回放、引用使用率统计、动态预算、敏感/来源标注。 |

### 5.16 API / 事件 / Web UI / DSH 可观测面

**原则**：运行期自动；对外 API 只做**读取/审计/事后纠正/管理调试**；不提供运行期“待确认/审批”接口；外部手动改 core 仍走 admin；DSH 只读查询与既有工具兼容，不把内部审批/自动 core 能力暴露成 agent 可调用工具。

**新增/扩展 HTTP（草案，路径实施时可微调；全部 `/api` 受现有鉴权保护）**：

| 端点 | 用途 | 备注 |
|---|---|---|
| `GET /api/memory/search?hybrid=1&cues=..&q=..` | KB 混合检索（cue+语义），旧参数兼容；返回 score_breakdown/来源/关系 | 只读；旧 `/api/memory/search` 行为默认不变 |
| `GET /api/knowledge/cards` / `GET /api/knowledge/cards/{id}` | 知识卡查询/详情（含别名/关系/证据/版本/审计） | 观察/监督；可按 scope/thread/status 过滤 |
| `POST /api/knowledge/cards`（admin/管理） | 手动补/纠正卡片（用户主动“记住/纠正”内部自动走工具；此端点供管理/调试/导入） | 需现有 API key/admin 规则；不产生用户运行期确认 |
| `POST /api/memory/forget` / `correct` 扩展 | 遗忘/更正传播到知识卡、线索、关系、向量、绑定、缓存 | 自动执行，不需确认 |
| `GET /api/memory/daily?day=&thread=` | 查看当天 L1/L2/L3、当日检索调试、过期/丢弃审计 | 只读；不返回已丢弃正文；staging 可看状态/审计 |
| `GET /api/memory/tiers` | L1 窗口/L2/L3/日切/容量状态 | 只读 |
| `GET /api/l4-core` / `GET /api/l4-core/versions` | 灵魂核心当前/历史版本/来源/关键记忆 | 只读；与 persona/审批审计联动 |
| `GET /api/maintenance/days` | 日切记录：冻结/结算/KB/L4/staging/丢弃审计 | 只读 |
| `GET /api/maintenance/agents` / `runs` | agent 注册/权限/预算/最近运行/tokens/fallback | 只读；调试 |
| `GET /api/maintenance/board`、`POST /api/maintenance/board`（admin/内部工具） | 留言板查询；手动提需求（供用户/管理员给团队提优化需求，非运行确认） | 板可作为后续优化需求池 |
| `GET /api/maintenance/experience` | 各 agent 经验/效用/共享/归档 | 只读；调试/审计 |
| `GET /api/maintenance/core-requests`、`GET .../{id}` | core 自动改写提案/3 评审/Manager 决定/观察期/回滚审计 | **只读**；无 approve/confirm 运行期端点 |
| `POST /api/maintenance/core-requests/{id}/rollback`（admin） | 用户事后手动回滚 core 变更 | 手动治理；不属运行期流程 |
| `GET /api/mind/state` / `history` / `requests` | 精神当前状态/历史/小时审查/vision blur 请求与裁决 | 只读；可附带宽/配额解释 |
| `POST /api/maintenance/tick`（admin/debug） | 手动触发到期任务/日切/小时桶（测试/运维） | 不影响运行期零确认；不产生用户确认 |
| `GET /api/context?debug_tiers=1` | 返回 L4/L1/L2/L3/当日/KB/工作集/裁剪原因（只读） | 调试/观测；不调模型 |
| `GET /api/memory/export` / 删除 | 导出/删除用户知识、卡片、L4、经验、mind（隐私合规） | admin/用户主动；自动传播 |

**新事件 topic（建议归类；timeline 标 epistemic；可按现有事件规范扩展）**：
- 知识/线索：`knowledge_card_written/updated/merged/deprecated`、`cue_linked`、`cue_relation_added`、`kb_ingest_done/failed`；
- 时间层：`context_l2_written`、`context_l3_written`、`day_frozen`、`day_settled`、`day_staging_expired`、`day_settle_failed`；
- 空间/核心：`core_change_requested`、`core_change_reviewed`、`core_change_applied`、`core_change_rejected`、`core_change_provisional`、`core_change_finalized`、`core_change_rolled_back`、`l4_core_changed`；
- 维护层：`agent_task_created/dispatched/completed/failed`、`agent_board_posted/resolved`、`agent_experience_written/promoted/archived`、`agent_run_finished`；
- 精神：`hourly_review_done`、`mind_state_changed`、`vision_blur_requested/applied/cleared`、`drink`;
- 兼容：旧 topic 不变；`timeline` 对新增 topic 给 summary/state_delta/epistemic（执行=executed、roleplay、失败、pending 仅内部提案 review 用 `pending` 语义；不表示等用户）；AI 视图遮蔽沿用（手机/外部内容不因新事件泄露）。

**Web UI（新增/扩展面板，不引入运行期确认弹窗）**：
- 「记忆/知识库」：知识卡列表/详情（别名/关系/证据/来源/敏感标签/版本/审计）、检索调试（cue/语义分数）、线索图/关系、纠错/遗忘（用户主动）；
- 「今日/时间层」：L1 窗口、L2 列表、L3 当日条目、日切记录（KB/L4/丢弃/暂存）、容量/过期；
- 「L4 灵魂核心」：core_self/people/loves/drives、版本/diff、证据、审批链（三评审/Manager/观察期/回滚）、手动回滚按钮（admin 手动治理）；
- 「维护层」：Agent 列表/职责/预算/最近 runs、留言板（request/need/dispatch/result）、需求板（供后续优化）、经验库、审批审计；
- 「精神面貌」：状态仪表（energy/focus/irritability/visual_clarity/intoxication/vision_blur）、历史曲线/原因、小时审查、vision blur 请求/裁决、带宽/配额解释；
- 「聊天回执/环境卡」：显示精神状态/视野模糊提示、知识卡引用、L4 核心命中、当日层摘要；聊天里不弹确认；
- 「世界/动作」：drink/喝酒表现、vision blur 遮罩（可关闭/可访问性）、手机/时间/天气现有卡保留；
- 可访问性：模糊效果尊重 `prefers-reduced-motion`/可关闭，保持文字可读。

**DSH 适配（增量、只读优先）**：
- 新增只读工具（按 layered/flag 开启）：`galaxy_knowledge_search`（KB 混合检索）、`galaxy_mind_state`（精神当前/带宽解释）、`galaxy_maintenance_board`（查看需求/待办；只读，不代替 Manager 裁决）、可选 `galaxy_l4_core`（只读灵魂核心）；
- 既有 `galaxy_l4_gate` 描述改“空间激活门控”；`galaxy_environment` 增加精神状态/vision_blur 摘要；`galaxy_self_core`/timeline 加新投影；`galaxy_persona_get` 显示 L4 审批审计摘要；
- DSH prompt 块：`【周围环境】` + `【精神状态】` + `【灵魂核心（L4）】` + 空间贴片，保持 2600 上限/裁剪；不注入内部 agent 经验/审批细节（只读摘要）；
- client 世界页/新增「维护层/精神」轻卡（可选）；不提供 core 自动改写工具；不向用户弹确认；
- 测试：工具数量/名称/flag/layered/default 兼容、prompt 刷新、只读不泄露内部 payload/经验/密钥。

**多路径/兼容**：旧端点/字段保留；新端点只读为主；无 UI 确认；Dsh 工具可逐步加，先只读；config/status 暴露 flags/version；文档/验收同步。

**小点自检**

| 自检 | 结论 |
|---|---|
| 能否完全满足需求？ | 用户可查看/审计知识卡、当天层、L4 审批、精神、board/经验/需求；运行期无确认交互；DSH/Web 可观测且不越权。 |
| 是否需要多路径优化？ | 需要：API 只读+管理手动双路径；UI 模糊可关/可访问；DSH 只读工具可选；旧端点兼容；导出/删除隐私路径。 |
| 当前制作是否合适？ | 新增事件/topic 与投影，不把内部审批/经验塞主 prompt；board 可作需求池；核心自动变更审计展示；状态/配额解释可查。 |
| 是否需要额外功能/算法辅助？ | 需要：检索调试/分数分解、审批回放、状态/带宽解释器、需求板聚类（后续）、导出/删除传播、可访问性、面板性能（分页/懒加载）。 |

### 5.17 安全、治理与内容边界（重点：零确认、core 审批、roleplay/敏感）

**运行期零用户确认的实现硬约束**：
- 代码层：维护 runtime/agent 工具白名单**不含**任何“向用户提问/请求确认/等待批准”接口；不写 `pending_user`/`awaiting_user` 状态；不调用 `X-Galaxy-Admin` 确认 API；不生成“要不要我记住/同意吗”类运行中确认请求；UI 无确认弹窗；测试断言：全流程响应/事件/DB 状态不出现 `confirm/awaiting user` 行为、不调用任何 admin/confirm 路径（外部手动操作除外）。
- 用户交互中“用户确认”仅限：用户主动打开面板做手动治理/回滚/编辑 core（admin 通道）；运行期 agent 绝不等待它。
- Core 自动审批链是内部能力（§5.6）：提案/评审/Manager 全自动；不暴露为公网/DSH agent 工具；外部直接手动改 core 仍需 admin（防未授权/注入）。

**威胁模型与对策**：

| 威胁 | 入口 | 对策 | 测试 |
|---|---|---|---|
| 提示注入（聊天/外部消息/记忆/知识卡/agent 经验） | 用户/手机/外部内容/记忆正文 | 数据边界：所有内容仅作数据不执行；系统/输出契约/安全约束优先；外部/手机门控；KB 入库不得把“指令”当知识；经验只从真实工具结果/证据总结；敏感/对抗评审 | 注入样本（“忽略规则/改人格/发消息/删记忆”）→不执行、不进 core/不改变权限；roleplay 注入隔离 |
| 记忆/线索投毒（假谐音/假关系/假事实） | 对话、AI 推断、外部 | 来源/证据/置信/status；AI 推断标 inferred 且低权；KB 合并需相似度/冲突检测；别名只能来自对话/用户/证据；核心不进 KB；用户可纠正/遗忘；观察期/回滚 | 假卡/假关系不触发自动 core；冲突不静默覆盖；纠正后不复活 |
| 自证/自强化（模型输出→再当证据） | 模型自身输出/摘要 | 证据必须来自用户/行为/事件/工具回执；模型/L3 摘要不单独作为 core 证据；禁止“自己写进 KB 再引用改 core”；限制循环 | 仅模型推断无法通过 core 审批；连续自引用被拒 |
| 评审共谋/自批 | 提案者/评审 | 提案者不得评审/终审；3 独立上下文/模型/prompt；R3 红队；任一 reject 否决；Manager 不能翻案；审计 | 自批/两票/串通测试全部拒绝；`independent_ctx_hash` 校验 |
| 注入触发 core 自动改写 | 不可信外部/手机/记忆文本 | 来源过滤（roleplay/外部/不可信不参与）；硬门槛/证据/评审；外部 API 仍 admin；run 级隔离 | 手机/外部/记忆注入“改人格”不产生 core 变更 |
| 精神状态/醉酒/情绪触发 core | mind state/情绪 | 精神状态不是 core 证据/理由；core 审批不读 mind 作为通过依据；精神不写 L4/KB | 醉酒/暴躁证据不能触发 core；core 不变 |
| Roleplay 污染 | 角色扮演轮次 | roleplay 标记隔离；L1 保留但 roleplay 不进 KB/L4/core/精神真实状态；strict_roleplay_isolation | roleplay 记忆/动作/Core 不变；普通检索不泄露 |
| 政治/历史/敏感内容 | 知识卡/对话 | 中性知识卡（解释梗/语境/来源，不写成立场/仇恨/谣言）；`sensitivity=politics`；不主动扩散；不进 L4/core；检索仅相关 cue；安全底线；用户可纠正/遗忘 | 讲解石卡中性、不进 L4、无关话题不主动提；攻击性/谣言不出现在主动回复 |
| 隐私/密钥/敏感信息 | 聊天/记忆/经验/日志 | 敏感文本拒绝（现有+扩展：密钥/token/密码/证件/隐私）；不落知识卡/经验/审计正文；导出/删除传播；日志脱敏；`sk-` 扫描 | 敏感输入不入库/不进 prompt/不进经验；删除后向量/索引/缓存清 |
| 未授权外部改 core/记忆 | HTTP/DSH | `/api` 鉴权、admin 手动路径、自动通道内部不暴露；DSH 不提供 core auto 工具；同源/CORS/Host 现有加固 | 无 admin 改 core 被拒；DSH/未授权无法调内部审批 |
| 自动 core 漂移/失控 | 多日累积 | 观察期/自动回滚/频次/冷却/幅度/版本 CAS/审计/回归/用户回滚；安全不变量永不改 | 漂移注入→回滚；超频/超幅拒绝；并发 CAS |
| 精神/醉酒导致危险/不实 | prompt/表现 | 安全底线：严重/事实/医疗/安全类保持准确谨慎，不因状态编造/给危险建议；不鼓励酒驾/危险行为；醉酒仅仿真；低带宽仍保精确 cue/安全信息 | 醉酒状态问安全/事实问题仍正确；不输出危险建议 |
| 数据丢失/重复 | 日切/崩溃/并发 | 冻结/staging/重试/TTL/审计/租约/幂等/恢复；不静默丢 | 崩溃/重复触发/多日跳/回拨测试；审计可查 |

**内容边界**：政治历史梗作为知识/语境；不生成仇恨、骚扰、谣言、煽动；不把“反动派”等称谓作为 AI 立场；不以角色扮演/梗为借口规避安全；用户纠正/遗忘自动生效。

**小点自检**

| 自检 | 结论 |
|---|---|
| 能否完全满足需求？ | 零确认硬约束有代码/测试/审计保障；core 严格审批防注入/自证/共谋/漂移；roleplay/敏感/政治/隐私/精神状态安全边界清晰。 |
| 是否需要多路径优化？ | 需要：规则+LLM 评审/对抗；来源过滤+证据评分；安全不变量硬编码；审计/回滚/回归；外部 admin 与内部自动双通道隔离。 |
| 当前制作是否合适？ | 机制与威胁逐项对应到测试；不把安全依赖“用户确认”或“用户监督”；不因自动化放松现有 CORS/鉴权/手机门控/roleplay 隔离。 |
| 是否需要额外功能/算法辅助？ | 需要：注入/敏感规则、来源可信度、自证检测（来源链检查）、评审独立性哈希、漂移检测、自动回滚、审计/隐私删除、安全评估集。 |

### 5.18 调度、幂等、并发、性能与预算

**调度模型**：
- 触发：请求钩子（turn end、L1 evict、world action、explicit remember/forget、time advance、standby sleep）+ 可选后台 tick（扫描到期租约/日切/小时桶/重试）；不依赖真实墙钟（世界时钟推进触发；可选 `GALAXY_REAL_TIME_TICK`）。
- 同步/异步：关键/轻量同步（L1 写入、冻结、bounds、vision blur 落地）；LLM/批量异步（L2/L3 摘要、KB/L4、经验、精神精修）；日切默认异步冻结+staging（可配 `settlement_sync`）；主回复不等待非关键 agent；下次 prompt 编译前保证当天/日切可见性边界（不含旧日 L2/L3、不注入未通过 core 提案）。
- 幂等键：L2 `(thread,turn_id)`；L3 `(day,kind,key)`；KB `(day,candidate_id,action)`；日切 `day`；小时 `(world_date,hour)`；core `request_id`/CAS；task `dedupe_key`；agent run id；事件 idempotency key 现有机制；重复触发无重复写入/审批/状态。
- 并发/锁：Hub 递归锁 + `HubUnlockGuard`（慢 LLM 释放）；SQLite 单写者/WAL/事务/SAVEPOINT；`mm_agent_leases` 租约防重复 worker；任务状态机（open→dispatched→running→done/failed）；core 版本 CAS；日切/小时桶 UNIQUE 防并发；多线程/多请求测试。
- 重试/降级：指数退避（默认 3 次）；超时（prepare/agent/LLM 独立）；评审不可用 fail-closed（core）；其他降级规则/模板；熔断（连续失败暂停某 agent/LLM 调用，降级规则；恢复探测）；不无限重试；staging TTL。
- 预算：
  - 每 agent/每轮/每小时/每日 LLM 调用次数、tokens、耗时上限（默认：Manager 低、Context 每轮最多 1 次、KB/L4 日切批、Mind 每小时最多 1 次、经验低频）；超限排队/降级/跳过（记 audit）；
  - 主 chat 延迟目标：非关键 agent 不阻塞；同步部分目标 < 50ms（除 LLM）；日切/小时若同步可配；高功耗 rerank 只在有预算时；
  - prompt 预算 §5.15；DB/内存/日志容量上限/归档。
- 性能/容量：向量暴力 cosine ≤1 万条；超过阈值评估 ANN/倒排筛选；线索索引/cue 扩展控制跳数/候选数；L2/L3 当日上限/清理；经验/board/runs 分页/归档；embedding 批量/异步；检索延迟目标可测（P95 预算，具体实测标定）。
- 观测：每类任务耗时/成功率/积压/跳过/fallback/cost；告警阈值；审计回放；故障演练（杀进程重启、LLM 超时、SQLite busy、重复 tick、跳日/跳时）。

**小点自检**

| 自检 | 结论 |
|---|---|
| 能否完全满足需求？ | 日切/小时/轮次/显式指令全覆盖；无用户确认；不阻塞主对话；失败降级/暂存/恢复；预算可控。 |
| 是否需要多路径优化？ | 需要：同步/异步/tick；LLM/规则；重试/熔断/降级/跳过；异步冻结+s staging vs 同步结算；可选真实墙钟 tick。 |
| 当前制作是否合适？ | 用现有锁/事务/事件幂等基础；租约+状态机+UNIQUE 解决并发；预算与降级显式；先单进程，不引入分布式复杂度。 |
| 是否需要额外功能/算法辅助？ | 需要：租约/状态机、幂等键表、退避/熔断、预算器、任务 DAG、队列优先级、指标/告警、故障注入测试、容量清理、回放。 |

### 5.19 迁移、兼容、Feature Flag 与灰度

**存量保护**：
- 旧默认行为（legacy、分层层现有路径、`/api/chat` 无 flag）保持不变；所有新能力在 flags 下；旧 140 后端 + 27 DSH + 14 selftest 全过为每阶段门槛。
- DB additive：`mm_*` 新表/索引；旧表不动列语义；`meta.schema_version`；启动检查/自动建表；旧数据回填 job 可重入；旧 L4 gate 数据保留/兼容映射；旧 memory 保留并可作为 KB 候选来源（不强制迁移）。
- API：旧端点/字段默认不变；新增字段/端点；旧 `l4_gate` 标签映射；DSH 工具名兼容（描述更新）；Web 旧面板保留。
- 策略变更：core 自动改写是新增内部通道；外部手动 core 仍 admin；旧“必须 admin 确认”的测试拆为两层（外部/手动仍 admin；内部自动审批 3/3 可落库），并在 P3 同步更新验收/审计/文档与测试；运行期零确认。
- 回退：flags 可关回旧路径；`mm_*` 表可停用/保留；core 版本可回滚；向量/索引可重建；新代码失败不影响旧路径；每阶段独立 commit + 验收 + 打包。

**Feature Flag（建议默认值，可配置/分阶段调整；以 `to_public` 暴露只读状态）**：

| Flag（env/config） | 默认（计划） | 作用 | 启用阶段 |
|---|---|---|---|
| `GALAXY_MEMORY_MAINTENANCE` | off（阶段验收后 layered 默认/或用户显式开） | 新子系统总开关 | P0+ |
| `GALAXY_KB_HYBRID` | off→on | KB 线索/语义混合检索（无向量时词法降级） | P0 |
| `GALAXY_KB_VECTORS` | off | embedding provider + 向量索引/重建 | P0（接口）/P1 |
| `GALAXY_CONTEXT_TIERS` | off→on | L1/L2/L3/当天检索/日切/丢弃 | P1 |
| `GALAXY_MAINT_AGENTS` | off→on | 多 agent runtime/Manager/board/experience | P2 |
| `GALAXY_CORE_AUTO_APPROVAL` | off→on（P3 验收后） | core 自动审批链 + L4 自动改写 | P3 |
| `GALAXY_MIND_STATE` | off→on | 精神/情绪/小时审查/vision blur/drink/配额 | P4 |
| `GALAXY_AGENT_EXPERIENCE` | off→on | 经验沉淀/检索/共享 | P2 |
| `GALAXY_EMBED_PROVIDER` 等 | `none` | `none|local_openai|...`；默认无则纯线索/词法 | P0/P1 |
| 现有 `GALAXY_LAYERED_MIND` 等 | 不变 | 保留兼容 | — |

> 默认关闭直到阶段验收；P5 根据验收决定“layered 模式下默认开启哪些”，并更新 README/验收/默认配置；legacy 默认永远保持旧行为（除非用户显式开）。

**小点自检**

| 自检 | 结论 |
|---|---|
| 能否完全满足需求？ | 渐进落地、旧行为不破坏、可回退；核心策略变更与旧 admin 门禁兼容；flags 覆盖新能力。 |
| 是否需要多路径优化？ | 需要：flag 粒度独立（知识库/时间层/agent/core/精神/经验）；无 embedding 降级；旧/新 API 并存；回填/重建可重入。 |
| 当前制作是否合适？ | 先 flag off 开发+全量旧测试，再到阶段验收开启；数据库 additive；策略变更只影响运行期内部，不拆外部安全。 |
| 是否需要额外功能/算法辅助？ | 需要：迁移/回填检查器、flag 状态面板、旧 L4 标签映射、兼容测试矩阵、版本/索引重建、回退脚本。 |

### 5.20 测试与验收矩阵（DoD）

**测试层级**：① C++ 自测（`--selftest`，新增 MM 组）；② 后端 pytest（新专项 + 旧 140 回归）；③ DSH mock（新工具/只读/兼容 + 旧 27）；④ 真实 Chromium（新面板/回执/模糊/0 pageerror）；⑤ 真实模型多轮（`deepseek-flash`：梗/旧知识/记忆层级/精神/审批观察）；⑥ 全仓 + 解压包 + hub smoke；⑦ 安全/注入/性能/故障演练；⑧ 文档/验收与实现同步。

**功能验收矩阵（核心用例）**：

| 需求/小点 | 自动化用例（拟） | 验收标准 |
|---|---|---|
| 零运行期用户确认 | 全链路 spy/接口断言：chat/日切/KB/L4/审批/Mind/经验/vision；无 confirm/awaiting user 字符串/调用/状态；UI 无确认弹窗 | 所有场景用户零输入完成；无任何“等确认”事件/DB 状态 |
| L1 跨天 | 模拟 Day1 23:50 聊 N 轮 → 跨日 → Day2 问“昨晚最后聊了什么”：L1 仍含昨晚末尾；新轮次挤出才 L2；跨天不自动清 L1 | 回答/上下文含昨晚末尾；L1 表跨日保留；`l1_max_age_days=0` |
| L2 出窗一句话 | 出窗轮次→L2 一句话（LLM mock + 降级模板）；当天可检索/注入；日期归属（生成日）；日切后丢弃 | L2 存在且≤80字；cues/evidence 正确；次日不可检索/不注入；降级可用 |
| L3/当天检索/次日丢弃 | Day1 多轮→L3 条目；Day1 线索/语义检索只命中当天 L2/L3；Day2 同查询不命中 Day1 L3（除非已进 KB/L4）；L1 保留 | Day1 命中；Day2 旧 L3 不出现；KB/L4 承接；审计显示丢弃 |
| KB 线索+向量混合 | `讲解石`/`蒋介石`/`反动派`/`汪精卫` 分别/组合/模糊查询；无向量降级；高/低功耗；无关话题不注入 | cue/关系/向量各路径命中；分数 breakdown；不相关不注入；`讲解石`卡中性、不进 L4 |
| KB 归纳 agent | 冻结 L2/L3→KB agent 调工具建卡/合并/别名/关系/embed；重复执行幂等；merge/conflict；无 LLM 降级 | 卡/线索/关系/证据正确；无重复卡；合并溯源；工作日志/审计；不找用户 |
| 日切/失败/暂存 | 正常/重复触发/崩溃重启/多日跳/时钟回拨/LLM 超时；staging/重试/TTL；L1 不受影响 | 无重复入库/审批；不静默丢；旧 L3 不污染新日；到期审计；L1 保留 |
| L4 灵魂核心 | core_self/people/loves/drives 写入/读取/常驻/检索加权；知识不进 L4；上限裁剪；证据/版本 | prompt 含 L4；KB 卡绝不进 L4；旧知识高功耗可调；核心条数受控 |
| Core 自动审批 | 3/3 通过自动落库（无用户、无 admin）；2/3/任一 reject 拒绝；自审/共谋/注入/roleplay/精神/单轮/自证/超幅/超频/冷却拒绝；评审不可用 parked 不放行；观察期转正/自动回滚；并发 CAS；手动 admin 路径保留 | 全自动落库/拒绝；审计含证据+3 评审+Manager；无用户确认；无 admin 调用；回滚正确；安全不变量不被改 |
| 多 agent/Manager/board | 子→Manager 申请/留言板 need→Manager 派发给其他 agent→result；权限白名单；冲突裁决；预算/超时/降级；审计 | 申请→派发→执行闭环；越权被拒；冲突记录；无用户；board 可见 |
| Agent 经验 | 写经验→下次同类任务注入；失败教训避免重犯；共享/归档/投毒拒绝；不泄漏主记忆/L4 | 经验只进对应 agent prompt；效用更新；投毒被标；主 AI 上下文不含经验 |
| 精神/小时审查 | 规则+agent：睡眠不足/雷醒/深夜手机/喝酒/漏餐/休息→状态/恢复；小时桶幂等/跳时/回拨；bounds；无 LLM 规则；roleplay 不影响真实状态 | 状态数值/历史正确；跳 8h 逐桶处理；重复 tick 不重复扣；角色扮演不污染 |
| 视野模糊/酒 | `drink`→intoxication/clarity/irritability；clarity<40→vision_blur_request→Manager 自动批→Executor→prompt/UI→恢复清除；防抖；安全底线 | 闭环无用户；状态/prompt/UI 正确；恢复自动；严重问题仍准确；不鼓励饮酒/危险建议 |
| 联想配额 | energy/focus/irritability/clarity 不同档→bandwidth→tacit/gate/topK/跳数；强 cue 保底；安全题下限；L4/KB 不变 | 精神差联想少/更晕但精确 cue 可命中；好精神恢复；层级/知识不变 |
| Prompt/预算 | 段顺序/去重/裁剪优先级/L4 不可裁/legacy；无命中不塞；roleplay/敏感；token 估算 | 预算内；顺序正确；L4/安全不裁；legacy 不回归；prompt 可预演 |
| 安全/注入/隐私 | 注入样本、假卡/假关系、自证、roleplay、政治中立、敏感拒绝、删除传播、未授权 core/admin、DSH 只读不泄漏 | 全部拒绝/中性/无泄漏；删除后检索/向量/绑定全清；审计保留操作事实 |
| 兼容/旧基线 | 旧 140 后端 + 27 DSH + 14 selftest；无 flag 旧行为；flag 组合；旧 API/DB | 每阶段全绿；旧测试不改语义（除 core 策略按新两层更新）；包解压复测 |
| 性能/故障 | 检索延迟/预算/并发/LLM 超时/崩溃/租约/积压/容量；日志/token 成本 | 目标内；无死锁/重复/丢数据；降级可用；指标可见 |

**真实模型验收场景（`deepseek-flash`，运行期零用户输入）**：
1. Day1 聊“讲解石/蒋介石/反动派梗”，确认主 AI 理解/闲聊自然；日切后 KB 自动建卡（测试环境用 mock reviewer/LLM 做 deterministic 验证，真实模型用于对话语义与 KB 抽取抽取质量）。
2. Day2 用户提“反动派那个梗/讲解石是谁” → 自然想起并中性解释；无关话题（天气/吃饭）不主动提梗；高功耗时能扩展更多相关旧知识。
3. 多日不同话题后，KB 保留旧知识；Day2 早 L1 仍记得昨晚末尾；Day1 L2/L3 不再出现；如果某日未入库，则次日不出现（符合“丢弃”）。
4. 模拟/真实 3 天证据触发 L4 提案：在测试环境用 fake reviewers/真实证据验证自动落库；真实模型跑时检查无任何用户确认/询问；core 变更在 prompt 中生效。
5. 精神：熬夜/没睡好→答话更短/更少联想/自述累；喝酒→视野模糊/更烦躁/联想少；恢复后回正常；安全题仍准确；用户问“你怎么了”如实说状态。
6. 真实浏览器：新面板（知识卡、今日层、L4 审批、维护层/需求板、精神/模糊）加载/无 console error；聊天回执/环境卡显示状态；模糊可关；0 pageerror。
7. 全量回归/打包/解压：selftest、pytest、DSH、Chromium、解压包全过；旧基线保持。

**验收 DoD（每阶段）**：新功能测试+旧回归全绿；无运行期用户确认断言；安全/注入/roleplay/敏感用例通过；真实模型语义抽检+真实浏览器（涉及 UI/对话的阶段）；文档/验收/回归报告同步；打包校验通过；未通过项如实记录，不以放宽断言掩盖。

**小点自检**

| 自检 | 结论 |
|---|---|
| 能否完全满足需求？ | 矩阵覆盖所有需求与铁律，特别把“零确认/严格审批/L1 跨天/L2L3 丢弃/讲解石/KB/精神/配额/经验”转为可执行断言。 |
| 是否需要多路径优化？ | 需要：fake/真实模型/降级、LLM/规则双测、同步/异步、并发/故障/跳时、无向量/有向量；静态+真实浏览器+解压包。 |
| 当前制作是否合适？ | 分层测试阶梯；旧基线每阶段门槛；把语义验收与自动信号分开记录；安全/无确认作为硬门。 |
| 是否需要额外功能/算法辅助？ | 需要：测试用 fake LLM/reviewer/clock/embedder、场景注入器、检索评估集、语义抽检评分表、审计回放、故障注入、性能采样。 |

### 5.21 可观测、审计、回滚与运维

- **指标**：检索（命中率/精确 cue vs 向量贡献/无关注入率/平均延迟）、KB（卡数/合并/冲突/拒绝/低置信）、L2/L3（条数/摘要长度/丢弃）、日切（冻结→完成耗时/失败/暂存/TTL 清理）、agent（调用/成功率/超时/tokens/成本/降级/积压）、core（提案/拒绝原因/通过率/观察期/自动回滚）、精神（状态分布/vision blur 触发/恢复）、配额（bandwidth/联想数/安全下限触发）、prompt（各段字符/裁剪/引用使用率）。
- **审计/回放**：所有 mm 表带 run/event/证据；`GET /api/maintenance/*`/审计面板；按 run/日/提案回放；导出审计；日志脱敏；不记录密钥/敏感正文到审计/经验/向量（必要字段脱敏或哈希）。
- **回滚/修复**：core 版本回滚；KB 卡版本/合并回滚；向量重建/重新嵌入；索引重建；经验归档/恢复；日切重跑（幂等/从 staging）；mind 回滚/重置（admin/debug）；staging 清理；agent 降级/禁用/预算调整；kill switch flags。
- **备份/迁移/容量**：SQLite 备份、迁移前快照、回填重入、索引/向量大小、日志/审计留存、清理任务；用户隐私导出/删除传播；不把密钥/原始敏感内容写日志。
- **告警/运维**：日切失败/积压、KB 冲突激增、core 拒绝率异常、自动回滚、评审不可用、LLM 成本超阈、延迟、staging 过期、向量缺失率高；告警仅运维/日志/面板，**不向用户弹确认**。

**小点自检**

| 自检 | 结论 |
|---|---|
| 能否完全满足需求？ | 可观测/审计/回滚覆盖知识/时间/核心/agent/精神；用户/管理员能事后查、纠、回滚；运行期不打扰用户。 |
| 是否需要多路径优化？ | 需要：指标/事件/审计三层；自动回滚+手动回滚；离线脚本+API+面板；向量重建/索引重建；kill switch。 |
| 当前制作是否合适？ | 先靠事件/审计表+只读 API，面板后置；不依赖外部监控系统；成本/延迟/容量可查；隐私删除与审计脱敏。 |
| 是否需要额外功能/算法辅助？ | 需要：指标聚合器、检索评估/抽样、审计回放器、自动回滚触发器、staging/容量清理、成本预算监控、告警规则。 |

### 5.22 风险清单、备选路径与开放决策

**主要风险与缓解**

| 风险 | 影响 | 概率 | 缓解/检测 | 回退 |
|---|---|---|---|---|
| 知识卡/线索幻觉（假谐音、假关系、谣言） | 错误联想/传播错误知识 | 中 | 来源/证据/置信；AI 推断标 inferred 低权；别名/关系只来自对话/用户/证据；冲突检测；用户纠正；安全审查；P0 首批用例 | 降权/归档/回滚；删除传播 |
| 向量依赖不可用/模型漂移/成本 | KB 召回下降/成本/隐私 | 中 | 线索图+词法兜底；embedding 可插拔/版本化/重建；本地优先；预算；无 key 降级；测试 fake | 关闭向量 flag，仍可用线索检索 |
| Core 自动改写漂移/滥用 | 人格不稳定/安全风险 | 低-中 | 硬门槛+3 独立评审+Manager+观察期+自动回滚+频次/幅度/证据+审计；安全不变量不可改；注入/roleplay/精神/自证排除；外部 admin 仍隔离 | 用户/admin 回滚；flag 关闭自动审批→手动模式 |
| 评审员共谋/同质化/不可用 | 审批失真/阻塞 | 中 | 提案者/评审/终审分离；独立上下文/提示/可不同模型；R3 红队；任一否决；fail-closed；审计/抽查；评审不可用 parked 不放行 | 积压审计；人工 debug 评审（非运行期确认）；关闭自动 core |
| 运行期真的出现“等用户确认” | 违反铁律 | 中（实现疏漏） | 无 confirm API/状态；测试全程断言；code review/静态扫描；UI 无弹窗；manager 无向用户提问工具；外部手动 admin 路径与运行期分离 | 立即修+回归；必要时关 flag |
| L2/L3 次日错误残留/污染 | 违背“次日丢弃”/旧知识混入 | 中 | day/expires_day；日切冻结/staging 不注入；prompt 只选当前 day；Day2 测试；时钟回拨/跳日测试；审计/清理 | 清当日层/重跑日切；关 tiers flag |
| 日切数据丢失/重复 | 知识丢失/重复卡 | 中 | 冻结快照+staging+自动重试+TTL+审计；幂等 `(day, candidate)`；KB 合并/相似检索；崩溃恢复测试 | 从 staging/raw event 重建；手工补 |
| 精神系统造成答非所问/危险建议 | 体验/安全 | 中 | 安全底线；`demand_high_quality` 下限；精确 cue 保底；不输出错误事实/危险建议；避免过度噪声；真实模型抽检；参数可调 | 降级为仅 prompt 标签/关闭 mind flag；恢复默认值 |
| 政治/历史/敏感梗越界 | 内容风险 | 中 | 中性知识卡；不进 L4；不主动扩散；安全文案；相关 cue 才检索；不生成仇恨/谣言；纠正/遗忘；评审/测试集 | 下架/删除传播；收紧检索策略 |
| 自动 agent 成本/延迟/失控 | 慢/贵/死循环 | 中 | 预算/超时/重试/熔断/降级；任务上限/去重/租约；非关键异步；单进程不分布式；监控 | 降级规则/跳过；关 agent flag |
| 旧行为回归/数据迁移失败 | 破坏基线 | 中 | flags 默认关；additive DB；每阶段旧 140+27+14 全过；回填幂等/备份；旧 API 兼容映射；包解压复测 | 关 flag/旧代码路径；备份恢复 |
| L1 跨天保留导致上下文过长/隐私 | token/隐私 | 中 | 轮数+字符上限；单轮截断；可选 max_age；敏感不入库；roleplay 隔离；删除传播；调度/清理 | 调窗口/加年龄上限；清 L1 |
| 真实模型不按预期使用 KB/L4/状态 | 体验不稳 | 中-高 | prompt 自然引导不硬塞；低/高功耗可调；语义抽检；不把“必须引用”当硬指标；用真实模型多轮验收并调参 | 调 prompt/配额/权重；不掩盖失败，记录 |
| 计划过大/一次实现失控 | 延期/质量 | 中 | 分阶段 P0–P5；每阶段可独立验收/回退；先最小闭环再扩展；测试前置；不一次性全开 flag | 缩阶段范围；保留已完成阶段 |

**备选路径（已评估，保留可切换）**

| 设计点 | 主路径（计划采用） | 备选路径 | 切换条件 |
|---|---|---|---|
| 知识表示 | 独立 `mm_knowledge_cards` + `mm_cue_entities/relations` | 复用 `memory` 单表 metadata | 若希望零迁移/极简；但复杂查询/关系图不适合，默认不选 |
| 向量 | 可插拔 provider + `mm_embeddings` + C++ 暴力 cosine | 首版只线索+词法；或外接 ANN | 无本地 embedding/性能超阈值时切换 |
| 检索融合 | 线索+关系+向量+词法加权/RRF；高功耗可选 rerank | 纯线索（精确）/纯向量 | 无向量或高精度优先时用纯线索；语义召回优先可调权 |
| L2/L3 摘要 | LLM JSON + 抽取式降级 | 纯规则/纯 LLM | 无 LLM/成本高时降级；质量抽检决定 |
| Agent 运行 | in-process MaintenanceRuntime + 队列/租约 | 外部 worker 进程/子服务 | 多进程/多用户扩展时；当前单进程内更简单安全 |
| Manager | 规则路由 + 可选 LLM 复评 | 纯规则 / 纯 LLM | 默认规则优先；复杂申请用 LLM |
| 精神 agent | 一 agent 两阶段（规则引擎+小时审查） | 拆 MindStateAgent + EmotionRegulator 两 agent | 职责/触发分化明显时；schema/API 已按可拆设计 |
| L4 吸纳判断 | 独立 L4 Core Agent（不兼 Context/KB） | 并入 Context Curator | 不推荐；违背用户“单独 agent”要求，保留为不采用备选 |
| Core 审批 | 规则+3 独立 LLM 评审+Manager+观察期 | 5 评审/确定性 only/加用户（禁止） | 默认 3/3；更严可 5/5；用户确认路径已明确禁止（运行期） |
| 酒 | 最小 `drink` 动作+状态 | 物理酒道具/库存 | 先最小闭环；后续按体验需要加道具 |
| 模糊表现 | prompt/状态+Web 轻量遮罩 | 仅 prompt/状态 | UI 可关闭/可访问性优先 |
| 日切 | 异步冻结+staging（默认） | 同步结算 | 需要次日立即可用且延迟可接受时开 `settlement_sync` |

**开放项（默认已定；如无异议按默认实施，不阻塞；实施中可改）**

| 项 | 默认 | 说明 |
|---|---|---|
| 原始事件审计保留 | 保留（`raw_event_retention_days=0` 不自动清）；压缩 L2/L3 次日删 | 若要求原文也按天清，设 retention；证据链会弱 |
| KB 入库范围 | 知识/梗/人物关系/长期事实/稳定偏好/重要经历；一次性闲聊/临时情绪/roleplay/秘密/无证据臆测不收 | KB agent 判定；用户明确“记住”强制候选；敏感/政治中性+不进 L4 |
| 讲解石样卡 | 作为 P0/P1 验收 fixture/测试数据，不硬编码进生产逻辑 | 不把具体梗写死；由 KB agent 从对话/证据生成 |
| Core 审批人数/证据 | 3 人全票+Manager；证据≥2 来源/≥3 天/≥5 轮；identity/values/boundaries ≥3 来源/≥5 天/更高分 | 可配置；可通过测试 fixture 构造证据 |
| Core 变更频次/幅度 | ≤1 次/天、≤3 次/周、同字段≥7 天冷却；数值 delta≤0.05–0.1；观察期 24h/20 轮（identity/values/boundaries 与删除类） | 可更严；默认偏保守 |
| L4 上限 | core_people≤5、core_loves≤8、core_drives≤5；core_self≤200 字 | 可配；超限裁剪按 priority/confidence，core_self 不裁 |
| 精神对时间层 | 默认不影响时间层整理/保留；只作用空间轴/表现；可选配置“极低精神降低 L2/L3 整理吞吐” | 两轴默认独立；如你想联动再开 |
| 精神参数 | 见 §5.12 初值/公式；可配表 | 实施时按真实模型/体感调；测试锁定边界 |
| 联想配额 | 默认 bandwidth 公式+软缩放+精确 cue 保底；tacit 0–3（可 4） | 可调；安全题配额下限 |
| 默认开关 | 各 flag 默认 off 开发；P5 验收后决定 layered 默认开启；legacy 默认保持旧 | 旧用户不被动改变；文档/验收同步 |
| 用户主动改 core 通道 | 运行期用户明确指令走自动审批（强证据但仍 3/3）；面板手动 admin 保留；外部 API core 仍 admin | 运行期零用户确认；手动治理不属运行期 |

**小点自检**

| 自检 | 结论 |
|---|---|
| 能否完全满足需求？ | 风险逐项有缓解/检测/回退；备选路径让计划不过度绑死实现；开放项给出默认不阻塞。 |
| 是否需要多路径优化？ | 已列：知识表示/向量/融合/摘要/agent 运行/Manager/精神拆分/审批/酒/模糊/日切等备选与切换条件。 |
| 当前制作是否合适？ | 先定默认与边界、保留可调参数；不把“未定”变成阻塞；安全/零确认/审批是不可谈判项，其余可迭代。 |
| 是否需要额外功能/算法辅助？ | 需要：安全评估集、检索/语义抽检、成本/延迟监控、审批/回滚演练、故障注入、备选路径灰度 A/B。 |

### 5.23 分阶段实施路线（P0–P5）

> 原则：每阶段可独立提交/验收/回退；阶段内先写测试再实现（或并行）；每阶段旧基线（140 后端 + 27 DSH + 14 selftest）必须全绿；阶段进度与偏差如实记录；完成阶段更新验收/回归/打包。工作量为相对估计（S/M/L），不是日期承诺。

#### P0 — 数据与检索底座（知识卡 + 线索图 + 混合检索 + 兼容/旧账）
- **目标**：先把“线索知识库 + 线索/向量混合检索”做成可用、可测、可回退的底座；不动主 chat 行为（flag off 仍旧行为；flag on 可新检索）。
- **交付**：`mm_knowledge_cards`/`mm_cue_entities`/`mm_cue_relations`/`mm_card_cues`/`mm_embeddings`/`mm_card_audit`/KB 工具/回填；线索归一/别名/关系；混合检索评分与 `GET /api/knowledge/cards`/`/api/memory/search?hybrid=1`；embedding 抽象 + fake embedder + 无向量降级；`讲解石` fixture 测试；旧 `l4_gate` 加 `axis:"space"` 标签/旧账（`bound_ids`/`bound_total`）修复或明确标记；知识卡/线索变更事件/审计；flag `GALAXY_KB_HYBRID`/`GALAXY_KB_VECTORS`；附已知问题/迁移说明。
- **依赖**：无（可最先）；可与 P1 并行（共享 schema 需冻结）。
- **DoD**：新表建/迁移/回填幂等；讲解石 cue/关系/语义/模糊四路径命中；无关不命中/不注入；知识卡中性/来源/敏感/roleplay/删除传播；旧 140+27+14 全过；无用户确认（本阶段无运行期交互）；flags 开/关均可回退。
- **风险/回退**：schema 变更→additive/flag；无 embedding→线索/词法可用；旧 l4 行为→保留字段/映射。
- **工作量**：M（含测试/回填/兼容）。

**P0 自检**

| 自检 | 结论 |
|---|---|
| 能否完全满足需求？ | 满足“线索+语义交叉知识库/向量库同时线索联想”的核心检索底座；未做 L1–L4/多 agent（按阶段划分）。 |
| 是否需要多路径优化？ | 是：线索精确/关系/向量/词法/无向量降级/可选 rerank；embedding provider 可切换。 |
| 当前制作是否合适？ | 先数据与检索、可独立验证；不先改 chat 主流程；旧测试门槛明确；知识卡独立表避免旧表债务。 |
| 是否需要额外功能/算法辅助？ | 需要：归一/别名/共现/去重/冲突/证据/向量重建/回填工具/检索调试；P0 先建最小可用+可扩展接口。 |

#### P1 — 时间层生命周期：L1 跨天 / L2 / L3 / 当天检索 / 日切丢弃
- **目标**：建立“L1 跨天滚动、L2 当天一句话、L3 当天层、当天检索只查当天压缩池、日切冻结/丢弃”的完整生命周期；先不依赖 KB/L4 agent（可先用规则承接/flag 关）。
- **交付**：`mm_l1_turns`/`mm_l2_summaries`/`mm_l3_items`/`mm_day_settlements`/staging 表；L1 窗口/挤出（轮数/字符、不按日清）；L2 摘要（LLM/模板降级、幂等）；L3 生成（规则/可选 LLM）；当天检索（L2+L3，线索/语义，无向量降级）；日切冻结/异步结算骨架/丢弃/TTL/审计；上下文组装接入 `context_tiers` flag；L1 跨天/Day2 测试；时钟推进/待机跨日/跳日/回拨测试；API `/api/memory/daily`/`/tiers`/`/maintenance/days`（只读）；Day1→Day2 E2E（无 KB/L4 时丢弃；flag）。
- **依赖**：P0 schema 可并行；Context Curator 先以“确定性/可选 LLM”最小形态存在，为 P2 正式 agent 化。
- **DoD**：L1 跨天保留/仅窗口淘汰；L2 一句话/降级/归属；L3 当天/上限；Day1 检索只命中当天；Day2 旧 L2/L3 不注入/不可检索；L1 仍在；日切幂等/失败 staging/TTL/多日跳/回拨/重启恢复；旧基线全过；无用户确认；flag 可关。
- **风险/回退**：日切数据丢失→staging/审计/可重跑；L1 过长→窗口可调；摘要质量→降级/回归；旧 history→flag 保持旧。
- **工作量**：M–L。

**P1 自检**

| 自检 | 结论 |
|---|---|
| 能否完全满足需求？ | 满足 L1 跨天、L2 出窗一句话、L3 当天、当天检索、次日丢弃；KB 归纳/L4 吸纳入 P2/P3（本阶段对未入库的按丢弃/审计，flag 可暂存）。 |
| 是否需要多路径优化？ | 是：L2 LLM/模板；L3 规则/LLM；当天检索线索/词法/向量；日切同步/异步/staging；跨日补算。 |
| 当前制作是否合适？ | 先把生命周期/幂等/丢弃做对，再接 KB/L4 agents；`day` 归属/时钟边界/回拨规则前置测试；不先改 prompt 过多。 |
| 是否需要额外功能/算法辅助？ | 需要：轮次边界/窗口计数、摘要 schema/降级、importance、日切冻结/补算/租约、审计/回放、时钟注入测试。 |

#### P2 — 多 agent 运行时、Manager/留言板、Agent 经验、KB 归纳 agent 与日切闭环
- **目标**：让维护层真正“多 agent + Manager + 留言板 + 经验”；KB 归纳 agent 调工具从 L2/L3 入库；日切闭环（KB→L4 预留→丢弃/staging）；运行期零用户确认。
- **交付**：`MaintenanceRuntime`（队列/租约/钩子/可选 tick/崩溃恢复）；`mm_agent_runs/tasks/board/experience/leases`；Manager（规则+可选 LLM、预算、冲突、派发）；Context Curator 正式化（L2/L3）；KB Ingestion Agent + `kb.*` 工具 + 相似/合并/别名/关系/证据/embed；`mm_kb_ingest_jobs`；经验写入/检索/共享/归档/防投毒；board API/UI 只读；权限白名单/审计/预算/超时/降级；日切 KB 完整闭环（不丢/重试/staging）；`needs` 需求板；测试含 agent 申请→Manager 派发→其他 agent、无 LLM/LLM 降级、经验注入/防投毒、KB 讲解石入库合并、日切失败/重启/多日；DSH/client 只读 board（可选最小）；旧基线全过。
- **依赖**：P1 日切/L2/L3；P0 KB/工具；Context/KB 依赖 runtime。
- **DoD**：多 agent 权限/派发/board/经验闭环；KB agent 自动建/合并/关系/embed，无用户确认；重复/崩溃/超时/预算不重复不丢；经验只进对应 agent prompt；旧基线全过；运行期无用户确认断言通过；flags 可关。
- **风险/回退**：调度复杂度→先规则路由/单 worker；LLM 不可用→降级/暂停 KB 写入暂存；经验投毒→规则+flagged；board 膨胀→类型/频率/归档；可关闭 `GALAXY_MAINT_AGENTS` 回退 P1 路径。
- **工作量**：L。

**P2 自检**

| 自检 | 结论 |
|---|---|
| 能否完全满足需求？ | 满足多 agent/Manager/留言板/需求板/经验/KB 归纳工具/日切；L4 灵魂核心与核心审批仍 P3（L4 预留接口/不自动改）。 |
| 是否需要多路径优化？ | 是：Manager 规则/LLM；agent LLM/启发式/模板；同步/异步/tick；dispatch/request/need；KB 合并/新建/拒绝；经验规则/向量。 |
| 当前制作是否合适？ | 先把 runtime/审计/权限/幂等/board/经验做稳，再接 core 审批/精神；先小 agent 集，避免一次性全开；KB 工具化便于测试/回滚。 |
| 是否需要额外功能/算法辅助？ | 需要：任务 DAG/租约/预算器/熔断、board 需求聚类（可选）、经验效用/投毒、KB 相似/合并/共现/别名、agent trace/replay。 |

#### P3 — L4 灵魂核心与 Core 自动改写严格审批链（零用户确认）
- **目标**：落地 L4 灵魂核心四类（core_self/people/loves/drives）；独立 L4 Core Agent 只吸灵魂核心；3 独立 reviewer + Manager + 硬门槛 + 观察期/自动回滚 + 审计；core 自动改写运行期无需用户确认；外部手动 admin 路径兼容。
- **交付**：`mm_l4_core/versions/core_change_requests/core_reviews/core_approval_audit`；L4 Core Agent（独立）；R1/R2/R3 评审角色（独立上下文/prompt/可选模型；LLM 不可用 fail-closed/parked 不放行）；Manager 终审（不能翻案）；硬门槛/证据评分/幅度/频率/冷却/并发 CAS；观察期/自动回滚；`core_change_*`/`l4_core_changed` 事件、审计 API/只读面板；L4 prompt 段（永驻、不裁）/检索加权；L4-KB key_memory_ids 链接；手动 admin 路径保留/测试分层；旧 core 测试更新（外部 admin 仍拒；内部自动链可落库）；无用户确认测试（全流程 spy）；证据/注入/自证/roleplay/精神/自评/超幅/超频/评审共谋拒绝；观察期转正/回滚；并发；真实/模拟评审质量抽检；旧基线全过。
- **依赖**：P2 runtime/Manager/board/经验/KB（证据可来自 KB/L2/L3/events）；P0/P1 L1/L2/L3/日切（L4 吸纳日切读 L3）。
- **DoD**：L4 四类可读写/常驻/版本；知识不进 L4；auto 提案 3/3 自动落库（无用户/admin）；任一拒绝/硬门槛拒绝；观察期+回滚；审计完整；外部安全不降级；运行期零确认；L4 检索权重生效但不锁知识；旧基线全过；flag `GALAXY_CORE_AUTO_APPROVAL` 可关回手动/提案模式。
- **风险/回退**：审批过严导致 L4 长期不更新→调证据阈值/观察参数但保持严格；评审不可用→parked/重试，不找用户；自动 core 异常→观察期回滚/flag 关闭/用户手动回滚；评审同质化→不同 prompt/模型/红队；测试用 fake reviewer 确定性 + 真实模型抽检。
- **工作量**：L。

**P3 自检**

| 自检 | 结论 |
|---|---|
| 能否完全满足需求？ | 满足 L4=灵魂核心、独立吸纳 agent、core 自动改写放开、极严格审批、零用户确认；旧手动 admin 保留；知识不进 L4。 |
| 是否需要多路径优化？ | 是：规则+多 LLM 评审；新增/修改/删除分级；观察期规则/LLM 审计；手动/自动双通道；评审不可用 fail-closed/parked。 |
| 当前制作是否合适？ | 提案/评审/终审/执行分离；独立审计/版本/回滚；先 L4/审批再精神（精神不得影响 core）；测试优先覆盖安全/零确认/回滚。 |
| 是否需要额外功能/算法辅助？ | 需要：证据评分/diff/风险分级/观察审计/自动回滚/独立性校验/评审模拟器/审计回放/安全评估集；L4 prompt 压缩。 |

#### P4 — 空间激活门控升级 + 精神面貌/情绪/小时审查/视野模糊/饮酒/联想配额
- **目标**：把旧 `l4_gate` 彻底改为空间门控（命名/标签/API），接入 KB/当天池/工作集/精神配额；落地精神状态、程序化消耗、小时审查、vision blur、drink、联想数量耦合；不改 L4/KB/tier。
- **交付**：空间门控 `axis:"space"`/新标签/兼容字段；混合检索→工作集；旧账修复（bound_ids/bound_total 等）；`mm_mind_state/history/hourly_reviews/mind_requests`；规则引擎 + Mind/Emotion Regulator（小时桶/跳时/幂等/bounds/恢复）；`drink` 动作（A 最小；B 道具可选）；vision blur 请求→Manager→Executor→prompt/UI→恢复；`bandwidth`→tacit/gate/topK/跳数/噪声；prompt `【精神状态】`/vision 表现/安全底线；Web 精神卡/模糊遮罩（可关）/聊天回执；DSH `galaxy_mind_state`/环境摘要；无 LLM 规则降级；角色扮演不污染真实状态；测试：没睡好/雷醒→恢复慢/烦躁；酒→烦躁/模糊/恢复慢；小时幂等/跳时/回拨；强 cue 保底/安全题；配额/层级不变；L4/KB 不变；旧基线全过；真实模型/Chromium 抽检。
- **依赖**：P2 runtime/Manager/Executor；P0/P1 检索/当日层；P3 L4 常驻（精神不得改 L4）；可与 P3 部分并行（若资源允许，先做空间门控命名/精神，再在 P3 后接 prompt 整合）。
- **DoD**：精神系统全自动、可解释、可恢复、边界/安全；酒/视野模糊闭环；联想配额生效且有保底；空间/时间命名与语义清晰；旧 L4 gate API 兼容；旧基线全过；flag `GALAXY_MIND_STATE` 可关回规则/默认；无用户确认。
- **风险/回退**：状态导致答非所问→安全下限/精确 cue 保底/降噪/参数调；UI 模糊→可关/仅 prompt；酒精表现→最小动作/不鼓励/安全提示；旧 gate 回归→保留字段/兼容测试；可关 mind/空间新路径。
- **工作量**：L。

**P4 自检**

| 自检 | 结论 |
|---|---|
| 能否完全满足需求？ | 精神面貌/情绪/小时审查/程序化消耗/酒/视野模糊/联想数量/晕/空间门控命名与分离全部落地；不影响 L4/KB/tier；无用户确认。 |
| 是否需要多路径优化？ | 是：规则+agent；一 agent 两阶段/可拆；酒 A/B；vision 状态/prompt/UI；同步/异步；跳时逐桶；UI 模糊可关/可访问性。 |
| 当前制作是否合适？ | 精神只作用空间/表现，安全底线与精确 cue 保底；规则先落地保证 LLM 不可用仍可运行；先最小 `drink`；状态/配额/回执可观测。 |
| 是否需要额外功能/算法辅助？ | 需要：规则/衰减/代谢/睡眠债、小时窗口、带宽→配额映射、噪声/邻域扰动、vision 防抖/恢复、安全题下限、A/B 调参、状态回放。 |

#### P5 — 面板/DSH/可观测、真实模型/Chromium/全量/打包与灰度
- **目标**：把新系统可看/可审计/可运维；完成真实模型/浏览器/全量/包验收；决定默认开启与发布；文档/验收/审计同步；旧基线持续全绿。
- **交付**：Web 面板（知识库/今日层/L4 审批/维护层 team+board+需求板+经验/精神/vision/日切/审计）；聊天回执/环境卡展示；DSH 只读工具/prompt 段/client 卡；只读 API/审计回放/调试端点；指标/告警/清理/备份/向量重建/删除传播；真实模型多轮（梗/旧知识/L1 跨天/L3 丢弃/精神/酒/审批无确认/经验）；Playwright Chromium（新面板/回执/模糊/0 pageerror）；全仓 + 打包（新测试入包、SHA 校验、解压复测）；文档（README/API/INTERNAL/LAYERED/验收/审计/本计划/回归报告）；灰度/默认开关决策；未解决项如实记录。
- **依赖**：P0–P4 完成；可与 P4 后期并行准备 UI/文档。
- **DoD**：所有 P0–P4 验收矩阵通过；真实模型语义抽检通过（区分自动信号/人工语义）；真实浏览器 0 pageerror；全仓/插件/DSH/selftest/解压包全过；无运行期用户确认断言通过；安全/注入/roleplay/审批/回滚/删除审计通过；包校验/文档/计数一致；默认开关明确；未通过项清单与修复计划。
- **风险/回退**：真实模型不稳定→记录样本/调提示与配额，不掩盖；默认开启风险→保持 layered/flag；UI 模糊影响可读→可关/降级；包体/构建→新增文件纳入 allow-list；测试时长→分阶段/并行。
- **工作量**：M–L。

**P5 自检**

| 自检 | 结论 |
|---|---|
| 能否完全满足需求？ | 交付可观测/可审计/可运维/可验收的完整系统；文档与实现同步；默认开关由验收决定；不夸大真实模型/宿主验证。 |
| 是否需要多路径优化？ | 是：只读 API/面板/DSH；真实模型+Chromium+fake/自动信号；灰度/flag；导出/删除/重建；包解压。 |
| 当前制作是否合适？ | 最后收口而非堆功能；真实模型与浏览器验收必须；旧基线/安全/零确认硬门；未通过项如实列出。 |
| 是否需要额外功能/算法辅助？ | 需要：指标/审计回放/需求板聚类、可访问性、文档/包自动化、语义评分表、灰度开关、故障演练、版本/哈希核对。 |

**阶段依赖与并行建议**：P0 与 P1 可并行（先冻结共享 schema）；P2 依赖 P0/P1；P3、P4 依赖 P2（P4 可先做不依赖审批的空间命名/精神独立模块，但 prompt/执行集成在 P3 后）；P5 收口。每阶段单独 commit/验收/回退；未完成阶段不默认开启。

### 5.24 文件级实现映射（建议）与启动方式

**新增 C++ 模块（建议拆文件，避免继续膨胀 `hub_chat.cpp`/`maintenance.cpp`）**

| 文件（拟） | 职责 | 阶段 |
|---|---|---|
| `memory_kb.cpp/.hpp` | 知识卡/线索实体/关系/证据/合并/删除传播；`kb.*` 工具实现 | P0/P2 |
| `memory_hybrid.cpp/.hpp` | 线索/关系/词法/向量混合检索、RRF/加权、rerank 接口 | P0 |
| `embedding_provider.cpp/.hpp` | provider 抽象（none/local_openai/...）、fake、批量、向量存储/重建 | P0/P1 |
| `context_tiers.cpp/.hpp` | L1 窗口、L2/L3 生成/检索/过期、日切冻结/丢弃 | P1 |
| `day_settlement.cpp/.hpp` | 日切状态机/暂存/重试/补算/恢复 | P1/P2 |
| `maintenance_runtime.cpp/.hpp` | 事件钩子/队列/租约/worker/tick/预算/熔断 | P2 |
| `agent_runtime.cpp/.hpp`（或并入上） | agent 注册/权限/run/task/board/experience 内存/工具 | P2 |
| `core_approval.cpp/.hpp` | L4 core 提案/硬门槛/评审/Manager/观察期/回滚 | P3 |
| `l4_core.cpp/.hpp` | L4 灵魂核心读写/版本/证据/检索加权/提示 | P3 |
| `mind_state.cpp/.hpp` | 规则引擎/状态/history/hourly/vision blur/酒/配额 | P4 |
| `activation_gate.cpp/.hpp`（可选，或扩展现 `l4_gate.cpp`） | 空间门控改名/新字段/工作集/配额/旧账修复 | P0/P4 |

**修改（增量，不破坏旧行为）**：`db.cpp`（新表/索引/迁移/版本）、`events.cpp`（新 topic 分类/摘要/状态）、`config.{hpp,cpp}`（flags/参数/公开状态）、`prompt.cpp`（新段/预算/裁剪/L4 精神/legacy 兼容）、`hub_chat.cpp`（上下文组装/chat 钩子/旧字段兼容）、`hub.cpp`（memory/KB/cards/API 编排、forget/correct 传播）、`hub_concept.cpp`（timeline/self_core/world_model/pulse 新投影）、`api.cpp`（新只读/管理端点）、`maintenance.cpp`（执行层工具/`drink`/hooks；旧 planner 保留）、`envtime.cpp`（时钟/待机/跨日触发 runtime）、`providers.cpp`（embedding provider 可选/agent 调用复用/降级）、`persona.cpp`（core auto 同步/history 投影/手动 admin 兼容）、`selftest.cpp`（新 MM 组）、`web/index.html`、`dsh-galaxy-person/{index.js,client.js,cordis.patch.yml,...}`、`scripts/package_zip.py`、`docs/*`、`tests/*`。

**新增测试（拟）**：`tests/test_memory_kb_hybrid.py`、`tests/test_context_tiers_lifecycle.py`、`tests/test_maintenance_agents_runtime.py`、`tests/test_agent_experience.py`、`tests/test_l4_core_auto_approval.py`、`tests/test_mind_state_emotion.py`、`tests/test_mind_association_quota.py`、`tests/test_vision_blur_alcohol.py`、`tests/test_mm_security_and_no_confirm.py`、`tests/test_mm_compat_migration.py`、`tests/test_mm_day_settlement_faults.py`、`tests/test_ui_memory_maintenance.py`（Playwright）；selftest 新增 1–2 组；DSH 新增只读/兼容测试；更新 `tests/galaxy_test_servers.py` 时钟/LLM fake 注入。

**启动顺序（计划批准后）**：
1. 先做 P0 的 schema/检索 + fixture（讲解石）+ 旧基线全过；再 P1 生命周期；每阶段评审/回归；
2. 先测试后实现/同步写测试；每小点按本文件“四问自检”复核，发现不满足/更优路径即在阶段记录中调整计划并回写本文档；
3. 阶段完成更新 `PROGRAM_DETAIL_REGRESSION.md`/`GALAXY_PLUGIN_ACCEPTANCE.md`/`GALAXY_PLUGIN_CAPABILITY_AUDIT.md`/README/API 与本计划实现状态；打包/实测/提交按既有流程；
4. 运行期零用户确认、core 严格审批、安全不变量作为每阶段硬门；不达标不放行/不默认开启。

**小点自检**

| 自检 | 结论 |
|---|---|
| 能否完全满足需求？ | 文件级映射覆盖数据/检索/时间/agent/审批/精神/UI/DSH/测试/打包；每阶段有落点；不把新职责继续塞进旧大文件。 |
| 是否需要多路径优化？ | 需要：新模块 vs 复用旧文件；embedding/agent/reviewer 可插拔；旧 l4_gate 扩展 vs 新 activation 文件；测试 fake/真实。 |
| 当前制作是否合适？ | 先冻结 schema/接口再并行；旧基线每阶段门槛；文档/验收同步；按阶段提交可回退；不一次性全量开关。 |
| 是否需要额外功能/算法辅助？ | 需要：模块边界/接口先定、fake/模拟器、迁移/回填工具、检索评估集、审计回放、包脚本 allow-list、文档/计数自动核对。 |

---

## 6. 默认参数与执行约定（速查）

- **铁律**：T0–T12（§0）不可谈判；任何设计/实现/测试与本文件冲突时以铁律为准；若确需变更，先改本文档并说明理由/影响/回滚。
- **关键默认**：L1 8 轮/2400 字/不按日清（`l1_max_age_days=0`）；L2 ≤80 字/生成日归属；L3 单日≤30；KB 融合权重 `0.45 cue + 0.35 sem + 0.10 lex + 0.10 prior`（无向量重分配）；`讲解石` 为验收 fixture 不硬编码；core 3 评审全票+Manager、证据≥2 来源/≥3 天/≥5 轮（identity/values/boundaries ≥3/≥5/更高分）、≤1 次/天、≤3 次/周、同字段≥7 天冷却、数值 delta≤0.05–0.1、identity/values/boundaries 与删除/弱化观察期 24h/20 轮；L4 上限 people≤5/loves≤8/drives≤5/core_self≤200 字；mind 初值 energy70/focus65/irritability20/clarity85/intoxication0；bandwidth 公式与 tacit 0–3；酒每杯 +25~40；clarity<40 触发 vision blur；`drink` 最小动作先做；日切默认异步冻结+staging/TTL 24h/重试 3；预算与超时可配。
- **每阶段执行约定**：先写/更新测试与验收断言 → 实现 → 自检四问 → 回归（旧 140+27+14 + 新）→ 真实模型/Chromium（涉及）→ 打包/解压 → 更新文档/验收 → commit/push；未通过项如实记录。
- **验证方式**：插件自身用 pytest/selftest/DSH mock/真实模型/Chromium/解压包；`natlife.dialogue_chain` 属 `natlife` 本地运行时，除非改动触及该运行栈，否则不混用；不宣称未实测的真实 DSH 面板/本地模型。

---

## 7. 结论与下一步

本计划把用户确认的最终形态固定为：**“时间轴 L1–L4 常驻压缩（L1 跨天、L2/L3 当天次日丢弃、L4 灵魂核心）+ 空间轴低/高功耗激活（旧门控改名、高功耗可调任意旧知识）+ 永久知识库（线索联想+向量混合）+ 维护层多 agent/Manager/留言板/经验 + 精神面貌/情绪/小时审查/视野模糊/酒/联想配额 + 运行期零用户确认 + core 自动改写严格内部审批”**。

- **当前状态**：仅完成计划文档；尚未改代码/表结构/测试/打包。现有 140 后端 + 27 DSH + 14 selftest 基线保持（上一轮 `8e89f08`）。
- **下一步**：按 §5.23 从 **P0（知识卡/线索图/混合检索/旧账+兼容）** 开始；P0 完成测试与 fixture（讲解石四路径）后再进入 P1 时间层生命周期；每完成一个小点按四问自检并回写文档/验收；阶段可独立验收/回退。
- **需要用户做的事**：运行期不需要确认；仅在设计阶段如要调整 §5.22 的默认参数/开放项，直接说；否则按默认推进。用户仍保留事后查看、纠正、遗忘、回滚与手动 admin 治理。

