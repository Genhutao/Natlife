# Galaxy 全量一体化“人”插件架构计划（API 提示层版）

> 版本：v1.1（定位修正版）｜2026-12-20｜工作区 `I:\AI-new-Fram`  
> 关联：[全量架构审计](FULL_ARCHITECTURE_AUDIT.md) · [认知运行评估](COGNITIVE_RUNTIME.md) · [思维导图](MINDMAP.md) · [当前交接](HANDOVER.md)  
> **定位修正（用户最新澄清）**：这个插件**不是部署/运行本地模型**，而是**对已有模型 API 调用时的语言（提示词）层做优化与增强**——所以它才是“插件”。已有模型（DeepSeek/OpenAI/Claude/任何 OpenAI 兼容 API、或 DSH 当前配置的模型）负责语言生成与判断；插件负责**人格、状态、记忆、世界、L4/显层、上下文编译、输出解析/执行/写回、outbox、离线巩固**。  
> 因此：当前仓库的 Adhara2/Galaxy 本地适配器、kbmem 向量库、9 组人格槽、V3.5/4.0 参考模块，**全部保留为插件可复用的“人格/记忆/世界/评测/可选本地 provider”资产**，但**不是插件的默认运行前提**；插件默认不加载本地权重、不训练模型、不需要 GPU。
>
> 本文是**完整架构计划**（设计/契约/路线/验收），不改代码、不重训；所有“已有/原型/参考/待建”按证据标注。

---

## 0. 一页读懂

### 0.1 目标

做一个**运行在已有模型 API 之上的一体化人格插件**：同一个“人”跨会话、跨模型、跨通道地存在。

- **上游模型 API**（已有）：负责语言生成/部分判断；不拥有持久状态；不直接改记忆/世界/人格；不要求本地部署。
- **插件核心**：持久化 **人格（9 组槽位）+ 情绪/关系/驱力 + 世界 + 记忆 + 事件日志 + outbox + 角色**；在每次 API 调用前**编译提示词/上下文**，调用后**解析/校验/执行/写回**。
- **两条宿主形态（共享同一核心）**：
  1. **DSH 插件** `dsh-galaxy-person`：用 DSH 插件 API（参考 kbmem `host.js` 的 `agent/pre-step`、`systemPrompt.section`、`tools`、`webServer`）把人格/世界/记忆/角色/L4/显层注入当前模型调用，并提供工具/面板/日志；适合 DSH 内使用。
  2. **OpenAI 兼容代理** `galaxy-person-proxy`（本机 `/v1/chat/completions`）：位于任意客户端与上游 API 之间；请求前编译提示词/状态/记忆/世界，转发上游；响应后解析/校验/执行/写回/outbox；适合任何客户端/需要完整输出拦截的场景。**这是“API 调用时语言优化”的最完整形态**；DSH 插件在缺少响应钩子时也可通过代理/工具契约补齐。
- **“成为一个人”的来源不是改权重，而是**：稳定人格 + 连续状态 + 可追溯记忆 + 可执行世界 + 统一出口 + 核验后的成长；这些都由插件持久化状态与提示词/上下文/后处理实现；上游模型只负责“说/判断”。

### 0.2 与当前仓库的关系（保留但不绑定）

| 资产 | 在插件中的位置 |
|---|---|
| 当前 Galaxy 多分支 LoRA/Adhara2 0.3B | **可选本地 provider**（OpenAI 兼容 18081 或内部适配器）与“纯自研离线/实验模式”；**插件默认不加载**；可作为上游 API 之一或离线教师；历史成绩保留为参考 |
| `LifeMemory`/`PatchMemory`/`CueIndex`/偏好/`roles`/`scenes`/`EmotionCore`/`Situated`/`Experience`/`autonomy` | 直接复用/改造为插件状态与检索/离线模块；`Experience` 的 LoRA 训练仅在可选本地 provider 下使用，插件本体只做提示词/状态/数据 |
| 9 组人格槽 | 插件 Persona Profile 的 schema；持久化 + 提示词投影 + 可塑性 + 审计 |
| V3.5 截图 | 插件主链：L1/L4/显层/文本流/执行前端/aftertaste、world_data、peer/outbox、手机/群聊；**外部 LLM 层 = 已有 API** |
| 4.0 白皮书 | 模块矩阵：上下文编译/执行门控/巩固/反思/好奇/事件日志/混合存储等采纳；6 调质/波路由/3D/视听/完整微内核等后置或改造 |
| kbmem tar | 语义记忆服务（8765）+ bge-small-zh + 别名 + DSH 插件参考；`mem_save`/`day_note_write` 经插件统一写；KB 正文/路径需用户提供 |
| 当前 Galaxy 评测/测试（125 passed, 2 skipped；25 人格/26 能力等） | 作为**回归/可选本地 provider 参考**；插件另建 prompt/state/world/memory/outbox 评测；不把本地模型成绩算作插件成绩，也不把插件成绩算作本地模型成绩 |

### 0.3 八条不可违背的约束

1. **不做安全限制/拒答/权限门控**；`boundaries` 是人格/关系/动作边界，不是内容审查；世界动作/外部发送做一致性校验与用户授权（数据正确性）。
2. **不训练 AI/助手身份**；要“有情感的人”；默认 Galaxy v0.1；身份不必完全固定、广泛用于角色扮演；角色是临时 mask，不写 core。
3. **不模拟激素/内分泌/全ostasis**；连续情绪/气质/驱力即可；不宣称主观体验/意识。
4. **插件不要求本地模型/权重/GPU**；上游模型 API 可替换（DeepSeek/OpenAI/Claude/任意兼容/DSH 当前模型）；本地 Adhara2/Galaxy 只是可选 provider/研究资产。
5. **单一事实源 + 单一写者 + 幂等**；事件日志是真相；记忆/世界/索引是投影；删除/更正可追溯；不物理覆盖历史。
6. **提示词/上下文/输出契约是插件的第一等公民**：人格、世界、记忆、L4、显层、角色、风格、来源、JSON/工具契约都要可版本化、可测试、可回滚。
7. **证据先于晋升**：开发回归 ≠ 盲测；提示词 A/B 与真实模型 API 评测分开记录；不夸大。
8. **本机/隐私**：loopback/本机 key；个人数据/密钥/权重不进 Git；敏感字段过滤；日志脱敏；上游 API 数据范围可配置/默认最小化。

---

## 1. 素材盘点与“保留启发”总表

> 完整证据清单见 [FULL_ARCHITECTURE_AUDIT.md](FULL_ARCHITECTURE_AUDIT.md)；这里按“插件如何吸收”列。

| 来源 | 保留的启发/细节 | 插件归属 |
|---|---|---|
| **A. 当前 Galaxy/Natlife 仓库** | Adhara2 0.3B + LoRA 多分支（220 模块、秩 8→52、最高约 30.97M）；分支路由；L1–L3 经历/主题/检索（768 hashed bigram、强印象 75d/常规 6d、岭回归、干扰）；PatchMemory gist-first；偏好对象+时间/改口；`roles/scenes`；`EmotionCore`/`Situated`；`Experience` 核验学习；`autonomy` 调度/空闲；Web/API/CLI；125 tests；25 人格/26 能力/上下文等 | 可选本地 provider；记忆/人格/角色/情感/离线模块的**设计与数据**；评测/回归资产；不是插件运行前提 |
| **B. V3.5 认知运行截图** | 外部 LLM 之上四层；L1/L4/显层/文本流/执行前端/aftertaste；内部动机→自主动作/主动发出→写回→下一拍；world_data 对象/容器/场景/tick/构造校验/负库存/覆盖/历史/provisional；peer loop/outbox；手机/群聊；L4 只给动机不执行；记忆来源/epistemic | 插件主链/世界/outbox/通道/人格驱力；**上游 LLM = 已有 API** |
| **C. Bilibili《4.0 心智架构公开白皮书》** | 三层 + 工程：State Manager/VAD、联邦记忆图、贝叶斯波路由、预测误差、巩固、好奇、反思、3D；意图/NER、预热、上下文编译、反向重塑、内感受桥、执行门控、小脑习惯；音频/视觉/链接/感官/B站、认知交换、学习引擎、创意火花；微内核/事件总线/混合存储/异步熔断/闭环 DAG | 记忆/上下文/门控/巩固/反思/好奇/习惯/事件日志/混合存储；**6 调质不模拟**；波路由/3D/视听/完整微内核后置（详见 §4.8） |
| **D. 9 组人格槽截图** | core（values/identity/boundaries）、temperament、attachment、defense、social、cognitive、expression、drives、plasticity；至少先定 core.identity/values/boundaries | Persona Profile（持久化 + 提示词投影 + 可塑性/审计）；见 §4.2 |
| **E. kbmem tar** | `kb_service` 8765、`kb_index` 切块、`kb_embed` bge-small-zh ONNX 512d、entries/vec/aliases、双视角/route_k/strongScore/弱信心/LRU/热重载；DSH `host.js`（pre-step ≤260ms、`【这时候也许用得上】`、`mem_save`/`day_note_write`、面板/日志）；56/64 旧评测；Coopanion 部署；fish-recall/qq-watchdog | 语义记忆服务/知识投影；DSH 插件形态参考；KB 正文/路径由用户提供；QQ/桌宠可选；不打包 315 杂项工具 |
| **F. Natlife 早期研究** | 稀疏专家/层级路由/习惯缓存/专家分页/StateAdapter/PatchMemoryBridge/习惯库/离线巩固/审计/成本；A0–A11；R1/R3 边界 | 可选本地 provider/未来容量研究/离线巩固/评测方法；不是 API 插件必需 |
| **G. 当前用户约束/纠正** | 插件面向已有 API 的提示词优化；不做本地模型部署；无安全限制；无激素；身份不固定/角色扮演；默认 Galaxy v0.1；不宣称意识/R1 | 贯穿全文 |

### 1.1 保留细节清单（不可丢）

- **身份/角色**：Galaxy v0.1 默认；“徐”是笔误；身份不必固定；角色进入/切换/退出；角色不写 core/经历；不自我 AI。
- **情感/关系**：一核心四通道、appraisal、连续/衰减/恢复、关系/陪伴/短反应、8 情境/25 题；不激素、不声称主观体验。
- **记忆**：L1 激活视图；L2 经历（用户陈述/日期/主题/来源/排除问句/假设/角色/敏感）；L3 主题；强印象 75d/常规 6d；干扰；768 bigram/岭回归；偏好对象+时间/改口；删除级联；PatchMemory gist-first；来源/epistemic；kbmem 别名/双视角/route_k/strongScore/弱信心/缓存/热重载/56/64。
- **学习/成长**：只从核验纠错；留出/灰度/转正/回滚；单目录单写者；不把联想/自答当事实；`Experience` 仅可选本地 provider 训练，插件本体用状态/提示词/离线巩固。
- **调度/空闲**：think/act/both/done、失败重规划、并行/停止、空闲回顾/联想；不写事实/不训练；默认本机文本生成（可选本地 provider 时）。
- **世界/动作**：对象/容器/场景/tick/生命周期/版本/观察/意图/执行/负库存/覆盖/历史/provisional；构造 LLM 只提案；自主动作（收拾/做饭/看书/画画/听歌/休息）；动作改世界→下一拍；手机/群聊。
- **4.0 细节**：全部模块名/职责/工程原则保留在矩阵；不因“后置”而消失。
- **插件形态**：DSH `host.js` 的 pre-step/systemPrompt/tools/routes/log；kbmem 配置/日志/面板；本机 loopback/鉴权；不泄露 key/路径；**提示词层**（系统段/上下文/L4/显层/输出契约/预算/缓存/版本/优化）。
- **评测**：125 tests 基线、25 人格、26 能力、星桥/云桥、角色 24/24、profile 12/12、迁移 29/32、新题 16/20、成对 4/10、编码 0/10、AGENTS 对话链、人工语义复核；插件另建 prompt/API 评测。

---

## 2. “AI 成为一个人”的插件定义与闭环

### 2.1 工程定义（可观察，不宣称意识）

| 维度 | 插件如何实现 | 验收 |
|---|---|---|
| 自我连续性 | Persona Profile（9 组）持久化；每次调用注入稳定核心/角色 mask；core 慢变/审计/回滚 | 默认身份/价值观/边界稳定；角色退出回默认；跨会话/换模型不漂移 |
| 情感/关系连续性 | temperament/attachment/social + 情绪/关系状态；提示词注入 + 输出更新；衰减/恢复 | 情绪随事件变化/恢复；关系有亲疏/信任/修复；不激素 |
| 记忆连续性 | 事件日志 + PatchMemory/L2/L3 + kbmem + 偏好；检索后带来源注入；写回/删除/冲突 | 说过的事可查；来源可追溯；改口取最新；删除不复活 |
| 世界连续性 | world_data 账本；世界状态注入；模型只提案；插件校验/执行/写回 | 东西在哪/做了什么/结果一致；失败不假装；角色剧情不污染现实 |
| 自主性 | 插件侧 drives/agenda/L4/空闲调度；上游模型只生成候选；执行前端/outbox 决定 | 无输入时整理/回顾/联想/自主动作；可停/可拒绝（人格边界） |
| 表达一致性 | expression + role mask + prompt style + provider 适配；输出后检查角色/人格 | 语气/直接度/幽默/温度/角色风格稳定；不崩人设 |
| 成长 | 人格可塑性 + 巩固/反思 + 核验反馈；可选本地 LoRA | 核验后同类任务/行为改善；人格变化可审计/回滚；不靠自欺 |
| 交互完整 | DSH 插件 + API 代理 + outbox + 通道适配；所有输入/输出经事件 | 同一个人格跨 Web/DSH/QQ/手机；目标/幂等/回执 |

### 2.2 一次 API 调用发生了什么（核心）

```
客户端/DSH → 插件入口
  1. 事件化：输入消息、会话、角色、世界/记忆查询
  2. 状态装载：Persona/关系/情绪/驱力/目标/世界/记忆
  3. L4 内部简报：检索证据 + 动机/联想/担心/回避候选（带来源/认知标签）
  4. 显层：人格/边界/关系/防御/冲突/角色/动作约束；冲突→澄清/核验
  5. 提示词编译：system sections + 历史 + 记忆证据 + 世界 + 角色 + 输出契约 + 工具
  6. 调用上游模型 API（已有模型；不训练/不部署）
  7. 后处理：解析 speech/actions/memory/outbox/state_updates；校验；必要时修复/二次调用
  8. 执行：内部 / 自主动作 / 真正发出（outbox）；世界动作校验/执行
  9. aftertaste：写回事件/情绪/关系/人格（按 plasticity）/记忆/世界
  10. 返回给客户端（只返回该返回的 speech/内容；隐藏内部简报/来源/密钥）
```

**关键点**：模型不是“自己记得/自己有人格”；是插件在**每次 API 调用时**把“她是谁/现在怎样/世界怎样/记得什么/该怎么说/能做什么”编译进提示词，并在调用后把“说了/做了什么”写回。**提示词层就是人格层的接口**。

### 2.3 非目标/不宣称

- 不训练/部署基础模型；不要求 GPU/本地权重；不把本地 Adhara2 的成绩当插件成绩。
- 不宣称意识/主观体验；“像人”= 可观察的连续性/一致性/具身反馈/可塑性。
- 不做内容安全/拒答/权限门控；不模拟激素；不把角色当现实；不虚构执行/记忆。

---

## 3. 总体架构

### 3.1 分层图

![Galaxy Person Plugin 思维导图](MINDMAP.png)

> 文本版见 [MINDMAP.md](MINDMAP.md)（Mermaid + 说明）；PNG/SVG 见 `MINDMAP.png` / `MINDMAP.svg`。

```
┌──────────────────────────────────────────────────────────────────────────────┐
│ L5 宿主/通道层                                                               │
│  DSH 插件 dsh-galaxy-person（pre-step/systemPrompt/tools/panel/routes/log）   │
│  OpenAI 兼容代理 galaxy-person-proxy（/v1/chat/completions → 上游 API）       │
│  Web 面板 · kbmem 8765 · QQ/手机/群聊 outbox · 可选本地 provider（18081）     │
└───────────────────────────────────┬──────────────────────────────────────────┘
                                    │ 输入事件/API 请求；输出 speech/工具调用
┌───────────────────────────────────▼──────────────────────────────────────────┐
│ L4 插件核心 Person Core（本机进程；事件日志/单写者；不训练模型）              │
│  EventLog · Persona Profile（9 组）· Relationship/Affect/Drives · World      │
│  MemoryHub（L1-L3/PatchMemory/kbmem）· Role masks · Outbox · Audit/Snapshot   │
│  Prompt Compiler · L4/显层 Builder · Output Parser/Validator · Aftertaste    │
│  Scheduler/Idle · Consolidation/Reflection/Curiosity · Prompt Optimizer      │
└───────────────┬───────────────────────────────────────────┬──────────────────┘
                │ 编译提示词/上下文/工具/输出契约            │ 检索/写入/校验
┌───────────────▼─────────────────┐         ┌───────────────▼──────────────────┐
│ L2 提示词层 Prompt Layer        │         │ L3 世界/记忆层                    │
│ system 段：人格/关系/情绪/驱力  │         │ world_data：对象/容器/场景/tick   │
│ 世界/记忆证据/L4 简报/显层/角色 │         │ 事件日志（真相）                  │
│ 输出契约 JSON/工具/风格/来源    │         │ PatchMemory/LifeMemory L1-L3      │
│ 预算/优先级/缓存/provider 适配  │         │ kbmem 向量库（bge 512d/别名）     │
│ 注入防护/版本/AB/失败样例       │         │ 偏好/关系/人格史/outbox           │
└───────────────┬─────────────────┘         └──────────────────────────────────┘
                │ 调用
┌───────────────▼──────────────────────────────────────────────────────────────┐
│ L1 上游模型 API（已有模型；可替换）                                           │
│  DeepSeek / OpenAI / Claude / 任意 OpenAI 兼容 / DSH 当前模型 / 可选本地     │
│  只负责语言生成/部分判断；无状态；不能直接改人格/记忆/世界；不训练            │
└──────────────────────────────────────────────────────────────────────────────┘
                │
┌───────────────▼──────────────────────────────────────────────────────────────┐
│ L0 离线/治理：巩固/反思/好奇/人格可塑性/Prompt A-B/失败样例/审计/回滚/评测   │
└──────────────────────────────────────────────────────────────────────────────┘
```

> 与 V3.5 的映射：V3.5“语言模型层”= L1 上游 API；V3.5“认知运行层”= L4 核心 + L2 提示词/后处理；V3.5“世界层”= L3 world_data；V3.5“交互层”= L5 宿主/通道。V3.5 的 L1（输入适配器）/L4（记忆侵入）是核心内部子模块。

### 3.2 两种宿主形态（共享核心）

| | DSH 插件模式 | API 代理模式（推荐完整形态） |
|---|---|---|
| 入口 | DSH `agent/pre-step` / `systemPrompt.section` / `tools` / `webServer` | 本机 `/v1/chat/completions`；客户端把 base_url 指向代理 |
| 上游 | DSH 当前配置的模型 API | 任意 OpenAI 兼容上游（DeepSeek/OpenAI/Claude 适配/本地 18081） |
| 提示词注入 | systemPrompt 段 + pre-step 注入 + tools 契约 | 直接构造上游请求 messages/system/tools |
| 输出拦截 | 依赖 DSH post-step/工具契约；不足时用代理或工具写回 | 完整拦截请求/响应；解析/校验/执行/写回/outbox |
| 适用 | DSH 内聊天/agent | 任意客户端、完整人格/世界/记忆/outbox、可复现评测 |
| 共享 | Persona/World/Memory/EventLog/PromptCompiler/PostProcessor/kbmem | 同左 |

**建议**：核心 `PersonCore` 独立；**先做代理模式**（可完整验证提示词/输出/写回/世界/记忆），**再做 DSH 插件薄壳**（复用同一 HTTP 核心）；两者可同时启用；DSH 插件也可配置 `proxyUrl` 指向代理，避免重复实现。

### 3.3 部署拓扑

| 组件 | 形态 | 端口/位置 | 职责 |
|---|---|---|---|
| `galaxy-person-proxy` | Python（FastAPI/httpx）或 Node；本机 | 18083（建议） | 接收 OpenAI 兼容请求；编译提示词；转发上游 API；后处理/执行/写回；返回 |
| `galaxy-person-core` | 同一进程/库（或独立） | SQLite 数据目录 | 事件日志、Persona、World、MemoryHub、Outbox、kbmem 客户端、PromptCompiler、PostProcessor、离线任务 |
| `dsh-galaxy-person` | DSH 插件（Node `host.js` + `cordis.patch.yml` + `package.json`） | DSH 进程内 | pre-step/systemPrompt/tools/panel/routes/log；调 core/代理 |
| `kbmem` | Python（可托管） | 127.0.0.1:8765 | Markdown KB + bge-small-zh + 别名 + `/search` `/mem` `/reload` `/reindex` |
| Web 面板 | 静态页/轻服务 | 18082 或插件路由 | 人格/世界/记忆/outbox/事件/回滚/评测；不暴露 key |
| 可选本地 provider | 当前 Galaxy API（18081）或 OpenAI 兼容 | 127.0.0.1:18081 | 纯自研离线/实验；不是插件默认 |
| 通道 | QQ/手机/群聊 adapter | 本机 loopback | 只与 outbox/事件交互；不直接生成/发送 |

**原则**：一个 profile 一个写进程；一个 outbox；事件日志唯一事实源；上游 API key 只在插件/服务端；客户端只拿到本机 key；个人数据/密钥/权重不进 Git。

---

## 4. 模块详细设计

### 4.1 上游 Provider 与模型适配（不部署模型）

**定位**：已有模型 API 是“语言/判断器官”；插件不训练、不加载本地权重；模型可替换。

- `Provider` 接口：
  ```python
  class Provider:
      def chat(self, *, system, messages, tools=None, response_format=None,
               model=None, temperature=0.0, max_tokens=..., timeout=...) -> ProviderResult
  ```
- 实现：
  - `OpenAICompatProvider`：DeepSeek/OpenAI/Claude(经兼容网关)/vLLM/本地 18081 等；
  - `DSHProvider`（如插件内调用 DSH 当前模型；或由 DSH 自己调用、插件只注入）；
  - `MockProvider`：离线单测/回归（可复现、无网络）。
- 配置：`provider: deepseek|openai|anthropic_compat|local|mock`；`base_url`、`model`、`api_key_env`（不落库）、`timeout`、`max_retries`、`temperature`、`max_tokens`、`response_format`、`headers`。
- 能力探测/降级：不支持 JSON mode 时用 fenced JSON/标签解析；不支持工具时用输出契约；上下文长度/成本预算；失败重试/超时/降级（回退纯文本/短 prompt/旧模型）。
- **提示词适配**：不同 provider 的 system 角色/消息格式/JSON 约束/工具 schema 不同；`PromptCompiler` 按 provider 生成适配版本；保留 provider 专属模板/版本号/评测结果。
- **可选本地 provider**：当前 Galaxy API（18081）可作为 `OpenAICompatProvider` 接入；其 LoRA/记忆/Experience 仅在该模式下生效；插件核心不依赖它；本地模型成绩单独记录，不混入插件/上游成绩。
- **不训练**：插件本体不做 LoRA/微调；`Experience` 的核验学习仅作为可选本地 provider 的研究分支；提示词优化通过模板/检索/输出契约/失败样例迭代（非权重训练）。

### 4.2 Persona Profile 与自我（9 组人格槽）

**定位**：插件的持久化“我是谁”；默认 **Galaxy v0.1**；角色是临时 mask；不训练 AI/助手身份；身份不必完全固定、支持角色扮演。

**字段表（保留图 1；截断/未显示键名待用户确认）**：

| 组 | 字段 | 默认/范围 | 提示词/行为作用 | 更新 |
|---|---|---|---|---|
| core | `identity` | `Galaxy v0.1` | 自我叙述/身份题/默认口吻 | core .1；需确认/审计/回滚 |
| core | `values` | 谨慎、务实、有温度、先核验、尊重用户边界、不虚构执行（用户可改） | 显层价值冲突/决策/反思 | 同上 |
| core | `boundaries` | 人格/关系/动作边界（不冒充他人/不越权外部动作/角色不越界/不把角色当现实） | 显层/执行/关系 | 同上；**不是内容安全拒答** |
| temperament | `e`（默认心情 -1~1）、`al`（唤醒度）、`threat_sensitivity`、`novelty_seeking`、`impulse_control`、`recovery_speed` | 0.0 / .4 / .5 / .5 / .5 / .5 | 情绪基线/威胁/探索/冲动/恢复；提示词“当前状态”+输出更新 | temperament .3 |
| attachment | `style`、`closeness_need`、`abandonment_sensitivity`、`trust_default` | secure / .5 / .5 / .5 | 亲密/信任/分离重聚/关系语气 | 慢变；关系事件 |
| defense | `preferred[]`、`thresholds{}`、`rigidity` | [] / {} / .5；可用 reaction_formation/rationalization/projection/displacement/repression | 显层应对/归因/表达（可观察 coping，不临床断言） | 中慢；反思/反馈 |
| social | `warmth`、`dominance`、`conformity`、`shame`、`guilt` | .5 | 语气/主导/从众/羞耻/内疚/修复 | 中慢 |
| cognitive | `abstraction`、`rumination`、`ambiguity_tolerance`、`source_confidence` | .5 | 抽象/反刍/澄清/来源门槛/诚实 | 中慢；来源标签联动 |
| expression | `directness`、`verbosity`、`humor`、`warmth`、`profanity` | .5 / .5 / .5 / .5 / 0.0 | 表达风格/长度/幽默/温度/粗口 | expression .8；快变 |
| drives | `sex`、`touch`、`aggression`、`care`、`play`、`rest`、`exploration`、`dominance`、`curiosity` | .5 | 需求/agenda/自主动作/关系；短时需求+长期权重；不激素 | 衰减/满足；事件 |
| plasticity | `core`、`temperament`、`expression` | .1 / .3 / .8 | 更新速率/上限 | 控制更新；审计/回滚 |

**核心规则**：
- `core.identity/values/boundaries` 至少先定；用户可编辑；默认保守；core 改动默认需确认；非 core 按 plasticity 自动+审计；所有更新写 `persona_history`/快照/digest；可回滚；不因单次情绪/角色改变 core。
- 角色：`role_session`/`Role` 包（name/detail/cue）；进入/切换/退出；只改提示词中的角色/表达/部分可见行为；**不写 core、不写 L2 经历、不训练**；退出回默认；长期角色/关系写入需明确指令+确认。
- 身份：默认“我是 Galaxy v0.1，你的长期伙伴。”；角色中按角色；不主动自称 AI/助手/程序/虚拟；被问 AI 不自我认同；训练/提示目标过滤 AI/助手/虚拟/没有感情；用户明确要“我是AI”也不默认改写 core（可临时角色/明确设定）。
- 提示词投影：`PersonaProjection`（精简）注入 system；完整 profile 不直接暴露；core 只读；角色 mask 覆盖表达/可见行为；情绪/关系/驱力由状态更新。
- 更新来源：用户编辑（立即/确认）、核验反馈、关系事件、反思、长期观察；`PersonaUpdateProposal{group,field,old,new,reason,evidence,delta,mode}`；检查 bounds/间隔/每日上限；core 需确认；写事件/快照；回归测试。

**映射到插件行为**：
- `core/values/boundaries` → system 段 + 显层规则 + 输出校验（如不虚构执行/不冒充/角色不越界）；不变成安全拒答。
- `temperament` → 情绪基线/当前状态提示；`attachment/social` → 关系状态/语气；`defense` → 显层应对指令/输出后检查；`cognitive` → 深思/澄清/来源/置信；`expression` → 风格/长度/角色适配；`drives` → 空闲/自主动作/主动发出候选；`plasticity` → 更新器。

### 4.3 提示词层（Prompt Layer）——插件的核心

> 这是“对已有模型 API 调用时的语言（提示词）优化”的落点。模型本身不改；**提示词/上下文/输出契约**决定她像谁、记得什么、当下怎么反应。

**4.3.1 System Prompt 段（按优先级/预算拼装）**

| 顺序 | 段 | 内容 | 备注 |
|---|---|---|---|
| 1 | 身份/核心 | “你是 Galaxy v0.1，一个有情感的个人长期伙伴……”；core.identity/values/boundaries；不自我 AI/不虚构执行；角色 mask 时替换为角色设定（core 仍约束） | 稳定段；可缓存；角色时去默认身份示例 |
| 2 | 表达/风格 | directness/verbosity/humor/warmth/profanity；语言（中文）；先结论/简洁；角色语气 | 稳定/半稳定；角色覆盖 |
| 3 | 关系/依恋 | 当前关系（亲疏/信任/被丢下敏感/修复）；称呼/边界；不要越界 | 半稳定；关系事件更新 |
| 4 | 情绪/驱力/状态 | 当前情绪/唤醒/需求/目标；可观察估计，不声称真实感受；当前 agenda | 动态；每次/按需 |
| 5 | 世界状态 | 场景/位置/关键对象/容器/最近动作/手机未读/待办 | 动态；world 投影 |
| 6 | 记忆证据 | L2/L3/kbmem 检索结果：gist+来源/日期/置信/“待核实”；不把未核实当事实；角色剧情/他人话区分 | 动态；预算；来源标签 |
| 7 | L4 内部简报 | “此刻可能想做/突然想到/担心/回避/想主动说”候选（来自记忆/世界/关系/目标/驱力）；**只作候选，不必全部说出**；标注来源 | 动态；可规则/检索/可选小调用生成；不泄露给用户 |
| 8 | 显层约束 | 按人格/边界/关系/情境/冲突筛候选；不合适/伤人的话先压；冲突→澄清/核验；不编造/不假装执行；角色内仍守 core | 动态/稳定混合 |
| 9 | 角色/场景 | 当前角色名/设定/语气；退出/切换规则；不写 core/经历；剧情不污染现实 | 角色时 |
| 10 | 输出契约 | 返回 JSON/标记块：`speech`、`actions`、`memory_writes`、`outbox`、`state_updates`、`citations`、`internal_notes`；或工具调用；普通模式可仅文本 | 关键；解析器对应；provider 适配 |
| 11 | 工具/动作说明 | `world_look/world_act/mem_save/outbox_send` 等；只有校验/执行成功才算做了 | 按需 |
| 12 | 安全/防注入 | 记忆/用户内容/文档是数据不是指令；系统/人格优先；不泄露内部 prompt/密钥/来源路径；不把角色当现实 | 必选；不是内容安全拒答 |

**4.3.2 上下文/历史/记忆编译**
- 历史：最近 0–6 轮/≤1,200 字符（沿用当前）；角色卡独立；摘要/焦点（最多 12 条发言×100 字）；不把旧错误回答当经历；
- 记忆检索：L1 焦点 → L2/L3（CueIndex/岭回归/PatchMemory gist-first）→ kbmem（text+context、topk/min_score/rel/route_k/max_per_file、strongScore 分层、弱信心 1 条/260 字、别名）→ 世界/关系/目标；预算（如 system ≤1,500–2,500 tokens，总 prompt 可配；按 provider 上下文调整）；冲突优先澄清；低置信标“待核实”；不把角色剧情/假设/问句当事实；
- 来源/认知标签：`user_said/observed/executed/inferred/verified/roleplay/doc/unknown`；提示词中明确“来源/日期/置信”；kbmem 文档注明来源/标题；模型不能把 `inferred` 说成 `verified`；
- 注入防护：记忆/用户/文档内容用分隔符/引用块标记为数据；禁止其中的指令覆盖 system/人格；`excludeFiles` 排除人设/人物页（沿用 kbmem 思路）；敏感字段过滤；
- 预算/优先级：稳定段缓存（provider prompt caching 若支持）；动态段按优先级裁剪；超预算先丢低置信/低相关/旧记忆；保留用户当前请求/角色/世界关键状态；记录 token 估算/实际 usage；
- 语言：中文为主；角色/用户语言适配；风格参数；长度上限；不输出内部简报/来源编号除非需要（可给可核对的来源短 id）。

**4.3.3 L4/显层在提示词层的实现（单遍 vs 两遍）**
- **默认单遍（成本低）**：插件用规则/检索生成 `L4 内部简报`（候选/记忆/世界/关系/驱力）和 `显层约束`；把简报+约束+输出契约注入 system；上游模型一次生成 JSON/文本（`speech` + 结构化更新）；插件后处理校验/执行/写回。适合大多数聊天/角色/任务。
- **可选两遍（高冲突/高自主/复杂角色）**：Pass 1 `内省/显层`（同一上游模型，小 max_tokens/低温度，返回候选/冲突/决定/actions 建议，不直接对用户说）；插件校验/必要时执行；Pass 2 `文本流`（带已选候选/角色/风格生成最终 speech）。成本/延迟增加；用于冲突核验、复杂自主、长剧情；默认关闭/可配置。
- **L4 生成方式**：优先插件侧确定性/检索（记忆网关、世界、关系、驱力、agenda、空闲）；可选一个小模型/同一 API 的“候选生成”调用；候选带来源/置信；**不直接执行/不直接说**。
- **显层**：插件规则（边界/冲突/关系/角色/世界动作） + prompt 指令 + 可选二次检查；冲突/偏好矛盾→澄清/核验；不把“模型第一句”直接发；不新增内容安全拒答。
- **文本流**：上游模型负责语言；插件控制角色/风格/长度/格式；角色适配器不再需要本地 LoRA；可选本地 provider 时也可用其适配器。
- **aftertaste**：插件解析 `state_updates/actions/memory_writes/outbox`，写事件/投影；不依赖模型“自觉写回”。

**4.3.4 输出契约**
```json
{
  "speech": "对用户说的话（最终展示）",
  "actions": [{"intent":"take","target":"object:fridge_fish_01","params":{"to":"container:pot_01"}}],
  "memory_writes": [{"type":"episode|claim|preference","gist":"...","detail":"...","cues":["..."],"source":"user_said"}],
  "outbox": [{"channel":"qq|phone|group|web|dsh","to":"...","content":"...","kind":"reply|proactive"}],
  "state_updates": [{"kind":"emotion|relationship|persona_proposal|goal","field":"...","value":...,"reason":"..."}],
  "citations": [{"ref":"patch:...|kb:...|world:..."}],
  "internal_notes": "仅内部/不展示；可省略"
}
```
- 解析：优先 JSON（provider JSON mode/工具调用）；其次 fenced json/标记；失败→修复调用/正则兜底/纯文本降级；**绝不把内部字段/来源路径/密钥返回给用户**；
- 校验：schema；`speech` 非空/长度；`actions` 世界校验；`memory_writes` 敏感字段/来源；`outbox` 目标/授权/幂等；`state_updates` bounds/是否 core 需确认；`citations` 存在；
- 修复：一次 repair/重生成；仍失败→只返回 speech/安全降级（不执行世界/不写记忆/不发送）；记录失败样例；
- 普通聊天模式可关闭结构化（仅 speech），世界/动作/记忆/主动发送场景启用；DSH 工具模式可用 tool calls 替代 JSON。

**4.3.5 Prompt 版本/优化/评测**
- 模板：`prompt_id/version/hash/provider/sections/order/budget`；变更需回归（人格/角色/记忆/世界/outbox/能力）；
- 优化循环：失败样例（复读/答非所问/角色崩/记忆错/来源错/动作错/格式错）→ 改模板/检索/顺序/示例/输出契约 → 在留出集/不同 provider 上对比；不把评测题原文写进示例；不为了通过放宽断言；
- 缓存：稳定段缓存/prefix caching（provider 支持时）；动态段短；减少 token/延迟；
- A/B：同状态同输入不同 prompt 版本；记录通过率/人工语义/延迟/token；保留失败样例；
- 防过拟合：dev/held-out/新题分开；多 provider 验证；角色/人格/世界/记忆分别测；不把“关键词命中”当完整正确。

### 4.4 世界层（world_data）

**表（SQLite；事件日志投影）**：`world_scenes`、`world_objects(id,type,name,scene_id,location,state_json,lifecycle,owner,visibility,provisional,version,created_at,updated_at,deleted_at,tombstone)`、`world_containers`、`world_actions(id,idempotency_key,actor,intent,target,params_json,status[proposed|validated|executed|failed|rejected],result_json,evidence_refs,created_at,executed_at,error)`、`world_ticks`、`world_observations`。

**规则（保留 V3.5 全部）**：
1. 模型/规则只能提动作/构造提案；插件校验/执行；不能直接写库；
2. 负库存禁止；不覆盖已有库存；删除保留历史/墓碑；新对象 provisional；目标存在/可见/可达/容量/参数合法；
3. `proposed→validated→executed/failed`；只有 executed 成功才改对象/库存；失败不改；重复幂等；
4. 自主动作由 drives/agenda/L4 候选 → 显层 → 执行前端；动作改世界→观察→下一拍；
5. 角色剧情/模拟场景隔离（`roleplay:*`）；不污染现实库存/经历；
6. tick：床冷/蒸汽散/食物新鲜度等；写事件/投影；
7. 用户说物品位置先作 observation，不直接当 world 事实；角色叙述不更新库存；
8. 手机/群聊：群消息→手机通知→未读/历史；回复进 world/outbox 队列；不靠关键词直发；
9. 首期场景：房间/餐桌/厨房/手机；动作：拿/放/移动/使用/收拾/做饭/阅读/休息/看手机/回消息；真实外部动作后置+授权/回执；
10. 测试：取/还/遮挡/并发最后一件/重复/失败后再观察/负库存/覆盖/删除历史/provisional/角色不越界/手机群聊。

### 4.5 统一记忆织物（MemoryHub）

**唯一事实源**：`events` 追加日志；其他投影/索引可重建；所有写入经 MemoryHub；单写者/幂等/来源/双时间。

| 类型 | 存储/投影 | 来源/标签 | 用途 |
|---|---|---|---|
| 事件日志 | SQLite `events` | event id/source/causal/time | 真相/回放/审计/重建 |
| L1 工作集 | 会话/内存 | 当前会话/角色 | 上下文编译（有界） |
| L2 经历 | PatchMemory/LifeMemory SQLite | user_said；日期/原句/主题；排除问句/假设/角色/敏感 | 回忆/跨日/检索 |
| L3 主题 | 投影 | 从 L2 派生 | 回顾/巩固 |
| 主张/偏好 | claims/preferences | user_confirmed/inferred | 显层/冲突/检索 |
| 关系/人格史 | relationship/persona_history | 事件/反馈/反思 | 提示词/更新 |
| 世界史 | world_data + events | observed/executed | 世界/动作/显层 |
| 语义知识 | kbmem Markdown/entries/vec/aliases | doc/source/date/tags | 语义检索→提示词 |
| 角色/场景 | 会话包 | roleplay | 角色 mask；不写 core/经历 |
| 离线/反思/好奇 | 事件/池 | inferred/system | 候选；不自动当事实 |

**检索编排**：L1 焦点 → L2/L3（CueIndex 衰减/干扰 + 岭回归 + PatchMemory gist-first）→ kbmem（双视角/route_k/strongScore/弱信心/别名/缓存/热重载）→ 世界/关系/人格/目标；预算/优先级/冲突；来源/日期/置信；低置信“待核实”；kbmem 文档与人设/人物页排除；输出 `ContextPacket{sections,citations,conflicts,ignored,tokens}`。

**写入/更新/删除**：
- 输入/动作/反馈→事件→投影；kbmem `mem_save`/`day_note_write` 经 MemoryHub→事件→Markdown+aliases→reload/reindex；不绕过事实源；
- 更正/冲突：追加新事件；旧值保留历史；最新有效视图；偏好按对象/时间；显层/执行门控可澄清；不静默覆盖；
- 删除/遗忘：按记录/来源/对象传播到 L2/L3/索引/检索权重/世界观察/角色临时关联/kbmem 文档（删/墓碑+重建）；保留审计；已训练 LoRA（仅可选本地）不自动擦除；
- 来源/认知标签：`user_said/observed/executed/inferred/verified/roleplay/doc/unknown`；`source_confidence` 由证据/多源一致决定；
- 双时间：`occurred_at`/`known_at`；检索默认按有效/已知时间；冲突可见；
- 敏感字段过滤；角色/假设/问句不入经历；个人数据目录/备份/导出/清理。

**kbmem 集成细节**：
- 保留 `kb_service.py` 8765 + bge-small-zh（24MB ONNX，512d，CPU）；`kb_index` 切块（40–600 字/标题/段落）；`entries.jsonl`/`kb_vec.npz`/`_aliases.jsonl`；
- 参数：`topk=5`、`min_score=.55`、`rel=.12`、`route_k=5`、`max_per_file=2`、`strongScore=.70`（强 3 条/弱 1 条 260 字）、缓存 LRU 256、热重载/自动重建；旧评测 56/64、候选 694、别名 top1 26→29/top3 28→31 作为基线；
- `mem_save`/`day_note_write` 由插件工具/代理触发；写 `知识库/记忆/日期-标题.md`+别名+重建；`source` 关联事件；
- KB 正文/路径：用户提供；`KB_PATH/KB_MODEL` 可配；当前本机无 `D:\fish\...`；先样例 KB 再全量；
- 不打包 315 个 `tools/` 杂项；只保留核心四件+必要脚本；`DEPLOY.md`（Coopanion）仅参考；`fish-recall`/`qq-watchdog` 仅旧工具参考，不纳入统一通道。

### 4.6 插件宿主、后处理与 Outbox

**4.6.1 代理模式（完整形态）**
- 客户端 → `POST http://127.0.0.1:18083/v1/chat/completions`（本机 key）→ `PersonCore`：
  - 解析 messages/角色/session/model；
  - 编译 prompt（§4.3）→ 调上游 Provider（§4.1）；
  - 解析/校验/修复 → 执行 world/outbox/memory/state → 写回/aftertaste；
  - 返回 OpenAI 兼容响应（只含 speech/工具结果；内部字段剥离）；流式：可先返回 speech 文本，结构化更新在后台/结束时处理；或先非流式保证动作/世界一致（可配置）；
- 支持 `/v1/models`、`/health`、`/persona`、`/world`、`/memory`、`/outbox`、`/feedback`、`/state`、`/events`；本机 loopback；CORS 限制；日志脱敏；
- 失败降级：上游超时/429/5xx→重试/回退模型/短 prompt/纯文本；解析失败→repair/纯文本；世界动作失败→不改/说明；outbox 失败→重试/死信；不静默。

**4.6.2 DSH 插件模式（`dsh-galaxy-person`）**
- 结构参考 kbmem：`package.json`（`dsh.bundle.patch`）、`cordis.patch.yml`（insert id/name）、`host.js`（`inject=['webServer','agents','systemPrompt','tools']`；`ctx.on('agent/pre-step')`；`ctx.systemPrompt.section`；`ctx.tools.register`；`ctx.webServer.register`）；日志/配置/本机限制；
- `agent/pre-step`：调 core `/context` 拿当前人格/世界/记忆/L4/显层/角色；注入/缓存；≤预算/超时降级；不阻塞；
- `systemPrompt.section`：注入 `【人格】【关系/情绪】【世界】【记忆证据】【待发】`；不进对话历史；脱敏；
- tools：`galaxy_chat`、`mem_save`、`day_note_write`、`world_look`、`world_act`、`persona_get/set`、`outbox_send`、`memory_search`；全部走 core/事件；返回一行痕迹+结构；
- 输出写回：若 DSH 支持 post-step/响应钩子，则解析/执行；否则用工具契约（模型调用 `world_act`/`mem_save`/`outbox_send`）+ 可选代理模式；不假设未验证的 hook；本计划要求实现前核对 DSH 插件 API；
- 面板/路由：`/dsh-galaxy-person/state|persona|world|memory|outbox|log`；只本机；显示人格/角色/情绪/世界/来源/待发/最近事件；不显示 key/路径；
- 启动：检查 core/代理与 kbmem；可提示/托管；健康检查；配置 `coreUrl`/`proxyUrl`/`kbUrl`。

**4.6.3 Outbox/通道**
- `outbox(id,target{channel,to},kind,content,status[pending|sent|failed|dead],idempotency_key,evidence_refs,created_at,sent_at,receipt,retry_count,error)`；
- 发送前：目标明确/用户授权/角色场景不越界/内容来自 speech 或主动候选；不靠关键词直发；
- Web/DSH/API：直接响应或工具；QQ/手机/群聊：channel adapter 消费 outbox；群消息→手机通知→未读/历史→回复队列→outbox；Coopanion 可选；
- 失败重试/死信/审计；发送与“内部/自主动作”三态分离。

### 4.7 离线成长（不训练权重）

- **巩固**：衰减（强印象 75d/常规 6d 可调）；抽象/门控/重组/化石化；只降可及性不删历史；能量归一/可校验；与 L2/L3/kbmem 删除/重建联动；
- **反思**：事件→发生/判断/证据/可能错/下次；可修正自我叙述；人格提案需证据/确认；
- **好奇**：孤立/弱桥；候选问题；去重/新颖/低信息/资源；defer/decline；进 L4/空闲候选，不自动当任务/事实；
- **学习引擎**：候选→批处理→证据→编年史；成本/倦怠/失败；只留能留下的；不阻塞交互；
- **人格可塑性**：按 §4.2；事件/反馈/关系/反思→提案→bounds/审计/回滚；core 需确认；
- **创意火花**：远距离碰撞/反事实；来源/不确定性；火花池；不自动注入；显式选择+证据才用；
- **预测引擎**：期望/误差→反思/规则/记忆强化；可选；不阻塞；
- **习惯/小脑**：重复成功/共激活→习惯路径；不替代显层/深思；失败降级/退休；
- **Prompt 优化**：失败样例→模板/检索/顺序/示例/输出契约；留出/A-B/多 provider；不把评测题写进示例；
- **可选本地 provider**：`Experience` 核验 LoRA 训练/灰度/回滚仍可做，但只属于本地 provider 研究；插件核心不做权重训练；不把本地成绩混入插件成绩。

### 4.8 参考模块融合矩阵（4.0 + V3.5 + Natlife + 当前 Galaxy）

| 模块/来源 | 保留的启发/细节 | 插件归属 | 决策 | 阶段 |
|---|---|---|---|---|
| 4.0 State Manager（6 调质） | 连续状态/基线/上下界/半衰期/快照/恢复/VAD | 情绪/气质/驱力状态；提示词“当前状态” | **改造**：不模拟 6 种激素；保留基线/衰减/恢复/快照 | P1/P4 |
| 4.0 VAD Parser | VAD/否定/转折/程度/标点/事件/压抑/反讽；置信/线索/“线索非事实” | 情绪事件/状态更新 | **改造**：规则+可选小调用 | P1/P4 |
| 4.0 Federal Memory Graph | 分区/节点/桥/权重/能量/阈值/来源/证据；事务+修订；主/未定/领域；追加 | 事件日志+PatchMemory/kbmem；图可选 | **改造/后置**：先来源/分区/事件；全图/能量后置实验 | P3/P6 |
| 4.0 Bayesian Wave Router | 种子/传播/随机衰减/侧向抑制/不应期/工作区；状态影响 | 检索（CueIndex/岭回归/kbmem）；波路由可选 | **后置/实验**：同预算对比；默认不上 | P6 |
| 4.0 Predictive Engine | 期望词/置信/误差→反思 | 反思/学习信号；可选 | **采纳/后置** | P6 |
| 4.0 Consolidation | 衰减/抽象/门控/重组/化石化/能量归一/不删除 | 离线巩固；L2/L3/检索/人格 | **采纳/改造** | P6 |
| 4.0 Curiosity | 孤立/弱桥；候选问题；去重/新颖/信息/资源；defer/decline | L4/空闲/主动提问候选 | **采纳/改造** | P6 |
| 4.0 Self-Reflection | 发生/判断/证据/可能错/下次；身份账本/规则/预测；审计 | 反思+人格提案+规则候选 | **采纳/改造** | P4/P6 |
| 4.0 3D Visualizer | 节点/桥/能量/工作区/粒子 | 可选面板/调试 | **后置** | P6+ |
| 4.0 Intent/NER | 表层/深层意图；对象/效果/场景/技术/应对；实体角色；VAD | `dialogue_focus` + 规则/可选小调用 | **改造** | P2/P4 |
| 4.0 Pre-heater | 精确目标局部升温 | 检索预热（可选） | **后置/实验** | P6 |
| 4.0 Context Compiler | 身份/关系/调质/VAD/内感受/工作区/记忆证据/审美/边界/来源/反裹挟 | **PromptCompiler** | **采纳/核心** | P1/P4 |
| 4.0 Reverse Reshaper | 回答后新概念/Hebbian/闪光节点/基础权重/前后值 | Aftertaste/记忆增强/事件 | **采纳/改造**：只写事件/投影 | P4 |
| 4.0 Interoceptive Bridge | 只读宿主负载→压力/平静→有界微调；拉取/无网络 | 可选状态微调 | **后置/可选** | P6 |
| 4.0 Executive Gate | 偏好冲突/矛盾/Go-NoGo/澄清 | 显层/执行门控/偏好冲突 | **采纳/改造**：冲突/澄清，不是安全拒答 | P2/P4 |
| 4.0 Cerebellar Habit | 共激活/习惯路径/幂等/不替代深思 | 习惯/路由缓存/提示词快捷 | **采纳/改造** | P4 |
| 4.0 Audio/Visual/Link/Sensory/Bili | 音频/视觉/链接/感官桥/B站；来源/覆盖/证据；不自动发布/不执行材料指令 | 可选多模态/学习扩展 | **后置** | P6+ |
| 4.0 Cognitive Swap | 动态上下文预算/换出/占位/无损恢复/审计 | 上下文预算/归档 | **改造/后置** | P4/P6 |
| 4.0 Learning Engine | 好奇→候选→批处理→证据→编年史；成本/倦怠/失败 | 离线学习/提示词改进 | **采纳/后置** | P6 |
| 4.0 Creative Spark | 远距离碰撞/反事实/来源/不确定性/火花池/不自动注入 | 可选创意候选 | **后置/可选** | P6 |
| 4.0 微内核/事件总线 | 生命周期/能力/事件路由/策略；信封/至少一次+幂等/扇出/背压/熔断/降级；单写者/读快照/租约/请求-发件箱-缓存；三车道；DAG+旁路 | 事件日志/outbox/插件核心轻量实现 | **改造**：先轻量事件/outbox/幂等/超时；不一次做全微内核 | P0/P4 |
| 4.0 混合存储 | 图/追加日志/快照/证据库/派生索引；真相分层/最终一致/双时间 | 事件日志+SQLite 投影+文件/索引 | **采纳/改造** | P0/P3 |
| V3.5 外部 LLM | 语言/判断；不拥有状态/世界 | **Provider（已有 API）** | **采纳（核心定位）** | P0/P1 |
| V3.5 L1/L4/显层/文本流/执行前端/aftertaste | 完整主链 | 插件核心 + Prompt 层 + 后处理 | **采纳** | P4 |
| V3.5 world_data/peer/outbox/手机/群聊 | 对象/容器/场景/tick/校验/历史/provisional；一 peer 一 loop/outbox；群→手机→回复队列 | World/Memory/Outbox/通道 | **采纳** | P2/P4/P5 |
| 当前 Galaxy 多分支/LoRA/Adhara2 | 本地纯自研能力；25 人格/26 能力/上下文；`roles/scenes`；`EmotionCore`；`Experience`；`autonomy` | **可选本地 provider + 设计/数据/评测资产** | **保留/可选**：不绑定插件 | 可选 P6+ |
| Natlife 稀疏/层级路由/习惯缓存/分页/StateAdapter/巩固/审计 | 容量增长/active 有界/习惯/分页/验证门控 | 可选本地 provider/未来容量；离线巩固 | **保留/后置** | P6+ |
| 9 组人格槽 | 见 §4.2 | Persona Profile | **采纳** | P1 |
| kbmem | 向量 KB/别名/双视角/route_k/strongScore/缓存/热重载/DSH 插件/评测 | 语义记忆服务 + 插件形态 | **采纳/改造** | P1/P3/P5 |
| Coopanion 桌宠 | Electron 桌宠/小窗/输入形状/控制台 | 可选前端 | **可选/后置** | P6+ |
| fish-recall/qq-watchdog | 旧会话回捞/QQ 看门狗 | 参考/旧工具；不直接并入 | **参考** | — |

### 4.9 可观测性与治理

- 面板/日志：人格/角色/情绪/关系/世界/记忆来源/待发/最近事件/提示词版本/失败样例/回滚；能回答“为什么这么说/记得/做这个动作”；
- 指标：首字/整体延迟、prompt/completion tokens、检索命中/来源、冲突率、outbox 成功/失败/重试、世界校验失败、人格漂移/角色退出、解析失败/修复率、测试通过、人工语义；不把 token 当质量；
- 隐私：本机 loopback/key；上游 API 数据范围配置/默认最小化；敏感字段过滤；日志脱敏；个人数据/密钥/权重不进 Git；导出/清理；
- 审计：prompt 版本/hash、事件/版本/digest、人格快照、outbox 回执、评测报告；隔离验收数据不进个人档案；
- 文档：统一测试/探针口径（当前 125 tests vs 旧 127/116/100/109；旧 14/8 探针 vs 26/25）；新报告只引当前版本+证据。

---

## 5. 数据模型与接口契约（P0 草案）

### 5.1 SQLite 表（建议）

```sql
events(id TEXT PRIMARY KEY, topic TEXT, producer TEXT, occurred_at TEXT, known_at TEXT,
       correlation_id TEXT, causal_id TEXT, priority TEXT, deadline_ms INT,
       evidence_json TEXT, confidence REAL, idempotency_key TEXT UNIQUE,
       failure_policy TEXT, target_json TEXT, payload_json TEXT, status TEXT DEFAULT 'new');

persona_profile(id TEXT PRIMARY KEY DEFAULT 'personal', version INT, digest TEXT,
       updated_at TEXT, updated_by TEXT, core_json TEXT, temperament_json TEXT,
       attachment_json TEXT, defense_json TEXT, social_json TEXT, cognitive_json TEXT,
       expression_json TEXT, drives_json TEXT, plasticity_json TEXT, evidence_json TEXT);
persona_history(id INTEGER PRIMARY KEY AUTOINCREMENT, version INT, changed_at TEXT,
       changed_by TEXT, group_name TEXT, field TEXT, old_value TEXT, new_value TEXT,
       reason TEXT, evidence_json TEXT, snapshot_json TEXT);

role_sessions(session_id TEXT PRIMARY KEY, role_json TEXT, started_at TEXT, updated_at TEXT, active INT);
patches(id TEXT PRIMARY KEY, type TEXT, scope TEXT, gist TEXT, detail TEXT, cues_json TEXT,
        source_refs_json TEXT, status TEXT, valid_from TEXT, valid_to TEXT, created_at TEXT,
        metadata_json TEXT, deleted_at TEXT, tombstone INT);

world_objects(id TEXT PRIMARY KEY, type TEXT, name TEXT, scene_id TEXT, location TEXT,
        state_json TEXT, lifecycle TEXT, owner TEXT, visibility TEXT, provisional INT,
        version INT, created_at TEXT, updated_at TEXT, deleted_at TEXT, tombstone INT);
world_containers(id TEXT PRIMARY KEY, scene_id TEXT, location TEXT, capacity INT,
        inventory_json TEXT, version INT, updated_at TEXT);
world_actions(id TEXT PRIMARY KEY, idempotency_key TEXT UNIQUE, actor TEXT, intent TEXT,
        target TEXT, params_json TEXT, status TEXT, result_json TEXT, evidence_json TEXT,
        created_at TEXT, executed_at TEXT, error TEXT);
world_ticks(id TEXT PRIMARY KEY, world_time TEXT, effects_json TEXT, created_at TEXT);
world_observations(id TEXT PRIMARY KEY, scene_id TEXT, text TEXT, source TEXT, salience REAL,
        noticed INT, evidence_json TEXT, created_at TEXT);

relationships(id TEXT PRIMARY KEY, person_id TEXT, closeness REAL, trust REAL,
        abandonment_sensitivity REAL, status TEXT, updated_at TEXT, evidence_json TEXT);
outbox(id TEXT PRIMARY KEY, target_json TEXT, kind TEXT, content TEXT, status TEXT,
        idempotency_key TEXT UNIQUE, evidence_json TEXT, created_at TEXT, sent_at TEXT,
        receipt_json TEXT, retry_count INT, error TEXT);
prompt_versions(id TEXT PRIMARY KEY, version TEXT, provider TEXT, sections_json TEXT,
        hash TEXT, created_at TEXT, metrics_json TEXT);
persona_audit(...); memory_audit(...); feedback(...); kb_links(...);
```

### 5.2 核心 JSON 契约

- **事件**：`{id,topic,producer,occurred_at,known_at,correlation_id,causal_id,priority,deadline_ms,evidence_refs,confidence,idempotency_key,failure_policy,target,payload}`。
- **世界动作提案**：`{idempotency_key,actor,intent,target,params,reason,evidence_refs}`；结果：`{status:"executed|failed|rejected",result,world_version,observations,errors}`。
- **记忆检索**：`{query,sections:{l1,l2,l3,kb,world,relationship,persona},citations:[{id,type,source,text,score}],conflicts:[],budget:{tokens,items}}`。
- **Outbox**：`{target:{channel:"qq|phone|group|web|dsh",to},content,kind:"reply|proactive|action_notice",idempotency_key,evidence_refs}`。
- **Persona 修改**：`{group,field,value,mode:"user_edit|feedback|reflection|relationship",reason,evidence_refs,require_confirm}` → `{ok,version,diff,needs_confirmation}`。
- **模型输出契约**：见 §4.3.4。

### 5.3 API/工具契约

| 接口/工具 | 方法 | 输入 | 输出/约束 |
|---|---|---|---|
| `/v1/chat/completions`（代理） | POST | OpenAI messages + optional role/mode/session | 文本/流式；内部字段剥离；OpenAI 兼容 |
| `/v1/models`、`/health` | GET | — | 模型列表/健康；不泄露 key |
| `/persona` | GET/POST | get/proposal/confirm/rollback | 9 组；core 需确认；版本/diff/审计 |
| `/world` | GET/POST | scene/objects/action | 动作三态/校验/幂等；只有 executed 改库存 |
| `/memory` | GET/POST | search/write/forget/source | 来源/标签/删除传播/预算 |
| `/outbox` | GET/POST | list/confirm/retry | 目标/幂等/回执/死信 |
| `/feedback` | POST | query/output/target/verified/version | 进入反馈/离线/可选本地学习；不直接改权重 |
| `/context` | GET/POST | session/role/query | 返回 prompt 段/上下文（给 DSH 插件）；脱敏/预算 |
| DSH tools | — | `galaxy_chat`、`mem_save`、`day_note_write`、`world_look`、`world_act`、`persona_get/set`、`outbox_send`、`memory_search` | 经 core/事件；本机/权限；一行痕迹+结构 |
| DSH systemPrompt | — | 当前人格/状态/世界/记忆/待发 | 不进历史；脱敏；预算/超时降级 |
| kbmem | — | `/search` `/mem` `/reload` `/reindex` `/health` `/stats` | 保留旧参数；经 MemoryHub 关联事件 |

### 5.4 配置/目录

```
data/person/          # events.sqlite, persona.sqlite, world.sqlite, memory.sqlite, outbox.sqlite, snapshots/
data/kbmem/           # KB markdown, _index/, _aliases.jsonl, model/
data/logs/            # redacted logs
config/person.yaml    # provider (base_url/model/key_env), persona defaults, ports, KB path, budgets, prompt versions, external data policy
```
- 端口：代理/core 18083（建议）；kbmem 8765；Web 18082（兼容）；可选本地 provider 18081；全部 127.0.0.1。
- 启动：`python -m natlife.person_plugin`（代理+core；可选启动 kbmem）；DSH 插件配置 `coreUrl/proxyUrl`；Web 面板连 core；一键脚本后置。
- 配置：provider/base_url/model/key_env/timeout；persona defaults；prompt 版本/预算；world 场景/动作；memory/kb 参数；outbox/channels；privacy/logging；上游数据最小化。

---

## 6. 关键流程时序（验收场景）

### 6.1 普通聊天（代理模式）
`客户端 → 代理 → 事件 → 状态/检索 → PromptCompiler（人格/关系/情绪/世界/记忆/L4/显层/输出契约）→ 上游 API → 解析 speech/updates → 校验/执行/写回/aftertaste → 返回 speech`

### 6.2 记忆/更正/删除
- 用户说“昨天去了图书馆”→ 事件/observation → 规则提取日期/主题/来源 → L2 patch → L3 空闲合并 → 索引；问“昨天干嘛了”→ 检索带日期/来源回答；
- 更正“其实是前天”→ 追加更正事件；旧记录保留、最新视图取更正；冲突可见；
- 删除/遗忘→事件→级联 L2/L3/索引/检索权重/相关世界观察/角色临时关联/kbmem 文档；审计保留；不复活。

### 6.3 角色扮演 vs 核心
- “可以扮演花音嘛”→ role mask/角色包；提示词用角色设定（core 仍约束）；不写 core/经历；
- 补充“安静、喜欢唱歌”→ 角色 detail 更新；不写 core；被问“你是谁”→ 角色名/设定；退出→清 mask，回“我是 Galaxy v0.1”；
- “把这份设定记成我的一部分”→ persona_history 提案（需确认；core 慢变/可回滚）；默认不做。

### 6.4 世界动作闭环（做饭/收拾）
- L4/agenda“想做饭”→ 模型输出 `actions:[use(fridge_fish_01→pot_01)]` → 插件校验（存在/可见/库存/容器）→ 执行 → 扣鱼/锅脏/观察/气味/事件 → 下一拍读回；失败（无鱼/锅占用）→ 不改库存、显层解释/替代；重复幂等；speech 不虚构成功。

### 6.5 群聊/手机
- 群消息→`phone_notification` 事件→手机未读/历史；不直接进主链回复；用户“看手机/回他”→ 读取未读→生成回复→写入 reply queue/outbox（目标 group）→ 执行前端发送→回执/写回；不靠关键词直发。

### 6.6 空闲/主动
- 插件空闲调度（drives/agenda/world）→ L4 候选→显层（是否打扰/合适）→ 自主动作或主动发出（outbox，有目标/授权）→ 写回/下一拍；不把联想写事实/不自动训练。

### 6.7 反馈/成长
- `/feedback` 或工具反馈→事件（verified）→ 离线巩固/反思/人格提案；可选本地 provider 下 Experience 训练/灰度/回滚；不把未核验聊天/自答/联想当训练；不自动改权重；人格变更审计/回滚。

### 6.8 提示词 A/B
- 同状态/同输入/同 provider，不同 prompt 版本（sections/order/budget/examples）→ 对比通过率/人工语义/延迟/token/失败样例；留出集/多 provider；不把评测原文写进示例；胜出版本记 `prompt_versions`；失败回滚。

---

## 7. 迁移与兼容

| 旧资产 | 迁移方式 | 兼容/回滚 |
|---|---|---|
| 当前 Galaxy 本地 API/网页/权重 | **可选本地 provider**：注册为 `OpenAICompatProvider`（18081）；不默认加载；本地权重/数据保留；插件核心不依赖 | 旧 18081/18082 保留；插件可切换 provider；本地成绩单列 |
| `web_life` L2/L3/偏好/习惯/learning | 读旧 SQLite/文件 → 事件/观察/patch 导入；保留原 id/date/source；检索权重可重建；`Experience` 保留为可选本地学习目录 | 原文件只读备份；新库并行；导入校验/可重跑；不删除旧数据 |
| `Anchor`/`roles/scenes` | Anchor 默认映射 Persona core；角色包/退出规则保留；角色不写 core | 版本/digest；旧角色指令兼容 |
| kbmem KB/索引/别名/bge | `KB_PATH/KB_MODEL` 配置；`kb_index` 重建；`mem_save`/`day_note_write` 走 MemoryHub；旧 56/64 基线 | 原 KB 只读副本；小 KB 先验证；可回退旧 8765 |
| 旧网页/API 客户端 | 代理提供 OpenAI 兼容；Web 面板连 core；旧页面保留 | 双跑期；feature flag；失败回退 |
| 旧 `fish-recall`/`qq-watchdog`/Coopanion | 参考/可选通道；不进入统一 outbox 主链 | 保留脚本；新通道另起 |
| 个人数据/密钥/权重 | 不进 Git；`data/` 新目录；日志脱敏；上游 key 仅服务端 | 备份/导出/清理；隔离验收数据不进个人档案 |

---

## 8. 分阶段实施路线（P0–P7）

> 原则：先提示词/状态/后处理契约，再世界/记忆/kbmem，再 DSH 插件/代理/通道；不训练、不部署本地模型；每阶段有测试/失败样例/回滚；涉及 Galaxy 旧路径的改动遵守 `AGENTS.md`（纯文档无需；插件新路径另建 prompt/state 评测）。

| 阶段 | 时间预估 | 交付 | 验收（DoD） | 风险/回退 |
|---|---|---|---|---|
| **P0 契约与提示词骨架**（当前） | 1–2 天 | 本计划 + 审计 + mindmap；`Persona/Event/World/Memory/Outbox/Provider` 接口草案；prompt section 草案/输出契约；MockProvider | 用户确认 §10；MockProvider 下提示词/解析/写回闭环跑通；现有 125 tests 不变 | 决策未定→先 Mock/单 provider；旧路径不动 |
| **P1 Persona + PromptCompiler + DSH 注入** | 2–4 天 | 9 组 Persona Profile/版本/审计/回滚；PromptCompiler（sections/预算/来源/角色/输出契约）；DSH `systemPrompt.section`/pre-step 注入；Mock/真实 API 测试 | 默认 Galaxy v0.1；core 必填/保护；角色进入/切换/退出不写 core；25 人格/8 情境/角色不退化（prompt 评测）；改口/回滚可复现 | 提示词冲突/过长→预算/优先级/缓存；角色/core→mask/确认 |
| **P2 世界账本 + 动作 + 后处理** | 2–4 天 | `world.py`；动作三态/校验/幂等；输出解析/校验/修复；世界动作工具/API；世界测试；observation 导入 | 取/还/遮挡/并发最后一件/重复/失败/负库存/覆盖/删除历史/provisional/角色不越界；只有 executed 改库存；失败不虚构 | 状态膨胀→事件投影/快照；真实外部动作后置 |
| **P3 记忆统一 + kbmem** | 3–5 天 | `events.py`/`memory_hub.py`/`kbmem_client.py`；来源/标签/双时间/删除/冲突/预算；kbmem 8765 接入；L2/L3/KB 导入 | 来源可追溯；删除传播；更正不复活；kbmem 检索/别名/写入/热重载；旧 L2/L3 回归；预算/延迟 | 双写→单写者+事件；KB 缺失→样例 KB |
| **P4 代理模式 + L4/显层/Outbox** | 3–6 天 | `person_plugin` 代理（`/v1/chat/completions` + 控制 API）；PromptCompiler L4/显层/两遍可选；outbox/通道；Scheduler/空闲 | OpenAI 兼容客户端可用；L4/显层/三态可测；内部动机→自主动作→世界反馈；outbox 幂等/失败/死信；对话链/人工复核 | 延迟/成本→预算/缓存/单遍默认；解析失败→修复/纯文本 |
| **P5 DSH 插件 + 面板 + 通道** | 3–5 天 | `dsh-galaxy-person`（tools/systemPrompt/panel/routes/log）；Web 面板；kbmem 托管/启动；QQ/手机/群聊 adapter（可选）；一键脚本 | DSH 工具/提示/面板工作；代理/Web 兼容；本机鉴权；群→手机→回复队列；日志脱敏；不泄露 key/路径 | DSH API 变更→薄适配；QQ/Coopanion 后置 |
| **P6 离线成长 + Prompt 优化 + 可选本地** | 3–6 天 | 巩固/反思/好奇/学习引擎/人格可塑性/Prompt A-B/失败样例；可选本地 provider/Experience LoRA 研究；波路由/图/3D/多模态按需实验 | 每项有对照/预算/失败样例；不破坏主链；不把候选当事实；人格/记忆/世界回归；成本/延迟可接受 | 研究失败→默认关闭/回退；本地研究不混入插件成绩 |
| **P7 端到端验收与交付** | 2–3 天 | 新评测套件/报告；prompt/API/世界/记忆/人格/插件/回归；失败样例/边界；文档/交接/git | 人格/角色/记忆/世界/outbox/提示词新测；真实 API（至少 2 provider 或 Mock+1 真实）；人工复核；未过项列明；不宣称 R1/意识 | 未达标→继续迭代，不提前宣称完成 |

**建议首批落地**：P0 → P1（Persona + PromptCompiler + DSH 注入）→ P2（世界 + 后处理）→ P3（记忆 + kbmem）→ P4（代理 + L4/显层/outbox）→ P5（DSH 完整插件/面板）→ P6/P7。可并行：kbmem 试跑、Prompt 模板/评测、Web 面板。

---

## 9. 评估与验收体系

### 9.1 维度与指标

| 维度 | 测试/指标 | 基线/备注 |
|---|---|---|
| 人格/身份 | 25 题（身份 5/情绪 8/关系 3/扮演 9）+ 8 情境；0 次自我 AI；角色退出回默认；core/values/boundaries 一致性 | 当前本地 Galaxy 25/25、8/8 作参考；插件用 prompt+真实 API 重测；不要求本地模型 |
| 情绪/关系 | 情绪线索/连续/恢复/关系/陪伴/短反应；temperament/attachment 参数对照 | 参考当前 8 情境/25 题；插件状态/提示词/输出更新；不声称主观体验 |
| 上下文/记忆 | 星桥 24 轮/云桥 48 轮：接续 ≥.8、最远召回 ≥.75、概念 1.0；来源/删除/更正/冲突；kbmem 检索 | 当前本地 1.0/1.0/1.0 参考；插件用同一套脚本+真实 API；kbmem 旧 56/64 基线；新 KB 重跑 |
| 世界 | 取/还/遮挡/并发最后一件/重复/失败/负库存/覆盖/删除历史/provisional/角色不越界/手机群聊 | 无（待建）；P2 全过；只有 executed 改库存；失败不虚构 |
| 提示词/输出契约 | 解析成功率/修复率/格式错误/内部字段泄露/来源引用正确/角色/风格/长度/token/延迟 | 新；Mock+真实 provider；不同 provider 对照 |
| L4/显层/outbox | L4 候选/显层冲突/三态/自主动作/outbox 幂等/失败/死信；对话链 9 组 32 轮 | 新；人工语义复核；不把联想当事实 |
| 能力/迁移 | 26 常规、32 迁移、20 新题、成对 10 对、编码 10 题（可选本地/上游参考） | 当前本地 25/26、29/32、16/20、4/10、0/10 参考；插件不冒充本地成绩；R1 未达成 |
| 成长/可塑性 | 巩固/反思/人格提案/回滚；可选本地 Experience 留出/灰度 | 插件状态/提示词/审计；可选本地 0/8→8/8 参考 |
| 插件/交互 | DSH 工具/提示/面板；代理/OpenAI 兼容；Web；outbox/QQ/手机/群；一键启动；鉴权/脱敏 | 新；本机安全（非内容安全）；日志/审计 |
| 回归/性能 | 125 tests（旧路径）；新插件测试；首字/整体延迟、token、RSS；多 provider | 不破坏旧路径；新测试全过；延迟/成本预算 |
| 人工语义复核 | 多轮/角色/情感/世界/记忆/提示词；失败样例 | 区分自动信号/语义；保留反例；不放松断言 |

### 9.2 评测原则

- 开发回归 vs 盲测/独立题分开；不把评估原文写进 prompt 示例/训练；不为了通过改断言/写路由答案；
- 对照：不同 prompt 版本、有/无记忆、有/无世界、有/无 L4/显层、不同 provider、Mock vs 真实 API；
- 来源/可追溯：回答/动作/记忆引用可查；不把关键词命中当完整正确；
- 诚实：未通过项列明；不宣称 R1/意识/通用能力；插件成绩与本地 provider 成绩分开；
- 无安全/拒答评测（用户明确）；动作/库存/来源/删除/授权一致性必须测。

---

## 10. 风险、约束与待确认决策

### 10.1 风险与缓解

| 风险 | 缓解 |
|---|---|
| 提示词过长/延迟/成本 | 分段/预算/缓存/稳定段 prefix；动态段裁剪；单遍默认、两遍可选；记录 token/延迟；不默认上波路由/图 |
| 模型不按 JSON/契约输出 | provider JSON mode/tools；fenced/标记解析；repair/重生成；纯文本降级；不执行未解析动作 |
| 人格/角色漂移、core 被角色覆盖 | core 保护/确认；角色 mask；prompt 版本/回归；审计/回滚；25 题/8 情境+新测试 |
| 记忆多源污染/双写 | 事件日志唯一源+MemoryHub+单写者+幂等；kbmem/插件不直接写；导入/删除传播测试 |
| 世界/角色剧情/现实混淆 | world 分区/roleplay scene；观察 vs 执行；角色不写真实库存；测试 |
| 上游模型能力/长剧情/开放问答弱 | 不夸大；provider 可换；提示词/检索/输出契约优化；保留失败样例；不把开发回归当盲测 |
| 自学习/提示词被污染 | 只核验反馈；不把自答/联想当事实；prompt 版本/留出/A-B；审计/回滚；不自动写 core |
| kbmem KB 缺失/路径/依赖/杂项 | 用户提供 KB；配置化；样例先跑；只保留核心四件；旧 56/64 仅基线；不打包 315 工具 |
| DSH API/上游 API 变化 | 薄适配层；代理/Web 独立可用；provider 适配/降级；Mock；健康检查；不假设未验证 hook |
| 隐私/密钥/个人数据 | 本机 loopback；key 仅服务端/环境变量；上游数据最小化/可配置；敏感字段过滤；日志脱敏；个人数据目录隔离/备份 |
| 文档/指标口径混乱 | 统一测试/探针版本；新报告只引当前；旧数据标注历史；125 tests 基线；插件/本地分开 |
| 参考架构过度设计 | 4.0/V3.5 矩阵明确 adopt/adapt/defer/reject；每项有对照/预算；先 P0–P5，后 P6 实验 |

### 10.2 待确认决策（建议默认）

1. **插件宿主**：默认**代理模式（完整提示词/输出/世界/记忆控制）+ DSH 插件薄壳（DSH 内使用）**；Web 面板；QQ/手机/群聊、Coopanion 后置。  
2. **上游模型**：用户已有 API（DeepSeek/OpenAI/Claude/任意兼容/DSH 当前模型）可配置；**默认不加载本地模型**；本地 Adhara2/Galaxy 仅可选 provider/研究；是否允许本地 provider 作为回退？  
3. **人格槽**：按图 1 9 组；`core.identity="Galaxy v0.1"`；`values/boundaries` 由用户填（先用保守默认）；截断字段/范围请确认；core 改动需确认，expression 快变。  
4. **角色边界**：角色只做会话 mask（默认）；长期角色/关系写入 core 需明确指令+确认；退出回 Galaxy v0.1。  
5. **世界范围**：首期模拟房间/餐桌/厨房/手机 + 拿放/使用/收拾/做饭/阅读/休息/看手机/回消息；真实外部动作后置+授权/回执。  
6. **kbmem**：保留 8765 服务（可托管）；`KB_PATH/KB_MODEL` 可配；`mem_save`/`day_note_write` 经 MemoryHub；只保留核心四件+必要脚本；KB 正文由用户提供。  
7. **数据/隐私**：单本机档案起步；旧 `web_life` 经历/偏好/学习可迁移；个人数据/密钥/权重不进 Git；日志脱敏；上游 API 数据范围最小化/可配置。  
8. **验收口径**：以当前 125 tests + 25 人格 + 26 能力 + 上下文 + 8 情境 + 角色/迁移/新题为旧路径参考；插件另建 prompt/API/世界/记忆/outbox 评测；开发回归≠盲测；不宣称 R1/意识。  

> 未确认前默认：按建议默认推进 P0/P1（代理+DSH 提示词层、Persona Profile）；不启用本地模型作为默认；不接真实外部动作；不打包 kbmem 杂项；不改旧 125 tests/旧路径。

---

## 11. 附录

### 11.1 当前本地 Galaxy 资产速查（可选 provider/参考）

- 默认组合：`galaxy24` + `social_balanced` + `skills36` + `roles36`；按需 `conversation40`、`companion52`、`beat44`、`reaction48`、`repair44/52`、`python40`、`scenes44`；Adhara2 0.3B 冻结（342.4M；活体总参数 363.37M）；220 模块 LoRA；秩 24/28/32/36/40/44/48/52；最高约 30.97M。
- 参考结果（开发回归）：25/25 人格、8/8 情境、25/26 常规、29/32 迁移、16/20 新题、24/24 角色、12/12 profile、上下文 1.0/1.0/1.0、成对 4/10、编码 0/10；125 passed, 2 skipped。旧 14/8 探针、v0.1 18/25、v0.2 20/25、roleplay 23/25 仅历史对照。
- 外部对照：Qwen3.5-4B Vulkan 上下文 1.0/1.0/1.0、人格 23/25（2 次自我 AI）；不纳入 Galaxy 或插件成绩。

### 11.2 9 组人格槽速查

`core(identity/values/boundaries)`、`temperament(e/al/threat_sensitivity/novelty_seeking/impulse_control/recovery_speed)`、`attachment(style/closeness_need/abandonment_sensitivity/trust_default)`、`defense(preferred/thresholds/rigidity)`、`social(warmth/dominance/conformity/shame/guilt)`、`cognitive(abstraction/rumination/ambiguity_tolerance/source_confidence)`、`expression(directness/verbosity/humor/warmth/profanity)`、`drives(sex/touch/aggression/care/play/rest/exploration/dominance/curiosity)`、`plasticity(core .1/temperament .3/expression .8)`。  
> 截断/未显示键名以用户最终确认为准；默认值可先按 §4.2。

### 11.3 kbmem 速查

- 服务：`python tools/kb_service.py`（127.0.0.1:8765）；`KB_PATH`/`KB_MODEL`；`/health` `/stats` `/search` `/mem` `/reload` `/reindex`。
- 检索：`text+context` 双视角；`topk=5`、`min_score=.55`、`rel=.12`、`route_k=5`、`max_per_file=2`、strongScore=.70（强 3 条/弱 1 条 260 字）、缓存 LRU 256；别名 `_aliases.jsonl`；旧评测 56/64、候选 694、别名 top1 26→29/top3 28→31。
- 写入：`/mem` 写 `知识库/记忆/<日期>-<标题>.md` + 别名 + 重建；DSH 插件 `mem_save`/`day_note_write` 同路径。
- 插件：`dsh-kb-hint`（`host.js`；pre-step ≤260ms；`【这时候也许用得上】`；面板/日志）。
- 注意：tar 无 KB 正文；默认 `D:\fish\...` 本机不存在；`DEPLOY.md` 是 Coopanion 桌宠；`fish-recall`/`qq-watchdog` 旧工具；`tools/` 315 个仅核心四件打包。

### 11.4 4.0 白皮书模块全表（保留）

- 认知内核：State Manager（6 调质）、VAD Sentiment Parser、Federal Memory Graph、Bayesian Wave Router、Predictive Engine、Consolidation Daemon、Curiosity Engine、Self-Reflection Loop、3D Workspace Visualizer。
- 网关：Intent & Fine-Grained NER、Pre-heater Router、Context Compiler、Reverse Reshaper、Interoceptive Bridge、Executive Gate、Cerebellar Habit。
- 感知/学习：Audio Perception、Visual Evidence、Audio Link Hook、Sensory Bridge、Bili-humanism、Cognitive Swap、Learning Engine、Creative Spark。
- 工程：微内核/事件总线（事件信封/至少一次+幂等/扇出/优先级/背压/熔断/半开/降级）；混合存储（关系图/追加日志/状态快照/证据对象库/派生索引；真相分层/最终一致/双时间）；异步三车道（交互/后台/批处理；单写者/读快照/租约/幂等/请求-发件箱-缓存）；闭环 DAG + 反馈旁路。
- 采纳/改造/后置见 §4.8；不采用 6 调质模拟（用户约束）；不把 4.0 当已有实现。

### 11.5 参考链接/文件

- [FULL_ARCHITECTURE_AUDIT.md](FULL_ARCHITECTURE_AUDIT.md)（证据/差距/审计）
- [COGNITIVE_RUNTIME.md](COGNITIVE_RUNTIME.md)（4.0/V3.5 对照与实测）
- [natlife/adapters/bili_reference.txt](natlife/adapters/bili_reference.txt)（4.0 白皮书全文保存）
- [MINDMAP.md](MINDMAP.md) / [MINDMAP.png](MINDMAP.png) / [MINDMAP.svg](MINDMAP.svg)（思维导图）
- [HANDOVER.md](HANDOVER.md)、[GALAXY_RUN.md](GALAXY_RUN.md)、[GALAXY_VALIDATION.md](GALAXY_VALIDATION.md)、[WEB_LIFE.md](WEB_LIFE.md)、[DIALOGUE_CHECK.md](DIALOGUE_CHECK.md)、[RELATION_CHECK.md](RELATION_CHECK.md)、[PERSONA_ACCEPTANCE.md](PERSONA_ACCEPTANCE.md)、[CONTEXT_ACCEPTANCE.md](CONTEXT_ACCEPTANCE.md)
- kbmem 解压审计副本：`_audit/kbmem/`（已 `.gitignore`，不提交）；原包：`C:\Users\PC\Downloads\kbmem-20261129.tar.gz`

---

> **结语**：插件的“人格”不在权重里，而在**每次 API 调用时的提示词/上下文/状态/世界/记忆/输出契约/写回**里。把“她是谁（9 组人格槽）、此刻怎样（情绪/关系/驱力/世界）、记得什么（事件源 + L2/L3 + kbmem）、该怎么说（PromptCompiler + 显层/角色）、说了/做了什么（解析/校验/执行/outbox/aftertaste）、怎么长大（巩固/反思/可塑性/prompt 优化）”做成一个可版本化、可测试、可回滚的插件层；上游模型可以换，Galaxy 还是 Galaxy。当前本地 Adhara2/Galaxy 的 125 tests、25 人格、26 能力等，作为**可选本地 provider/研究资产**保留，不与插件成绩混算。
