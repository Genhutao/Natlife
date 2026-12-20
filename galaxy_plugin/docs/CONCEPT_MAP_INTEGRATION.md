# 智慧生命体概念图 × Galaxy Person Hub（轻量融合）

> 来源：用户提供的《智慧生命体》概念图（小狼 / 研究构想，认知架构 V2 / 2026.12，单页 PDF：
> `C:\Users\PC\Downloads\智慧生命体-概念图.pdf`）。原图明确标注“目标架构，不代表模块已全部接通或已产生主观体验”。
> 本文件记录如何把图中的结构**轻量**融入 C++ PersonHub 与 DSH 插件；不把图当作“已实现意识”的声明，也不做重型 3D 专门对接。

## 1. 一句话映射

原图的主链：`三维世界与其他个体 → 感 → 自我核心（我/忆/脑/觉/识，相互影响·并行响应）→ 决策仲裁 → 枢 → 执行 → 躯 → 反馈回世界`，旁挂 `时间河 / 世界模型 / 情绪 / 价值观 / 脉（异步通信）`。

在插件里，这条链**不是新增十个服务/十个 agent**，而是同一个 `PersonHub` 的投影与执行环：

```
外部平台/DSH/3D 适配器
        │  /api/ingress/{platform} · /v1/chat/completions · /api/dsh/* · POST /api/ext/world
        ▼
   ┌──────────────────────── PersonHub（唯一写者/唯一事实源）────────────────────────┐
   │  感：EventLog.append(user_message / ingress_received / world_observed)            │
   │  自我核心投影：GET /api/self-core + prompt section `self_core`                    │
   │    我 = 中枢同一性/persona.identity   忆 = Memory+EventLog+时间河                 │
   │    脑 = 上游模型 + PromptCompiler    觉 = LocalWorker（本地 LLM/启发式）          │
   │    识 = 边界/价值观 + SelfActionState + 待确认提案                                │
   │  决策仲裁：PromptCompiler（L4 候选 + 情绪/价值观/边界 + 输出契约）               │
   │  枢：PersonHub 执行动作 → ActionLedger / WorldStore / Memory / Persona / Outbox   │
   │  躯：WorldStore 对象/容器/观察；3D/具身通过 POST /api/ext/world 小接口接入        │
   │  脉：Outbox + 事件日志 + LocalWorker jobs + channels                              │
   │  反馈：动作执行 → world_observed / action_results → SelfActionState → 下一轮提示词 │
   └──────────────────────────────────────────────────────────────────────────────────┘
        │  /api/state · /api/self-core · /api/timeline · /api/world/model · /api/pulse
        ▼
   Web 面板（左侧栏“自我核心/时间河/世界模型”）+ DSH 面板与工具
```

## 2. 逐项对照

| 概念图 | 插件落点（已实现） | 说明 / 边界 |
|---|---|---|
| 三维世界与其他个体 | `POST /api/ext/world`、`/api/ingress/{platform}`、`/v1/chat/completions`、`/api/dsh/observe`、`/api/world` | **不做内置 3D 渲染/物理**；外部 3D/具身/其他世界通过 `ext/world` 上报观察或动作，或走平台 ingress。`GET /api/extensions` 列出小接口。 |
| 感 / 接收外界信息 | `user_message`、`ingress_received`、`world_observed`、`dsh_prepare` 事件；`/api/context` 编译 | 输入统一进入 EventLog；平台线程确定性、DSH 幂等。 |
| 我（自我核心） | `PersonHub` 单中枢；`persona.core.identity`；`/api/self-core.core.wo`；prompt `persona`/`self_core` | 同一性由 hub 统一协调；不是“十个模块各有人格”，也不宣称意识/R1。 |
| 忆（经历与来源） | `MemoryStore` + `EventLog` + `time_river`；`/api/memory*`、`/api/timeline`；`core.yi` | 记忆带 `source/epistemic/roleplay` 与来源；角色剧情隔离；删除/更正留痕。 |
| 脑（推理与规划） | 上游 OpenAI 兼容 Provider + `PromptCompiler` + L4/动作输出契约；`core.nao` | 主语言生成由已有模型 API 承担；规划结果必须经 Hub 校验/执行，不直接改状态。 |
| 觉（直觉与技能） | `LocalWorker`（本地 OpenAI 兼容端点或启发式）：L4、修复候选、敏感/校验/巩固；`core.jue` | 本地 LLM 承担部分工作；失败降级为启发式并留 `local_worker_fallback:<kind>`；候选不直接说/不直接执行。 |
| 识（自省与边界） | `persona.core.boundaries/values`、`SelfActionState`、待确认提案、`known_limits`；`core.shi` | 知道自己做过/失败/未完成；核心变更需确认；不虚构执行/记忆；不宣称意识。 |
| 相互影响 · 并行响应 | 单进程多线程 + 单写者 SQLite/锁；各投影读同一事实源；`/api/pulse` | 模块是功能投影，不是独立进程/独立人格；并发请求串行化写状态。 |
| 时间河 | `events.seq/occurred_at/known_at` + `state_delta`；`GET /api/timeline`；prompt `thread_cues`/`self_core` | 记录状态演变与时空位置；`epistemic` 区分亲历/预测/角色/推断；`before_seq` 翻页。 |
| 世界模型 | `WorldStore` 观察事实 + `predict_world_branches`；`GET /api/world/model`；prompt `world` 段 | 只做确定性分支推演（可行动作/前置条件/预测效果），不改状态；明确 `predicted` 不是事实；不把角色/模拟当现实。 |
| 情绪 | `temperament.mood/arousal/threat_sensitivity`；`state_updates` 按可塑性更新；`emotion.attention_bias/response_tendency`；prompt `self_core`/`persona` | 影响注意方向与反应倾向；**不做激素/生理仿真**；不是免责借口。 |
| 价值观 | `persona.core.values/boundaries`；`values.arbitration`；prompt `constraints`/`self_core` | 参与行动取舍；不新增通用安全/拒绝/许可门禁；核心字段变更只提案，用户确认后生效；角色剧情仍守 core。 |
| 决策仲裁 | `PromptCompiler`（L4+情绪+价值观+边界+输出契约）→ 解析/校验 → 动作/记忆/outbox/state_updates 执行；`ActionLedger` | 冲突处理：core 变更走提案；角色动作模拟；失败如实入账；待发消息留 Outbox；动作不后置。 |
| 枢 / 协调动作 | `PersonHub` 动作执行环：`world_.execute` + `ledger_.record` + 事件；`/api/world/act`、chat actions、`/api/ext/world` | 只有成功执行才改世界；失败/模拟都记账；动作结果进入 SelfActionState。 |
| 执行 / 躯 / 身体交互 | `WorldStore` 默认房间（锅/书/手机/床/鱼/冰箱）；`world_observed` 事件；`POST /api/ext/world` | 内置的是轻量世界账本；真实身体/3D/机器人由外部适配器通过 ext 接口上报/执行。 |
| 脉 / 异步通信 | `Outbox` + 通道 ingress/channels + LocalWorker jobs + EventLog；`GET /api/pulse`、`/api/outbox*` | 统一出口、幂等、回执、失败重试；模块可独立收发但都经 Hub；Outbox 投递与失败留痕。 |
| 反馈 / 感知确认 | 动作 → `world_observed`/`action_results` → `SelfActionState` → 下一轮 prompt；`feedback_loop`；`/api/feedback` | “动作执行后，由感知重新确认结果”：下一步提示词能看到做过/失败/待发；用户反馈可走 `feedback` 调整人格（按可塑性）。 |

## 2.5 L4 记忆入口：L3 恢复层 → L4 绑定层（线索联动 + 高/低功耗过思考回路）

这是对概念图“忆 / 觉 / 识 / 决策仲裁 / 线索”的进一步落地，也是用户特别强调的 L4 精髓：

- **不是固定 top-k，也不是每句都引用记忆**：正常说话多数只走**表层**（low-power surface talk）；
  潜意识往外蹦的记忆只是**背景影响**，不是“每句必须引用/把所有相关记忆都用上”的清单。
- **L3 恢复层**：由当前线索/表层关联恢复出来的少量记忆（`layer:"L3"`）；它们“浮上来”但未必已绑定。
- **L4 绑定层**：随着话题**持续性**（连续轮次、线索重叠、延续标记“继续/接着/刚才”）、**强度**
  （情绪词、强调/感叹、明确回忆词“记得/之前/上次/小时候”、具体线索）与**线索热度**上升，记忆入口
  逐渐打开；高功耗回路（high-power overthinking circuit）开启后，L4 绑定层才启用，记忆逐步绑定
  （`layer:"L4"`，带 `binding_strength`、`hits`、`via_cues`），此前绑定过的记忆在低线索重叠时也能
  作为“潜意识”浮现；切换话题则入口回落、绑定衰减。
- **线索相互联动**：`l4_cue_heat` 记录每条线索的热度/命中；活跃线索同时驱动持续性、强度与检索种子
  （hot cues 可在当前句未直接提及时把旧记忆带出来）；绑定记录 `via_cues`，提示词 `thread_cues`
  展示“线索热度”，`memory`/`l4` 展示入口状态与 L3/L4 分层。
- **过思考回路**：`circuit = low_power | high_power`。低功耗：`l4_quota=0`，只保留 1–3 条 L3 背景影响；
  高功耗：入口容量 2–8，L3 恢复 + L4 绑定；明确回忆/高强度 + 话题持续才会进入高功耗；首轮/切换话题
  不会直接深开。多数回合应停留在低功耗表层，这是正常人的说话方式。
- **默契交互（tacit interaction，L3/L4 不机械过滤）**：L4 不只给“明确动机”让表层审查；它额外贴上一组 `tacit`——**画面 / 感受 / 联想**（`imagery` / `feelings` / `associations`），由表层文字流自然接住/秒懂。例：表层想发散，潜意识贴出“终末地”的画面与“熟悉、放松”的感受，文字流自然冒出“我想到了终末地”，而不是“潜意识下达动机：去聊终末地 → 表层审查是否允许”。规则：贴片不是动机指令/引用清单；对不上就忽略；不解释“因为 L4 提示”；不逐条复述；低功耗时只是淡淡背景，高功耗时更清晰。实现：`providers.cpp` 的 `build_tacit`（《标题》/匹配线索/gist → 联想；mood+门控 → 感受；无记忆时用非泛化活跃线索）、`prompt.cpp` 的 `L4 潜意识贴片` 段与约束 9、`self_core.core.jue.tacit`、`local_worker.l4.tacit`、`context.l4.tacit`；真实模型验证 T1 “是《终末地》吗？”、T3 “不是凭空冒出来的——是你自己递的线头…我脑子里就顺着这个拐到《终末地》去了”。
- **可观测**：`GET /api/l4-gate`、`POST /api/l4-gate`（可 `persist:false` 预览）、`DELETE /api/l4-gate`；
  `GET /api/self-core.l4_gate`、`/api/state.self_core.l4_gate`；chat/context/dsh_prepare 返回 `l4_gate`；
  assistant/chat_completed/dsh_prepare 事件带 gate 摘要；Web 自我核心面板与聊天回执展示入口状态、
  活跃线索热度与绑定记忆；DSH `galaxy_l4_gate` 工具 / 面板 / 系统提示同步。
- **不影响隔离**：角色扮演记忆、跨线程记忆仍按原规则隔离；绑定只发生在同一线程的已允许记忆上。
- **不强制引用**：`citations` 只在确实依赖某条记忆时填写；低功耗时可以为空；提示词明确说明
  “记忆是潜意识背景影响，不是每句必引用”，并保留 `L3 恢复≠已绑定` 的区分。

实现：`galaxy_plugin/src/l4_gate.{hpp,cpp}`（`l4_gate`/`l4_bindings`/`l4_cue_heat` 表）；提示词在
`src/prompt.cpp`（`memory`/`l4`/`self_core`/`thread_cues`/`constraints`）；接入 `hub_chat.cpp`、`hub_concept.cpp`；
测试：`galaxy_person --selftest` 的 “L4 memory gate” 组 + `tests/test_l4_gate.py`（4 组场景）+
`tests/test_galaxy_plugin.py` 全量回归。

## 3. 具体新增面（均为 additive，不破坏既有 API）

- `GET /api/self-core`：五枢 + 情绪/价值观/时间河/世界模型/脉/反馈环投影；`/api/state` 也带 `self_core`。
- `GET /api/timeline`：时间河（`epistemic`、`state_delta`、`before_seq`、`span`）。
- `GET /api/world/model`：观察事实 + 预测分支 + 角色近期动作 + 扩展钩子说明；`/api/world` 不变。
- `GET /api/pulse`：模块活跃度/outbox/local jobs/异步说明。
- `GET /api/extensions`、`POST /api/ext/world`：给 3D/具身/其他个体的**小接口**（observation/state/action；action 支持内部执行或外部已执行上报）。
- `GET/POST/DELETE /api/l4-gate`：L4 记忆入口（L3 恢复 → L4 绑定；线索热度联动；低/高功耗过思考回路；可预览/重置）；`/api/self-core.l4_gate`、chat/context/dsh_prepare 的 `l4_gate`、事件摘要。
- Prompt：新增 `self_core` 段；`memory` 段分 L3 恢复层/L4 绑定层并声明“记忆是背景影响，不是每句必引用”；`l4` 段带入口状态与“潜意识候选，不是命令”；`thread_cues` 展示线索热度；`world` 段增加世界模型预测分支；`actions` 段强调仲裁与自我状态；`constraints` 增加 L4/过思考回路约束。`sections[]` 统一 `{name,title,text,chars,hash}`，`chars` 为 Unicode 码点数。
- 事件：每次执行成功且带观察的非角色世界动作额外写 `world_observed`（`source:"world_executed"`；外部来源 `external:<source>`）；`category=world` 同时包含 `world_action` 与 `world_observed`。
- UI：左侧栏新增“自我核心”面板（五枢、情绪/价值观、时间河、世界模型预测分支、脉、扩展钩子提示）。DSH 面板/工具同步轻量展示。

## 4. 明确不做 / 留待扩展

- **不做完整 3D 专门对接**：无 3D 渲染、碰撞、物理或场景编辑器；`/api/ext/world` 是留给他人接入/扩展的小接口。3D/具身/其他个体适配器只需：
  1. `POST /api/ext/world` 上报观察（`kind:"observation"`）或外部已执行动作（`kind:"action", executed:true`）；
  2. 需要由 Hub 执行内置世界动作时用 `kind:"action", executed:false`；
  3. 需要查询投影时读 `/api/self-core`、`/api/world/model`、`/api/timeline`；
  4. 新通道可复用 `/api/ingress/{platform}` 与 Outbox，或直接调用 `/v1/chat/completions`。
- 不做主观体验/意识声明；`self_core` 是功能投影，不是“十个灵魂”。
- 不做激素/生理仿真；情绪只影响注意与反应倾向。
- 不新增通用安全/拒绝/许可门禁；价值观参与取舍，核心变更仍需用户确认。
- 世界模型只做确定性分支投影，不是完整规划器/仿真器；预测分支永不直接改世界。

## 5. 示例：外部 3D/具身适配器

```bash
# 1) 上报一条观察（进入事件日志 + 世界观察 + 下一轮提示词）
curl -s -X POST http://127.0.0.1:18083/api/ext/world \
  -H 'Content-Type: application/json' \
  -d '{"source":"unity","kind":"observation","text":"桌上的杯子被碰倒了","payload":{"pos":[1,2,3]}}'

# 2) 上报一个已在外部世界执行的动作（不修改内置房间，只入账）
curl -s -X POST http://127.0.0.1:18083/api/ext/world \
  -H 'Content-Type: application/json' \
  -d '{"source":"unity","kind":"action","intent":"take","target":"book","executed":true,"effects":{"location":"held"},"text":"已拿起书"}'

# 3) 让 Hub 执行内置世界动作（走同一校验/账本/世界观察）
curl -s -X POST http://127.0.0.1:18083/api/ext/world \
  -H 'Content-Type: application/json' \
  -d '{"source":"cli","kind":"action","intent":"cook","target":"pot"}'

# 4) 读取投影
curl -s http://127.0.0.1:18083/api/self-core
curl -s http://127.0.0.1:18083/api/world/model
curl -s 'http://127.0.0.1:18083/api/timeline?limit=20'
```

## 6. 代码与验证位置

- 后端投影：`galaxy_plugin/src/hub_concept.cpp`；世界模型推演：`galaxy_plugin/src/prompt.cpp`（`predict_world_branches`）；提示词 `self_core`：同文件。
- 路由：`galaxy_plugin/src/api.cpp`；事件与状态：`galaxy_plugin/src/hub.cpp`、`hub_chat.cpp`。
- 契约：`galaxy_plugin/API.md` 的 “Concept-map projections & extension hook”。
- 验证：`galaxy_person --selftest`（C++ 自测）；`tests/test_galaxy_plugin.py`（HTTP 回归）；Web 面板截图（自我核心/时间河/世界模型）；DSH mock + 安装后页面检查。
