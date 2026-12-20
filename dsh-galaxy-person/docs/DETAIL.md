# Galaxy 人格中枢（dsh-galaxy-person）

把 DeepSeek Harness（DSH）接到本机的 **Galaxy Person Hub**（C++ 常驻服务，默认
`http://127.0.0.1:18083`）。DSH 仍是对话宿主；人格、关系、世界、记忆、动作账本、
Outbox 和事件日志由 Hub 统一保存，插件只做适配与展示。

## 功能

- **19 个 `galaxy_*` 工具**：
  - 对话/状态/动作/Outbox：`galaxy_chat`、`galaxy_state`、`galaxy_context`、
    `galaxy_actions_recent`、`galaxy_outbox_send`；
  - 记忆/世界：`galaxy_mem_save`、`galaxy_memory_search`、`galaxy_world_look`、
    `galaxy_world_act`；
  - 人格：`galaxy_persona_get`、`galaxy_persona_propose`、`galaxy_persona_confirm`、
    `galaxy_persona_update`、`galaxy_persona_promote_role`；
  - 概念图（自我核心/时间线/世界模型）/L4 门控/扩展钩子：`galaxy_self_core`
    （GET `/api/self-core`，五枢 + 情绪/价值观/时间河/世界模型/脉 + **L4 记忆入口**摘要）、
    `galaxy_timeline`（GET `/api/timeline`，带认识论标签的时间线·时间河）、
    `galaxy_l4_gate`（GET `/api/l4-gate`，读取当前/指定线程的 L4 记忆入口与过思考回路：
    回路·开放度·阶段·持续性·强度·容量·L3/L4·活跃线索热度·绑定记忆 + 说明）、
    `galaxy_world_model`（GET `/api/world/model`，已观察 vs 预测分支）、`galaxy_ext_world`
    （POST `/api/ext/world`，3D/具身/外部世界适配器钩子）。
  工具只回传简洁中文文本；后端不可用时返回 `失败：...`，不会让宿主崩溃。
- **每一步前准备**：`agent/pre-step` 取当前轮真实用户消息（优先用本轮 claim 的消息，其次回溯
  `agent.session` 的 `user/message`，过滤插件/系统注入），以
  `thr_dsh_<sha256(sessionId)[:12]>` 线程和 `dsh:<sessionId>:<seq>` 幂等键调用
  `POST /api/dsh/prepare`（约 900ms 超时）；失败时沿用旧缓存，不阻塞本轮。
- **系统提示段**：装配提示词时注入 `【Galaxy 人格中枢】` 紧凑块（人格/自我核心/关系与情绪/
  世界与动作/记忆证据 `[mem_id]`/**L4 记忆入口**/L4 候选/角色面具/工具契约），截断到约 2600 字，
  不写进对话历史。其中 **【自我核心】** 来自 `/api/dsh/prepare` 的 `self_core` 段，投影
  我/忆/脑/觉/识 + 情绪/价值观/时间河/世界模型/脉；按段名选择，不会与「关系与长期角色」或
  角色面具混淆。五枢是同一中枢的功能投影，不是五个独立人格，也不代表意识宣称；预测与角色
  扮演不等于事实。
- **L4 记忆入口（过思考回路）**：prompt 块中的 **【L4 记忆入口】** 来自 prepare 的 `l4_gate`
  （含 `local_worker.l4.memory_gate`）：当前回路（**低功耗表层** / **高功耗深思**）、开放度、
  阶段、话题持续性、强度、容量、L3/L4 计数、活跃线索热度、绑定记忆与理由；并明确写入
  “**记忆是背景影响，不是每句必引用**；多数话只走表层，高功耗深思时才逐渐绑定 L4”。
  多数话只走 L3 恢复层；切换话题入口回落并衰减；L3 恢复不等于已绑定。
- **回复写回**：监听 `assistant/message` 与 `session/event` 中的 `assistant/message` 事件，
  把助手文本以 `dsh-assistant:<sessionId>:<seq>` 幂等键发到 `POST /api/dsh/observe`（异步、不阻塞）；
  工具消息、空文本、角色扮演以外不需要的内容会跳过。同一事件两路都到达时只发一次。
- **HTTP 代理**：在 DSH Web 服务器注册 `/api/galaxy` 前缀路由，将
  `/api/galaxy/<rest>` 转发到后端 `/api/<rest>`（`/api/galaxy/health` → `/health`），
  只允许 GET/POST/DELETE，保留查询串与请求体（上限 2MB），注入 `X-Galaxy-Key`；
  后端不可达时返回 502 JSON。
- **面板**：侧边栏「Galaxy 人格」→ 主页面板。左侧子导航：总览 / 自我核心 / 对话 / 人格 /
  事件 / 线索 / 世界 / 动作 / 记忆 / Outbox / 本地 Worker。约 3 秒轮询 + 手动刷新；优先走
  `/api/galaxy`，失败自动回退直连 `http://127.0.0.1:18083`；使用宿主
  `--dsw-alias-*` 主题变量。
  - 总览：人格/计数/上游与 Worker/自我状态、待确认提案（通过/驳回）、待发 Outbox、最近线程、
    线索、最近事件（点击跳到事件详情）、连接与认证（直连 API Key 仅存 localStorage）。
  - 自我核心（概念图）：座右铭与五枢（我/忆/脑/觉/识）、情绪与注意、价值观与取舍、**L4 记忆
    入口 · 过思考回路**卡片（回路徽标 低功耗表层/高功耗深思、开放度/阶段/持续性/强度/容量/
    L3/L4/影响权重/轮次、活跃线索热度 chips、绑定记忆 gist/强度/命中/经由线索、判定理由与
    说明）、时间线（时间河，带 epistemic 标签的最近事件）、世界模型（已观察 vs 预测分支，明确
    predicted 不是事实）、脉/异步通信模块与 Outbox 统计、扩展接口说明（`POST /api/ext/world`、
    `GET /api/extensions`；**无内置 3D 渲染器**，3D/具身适配器通过钩子接入）。
  - 对话：线程选择/新建、roleplay 开关、角色名/细节、provider 选择、发送并展示
    speech / 动作结果 / 记忆写入 / Outbox / 引用 / 警告 / 线程 id。
  - 人格：9 组展示、提案确认/驳回、历史回滚、长期角色提升、提案与直接更新表单；
    确认/提升为长期角色只在用户明确点击后提交。
  - 事件：分类/topic/关键词/线程筛选，点击查看完整事件 JSON；线索可跳到相关事件。
  - 记忆：搜索、新增、纠正、遗忘；Outbox：入队、投递成功/失败；本地 Worker：
    l4/extract_memory/validate/consolidate/summarize_actions/sensitive 与作业列表。
  - 世界动作与人格/记忆/Outbox 操作都有成功/失败回执；所有不可信文本以 React 子节点渲染。

## 使用

1. 构建并启动 Hub（或让插件自动启动）：
   `galaxy_person --home <DIR> --port 18083`；健康检查 `GET /health` 返回
   `{"ok":true,"name":"galaxy-person",...}`。
2. 安装 `dsh-galaxy-person/` 为 DSH bundle（由管理员在「插件」中安装/启用），重启或热加载后
   新开一个会话。`cordis.patch.yml` 插入行 `galaxy-person`，默认配置：
   `backendUrl: http://127.0.0.1:18083`、`autoStart: true`、`binaryPath: ''`、`home: ''`。
3. 打开侧边栏「Galaxy 人格」查看状态与事件；在对话中直接说话，模型会在需要时调用
   `galaxy_*` 工具；也可用面板直接操作 Hub。

配置与环境变量（非空环境变量覆盖行配置）：

| 配置 | 环境变量 | 说明 |
|---|---|---|
| `backendUrl` | `GALAXY_PERSON_BACKEND` | 后端地址，默认 `http://127.0.0.1:18083` |
| `autoStart` | — | 后端 `/health` 不可达时是否自动启动，默认 `true` |
| `binaryPath` | `GALAXY_PERSON_BIN` | 显式可执行文件；设置后不再搜索默认候选 |
| `home` | `GALAXY_PERSON_HOME` | 传给 `--home` 的数据目录；空则用工作区 `<repo>/.galaxy-person`（避免沙箱子进程写 `~/.galaxy-person`） |
| `apiKey` / `api_key` | `GALAXY_PLUGIN_API_KEY` | 后端要求鉴权时发送 `X-Galaxy-Key`（不会暴露给页面） |
| `prepareTimeoutMs` | — | pre-step 准备超时，默认 `900` |
| `sectionOrder` | — | 系统提示段顺序，默认 `10360`（在部署人格后缀 `10200` 之后） |

自动启动的候选顺序：显式的 `binaryPath` / `GALAXY_PERSON_BIN`（二者任一存在时只用它）；
否则 `bin/galaxy_person.exe`、`bin/galaxy_person`、`../galaxy_plugin/build/galaxy_person.exe`、
`../galaxy_plugin/build/Release/galaxy_person.exe`、对应无扩展名路径、`PATH` 中的
`galaxy_person(.exe)`。进程以 `detached` 启动，`cwd` 设为工作区仓库根（或插件包目录，便于解析
`galaxy_plugin/web/index.html`），传入 `--home`（配置 / `GALAXY_PERSON_HOME` / 默认
`<repo>/.galaxy-person`）与从 `backendUrl` 解析的 `--port`（非默认主机另传 `--host`），
随后最多轮询 `/health` 约 10 秒。显式 `binaryPath` / `GALAXY_PERSON_BIN` 指向不存在的文件时
不会回退到其他候选，只记录“未找到可执行文件”。

面板直连回退时若后端设置了 API Key，可在「总览」底部的「连接与认证」里填写 Key（存于浏览器
`localStorage`，仅用于直连请求）；走 `/api/galaxy` 代理时由插件注入，无需填写。

## 限制与注意

- **依赖后端**：未启动且找不到/起不来可执行文件时，工具返回 `失败：...`，提示段为空，
  代理返回 502，面板显示离线并持续重试；DSH 对话本身仍可继续。
- **自动启动**：本包 `bin/galaxy_person.exe` 已内置重建的 Hub 二进制；已在真实二进制上实测
  自动启动（发现 `bin` 或 `../galaxy_plugin/build`、`--home <repo>/.galaxy-person`、`--port`、
  `cwd` 为仓库根、`/health` 就绪后重试工具）及真实 API/面板渲染冒烟；**尚未**在已安装的 DSH
  宿主中实测。二进制路径/参数以 `galaxy_plugin/API.md` 的 CLI 为准。
- **概念图是投影，不是新主体**：`self_core`/时间河/世界模型是对同一 Hub 的轻量投影，不宣称
  意识或独立人格；`predicted` 分支是推演、不是事实；角色扮演/模拟动作不入现实。
- **L4 记忆入口 / 过思考回路不是安全门禁**：高/低功耗只描述“表层回应 vs 深思并逐渐绑定
  记忆”的认知回路，不是内容审核或许可门禁；记忆入口随话题持续性与强度/线索热度渐变，
  切换话题会回落并衰减；低功耗表层下 L4 绑定不会形成，L3 恢复不等于已绑定；记忆是背景影响，
  不是每句必引用。`galaxy_l4_gate` 只读；评估/预览/重置走 `/api/l4-gate`（POST/DELETE）。
- **无内置 3D 渲染器**：插件与面板都不渲染 3D；3D/具身/外部世界适配器通过
  `POST /api/ext/world` 接入（`GET /api/extensions` 可列出全部钩子；模型侧用
  `galaxy_ext_world`），`executed:true` 只上报已执行动作，不改变内置房间。
- **没有安全门禁**：`galaxy_world_act`、`galaxy_mem_save`、`galaxy_outbox_send` 等会直接写
  本机 Hub；角色扮演动作只模拟、不改世界，但会记账。敏感内容由后端拒绝；插件不做额外内容审核。
- **动作不是现实操作**：世界动作只改 Hub 的模拟世界与动作账本；Outbox 只入队，不会自动发到
  真实联系人（需通道适配器或面板「投递」标记）。
- **人格 core 变更**：后端要求提案 + 确认；工具描述要求模型仅在用户明确确认后调用
  `galaxy_persona_confirm(approved:true)` 或带 `confirmed:true` 的更新/提升。这是提示层约束，
  不是强制授权门禁。
- **`assistant/message` 事件**：DSH 2.0.24-next 中未发现独立广播事件，本插件同时监听
  `session/event` 兜底；若宿主版本提供 `assistant/message` 也可用，两路用幂等键去重。
- **`auth: 'required'`**：按 DSH 2.0.24-next 现行插件写法传给 `webServer.register`；该版本
  host 不解析此字段（路由鉴权由宿主/部署负责），因此代理路由的可达性取决于 DSH Web 服务器
  的监听范围（默认仅本机回环）。
- **面板未在真实浏览器 + 已安装 DSH 中做视觉验收**；本包提供 21 项 mock 测试、语法检查、
  真实后端工具/自动启动冒烟与最小渲染器下的 11 个页签渲染冒烟，安装后的图标/详情页/主题
  渲染由 DSH 安装方验证。

## English summary

`dsh-galaxy-person` is a thin DSH adapter over the local Galaxy Person Hub (default
`http://127.0.0.1:18083`). It registers 19 `galaxy_*` tools — chat/state/context, memory, world,
actions, persona, outbox, plus concept-map projections (`galaxy_self_core`, `galaxy_timeline`,
`galaxy_world_model`), the L4 memory-gate reader (`galaxy_l4_gate`) and the external-world hook
(`galaxy_ext_world`) — calls `/api/dsh/prepare` before each agent step, injects a compact
`【Galaxy 人格中枢】` system-prompt section (≈2600 chars) including `self_core` (我/忆/脑/觉/识 +
emotion/values/time-river/world-model/pulse) and `【L4 记忆入口】` (low-power surface /
high-power deliberation circuit, openness, stage, persistence, intensity, gate size, L3/L4,
active cue heat, bound memories, “记忆是背景影响，不是每句必引用”), records assistant replies
via `/api/dsh/observe`, proxies `/api/galaxy/*` to the backend, and adds a “Galaxy 人格” sidebar
panel with overview, 自我核心 (self-core + L4 gate card), chat, persona review/rollback/promote,
event inspector, cues, world actions, action ledger, memory, outbox and local worker views. The
Hub must be running or auto-started from a discovered binary (the bundle ships
`bin/galaxy_person.exe` and defaults auto-start `--home` to `<repo>/.galaxy-person`); no safety
gate is added; world actions are ledgered/simulated, outbox items are only delivered by a channel
adapter, and there is **no built-in 3D renderer** (3D/embodiment adapters connect through
`POST /api/ext/world`; list hooks with `GET /api/extensions`). The concept-map faculties are
projections over the same Hub, not separate agents or a consciousness claim; the low/high-power
circuit is an overthinking/memory-entry model, not a content safety gate. See `README.md` for the
file map and test command.
