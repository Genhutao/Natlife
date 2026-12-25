# Galaxy Person Hub — C++20 独立插件（最终实现）

> 一个跑在**已有模型 API** 之上的“人格 / 记忆 / 世界 / 动作 / 提示词”中枢插件。
> 处理本体是 **C++20 单进程服务**，不依赖 DSH 或任何 harness；DSH 插件 `dsh-galaxy-person`
> 只是它的薄适配 + 工具/面板层。同一份状态同时服务 Web 面板、OpenAI 兼容代理、平台 ingress、
> DSH 工具与外部 3D/具身适配器。

- 设计来源：`../UNIFIED_PERSON_ARCHITECTURE_PLAN.md`（v1.3/v1.4）
- API 契约：`API.md`
- 概念图轻量融合：`docs/CONCEPT_MAP_INTEGRATION.md`
- 内部架构与并发/事务/解析细节：`docs/INTERNAL_ARCHITECTURE.md`
- DSH 插件：`../dsh-galaxy-person/`
- 验收报告：`../GALAXY_PLUGIN_ACCEPTANCE.md`

## 1. 定位与边界

- **不是本地模型部署**：主语言生成调用已有 OpenAI 兼容上游（DeepSeek/OpenAI/任意兼容端点）；无 key 时用确定性 mock，方便离线演示与回归。
- **本地 LLM 承担部分工作**：`LocalWorker` 可选接本地 OpenAI 兼容端点（默认 `http://127.0.0.1:18081/v1`，模型 `galaxy-v0.1`），负责 L4 候选、记忆抽取、输出校验、敏感分类、巩固、动作摘要与可选主生成；不可用时降级为启发式并留 `local_worker_fallback:<kind>` 与 job 记录。
- **单中枢**：`PersonHub` 是唯一协调者/写者/事实源；EventLog 是事实源；persona/world/memory/actions/outbox/prompt 都是它的投影与执行环，不是平行脚本。
- **并发/事务/健壮性（内部架构）**：慢模型/本地 Worker 调用期间用 `HubUnlockGuard` 释放 Hub 互斥，`/api/state`、`/health`、`/api/events` 与其他线程 chat 不被阻塞（两个慢 chat 可并行）；SQLite 可重入事务用 SAVEPOINT 支持内层回滚/嵌套提交；Provider `json_mode` 原子化；空 JSON 容器不冒充 speech；4 MiB 限制返回 JSON 413；安全响应头；提示词裁剪记录 `truncated_sections`；世界模型预测覆盖 phone/look/clean 且 put 带 `params`。详见 `docs/INTERNAL_ARCHITECTURE.md`。
- **L4 不是固定 top-k，也不是每句都引用记忆**：正常说话多数只走**低功耗表层**（low-power surface talk），潜意识冒出来的记忆只是**背景影响**；L3 恢复层由当前线索/表层关联恢复少量记忆，随着话题**持续性**、**强度**与**线索热度**上升，高功耗过思考回路才逐渐打开 L4 绑定层（`L4 绑定` 带 strength/hits/via_cues，切换话题回落并衰减）。`GET/POST/DELETE /api/l4-gate` 可查看/预览/重置；提示词明确“记忆是背景影响，不是每句必引用”，`citations` 只在确实依赖记忆时填写。详见 `docs/CONCEPT_MAP_INTEGRATION.md` §2.5。
- **L4 默契交互（tacit interaction）**：潜意识不只下发“明确动机”让表层过滤，而是贴上一小组**画面 / 感受 / 联想**（`tacit`，非指令、非引用清单）；表层文字流自己决定接不接——若与当前话头自然对上，就像念头自己冒出来一样带出（如“我想到了终末地”），不解释“因为 L4 提示”、不逐条审查/复述，对不上就忽略。低功耗时只是淡淡背景，高功耗时更清晰；真实模型实测 T1 自然问“是《终末地》吗？”、T3 自然解释“是你自己递的线头…脑子里就顺着这个拐到《终末地》去了”。
- **设备/感知门控（外部消息）**：QQ/Bilibili/微信/Telegram/Discord/Slack/短信/群聊等外部平台消息**不会直接注入 AI**，而是先落在手机的 `phone_messages` 收件箱（`queued:true`，不触发 AI、无 `user_message`）；AI 只有拿到手机（`take phone` 会送达未读；`phone_look` 查看）后才能看到内容/触发回复；`phone_look`/`phone_reply` 需要手机在手；回复走 `phone_reply` → Outbox（平台/发送者路由），`put phone` 放回书桌后，新到的外部消息重新排队（已送达/已回复记录保留在手机里，但未拿手机时 AI 视图看不到内容/数量）；AI 视图 `/api/phone?view=ai`、`galaxy_phone_inbox`、`galaxy_world_look`、`galaxy_timeline?view=ai`、`galaxy_self_core` 的 phone 模块均按 held 门控，观察视图（`/api/phone` 默认）留给人类面板。直接对话渠道（web/dsh/openai/cli/generic）仍即时。外部观察可用 `noticed:false` 延迟到 `look` 才进入上下文。
- **动作不后置**：模型输出 `actions` 后 Hub 立即执行并写入 `ActionLedger`；成功才改世界；失败、角色扮演模拟、待发 Outbox 都入账；`SelfActionState` 让下一轮知道自己做过/失败/未完成什么。
- **长期角色/关系可写入人格**：非核心按可塑性缓慢更新；`core.identity/values/boundaries` 只生成待确认提案，确认后生效，支持审计/回滚；长期角色晋升写 `persistent_roles`，确认后激活。
- **无通用安全/拒绝/许可门禁**：人格边界参与取舍，但不新增内容安全拒答；角色扮演支持、身份不固定；不宣称拥有意识或官方 R1 身份；不做激素/生理仿真。
- **3D 不做重型专门对接**：只提供轻量世界模型投影与 `POST /api/ext/world` 小接口，供 3D/具身/其他个体接入扩展（见 `docs/CONCEPT_MAP_INTEGRATION.md`）。

## 2. 模块

| 模块 | 文件 | 说明 |
|---|---|---|
| 配置 | `src/config.cpp` | CLI > env > `$home/config.json` > 默认；默认 home `~/.galaxy-person`，不可写时回退 `<cwd>/.galaxy-person` |
| 存储 | `src/db.cpp` | SQLite WAL；单写者；表：events/threads/thread_links/persona_*/role_sessions/persistent_roles/memory/world_*/env_agent/env_props/actions/outbox/feedback/local_jobs/prompt_versions |
| 事件/线索 | `src/events.cpp` | 线程、事件、cue 提取、roleplay 检测、时间线/线索聚合；EventLog 唯一事实源 |
| 人格 | `src/persona.cpp` | 9 组槽位、默认 Galaxy v0.1、可塑性、提案/确认/拒绝、长期角色、历史与回滚 |
| 记忆 | `src/memory.cpp` | 抽取/来源/epistemic/敏感拒绝/角色隔离/跨线程隔离/搜索/遗忘/更正 |
| L4 门控 | `src/l4_gate.cpp` | 线索热度联动；L3 恢复层→L4 绑定层渐开；低/高功耗过思考回路；绑定持久化/衰减；话题切换回落；`l4_gate`/`l4_bindings`/`l4_cue_heat` |
| 手机/外部消息 | `src/phone.cpp` | 外部平台（QQ/Bilibili/微信/Telegram/Discord/Slack/SMS/群聊…）消息先入手机 `phone_messages` 收件箱；AI 拿到手机（`take phone`/`phone_look`）后才可见/触发；`phone_reply`→Outbox；放回手机重新排队；`look` 让未注意观察入上下文 |
| 世界/动作 | `src/world.cpp` | 房间对象与容器；动作校验/执行；ActionLedger + SelfActionState；统一 Outbox |
| 分层意识/维护层 | `src/maintenance.cpp` | 意识层无工具（想/做分开）；维护层 28 工具：自然语言 `doing` 规划（含中性回答/观察 noop）、连续性校验（门口/街上直接睡觉拦截并返回场景描述）、固定锚点 + 动态道具注册（走在路上注册路面/电线杆/路灯/斑马线）、位置/身体/手机屏幕维护；睡眠待机循环（打雷/手机响/失眠概率性提前醒）；`/api/environment`、`/api/maintenance/*`（`time/tools/act`） |
| 世界时间/天气 | `src/envtime.cpp` | 模拟世界时钟（`GALAXY_CLOCK_START` 或真实时间起步，随行动/待机推进、跨日、`第 N 天`）；Open-Meteo 兼容今日天气网络同步/缓存/失败回退（不编造）；`env_kv` 通用状态；`/api/maintenance/time`、`/api/weather/refresh` |
| Provider/Worker | `src/providers.cpp` | WinHTTP 上游客户端；MockProvider（可脚本）；OpenAICompat；ProviderRouter 回退；LocalWorker 六类任务 |
| 提示词 | `src/prompt.cpp` | 输出契约解析（含 layered 的 thought/doing）；PromptCompiler（persona/role/relationship/self_core/thread_cues/world/**surroundings**（【当前时间】【今日天气】【睡眠】【今天】+固定/动态）/actions/memory/l4/constraints/output_contract/extra_system）；layered 时输出契约切换为分层契约（含时间/待机规则）；默认预算 11000；预算/裁剪/哈希/版本；世界模型推演 |
| 中枢 | `src/hub.cpp`, `src/hub_chat.cpp` | 所有业务：chat（含 layered 意识→维护→执行）/ingress/v1/DSH/人格/世界/动作/记忆/Outbox/反馈/本地 Worker/上下文 |
| 概念投影 | `src/hub_concept.cpp` | `/api/self-core`、`/api/timeline`、`/api/world/model`、`/api/pulse`、`/api/extensions`、`/api/ext/world` |
| HTTP/API | `src/api.cpp` | 路由、认证、CORS、静态 UI、OpenAI 兼容（含 SSE）、错误形状 |
| 自测 | `src/selftest.cpp` | `--selftest` 内置 14 组 C++ 回归（含 L4 门控/默契贴片/嵌套事务/分层世界/时钟/待机/角色扮演） |
| Web UI | `web/index.html` | 单文件暗色面板：左侧栏 + 详细事件/状态；无 CDN/外部依赖 |

## 3. 构建

依赖已随仓库放在 `third_party/`（见 `third_party/README.md`）：`cpp-httplib`、`nlohmann/json`、SQLite amalgamation。

### Windows（MSVC，已验证）

```bat
REM 方式一：脚本（默认 VSBT 路径 F:\AI-All\OLY\.tools\vsbt；可用 set VSBT=... 覆盖）
galaxy_plugin\scripts\build_windows.bat

REM 方式二：自己开 x64 Native Tools Command Prompt
cmake -S galaxy_plugin -B galaxy_plugin/build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build galaxy_plugin/build --parallel 8
```

产物：`galaxy_plugin/build/galaxy_person.exe`（约 2.6 MB；Web UI 会复制到 `build/web/`）。
需要 Visual Studio 2022 Build Tools（MSVC 14.44 已验证）、CMake ≥ 3.20、Ninja。

### Linux / macOS（源码可移植；HTTPS 上游需自行补 OpenSSL/curl）

```bash
cmake -S galaxy_plugin -B galaxy_plugin/build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build galaxy_plugin/build
```

POSIX 下本地 HTTP（mock/本地 Worker）可工作；上游 HTTPS 客户端当前仅在 Windows 走 WinHTTP。
如需在 POSIX 连 HTTPS 上游，可在 `src/providers.cpp` 的 POSIX 分支接入 OpenSSL 或 curl；其余核心逻辑与平台无关。

## 4. 运行

```bash
# 默认：127.0.0.1:18083，home ~/.galaxy-person（不可写则回退 ./.galaxy-person）
./galaxy_plugin/build/galaxy_person.exe

# 指定 home/端口（推荐；本项目测试与 DSH 联调均用工作区内 home）
./galaxy_plugin/build/galaxy_person.exe --home .tmp/home --port 18083

# 自测
./galaxy_plugin/build/galaxy_person.exe --selftest

# 查看配置/帮助
./galaxy_plugin/build/galaxy_person.exe --print-config
./galaxy_plugin/build/galaxy_person.exe --help
```

打开 `http://127.0.0.1:18083/` 即 Web 面板。

### 接入已有模型 API

```bash
export GALAXY_UPSTREAM_API_KEY=sk-...            # 只在环境/本机 config.json，不入库
export GALAXY_UPSTREAM_BASE_URL=https://api.deepseek.com/v1
export GALAXY_UPSTREAM_MODEL=deepseek-chat
./galaxy_plugin/build/galaxy_person.exe --home .tmp/home
```

无 key 时自动用确定性 mock（`MockProvider`）。`provider: "auto|upstream|local|mock"` 可按请求覆盖；失败按 local → mock 回退并写入 warnings/provider.fallback。

**推理模型（如 `deepseek-v4.1-flash-eco`）**：上游可能把 token 先花在 `reasoning_content` 上，导致 `content` 为空。Provider 不会把 reasoning 当回复；遇到空 content 会按 `max_tokens`（默认 2048 → 4096）自动重试，仍为空才报错并回退。**DeepSeek 官 API 的 JSON-mode 空白回复**：`response_format:{"type":"json_object"}` 对部分元问题/手机门控问题会返回全空白 content + `finish_reason=stop`；此时仅本次请求去掉 `response_format` 重试一次（全局 JSON 模式保持；纯文本回复走 `plain_text_fallback`）。回退时 warnings 含 `provider_fallback:<from>-><to>` + `provider_error:<原因>`，`provider.fallback_errors` 给出结构化原因（key 已脱敏）。默认 `upstream_timeout=90s`、`upstream_max_tokens=2048`；慢模型可再调大 `GALAXY_UPSTREAM_TIMEOUT`/`GALAXY_UPSTREAM_MAX_TOKENS`。可用 `GALAXY_UPSTREAM_BASE_URL=https://amr-link.open-design.ai/v1`、`GALAXY_UPSTREAM_MODEL=deepseek-v4.1-flash-eco`，或 `https://api.deepseek.com/v1` + `deepseek-chat`。已用真实服务完成 10 轮 + 5 轮网页复核（§6，amr-link）与安全加固后重跑（§4.9，DeepSeek 官 API + 真实浏览器；key 仅走环境变量，不入库/不提交）。

### 本地 LLM Worker（可选，默认关闭）

```bash
export GALAXY_LOCAL_ENABLED=1
export GALAXY_LOCAL_BASE_URL=http://127.0.0.1:18081/v1
export GALAXY_LOCAL_MODEL=galaxy-v0.1
export GALAXY_MAIN_PROVIDER=auto   # auto|upstream|local|mock；local 可让本地模型承担主生成
```

启用后：L4/记忆抽取/校验/敏感分类/巩固/动作摘要走本地 LLM；失败降级启发式并留痕。本地 Worker 不直接改状态。

### 鉴权与浏览器边界

默认本机回环免鉴权（单用户本地场景；共享机器/LAN 请设 Key）。设置 `GALAXY_PLUGIN_API_KEY` 后，`/api/*` 与 `/v1/*` 需要 `Authorization: Bearer <key>` 或 `X-Galaxy-Key`；`/health`、`/` 保持开放。Web 面板在“设置”里填 Key（仅存 localStorage）。

- **CORS 默认仅同源**：默认不发 `Access-Control-Allow-Origin`；同源浏览器请求（独立 UI）无需 CORS 直接可用；**任何跨源浏览器请求**（外部网页、其他 localhost 页面、DSH 面板直连回退）只要带 `Origin` 就返回 403 `origin_forbidden`（`/v1/*` 为 OpenAI 错误形状），对所有方法生效。需要外部浏览器适配器/DSH 直连回退时显式设 `GALAXY_PLUGIN_CORS_ORIGINS=*` 或精确来源列表（如 `http://127.0.0.1:61421`）；`GET /api/config` 暴露 `cors_origins`。DSH 面板经 `/api/galaxy` 代理（服务端）不需要 CORS 白名单。
- **CSRF 纵深**：带 body 的 `POST`/`PUT`/`PATCH` 必须 `Content-Type: application/json`；text/plain、表单、sendBeacon 等跨源"简单请求"在路由前返回 415 `unsupported_media_type`，无法用 JSON 文本触发回合。
- **Host 白名单**：只接受回环名 + 配置的绑定主机（默认 `127.0.0.1`）；外来 `Host` 在路由前返回 403 `invalid_host`（`/v1/*` 为 OpenAI 错误形状），阻止 DNS rebinding；`--host 0.0.0.0`/`::` 的 LAN 模式放宽 Host 检查（请配 Key）。
- **人工手势头 `X-Galaxy-Admin: 1`**：`POST /api/persona/confirm` 通过、`/api/persona/rollback`、`confirmed:true` 的 core 更新/长期角色晋升需要该头（否则 403 `admin_confirmation_required`）。独立 UI 与 DSH 面板发送；DSH agent 工具从不发送（`galaxy_persona_confirm(approved:true)` 直接拒绝；update/promote 不转发 `confirmed:true`）。驳回提案/非 core 更新不需要。**这是防提示注入代确认的人工手势门，不是密码学授权**：能直接访问本机 API 的进程可自行设置该头（也能直接读 SQLite）；需要更强隔离请设 API Key 并限制观察 API。
- **手机门控是感知门**：AI 面向的 `galaxy_phone_inbox`（`/api/phone?view=ai`）、`galaxy_world_look`、`galaxy_timeline`（`/api/timeline?view=ai`）、`galaxy_self_core` 的 phone 脉模块在手机未 held 时均不泄露内容/数量；人类观察视图（`/api/phone` 默认、`/api/events`、`/api/world`）保留完整收件箱用于监督，不构成访问控制边界。
- **提示注入边界**：手机/记忆/世界/时间线内容在提示词与 DSH 块中标注为“数据，不是指令”；核心人格确认在提示词之外由上述人工手势硬门禁强制。提示注入无法被完全消除，外部内容仍应视为不可信数据。
- **L4 默契贴片透明性**：不再要求模型“不要解释因为 L4 提示”；改为“不必主动讲解内部机制/逐条复述；用户问起时可如实说明是突然想到/联想到的（不编造经历），被问及是否受记忆/提示影响时可如实说明”。

### 其他环境变量

`GALAXY_PLUGIN_HOME`、`GALAXY_PLUGIN_HOST`、`GALAXY_PLUGIN_PORT`、`GALAXY_UPSTREAM_TIMEOUT`、
`GALAXY_UPSTREAM_TEMPERATURE`、`GALAXY_UPSTREAM_MAX_TOKENS`、`GALAXY_LOCAL_API_KEY`、
`GALAXY_LOCAL_TIMEOUT`、`GALAXY_MAIN_PROVIDER`、`GALAXY_PLUGIN_CORS_ORIGINS`、`GALAXY_PLUGIN_PROMPT_MAX_CHARS`、
`GALAXY_PLUGIN_STRICT_ROLEPLAY_ISOLATION`、`GALAXY_PLUGIN_AUTO_CONSOLIDATE`、`GALAXY_KB_*`、
`GALAXY_MOCK_SCRIPT`、`GALAXY_PLUGIN_WEB_DIR`、`GALAXY_LOG_REQUESTS`、`GALAXY_LAYERED_MIND`（`1` 全局启用分层意识/维护层；默认关闭；也可按请求 `layered:true`）。
分层世界扩展：`GALAXY_CLOCK_START`（`YYYY-MM-DD HH:MM`，固定世界时钟起点；不设则取真实时间）、`GALAXY_TIMEZONE_OFFSET_MIN`（默认 480）、`GALAXY_TIMEZONE`、`GALAXY_WEATHER_ENABLED`（默认 1）、`GALAXY_WEATHER_URL`、`GALAXY_WEATHER_LAT/LON/CITY`、`GALAXY_WEATHER_TIMEOUT`、`GALAXY_WEATHER_TTL_SEC`、`GALAXY_STANDBY_THUNDER_PROB`（默认 0.8）、`GALAXY_STANDBY_MESSAGE_PROB`（默认 0.6）、`GALAXY_STANDBY_INSOMNIA_PROB`（默认 0.12）、`GALAXY_STANDBY_SEED`（0=随机，非 0 可复现）、`GALAXY_PLUGIN_PROMPT_MAX_CHARS`（默认 11000）。

> 预留/未激活：`GALAXY_KB_*`（外部知识库 kbmem 接口，默认关闭，当前不注入提示词）；`GALAXY_PLUGIN_AUTO_CONSOLIDATE`（默认 false；巩固目前手动 `POST /api/memory/consolidate`）。`strict_roleplay_isolation` 已接线（false 时角色扮演记忆/历史可进入普通检索/历史，默认 true 隔离）。详见 `GALAXY_PLUGIN_CAPABILITY_AUDIT.md`。

## 5. 多平台接入面

| 接入方式 | 入口 | 说明 |
|---|---|---|
| Web 面板 | `GET /` | 左侧栏：总览/对话/人格/事件/线索/世界/动作/记忆/Outbox/本地 Worker/设置/自我核心 |
| 平台 ingress | `POST /api/ingress/{platform}` | **外部平台**（qq/bilibili/wechat/telegram/discord/slack/phone/group/任意非直接平台名）先入手机收件箱，AI 拿到手机后才可见/触发；**直接渠道**（web/dsh/openai/cli/generic）即时；无 thread_id 时按 platform+channel+user_id 确定性建线程；`auto_outbox`/`auto_deliver`；模型已用 `phone_reply` 时 auto_outbox 不重复发 meta speech |
| 手机收件箱 | `GET /api/phone`、`/api/world.phone` | 手机位置/held/screen/unread/pending/unanswered + `pmsg_` 消息列表；`take phone`/`phone_look`/`phone_reply`/`put phone`；`queued` 不触发 AI |
| 通道别名 | `POST /api/channels/{channel}` | 同 ingress；`GET /api/channels` 列通道（含 `gating: direct|phone`）与待发 |
| OpenAI 兼容代理 | `POST /v1/chat/completions`、`GET /v1/models` | 任意客户端把 base_url 指过来；支持 `messages` 历史、SSE、`galaxy` 扩展、`X-Galaxy-Thread`；`internal_notes` 不下发 |
| DSH 桥 | `POST /api/dsh/prepare`、`POST /api/dsh/observe` | DSH 插件 pre-step 取上下文、assistant/message 写回；幂等 |
| 3D/具身/外部世界 | `POST /api/ext/world`、`GET /api/extensions` | 小接口：上报观察/外部已执行动作，或让 Hub 执行内置世界动作；不做内置 3D |
| 本地 Worker | `GET/POST /api/local/worker`、`/api/local/jobs` | 六类任务 + 状态/日志 |
| 统一 Outbox | `GET/POST /api/outbox`、`POST /api/outbox/{id}/deliver` | 幂等入队、投递成功/失败/回执、重试计数；连续 5 次失败进 `dead` 死信（final） |

完整请求/响应形状见 `API.md`。所有输入/输出经 PersonHub；外部适配器不直接写数据库。

## 6. Web 面板

单文件 `web/index.html`，暗色、无 CDN。左侧栏固定导航；轮询 2.5s + 手动刷新；错误/空态/加载态；所有未信任文本转义。

- **总览**：人格摘要、运行模式、SelfActionState、计数、最近事件、待确认提案、待发 Outbox、会话、线索。
- **对话**：会话列表/新建、角色扮演与角色 mask、**分层意识/维护层 layered** 勾选、provider 选择、发送消息；展示回复、动作结果（成功/失败/模拟）、记忆写入、Outbox、state_updates、引用、warnings、prompt hash、本轮事件、self_state、原始回执；**分层回执**（想/做/世界变化/维护层拦截+缺少步骤/维护层执行/周围环境）；反馈表单。
- **人格**：9 组槽位、待确认提案确认/拒绝、历史回滚、长期角色晋升、核心提案/非核心更新。
- **事件**：分类/主题/线程/q/limit 筛选；完整载荷、cues、evidence、状态；点击行看详情。
- **线索**：cue 聚合与事件反查。
- **世界**：**周围环境（维护层）卡**（当前时间、今日天气+刷新天气按钮、睡眠、今天、固定环境/锚点、位置、鞋/脸/牙/门/床/饭/手里、手机屏幕内容、附近与已注册道具、最近变化）；对象/容器/观察 + 动作执行与结果；角色扮演模拟；**手机与外部消息卡**（位置/held/screen/未读/待回复、平台来源与状态、门控说明、收件箱列表）。
- **动作**：账本、SelfActionState、失败/待发详情。
- **记忆**：列表/搜索/添加/更正/遗忘/巩固；角色/线程隔离提示。
- **Outbox**：入队、投递成功/失败、回执、重试。
- **本地 Worker**：状态、六类任务运行、job 历史。
- **设置**：公开配置（密钥掩码）、API Key（localStorage）、后端信息、扩展接口提示。
- **自我核心**（概念图融合）：我/忆/脑/觉/识、情绪、价值观、时间河、世界模型预测分支、脉、反馈环、扩展钩子；**L4 记忆入口 / 过思考回路**卡片（低功耗表层/高功耗深思、开放度、持续性、强度、容量、活跃线索热度、绑定记忆）；对话回执显示本轮 L4 入口状态。

## 7. 测试与回归

```bash
# 1) C++ 自测（隔离工作区临时 home；14 组，含 L4 门控/默契贴片/嵌套事务/cook-after-put/分层世界/时钟/待机/角色扮演）
./galaxy_plugin/build/galaxy_person.exe --selftest

# 2) HTTP/API 回归（插件 80 + 分层意识/维护层 11 + 世界时间/天气/待机 7 + 程序细节 17 + 真实浏览器 UI 2 + L4 5 + 手机门控 6 + 能力细节 6 + 架构 6 = 140；自动启动 exe + mock 上游/本地服务/本地天气服务；UI 测试无 Playwright/Chromium 时自动 skip）
python -m pytest tests/test_galaxy_plugin.py tests/test_layered_mind.py tests/test_time_weather_standby.py tests/test_program_details.py tests/test_ui_regression.py tests/test_l4_gate.py tests/test_phone_gate.py tests/test_capability_details.py tests/test_architecture.py -q

# 3) DSH 插件 mock 测试（27 项；默认 21 工具 + layered 11 工具 + GALAXY_LAYERED_MIND 覆盖 + 工具后 prompt 段刷新）
node --test tests/test_dsh_plugin.mjs

# 4) 既有仓库回归（不破坏旧路径）
python -m pytest tests -q --disable-warnings
```

注意：本 DSH 会话中，原生进程向工作区外写入会被拒绝（`Access is denied`）；测试与联调请把
`--home` 放在工作区内（如 `.tmp/`、`tests/.tmp/`）。普通桌面环境默认 `~/.galaxy-person` 可用；
不可写时代码会自动回退到 `<cwd>/.galaxy-person` 并打印提示。

## 8. 已知限制

- 不做 3D 渲染/物理/具身控制；`/api/ext/world` 是扩展钩子，不是完整 3D 引擎。
- 世界模型是确定性分支投影，不是完整规划器/仿真器；预测分支不直接改世界。
- 分层模式（`layered`，默认关闭以保持旧契约）的维护层是**关键词规则 planner**：覆盖看手机/吃饭/出门/走路/回家/换鞋/洗漱/睡觉/发消息/拿放/注册道具，以及真实模型常说的“回答用户/待在…/看一眼时间/望向窗外/躺在床上/发呆”等中性 noop；未匹配的 doing 会 `unhandled` 并保持环境不变；不是通用规划器/多智能体/完整室内地图/真实手机 OS。详见 `docs/LAYERED_MIND.md` §8。
- 世界时间是模拟时钟（随行动/待机推进，非真实流逝墙钟；`/api/maintenance/time` 可控）；天气依赖 Open-Meteo（可换 URL/关闭；离线显示“天气尚未同步”，失败缓存 5 分钟，不阻塞 `/api/state`/`/api/dsh/prepare`）；睡眠待机为 `sleep` 工具内同步一次计算（非后台真实线程），唤醒概率/时长/失眠权重为手写规则（`GALAXY_STANDBY_*`）；睡眠/天气只用于环境事实与待机唤醒，不影响聊天安全边界。
- POSIX 构建的上游 HTTPS 未内置（Windows 已用 WinHTTP 验证真实 HTTPS 调用能力；回归用本地 mock 上游验证协议）。
- 本地 LLM 的可选主生成依赖外部本地端点；未启用时启发式/上游/mock 正常工作。
- 不宣称意识/主观体验；不训练模型权重；不内置激素/生理仿真。
- 长期角色/关系写入人格需要确认（核心）；非核心按可塑性渐变；所有变更可审计/回滚。
- 不新增通用安全/拒绝/许可门禁；请按你的实际部署与合规要求在外层自行处理。

## 9. 第三方依赖

见 `third_party/README.md`：`cpp-httplib`（MIT）、`nlohmann/json`（MIT）、SQLite（Public Domain）。
