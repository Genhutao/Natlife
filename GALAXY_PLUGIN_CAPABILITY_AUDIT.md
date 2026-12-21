# Galaxy Person Hub · 能力逐项审计（"是否每一项都用心完成且具备充分细节？"）

> 日期：2026-12-21｜对应提交：`5b6b2d4` 之后的本轮（设备门控/能力补全，见 §6）
> 结论先说：**核心能力是深实现、有代码/契约/测试/真实模型四层证据；但不能说"每一项都同等完整"**。有 3 类必须如实标注：① 明确预留未接线（KB、auto_consolidate）；② 有边界的能力（世界为单 agent 符号场景：旧紧凑房间 + 分层模式的家/街道固定锚点与动态道具；无内置 3D、无内置真实平台网络传输、非向量记忆检索；分层维护层为关键词规则 planner）；③ 本环境未实测项（真实本地模型、DSH 面板实景视觉、POSIX HTTPS）。本文件逐项给出证据与缺口，不用"全部完成"一笔带过。

## 0. 审计方法与分级

- 分级：**A = 深实现**（独立模块 + 契约 + 正/反/边界测试 + 真实链路/真实模型或 UI 实测）；**B = 可用但有明确边界**（功能真实、测试覆盖，但范围/深度有限）；**C = 预留/未接线**（配置或占位存在，不应当作已完成能力）。
- 证据来源：`galaxy_plugin/src/*`（约 1.2 万行 C++）、`API.md`、`web/index.html`、`dsh-galaxy-person/`、`tests/*`、`--selftest`、真实上游 `deepseek-v4.1-flash-eco` 复核、Playwright 真实网页/真实后端。
- 本轮针对审计发现直接修复的项：外部消息手机门控（用户纠正）、反馈列表详情、`look`/未注意观察、`strict_roleplay_isolation` 接线、Outbox 死信、角色退出/身份提问误判、推理模型空 content/JSON mode、`put` 到桌面、真实模型重复 outbox、`auto_consolidate` 默认值/文档。

## 1. 能力矩阵

| # | 能力 | 级别 | 内部细节与证据 | 已知边界/缺口 |
|---|---|---|---|---|
| 1 | C++ 单中枢 / SQLite / 事件源 / 线程 / 线索 / 幂等 | **A** | `hub.cpp`/`events.cpp`/`db.cpp`；单写者 WAL；线程/事件/cue/链接/幂等键；事件分类/时间线/线索聚合；并发与幂等 pytest；`--selftest` | 单进程；**CORS 默认仅同源**（跨源 Origin 403；`GALAXY_PLUGIN_CORS_ORIGINS` 显式白名单；非 JSON body 415；Host 白名单）；无速率限制/TLS；无分布式多写 |
| 2 | 人格 9 组 / 可塑性 / 核心确认 / 回滚 / 长期角色 / 关系 | **A** | `persona.cpp` 541 行；9 组字段、默认档案、core→提案、确认/拒绝、历史/回滚、长期角色晋升、relationship；**核心确认/回滚/confirmed core 更新/confirmed 晋升需 `X-Galaxy-Admin` 人工手势（agent 工具不能代确认）**；pytest 多组 + selftest | 情绪/关系是数值投影，不是生理/激素仿真（按用户要求不做）；关系变化依赖模型/反馈输入；admin 头是本机人工手势而非密码学授权（本机进程可设/可读库） |
| 3 | 记忆：抽取/来源/敏感/隔离/检索/更正/遗忘/巩固/引用 | **A-** | `memory.cpp`；heuristic+local+model 三来源、敏感拒绝、roleplay/跨线程隔离（`strict_roleplay_isolation` 已可切换）、L4 检索、更正/遗忘/巩固、citations 校验；pytest 多组 | 检索是线索/字符 n-gram + L4 绑定，**不是向量语义检索**；真实模型下多来源会重复落库（T1 5 条、T6 2 条、网页 T4/T5 近似重复；检索/引用正确，待做跨来源语义去重）；自动巩固未启用（见 #15） |
| 4 | L4 记忆入口（L3→L4 渐开、线索联动、高低功耗过思考回路、默契交互） | **A** | `l4_gate.cpp` 680 行；`l4_gate`/`l4_bindings`/`l4_cue_heat`；首轮半开→持续/强度/明确回忆→高功耗绑定→切题回落/衰减；预览只读；`GET/POST/DELETE /api/l4-gate`；**`tacit` 默契贴片（画面/感受/联想，非动机指令）** + `L4 潜意识贴片` 提示词段/约束 9/`core.jue.tacit`/`local_worker.l4.tacit`；selftest + 5 专项 + 真实 10 轮 + 真实网页 5 轮 + 真实默契实验 | 强度/持续性/线索热度是启发式权重（可调但非学习）；话题键/兜底联想偶尔含 n-gram 片段（已过滤泛化词，仍非语义模型）；`tacit` 是启发式贴片（标题/匹配线索/mood），不是真正的图像/情绪生成；真实模型行为受模型自身影响（如 T1 主动 take phone，属合理） |
| 5 | 提示词编译 / 预算 / 版本 / 解析 / 输出契约 | **A** | `prompt.cpp` 1000+ 行；12 段（persona/role/relationship/self_core/thread_cues/world/phone/actions/memory/l4/constraints/output_contract + extra_system）；预算裁剪、hash、版本、sections；parser 容错（fenced/plain fallback/未知键丢弃）；`response_format`；真实模型 JSON 化后 10 轮 0 plain fallback | 纯文本兜底仍可能丢结构化字段（JSON mode 已大幅缓解）；prompt 上限 9000 字符（可配）；无 KV/前缀缓存；`auto_consolidate` 等见 #15 |
| 6 | Provider / 真实上游 / 本地 Worker / 回退 | **A-** | `providers.cpp` 1000+ 行；mock/upstream/local 路由；WinHTTP；reasoning 空 content 重试 2048→4096、不泄露 reasoning；`response_format` 自动降级；**JSON 模式空白 content（DeepSeek 官 API 实测）仅本次请求去 JSON 重试**；回退诊断 `provider_error`/`fallback_errors`（key 脱敏）；SSE；回退链；本地 Worker 6 类任务 + 本地主生成；真实上游已验证（DeepSeek 官 API + 此前 amr-link） | **真实本地模型端点未测**（本机 18081 未启用；仅 mock 协议 + 启发式）；POSIX HTTPS 未内置（WinHTTP 已验证）；验证/敏感/巩固的启发式较朴素（本地模型可接管）；amr-link key 会话缓存截断未复测 |
| 7 | 世界 / 动作 / 账本 / 自我动作状态 / 预测 | **B+** | `world.cpp` 650+ 行；6 对象/2 容器；take/put/move/use/cook/clean/read/rest/phone_look/phone_reply/look；校验/失败不改世界；ActionLedger/SelfActionState；world_observed；预测分支；`--selftest` + 多组 pytest | **紧凑演示房间，不是通用物理/多房间仿真**；无 agent 位置/距离约束（take 不要求走到桌边）；move 不校验地点存在；世界模型是确定性分支，不是规划器；无内置 3D |
| 8 | 手机 / 外部消息门控（本轮新增 + 评审加固） | **A** | `phone.cpp` 480+ 行；`phone_messages`；外部平台 ingress 先入收件箱不触发 AI；`take phone` 送达、`phone_look`/`phone_reply` 需在手、`put phone` 回桌后**新到**消息重新排队；AI 面向视图全部 held 门控：`/api/phone?view=ai`（未 held 无内容/数量/存在性）、`galaxy_phone_inbox` 走 `view=ai`、`galaxy_world_look` 不泄露数量、`/api/timeline?view=ai` 隐藏手机事件并重算 total、`galaxy_self_core` 隐藏 phone 脉模块；人类观察视图 `/api/phone` 默认、`/api/events`、`/api/world` 保留完整收件箱用于监督；`phone_reply`→Outbox；6 专项 + 架构/DSH 测试 + 真实模型 5 轮 | **AI 感知门，不是访问控制**：观察 API/本机进程仍可读收件箱；拿到手机后待处理消息在**下一轮**进入上下文（take 不递归触发 AI）；无距离/位置模型；内置世界只有手机这一终端；外部平台网络收发需适配器（见 #9） |
| 9 | 多平台 ingress / channels / Outbox / 投递 | **B+** | 直接渠道 vs 手机门控；确定性线程；`auto_outbox`/`auto_deliver`；幂等 outbox；回执/失败/重试计数/5 次失败 `dead`；channels 带 gating；pytest + 真实 `/v1`/SSE/ingress 微信/QQ | **没有内置 QQ/Bilibili/微信等真实协议客户端**：`ingress` 接收适配器转发，Outbox 由适配器 `deliver` 回执；`channels` 是静态能力清单；实际网络发送在外部适配器（明确契约，不冒充已接通） |
| 10 | 反馈 / 人格调整 / 关系调整 | **A-** | `feedback` 事件 + `feedback` 表；rating/text/adjustments/relationship/warnings；列表 join 事件载荷（本轮修复）；core 走提案；pytest | 列表是 join 事件（不冗余存列）；反馈对关系的影响按可塑性缩放；无自动学习/训练 |
| 11 | 概念图投影：自我核心/时间河/世界模型/脉/反馈环/扩展钩子 | **B+** | `hub_concept.cpp` 650+ 行；五枢、情绪/价值观、时间河（epistemic 标签）、世界模型预测、脉模块计数、反馈环说明、`/api/ext/world`（observation/state/action execute/report）、`/api/extensions`；pytest + selftest | **是同一 Hub 的投影/只读视图，不是独立认知模块**；世界模型是确定性分支；脉是最近 500 事件计数；无 3D/具身渲染；扩展钩子有 observation 未注意（noticed:false→look）与 action report/execute |
| 12 | DSH 插件（工具/预步/写回/代理/面板/autoStart） | **A-** | `dsh-galaxy-person/`：默认 21 工具（旧 20 + 只读 `galaxy_environment`；`galaxy_phone_inbox` 走 AI 视图）；**layered 模式 11 工具**（`galaxy_mind_turn` + 10 只读，无动作/写工具）；pre-step 传 layered；systemPrompt（含手机门控/默契贴片/数据边界/**`【周围环境】`**/分层契约）；observe 写回；`/api/galaxy` 代理（**自加同源守卫 + admin 转发**）；React 面板（手机卡/默契贴片/**周围环境（维护层）卡**）；autoStart（**无 PATH 搜索 + SHA-256 固定 + 最小 env**）；幂等、`engines.dsh` 兼容声明；**26 mock 测试**（含 layered 11 工具/mind-turn/环境工具/周围环境+分层契约）；已安装 applied；日志 autoStart；实时 pre-step/observe 落库；队友实跑手机 15/15、tacit 9/9、client 35–39/39 | **DSH 面板实景视觉未截图**（Web 401 鉴权，未绕过）；**分层/加固后未重做真实 DSH 宿主实跑**（mock 26 + 后端 112 + 真实 Chromium 分层/跨源/UI smoke + 真实模型覆盖）；DSH 内主模型由宿主决定；真实外部平台适配器投递未测（仅 Outbox 入队/回执契约） |
| 13 | Web 面板（12 面板/详细事件状态/手机卡/L4 卡/默契贴片/周围环境+分层回执） | **A-** | `web/index.html` 单文件；12 导航；总览/自我核心/对话/人格/事件/线索/世界/动作/记忆/Outbox/Worker/设置；事件抽屉、回执、L4 卡、默契贴片、手机卡、**周围环境（维护层）卡**、**layered 勾选 + 分层回执（想/做/世界变化/拦截）**、新 topic 摘要；Playwright 真实后端/真实模型/移动端/无 console error；手机专项 38/38、tacit 23/24（1 条非 bug 空态断言）；**layered 真实模型+真实浏览器 smoke 通过** | 轮询 2.5s（非 SSE 推送）；长会话聊天回执可能把回复顶到视口上方；无虚拟滚动；主题固定暗色；无 i18n 切换（仅中文面板 + DSH locale）；selfcore 的 tacit 来自最新 self-core，可能与所选线程 gate 快照略不同步（回执用 turn-local tacit，最准）；环境卡每次世界页刷新拉 `/api/environment`，非独立推送 |
| 14 | 安全 / 运维细节 | **A-** | API key（Bearer/X-Galaxy-Key）保护 `/api` 与 `/v1`，错误不回显 key；body 4MB；SQL 参数化；静态文件固定查找；敏感记忆拒绝；**CORS 默认仅同源 + 跨源 Origin 403 + 非 JSON 415 + Host 白名单**；**`X-Galaxy-Admin` 人工手势硬门禁（core 确认/回滚/晋升）**；数据边界；XSS 转义；密钥只 env/config；真实 Chromium 跨源拦截 smoke | 本机回环默认免鉴权（本机进程/同用户可访问；共享机器/LAN 请设 key）；admin 头非密码学授权；提示注入只能缓解；无速率限制/TLS；SQLite 明文；无审计日志轮转 |
| 16 | 内部架构：并发/事务/解析/HTTP 健壮性（专项） | **A-** | `HubUnlockGuard` 慢 I/O 释放 Hub 锁（实测慢模型期间读接口 <0.5s、双慢 chat 并行 <1.75s）；`Database::transaction` 嵌套 SAVEPOINT；Provider `json_mode` 原子；空 JSON 容器特判；`truncated_sections` 元数据；预测分支上限 20+put params；安全头+413 JSON；`docs/INTERNAL_ARCHITECTURE.md`；`tests/test_architecture.py` 6 项 + selftest 13 组 | `hub_chat.cpp` 仍偏大（chat/ingress/v1/DSH/local 约 1.8k 行，待拆）；同线程并发 chat 无 turn 队列（事件可能交错）；无版本化迁移框架；无速率限制/TLS；详见架构文档 §9 技术债 |
| 18 | 分层意识 / 维护层 / 执行层（2026-12-21 用户需求） | **A-** | `src/maintenance.cpp` + `env_agent/env_props`；意识层无工具只输出想/做（`thought/doing`，actions/outbox/state_updates 被忽略）；维护层 25 工具（`doing` 关键词 planner → 连续性 precheck → 执行）；固定锚点（家 10 + 街道 7）+ 动态道具注册（走在路上注册路面/人行道/电线杆/路灯/斑马线/路缘；`register_prop`）；身体/位置/手机屏幕（主屏/聊天/应用/屏幕行）；专属 `surroundings` 段（固定+动态，所有模式）；`/api/environment`、`/api/maintenance/tools|act`；连续性：门口/街上直接睡觉→拦截返回场景描述+缺少步骤且不改状态；blocked 时可见 speech=场景描述；9 项分层 pytest + DSH layered 11 工具/2 测试 + 真实 `deepseek-flash`（看手机/回复/吃饭/走在路上注册道具/门口与街上拦截/完整入睡）+ 真实浏览器（分层回执/环境卡/拦截/0 错误） | 维护层是**关键词规则 planner**（非通用规划器/LLM tool-use/多智能体）；未匹配 doing→`unhandled` 不改环境；家庭/街道为单 agent 符号场景（无坐标/路径/多人/真实时间天气）；手机屏是结构化文本非真实 OS；睡前/吃饭等连续性为手写前置条件；layered **默认关闭**（opt-in），旧模式默认不变；真实 DSH 宿主的 layered 实跑未做 |
| 17 | 安全评审 7 项"硬伤"加固（2026-12-21 评审轮） | **A-** | CORS 默认仅同源（跨源含 localhost 403）+ CSRF 非 JSON 415 + Host 白名单；DSH 代理自加同源守卫/不依赖 `auth:'required'`；无 PATH 搜索 + 内置 exe SHA-256 固定 + 最小子进程 env；手机 AI 视图（phone/timeline/self_core/world_look）全门控；`X-Galaxy-Admin` 核心确认硬门禁（agent 工具不能代确认）；数据边界 + 默契贴片透明化；`engines.dsh` + 24 DSH mock；真实 Chromium 跨源拦截 + 同源 UI 3 轮 smoke；**真实模型重跑（DeepSeek 官 key）**：T3 透明说明、手机门控、held-ingress 注入拒绝、记忆注入拒绝、真实浏览器 3 轮；并修掉真实模型暴露的 JSON-mode 空白回退 | 回环单用户默认免鉴权（本机信任模型）；admin 头非密码学授权；提示注入无法消除；**amr-link 对用户先后两把 key 均返回 401**（官 API 正常），amr-link `deepseek-v4.1-flash-eco` 未复测；长线程记忆注入轮曾因 `reasoning_only=true`（4096 tokens 全用于 reasoning）回退 mock，新线程正常（诊断已暴露）；加固后真实 DSH 宿主/面板实景未复测；`natlife.dialogue_chain` 非同一运行栈未跑；模型偶发重复 `take`（`action_failed:take` 警告，无副作用）；详见 `GALAXY_PLUGIN_ACCEPTANCE.md` §4.8/§4.9/§4.9.1 |
| 15 | 预留未接线项（KB、auto_consolidate） | **C** | `kb_enabled/kb_url/kb_timeout` 与 `auto_consolidate` 在配置/API/UI 中存在；本轮将 `auto_consolidate` 默认改为 `false` 并在 API/README 标注"预留"，KB 标注"预留外部知识库（kbmem 8765），当前不注入提示词"；`strict_roleplay_isolation` 已接线并测试 | **不应算已完成能力**：KB 检索未实现；自动巩固未实现（手动 `/api/memory/consolidate` 可用）；若需要可后续接 kbmem/自动巩固策略 |

## 2. 本轮（审计后）新增/修复的具体细节

1. **外部消息手机门控**（用户纠正"必须在 AI 拿到手机后才能触发"）：
   - 外部平台（QQ/Bilibili/微信/Telegram/Discord/Slack/短信/群聊/任意非直接平台）→ `phone_messages` 收件箱；未拿手机时 `queued:true`、无 `user_message`、不调模型、提示词不泄露内容/未读/是否存在；`take phone` 送达未读、`phone_look`/`phone_reply` 需在手、`put phone` 回桌重新排队；`phone_reply` 路由到平台/发送者并写 Outbox；held ingress 才触发 AI；auto_outbox 不与 `phone_reply` 重复；`[平台 发送者] 内容` 历史/提示词；通知类型。
   - 类比完善：`look` 环顾使 `noticed:false` 的外部观察进入上下文（`/api/ext/world` 支持 `noticed:false`）；`world` 提示词在未拿手机时屏蔽 unread/screen；`phone` 提示词段/约束/DSH prompt/UI 卡同步。
   - 真实模型实测（`deepseek-v4.1-flash-eco`）：手机在桌上时问"刚才是不是有人给我发QQ消息？"→"我还没拿到手机，所以看不到…我现在去拿手机看看" + `take phone`（送达 2 条，未泄露内容）；下一轮准确报出小林 QQ 与 B 站提醒；再 `phone_reply` 带 `message_id` → Outbox `qq/u_lin`；手机在手上时 QQ ingress 触发真实回复并 `phone_reply`，去重后仅 1 条 Outbox。
2. **反馈列表**：`GET /api/feedback` join 事件载荷，返回 `rating/text/adjustments/relationship/warnings`（此前只有裸行；UI 已能展示）；新增测试。
3. **Outbox 死信**：连续 5 次失败 → `status:"dead"`（final，`already_final`），`by_status.dead` 真实计数；新增测试。
4. **`strict_roleplay_isolation` 接线**：false 时角色扮演记忆/历史进入普通检索/历史；默认 true 隔离；env `GALAXY_PLUGIN_STRICT_ROLEPLAY_ISOLATION`；新增测试。
5. **角色检测**：身份提问（你现在是什么身份/你叫什么名字/你是老师吗）不误入角色扮演；扮演/口吻/你是一位…正常进入；退出语自动清角色并写 `role_cleared(reason=role_exit)`；selftest + pytest + 真实模型（身份提问 `roleplay:false`、扮演 `true`、退出 `false, role:null`）。
6. **`look` 动作**：不再空转；标记未注意观察并给出观察文本；预测分支/约束/提示词同步。
7. **预留项诚实化**：`auto_consolidate` 默认 false + 文档标注预留；KB 文档标注预留；不再让 UI/配置暗示"已自动生效"。
8. **内部架构与处理细节（"深度完善代码内部架构和处理细节"）**：慢模型/本地 Worker 调用释放 Hub 锁（`HubUnlockGuard`）+ 并发测试；SQLite 嵌套事务 SAVEPOINT + selftest；Provider `json_mode` 原子；空 JSON 容器不冒充 speech；提示词裁剪 `truncated_sections`；预测分支覆盖 phone/look/clean + put params；安全头/413 JSON；`docs/INTERNAL_ARCHITECTURE.md`。已知债：`hub_chat.cpp` 待拆分、同线程并发 chat 无 turn 队列、无迁移框架（见架构文档 §9）。
10. **安全评审 7 项硬伤加固 + 真实模型重跑（2026-12-21 评审截图轮）**：CORS 默认仅同源 + 跨源 Origin 403（含其他 localhost 页面）+ 非 JSON body 415 + Host 白名单；DSH 代理自加同源守卫、转发但不合成 `X-Galaxy-Admin`；无 PATH 搜索 + 内置 exe SHA-256 固定 + 最小子进程 env；手机 AI 视图（`/api/phone?view=ai`、`/api/timeline?view=ai`、`galaxy_self_core` 隐藏 phone 脉、`world_look` 不泄露数量）；核心人格/回滚/长期角色确认 `X-Galaxy-Admin` 硬门禁（agent 工具不能代确认；`world_act`/`outbox` 仍按"动作不后置"直接执行）；数据边界 + 默契贴片由"不解释"改为"用户问起可如实说明"；`engines.dsh` + 24 DSH mock；真实 Chromium 跨源拦截 + 同源 UI 3 轮 smoke。**真实模型重跑**（DeepSeek 官 key，`api.deepseek.com`/`deepseek-chat`）：修掉 JSON-mode 空白回复导致回退 mock 的问题（仅本次请求去 JSON 重试 + 回退诊断）；T3 透明说明、未拿手机不泄露、held 回复入 Outbox、put 后新消息 AI 不可见、held-ingress 注入拒绝且身份不变、记忆注入拒绝、真实浏览器 3 轮（共情/回忆/终末地）全部通过；详见 `GALAXY_PLUGIN_ACCEPTANCE.md` §4.8/§4.9。
9. **L4 默契交互（用户补充的可选优化，已评估并落地）**：
   - 评估：原实现 L4 候选多为“明确动机句”（如“记忆入口渐开…浮现出…”/“接着刚才的话题…”），确有“潜意识下发动机→表层过滤”的机械感；但门控/绑定/线索机制仍有效，不需要推翻，只需在“L4→L3 的表达层”加一层非指令贴片。
   - 落地：`build_tacit` 生成 `{mode, associations, imagery, feelings, note}`；来源=记忆《标题》/匹配线索/gist + mood/门控感受；无记忆时用非泛化活跃线索；记忆候选改写为“潜意识贴片…不是动机”；提示词新增 `L4 潜意识贴片（默契交互；不是动机指令，也不是引用清单）` 段 + 用法（自然接住/秒懂，如“我想到了终末地”；**2026-12-21 评审轮改为**：不必主动讲解内部机制/逐条复述，用户问起时可如实说明是突然想到/联想到的（不编造经历），被问及是否受记忆/提示影响时可如实说明；对不上忽略）；约束 9；`core.jue.tacit`、`local_worker.l4.tacit`、`context.l4.tacit`；DSH/UI 同步展示（见队友报告）。
   - 真实模型实验（`deepseek-v4.1-flash-eco`）：T1 用户只说“今天一直在玩一个游戏，有点停不下来”（未提游戏名）→ 模型自然问“是《终末地》吗？”并引用记忆；T2 自由发散 → 自然从游戏飘到雨夜城/鱼/书；T3 问“你怎么突然想到终末地的？”→“不是凭空冒出来的——是你自己递的线头。你说‘一直在玩一个游戏，有点停不下来’，我脑子里就顺着这个拐到《终末地》去了”（无“L4提示”泄露、无逐条复述）。T3 首跑遇到上游返回空 JSON `{}`，已加“空 JSON 容器重试”，复跑正常。
   - 边界：`tacit` 是文本启发式贴片（不是图像/情绪生成模型）；兜底联想偶尔仍会出现非理想短语（已过滤“想点/随便/发散/散地想”等泛化词）；真实模型是否“自然接住”受模型影响，不能保证每轮都出现。

11. **分层意识 / 维护层 / 执行层（2026-12-21）**：意识层无工具、只输出想（`thought`）/做（`doing`）/可选 speech；维护层 25 工具把 doing 变成真实动作，更新位置/身体/手机屏幕/环境，并注册街道与动态道具；专属 `surroundings` 段（固定位置+动态变化）注入所有模式；`/api/environment`、`/api/maintenance/tools|act`；`env_agent`/`env_props` 独立表不动旧世界计数；连续性检查：门口/街上直接睡觉→`blocked` + 场景描述 + `missing` 且不改状态，可见 speech 用场景描述覆盖；blocked 时原意识 speech 保留 `consciousness_speech`；新事件 `mind_thought`/`maintenance_result`/`maintenance_action`/`prop_registered` 全链路（事件、时间线、UI 摘要、动作账本、DSH 渲染）；DSH layered 11 工具（`galaxy_mind_turn`+只读）+ 默认 21 工具；UI 周围环境卡+layered 勾选+分层回执；`test_layered_mind.py` 9 项 + DSH 26 项 + 真实 `deepseek-flash`/真实浏览器验证；详见 `galaxy_plugin/docs/LAYERED_MIND.md` 与验收 §4.10。

## 3. 真实模型与真实网页证据（摘要）

- 真实上游 10 轮 + 聚焦 5 轮 + 真实网页 5 轮：见 `GALAXY_PLUGIN_ACCEPTANCE.md` §6；本轮手机门控 5 轮见 §2 与 `tests/test_phone_gate.py`。
- 自动信号（warnings/fallback/citations/world/outbox）与人工语义阅读均记录；真实模型小瑕疵：多来源记忆重复、T4 首跑"屏幕待机"轻微润色、T1 主动 take phone（合理）。
- 真实网页（Playwright + 真实后端 + 真实模型）已验证：聊天、引用、L4 卡、事件、无 console error；手机卡（UI 队友 38/38 专项 + 真实后端 5 轮）、默契贴片（UI 23/24 专项 + 本轮 Playwright 实测 selfcore 卡显示“默契贴片（L4 潜意识）…画面/感受/联想…规则”，chat receipt 显示默契贴片；0 console error）。
- 真实模型默契实验：T1 “是《终末地》吗？”（记忆引用）；T2 自由发散；T3 “不是凭空冒出来的——是你自己递的线头…我脑子里就顺着这个拐到《终末地》去了”；T3 首跑空 JSON `{}` 已加空容器重试。

## 4. 明确"不能确认"的部分（不夸大）

1. **不是所有能力都同等"充分"**：核心 1–6、8、10–13 是深实现；7/9/11/14 是"可用且有明确边界"；15 是预留。
2. **真实本地模型未测**：本机无本地权重/端点；本地 Worker 6 任务与本地主生成仅 mock 协议 + 启发式。
3. **DSH 面板实景未截图**：401 鉴权；已用安装 applied、autoStart 日志、实时 pre-step/observe（加固前）、26 mock、队友真实后端 hook 渲染与 client 模块测试覆盖；**分层/加固后未重做真实 DSH 宿主/面板实景**。
4. **分层模式边界**：维护层 `doing` 是关键词规则 planner（非通用规划器/LLM tool-use）；未匹配→`unhandled` 不改环境；单 agent 符号场景（无坐标/路径/多人/真实时间天气）；手机屏是结构化文本非真实 OS；连续性规则（睡前/吃饭等）为手写前置条件；layered 默认关闭（`layered:true` / `GALAXY_LAYERED_MIND=1` / DSH `layered:true`）。
4. **无内置 3D/真实平台网络传输**：按用户要求只留小接口/适配器契约；不冒充"已接通 QQ/Bilibili 服务器"。
5. **世界是紧凑演示房间**：不是通用仿真；手机门控是当前唯一外部终端模型。
6. **记忆检索非向量语义**：cue/n-gram + L4 绑定；跨来源去重未做；自动巩固未做；KB 未接。
7. **POSIX HTTPS** 未内置；无速率限制/TLS/静态加密；CORS 默认仅同源、Host 白名单、核心确认人工手势（但本机回环默认免鉴权、admin 头非密码学授权、提示注入不可消除；共享/LAN 请设 API Key 并限制本机访问）；真实模型改文案后已用 DeepSeek 官 key 重跑（§4.9；amr-link key 未恢复未复测）、加固后真实 DSH 宿主未复测（见 `GALAXY_PLUGIN_ACCEPTANCE.md` §4.8/§4.9/§7）。

## 5. 复验命令与当前计数

```bash
cd I:\AI-new-Fram
cmd.exe /c "galaxy_plugin\scripts\build_windows.bat"
galaxy_plugin\build\galaxy_person.exe --selftest
python -m pytest tests/test_galaxy_plugin.py tests/test_l4_gate.py tests/test_phone_gate.py tests/test_capability_details.py tests/test_architecture.py -q
node --test tests/test_dsh_plugin.mjs
```
- `--selftest`：ALL PASSED（13 组，含 L4 门控/默契贴片/嵌套事务/手机排队→take→held ingress）。
- 插件测试：**80 passed**；分层专项：**9 passed**；L4：5 passed；手机门控：6 passed；能力细节：6 passed；架构：6 passed（合计 **112**；全仓与包内计数见 `GALAXY_PLUGIN_ACCEPTANCE.md` §2/§8；包内只含本插件测试，解压后 112 passed）。
- DSH：**26 passed**（默认 21 工具含 `galaxy_environment`；layered 11 工具含 `galaxy_mind_turn`；新增代理同源/admin、哈希固定、核心确认硬门禁、self_core/timeline 门控、`【周围环境】`+分层契约）。
- 真实浏览器：Chromium 同源 UI 3 轮对话/世界页手机卡正常；另一 localhost 页面的跨源 GET 与 text/plain POST 均被阻断、无 `EVIL_PWN` 事件（`.tmp/browser_security_smoke.py`）。
- 真实模型/真实网页（改文案后，DeepSeek 官 key）：见 `GALAXY_PLUGIN_ACCEPTANCE.md` §4.9/§4.9.1（T3 透明说明、手机门控、注入拒绝、真实浏览器 3 轮；修掉 JSON-mode 空白回复回退；`deepseek-flash` 全流程 + `deepseek-v4-pro` 推理模型 T1–T3/注入复测；长线程 memory-injection 一轮 `reasoning_only=true` 回退 mock，新线程正常）；此前 amr-link `deepseek-v4.1-flash-eco` 证据见 §6；**新 key 被 amr-link 401 拒绝，amr-link 未复测**。
