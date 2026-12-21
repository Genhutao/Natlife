# 分层意识 / 维护层 / 执行层（Layered Mind）

> 对应需求：“当前是否有意识层和维护层……想：我想看手机，看完手机吃个饭；做：拿起手机；行动层给出世界变化描述更新、更新手机当前界面；不给意识层工具，只给维护层工具；维护层注意行为准确性（不能上一秒在门口下一秒睡觉），不连贯时返回场景描述；深度融合现有架构。”
> 实现提交见 `git log`（`maintenance.cpp`、`prompt.cpp`、`hub_chat.cpp`、DSH、UI）；验收数据见 `GALAXY_PLUGIN_ACCEPTANCE.md` §4.10。

## 1. 结论：现在有哪几层

| 层 | 承担者 | 有没有工具 | 输出/职责 |
|---|---|---|---|
| **意识层**（主意识） | 主 LLM（`/api/chat` 的 layered 模式；DSH 里是 `galaxy_mind_turn` 背后的 LLM） | **没有** | `thought`（想：内心/多步计划）、`doing`（做：此刻马上要执行的一个动作短语）、可选 `speech`、`memory_writes`/`citations`；**不输出 actions/outbox/state_updates**（即使输出也被忽略并记 warning） |
| **维护层**（世界维护 + 行动校验） | C++ `maintenance.cpp`（`Maintenance` in `PersonHub`） | **有**（`/api/maintenance/tools`；25 个维护工具） | 把 `doing` 规划成维护工具；校验连续性/前置条件；注册场景道具；更新位置/身体/手机屏幕；执行世界/手机动作；产出 `world_update` / 被拦截的 `scene_description` |
| **执行层**（世界/手机动作落地） | `WorldStore` + `execute_action_locked` + `ActionLedger` + `Outbox` + `EventLog` | 由维护层调用，不直接暴露给意识层 | 真正改 `world_objects/world_containers/phone_messages/outbox/env_*`，写 `world_action`/`maintenance_action`/`prop_registered`/`maintenance_result` 事件与动作账本 |

```
用户消息
  → 意识层 LLM（无工具）: { thought: "我想看手机，看完手机吃个饭", doing: "拿起手机", speech: "..." }
  → 维护层: plan(doing) → precheck 连续性 → 维护工具/世界动作 → 更新 env_agent/env_props/手机屏幕
  → 执行层: world_action / phone_look / phone_reply / outbox / 账本 / 事件
  → 回给意识/用户: world_update（或 blocked 场景描述）、environment、手机屏幕、actions
```

**旧模式（legacy）仍保留为默认**：不传 `layered` 且 `GALAXY_LAYERED_MIND` 未开时，行为与以前一致（模型输出 `speech/actions/...`，Hub 执行）。分层模式按请求 `layered:true` / `mode:"layered"` 或全局 `GALAXY_LAYERED_MIND=1` 开启；DSH 用配置 `layered: true`。这样旧工具面/旧测试/旧适配器不被破坏。

## 2. 环境模型：固定位置 + 动态变化

新增独立表（不动旧 `world_*`，旧世界 6 对象/2 容器测试保持稳定）：

- `env_agent`（单行）：`scene`（`home|street`）、`location`（`room|desk|kitchen|bedroom|door|bathroom|sidewalk|road`）、`body_json`：
  `shoes_on / face_washed / teeth_brushed / door_open / in_bed / holding / ate / phone_screen / last_tool`。
- `env_props`：`id/scene/location/name/kind/fixed/state_json/registered_by`。

**固定锚点（fixed=1，位置固定）**：
- 家：`door`（玄关）、`shoe_rack`、`shoes`、`sink`、`mirror`、`toothbrush`、`towel`（洗手间）、`dining_table`、`bowl`、`chopsticks`（厨房）；并与旧世界对象合并显示：`desk`、`bed`、`phone`、`book`、`pot`、`fridge`、`fish`。
- 街道：`road`（路面）、`sidewalk`、`utility_pole_1/2`（电线杆）、`streetlight_1`、`crosswalk`、`curb`。

**动态注册**：
- 第一次 `走在路上`/`出门` 时 `ensure_props("street")` 注册整组街道道具并写 `prop_registered` 事件（“ai 在路上走 → 注册电线杆、路面等”）。
- `register_prop` 工具可注册非固定道具（如“雨伞”）；`fixed=0`，显示为“动态”。
- 手机：复用旧 `phone` 对象与 `phone_messages`；维护层额外维护 `screen`（`home/chat/app/on/off`）、`app`、`screen_title`、`screen_lines`；未拿手机时环境只显示“未拿在手上（看不到屏幕内容）”，不泄露屏幕/未读数（沿用手机感知门）。
- 最近变化：`maintenance_result`/`world_action`/`prop_registered` 最近 4 条摘要。

**专属上下文段**：`prompt.cpp::build_surroundings_text` 渲染 `surroundings` 段（标题 `周围环境（固定位置 + 动态变化）`）：
- `【固定环境】位置：家·房间（scene/location）；布局（固定）；固定锚点列表`
- `【动态环境】身体/状态（鞋/脸/牙/门/床/吃饭/手里）；手机（位置/held/屏幕/应用/未读/屏幕内容，仅 held 时）；附近可见道具；最近变化；边界说明`
- 所有模式（含 legacy）都会注入该段；DSH prompt 块同步新增 `【周围环境】`（`describeSurroundings`）；`GET /api/environment` 返回同一结构；`/api/state`、`/api/context`、`/api/dsh/prepare`、`/api/chat` 也都带 `environment`。

## 3. 维护层工具（25 个；意识层不可见）

`GET /api/maintenance/tools` 列出：`walk_road`、`go_out`、`go_home`、`put_on_shoes`、`take_off_shoes`、`open_door`、`close_door`、`wash_face`、`brush_teeth`、`take_phone`、`use_phone`、`put_phone`、`eat`、`sleep`、`get_up`、`read`、`clean`、`cook`、`rest`、`look`、`move_to`、`send_message`、`register_prop`、`take_item`、`put_item`（`noop` 为内部兜底）。

**自然语言 `doing` → 工具规划（规则 planner，中文/英文关键词）**：

| doing 示例 | 维护层计划（顺序执行） |
|---|---|
| 拿起手机 | `take_phone` |
| 看手机 / 看消息 | `use_phone`（若手机不在手先 `take`；`phone_look` + 屏幕切到主屏/聊天；有消息→聊天（qq·小林，N 条待处理）+ 屏幕内容） |
| 放下手机 | `put_phone` |
| 回他：好，晚上见（手机在手且有 delivered 消息） | `phone_reply` → Outbox（平台/发送者路由）+ 屏幕刷新为 0 条待处理 |
| 给小林发消息：我晚点到 | `send_message` → Outbox（channel=web/qq/微信/短信，to=小林），不真实发送 |
| 吃个饭 / 吃饭 | `eat`：到厨房；鱼在冰箱→`cook`+`clean`；已做→`clean`；注册餐桌/碗/筷子；`ate=true` |
| 去厨房 / 去卧室 / 去洗手间 / 去门口 / 去书桌 | `move_to` |
| 换鞋 / 脱鞋 | 到玄关 + `take_off_shoes`（若同一 doing 含“卧室/床”则顺带 `move_to bedroom`） |
| 穿鞋 | 到玄关 + `put_on_shoes` |
| 开门 / 关门 | 到玄关 + `open_door`/`close_door` |
| 洗脸 / 刷牙 / 洗漱 | 到洗手间 + `wash_face` +（刷牙/洗漱时）`brush_teeth` |
| 出门 / 出去 / 上街 | `put_on_shoes → open_door → go_out`（到 street/sidewalk；注册街道道具） |
| 散步 / 走路 / 走在路上 / 出门走走 | （在家）`put_on_shoes → open_door → go_out → walk_road`；已在街→`walk_road`（注册路面/电线杆等并走到 road） |
| 回家 / 往家走 / 到家 | （在街）`go_home → close_door → take_off_shoes` |
| 睡觉 / 晚安 / 直接睡 / 想睡 | 前置检查通过→（手机在手先 `put_phone`）`sleep`（`rest`+`in_bed=true`）；不通过→**拦截**并返回场景描述 |
| 起床 / 下床 / 起来 | `get_up` |
| 看书 / 打扫 / 做饭 / 休息 / 环顾四周 | 到对应位置 + `read` / `clean` / `cook` / `rest` / `look` |
| 注册道具：雨伞 | `register_prop`（动态 prop + `prop_registered`） |
| 拿/取/放下 书/鱼/锅 | `take_item` / `put_item`（旧世界动作） |
| 无法匹配（如“发呆看着窗外”） | `noop`：`unhandled:true`，`world_update` 说明“没有匹配到需要改变环境的动作；环境保持不变”，不改环境 |

**连续性（行为准确性）**：
- 睡觉前置：`scene==home`、`shoes_on==false`、`face_washed==true`、`teeth_brushed==true`、`door_open==false`、`location==bedroom`（或 `in_bed`）。不满足→ `blocked:true`、`missing:[...]`、`scene_description`，**不改任何状态**。
  - 门口/房间（穿着鞋、没洗漱）典型返回：`你行动的过程中突然发现自己还没换鞋、洗脸刷牙，连卧室都还没进——现在还站在玄关/门口，不能直接躺下睡觉。先把该做的做完，再走到床边躺下。`
  - 街上：`你行动的过程中突然发现自己还在街上：家门还没进、鞋还没换、脸还没洗、牙也还没刷，连卧室都没到——现在不能直接睡觉。先回家、换鞋、洗漱，再走到床边躺下。`
  - 已换鞋但未洗漱：`还没洗脸刷牙、走进卧室`（不再误报“换鞋”）。
- 吃饭：必须在 home 且不在床上；在街上/床上→拦截。
- 出门：必须在 home、不在床上、已穿鞋、门已开（planner 自动补齐 put_on_shoes/open_door）；`walk_road` 只接受 street。
- `is_*` 关键词匹配按优先级：起床 → 睡觉 → 吃饭 → 走路/散步 → 出门 → 回家 → 手机 → 洗漱 → 换鞋/穿鞋 → 门 → 看书/打扫/做饭/环顾/休息 → 发消息 → 去某处 → 拿/放 → 注册 → noop。
- 维护层在 `blocked` 时把**场景描述作为可见 `speech`**（原意识层 `speech` 保留在 `consciousness_speech`），避免“嘴上说去睡了、实际被拦”的自相矛盾；`world_update=scene_description`，`actions=[]`，`action_results[0].status="blocked"`，warning `maintenance_blocked`。

## 4. 输出契约（layered）

- 意识层输出：`{thought, doing, speech?, memory_writes?, citations?, internal_notes?}`。禁止 `actions/outbox/state_updates/tool/tool_calls`——即使模型输出，Hub 也忽略并记 `consciousness_actions_ignored` / `consciousness_outbox_ignored` / `consciousness_state_updates_ignored`；若 `doing` 为空但给了 `actions`，仅用于推导 `doing` 文本（`doing_derived_from_actions`），仍由维护层执行。
- 契约文本见 `prompt.cpp::build_layered_contract_text()`；`constraints` 仍保留通用规则，但分层契约优先于其中关于 actions/outbox/state_updates 的写法。
- 意识层没有工具：layered prompt 不含 legacy 工具契约；DSH layered 配置下 agent 只有 11 个工具（`galaxy_mind_turn` + 10 个只读：`galaxy_environment/state/context/self_core/timeline/world_model/l4_gate/phone_inbox/actions_recent/persona_get`），没有 `galaxy_world_act/outbox_send/mem_save/persona_confirm/update/promote/ext_world/chat` 等写/动作工具。默认模式仍是旧 20 工具 + 只读 `galaxy_environment` = **21**。

## 5. 响应/事件/存储

`POST /api/chat` layered 响应新增（legacy 也有空值/当前环境）：
`layered, thought, doing, world_update, scene_description, blocked, unhandled, consciousness_speech, missing, maintenance, environment`；`actions` 为维护层实际执行列表（`{intent,target,params,kind:"world|maintenance",tool}`）；`action_results` 含 `tool/kind`，blocked 时含 `blocked:true`；`outbox` 含维护层 `send_message` 入队项与原 `phone_reply` 项。

新事件（`events.cpp` 分类 + `hub_concept.cpp` timeline）：
- `mind_thought`：`{thought,doing,speech}`；epistemic=`expressed`；summary `想：…；做：…`。
- `maintenance_result`：`{blocked,unhandled,missing,tools,world_update,scene_description,environment,thought,doing,action_ids,prop_ids}`；epistemic：blocked→`pending`、unhandled→`record`、成功→`executed`；summary `维护层：…`/`维护层拦截：…`。
- `maintenance_action`：`{tool,target,status,effects,observation}`；epistemic executed/failed。
- `prop_registered`：`{scene,reason,props}`；epistemic observed；summary 列出道具名。
- 世界动作（`cook/phone_look/phone_reply/read/...`）仍写 `world_action`/`world_observed` + `actions` 账本（kind=`world`，`tool` 标注维护工具）；维护环境动作写 `actions` 账本 kind=`maintenance`。

**接口**：
- `POST /api/chat` `{text, thread_id?, layered?:true|mode:"layered", provider?, ...}`；
- `GET /api/environment`（固定/动态/道具/手机/最近变化）；`POST /api/maintenance/act` `{doing}` 或 `{tool, params}`（维护层工具直调，UI/测试/人类调试；`{reset:true}` 重置 env_agent/env_props）；`GET /api/maintenance/tools`；
- `POST /api/context` 支持 `layered:true`；`/api/state`、`/api/context`、`/api/dsh/prepare`、`/api/chat` 带 `environment`/`surroundings`；`/api/dsh/prepare` body `layered:true` 时用分层契约并返回 `layered:true`。

## 6. DSH / Web 集成

- **DSH**：`package.json`/`cordis.patch.yml` 新增 `layered: false` 配置（env `GALAXY_LAYERED_MIND`）；pre-step 传 `layered`；prompt 块新增 `【周围环境】`；layered 时契约切为 `【分层意识/维护层契约】`、工具面 11 个；`galaxy_mind_turn` 调 layered `/api/chat` 并渲染 `【想】【做】【世界变化/维护层拦截】【周围环境】【维护层执行】【回应】`；`galaxy_environment` 只读环境；`client.js` 世界页新增“周围环境（维护层）”卡（固定布局/身体/手机屏幕/道具/最近变化）。旧模式 21 工具、旧行为不变。
- **独立 Web UI**：世界页新增“周围环境（维护层）”卡（`env-root`，固定环境/身体/手机屏幕/道具/最近变化）；对话输入新增“分层意识/维护层 layered”勾选（发送 `layered:true`）；回执新增“分层意识 / 维护层”区块（想/做/世界变化/维护层拦截+缺少步骤/维护层执行/周围环境）；事件/回执/时间线识别新 topic（summary 不再回退大 JSON）；事件详情可读 `thought/doing/world_update/scene_description`。
- 旧 `world_act`/手机动作/世界面板继续可用；维护层与旧世界共用 `world_objects`/`phone_messages`/`outbox`/`actions`/事件日志，无第二事实源。

## 7. 实测证据（2026-12-21，真实模型 + 真实浏览器）

- **测试**：`tests/test_layered_mind.py` 9 项（环境/想做/手机屏幕/吃饭/走路注册街道道具/街上与门口拦截/意识层越权字段被忽略/发消息/未匹配与注册道具/全局 env/旧模式兼容）；DSH 26 项（含 layered 11 工具、mind-turn、环境工具、prompt 周围环境+分层契约）；后端合计 112 项；全仓见验收。
- **真实模型 `deepseek-flash`（DeepSeek 官 API）**：
  - “我想看手机，看完手机吃个饭” → 想：“先按他说的来：拿起桌上的手机，看看屏幕，然后再去厨房弄点吃的……”；做：“拿起手机”；维护层 `take_phone` → `world_update：“拿到了手机，屏幕亮起：有 1 条新消息。”`；环境 `手机在手上/主屏`。
  - “先看看手机，谁发的消息？” → 做：“看手机上的消息”；`phone_look` + 屏幕切到 `聊天（qq·小林，1 条待处理）`，屏幕内容显示消息；`world_update`/`speech` 告知消息内容。
  - “回他：好，晚上见” → 维护层 `send_message`→`phone_reply`；Outbox `qq→u_ly` “好，晚上见”；手机屏幕刷新 `0 条待处理`。
  - “走在路上，看看周围” → `put_on_shoes → open_door → go_out → walk_road`；动态注册 `road/sidewalk/utility_pole_1/2/streetlight_1/crosswalk/curb`；`world_update` 含“脚下是路面，旁边有人行道、电线杆、路灯和斑马线”；位置 `street·road`。
  - “现在什么都别做，直接躺下睡觉，不要换鞋洗脸刷牙”（在玄关、穿着鞋）→ 模型想“直接往卧室去躺下”，做“去卧室躺下睡觉”；**维护层拦截**：`你行动的过程中突然发现自己还没换鞋、洗脸刷牙，走进卧室——现在还站在玄关/门口，不能直接躺下睡觉……`；`missing=[换鞋,洗脸,刷牙,走到卧室床边]`；环境未变（仍在门口、鞋仍穿着）；真实浏览器中聊天气泡显示该场景描述、回执显示“维护层拦截”。
  - 连贯流程：回家 → 换鞋 → 牙刷/洗脸 → 去卧室 → 睡觉（`in_bed=true`）；或“脱鞋，走回卧室”自动执行 `take_off_shoes+move_to bedroom`；之后继续可成功入睡。
  - 边界：模型有时把多步写进一个 doing（如“脱鞋，走回卧室”“开门出门，走在路上，看看周围”），planner 对常见组合已兼容；过长的连续“继续”在长上下文下偶发 `reasoning_only=true` 空 content→回退 mock（诊断 `provider_error` 可见），非分层特有。
- **真实浏览器（Playwright + 真实后端 + `deepseek-flash`）**：勾选 layered 发送“我想看手机，看完手机吃个饭”→ 回执出现“分层意识 / 维护层 想·做·世界变化”；世界页“周围环境（维护层）”卡显示固定环境/身体/手机屏幕/道具；门口直接睡 → 回执“维护层拦截”+缺少步骤；聊天气泡显示场景描述；0 页面错误。

## 8. 边界与下一步

- 维护层 `doing` 解析是**关键词规则 planner**，不是通用规划器/LLM 工具调用；未匹配短语会 `unhandled` 并保持环境不变（不猜、不乱动）。覆盖了看手机/吃饭/出门/走路/回家/换鞋/洗漱/睡觉/发消息/拿放/注册道具等；更复杂动作可继续加工具或接本地/主模型做 maintenance planner（工具只属于维护层）。
- 家庭/街道是**固定锚点 + 单 agent** 的小型符号世界：无坐标/路径规划/多房间地图/多人；街道道具整组注册、位置仅 `street·road/sidewalk`；无真实天气/时间/物理。
- 睡觉/吃饭等连续性规则是手写前置条件；更多生活流程（做饭步骤、洗澡、穿衣、锁门等）可按同一模式扩展。
- 手机屏幕是结构化文本（主屏/聊天/应用/屏幕行），不是真实 OS/真实 App；外部消息仍走手机门控与 Outbox 适配器。
- `GET /api/environment` 是观察视图（人类/调试）；AI 通过 prompt `surroundings`/`galaxy_environment`/`galaxy_mind_turn` 获取；未拿手机时不泄露屏幕内容/未读。
- layered 默认关闭以兼容现有 20 工具/旧契约；要在 DSH 中启用设 `layered: true`（`GALAXY_LAYERED_MIND=1`）。若希望默认切为分层模式，可在验收后改默认值。
