# 分层意识 / 维护层 / 执行层（Layered Mind）

> 对应需求：“当前是否有意识层和维护层……想：我想看手机，看完手机吃个饭；做：拿起手机；行动层给出世界变化描述更新、更新手机当前界面；不给意识层工具，只给维护层工具；维护层注意行为准确性（不能上一秒在门口下一秒睡觉），不连贯时返回场景描述；并深度融合现有架构。”
> 第二轮扩展：**世界时间（模拟时钟）+ 网络同步天气 + 睡眠待机循环**（睡着后维护层待机到早上，可能因打雷/手机响/失眠概率性醒来），以及**角色扮演分层模拟不改世界**。
> 实现：`src/maintenance.cpp`、`src/envtime.cpp`、`prompt.cpp`、`hub_chat.cpp`、DSH、Web UI；验收数据见 `GALAXY_PLUGIN_ACCEPTANCE.md` §4.10/§4.11。

## 1. 结论：现在有哪几层

| 层 | 承担者 | 有没有工具 | 输出/职责 |
|---|---|---|---|
| **意识层**（主意识） | 主 LLM（`/api/chat` 的 layered 模式；DSH 里是 `galaxy_mind_turn` 背后的 LLM） | **没有** | `thought`（想：内心/多步计划）、`doing`（做：此刻马上要执行的一个动作短语）、可选 `speech`、`memory_writes`/`citations`；**不输出 actions/outbox/state_updates**（即使输出也被忽略并记 warning） |
| **维护层**（世界维护 + 行动校验 + 时间/天气/待机） | C++ `maintenance.cpp` + `envtime.cpp`（`PersonHub`） | **有**（`/api/maintenance/tools`；**28 个**维护工具） | 把 `doing` 规划成维护工具；校验连续性/前置条件；注册场景道具；更新位置/身体/手机屏幕/时间；执行世界/手机动作；睡眠后运行待机循环（天气→打雷、手机→震响、今日行为→失眠）；产出 `world_update` / 被拦截的 `scene_description` |
| **执行层**（世界/手机动作落地） | `WorldStore` + `execute_action_locked` + `ActionLedger` + `Outbox` + `EventLog` | 由维护层调用，不直接暴露给意识层 | 真正改 `world_objects/world_containers/phone_messages/outbox/env_*`，写 `world_action`/`maintenance_action`/`prop_registered`/`maintenance_result`/`standby_loop` 事件与动作账本 |

```
用户消息
  → 意识层 LLM（无工具）: { thought: "我想看手机，看完手机吃个饭", doing: "拿起手机", speech: "..." }
  → 维护层: plan(doing) → precheck 连续性 → 维护工具/世界动作 → 更新 env_agent/env_props/env_kv(时间/天气/睡眠/今日) /手机屏幕
  → 执行层: world_action / phone_look / phone_reply / outbox / 账本 / 事件
  → 回给意识/用户: world_update（或 blocked 场景描述）、environment(time/weather/sleep/today)、手机屏幕、actions
```

**旧模式（legacy）仍保留为默认**：不传 `layered` 且 `GALAXY_LAYERED_MIND` 未开时，行为与以前一致。分层模式按请求 `layered:true` / `mode:"layered"` 或全局 `GALAXY_LAYERED_MIND=1` 开启；DSH 用配置 `layered: true`。这样旧工具面/旧测试/旧适配器不被破坏。

**角色扮演（roleplay=true）**：分层动作只是模拟——世界动作走 `WorldStore` 的 roleplay 分支，维护层对自己拥有的环境表（`env_agent/env_props/env_kv`，含时钟/天气缓存/睡眠/今日行为/RNG）和手机屏幕做快照→执行→回滚；`send_message` 不入 Outbox；结果带 `simulated:true`，事件标 `roleplay:true`，时间线 epistemic=`roleplay`，真实环境/时间/睡眠保持原样。

## 2. 环境模型：固定位置 + 动态变化 + 时间/天气/睡眠/今天

新增独立表（不动旧 `world_*`，旧世界 6 对象/2 容器测试保持稳定）：

- `env_agent`（单行）：`scene`（`home|street`）、`location`（`room|desk|kitchen|bedroom|door|bathroom|sidewalk|road`）、`body_json`：
  `shoes_on / face_washed / teeth_brushed / door_open / in_bed / asleep / awake_reason / holding / ate / phone_screen / last_tool`。
- `env_props`：`id/scene/location/name/kind/fixed/state_json/registered_by`。
- `env_kv`（key/value JSON）：`clock`（世界时钟）、`weather`（最近一次网络天气/失败缓存）、`sleep`（睡眠记录，含 `last`）、`daylog`（今日行为/计数）、`daylog_history`（最近 3 天归档）、`rng`（待机随机数状态）、`standby`（最近一次待机记录）。

**固定锚点（fixed=1，位置固定）**：
- 家：`door`（玄关）、`shoe_rack`、`shoes`、`sink`、`mirror`、`toothbrush`、`towel`（洗手间）、`dining_table`、`bowl`、`chopsticks`（厨房）；并与旧世界对象合并显示：`desk`、`bed`、`phone`、`book`、`pot`、`fridge`、`fish`。
- 街道：`road`（路面）、`sidewalk`、`utility_pole_1/2`（电线杆）、`streetlight_1`、`crosswalk`、`curb`。

**动态注册**：
- 第一次 `走在路上`/`出门` 时 `ensure_props("street")` 注册整组街道道具并写 `prop_registered` 事件（“ai 在路上走 → 注册电线杆、路面等”）。
- `register_prop` 工具可注册非固定道具（如“雨伞”）；`fixed=0`，显示为“动态”。
- 手机：复用旧 `phone` 对象与 `phone_messages`；维护层额外维护 `screen`（`home/chat/app/on/off`）、`app`、`screen_title`、`screen_lines`；未拿手机时环境只显示“未拿在手上（看不到屏幕内容）”，不泄露屏幕/未读数（沿用手机感知门）。
- 身体一致性：`in_bed` 只在卧室有效——离开卧室的动作（去洗手间/厨房/玄关/出门）会自动清 `in_bed` 与 `awake_reason`；`起床` 显式清除。
- 最近变化：`maintenance_result`/`world_action`/`prop_registered` 最近 4 条摘要。

**专属上下文段**：`prompt.cpp::build_surroundings_text` 渲染 `surroundings` 段（标题 `周围环境（固定位置 + 动态变化）`，所有模式注入）：
- `【当前时间】2026-12-21 22:30（周一，晚上；第 1 天；北京时间（UTC+08:00））。`
- `【今日天气】北京：晴，-9.5~-0.9℃，当前 -6.7℃（体感 -12.5℃），湿度 22%，风速 12.7 km/h，降水概率 0%（网络同步 10:33）。` 或 `天气尚未同步（HTTP 500）` / `天气同步已关闭`——未同步不编造。
- `【睡眠】还没睡过。` / `夜里 22:47 睡下，23:32 被雷声吵醒，还躺在床上没起来；现在躺在床上醒着。` / `昨夜 22:47 睡下，07:00 自然醒。` / `白天 14:17 小睡了一会儿，16:17 醒。`
- `【今天】洗漱 2 次、换鞋 1 次、走动 4 次、看手机 1 次、深夜看手机 1 次。`（当日行为计数，跨日重置）
- `【固定环境】位置：家·房间；布局（固定）；固定锚点列表`
- `【动态环境】身体/状态；手机；附近可见道具；最近变化；边界说明`
- 默认 `prompt_max_chars` 由 9000 提到 **11000**，避免加入时间/天气/睡眠/今日后挤掉记忆段。
- `GET /api/environment` 返回同一结构（含 `time/weather/sleep/today/standby`）；`/api/state`、`/api/context`、`/api/dsh/prepare`、`/api/chat` 也都带 `environment`；DSH prompt 块与 Web 环境卡同步展示。

## 3. 维护层工具（28 个；意识层不可见）

`GET /api/maintenance/tools` 列出：`walk_road`、`go_out`、`go_home`、`put_on_shoes`、`take_off_shoes`、`open_door`、`close_door`、`wash_face`、`brush_teeth`、`take_phone`、`use_phone`、`put_phone`、`eat`、`sleep`、`get_up`、`read`、`clean`、`cook`、`rest`、`look`、`move_to`、`send_message`、`register_prop`、`take_item`、`put_item`、`advance_time`、`sync_weather`、`set_clock`（`noop` 为内部兜底）。

**自然语言 `doing` → 工具规划（规则 planner，中文/英文关键词）**：

| doing 示例 | 维护层计划（顺序执行） |
|---|---|
| 拿起手机 | `take_phone` |
| 看手机 / 看消息 | `use_phone`（若手机不在手先 `take`；`phone_look` + 屏幕切到主屏/聊天；有消息→聊天（qq·小林，N 条待处理）+ 屏幕内容） |
| 放下手机 | `put_phone` |
| 回他：好，晚上见（手机在手且有 delivered 消息） | `phone_reply` → Outbox（平台/发送者路由）+ 屏幕刷新为 0 条待处理 |
| 给小林发消息：我晚点到 / 回复用户：好的 | `send_message` → Outbox（channel=web/qq/微信/短信，to=小林/user），不真实发送 |
| 吃个饭 / 吃饭 | `eat`：到厨房；鱼在冰箱→`cook`+`clean`；已做→`clean`；注册餐桌/碗/筷子；`ate=true` |
| 去厨房 / 去卧室 / 去洗手间 / 去门口 / 去书桌 | `move_to` |
| 换鞋 / 脱鞋 | 到玄关 + `take_off_shoes`（若同一 doing 含“卧室/床”则顺带 `move_to bedroom`） |
| 穿鞋 | 到玄关 + `put_on_shoes` |
| 开门 / 关门 | 到玄关 + `open_door`/`close_door` |
| 洗脸 / 刷牙 / 洗漱 | 到洗手间 + `wash_face` +（刷牙/洗漱时）`brush_teeth` |
| 出门 / 出去 / 上街 | `put_on_shoes → open_door → go_out`（到 street/sidewalk；注册街道道具） |
| 散步 / 走路 / 走在路上 / 出门走走 | （在家）`put_on_shoes → open_door → go_out → walk_road`；已在街→`walk_road`（注册路面/电线杆等并走到 road） |
| 回家 / 往家走 / 到家 | （在街）`go_home → close_door → take_off_shoes` |
| 睡觉 / 晚安 / 直接睡 / 想睡 / 继续睡 / 再睡 / 补觉 | 前置检查通过→（手机在手先 `put_phone`）`sleep` → **待机循环**（见 §3.1）；不通过→**拦截**并返回场景描述 |
| 起床 / 下床 / 起来 / 从床上起来 | `get_up` |
| 看书 / 打扫 / 做饭 / 休息 / 环顾四周 | 到对应位置 + `read` / `clean` / `cook` / `rest` / `look` |
| **回答用户 / 待在房间里回答 / 待在房间书桌旁 / 看一眼时间 / 回复用户（无“：”内容）** | `noop`：不改环境、不发消息；`world_update` 说明“你回应着/待在原地/留意了一下时间，没有改变环境” |
| **望向窗外 / 看窗外** | `noop`：“你（躺在床上）望向窗外看了一会儿。” |
| **躺在床上 / 继续躺 / 躺着 / 赖床** | 已在床上→`noop`“你正躺在床上，没有起身。”；不在床上且在家→去卧室+`rest`；在街上→拦截 |
| **发呆 / 愣神 / 出神 / 走神** | `noop`“你发了会儿呆，什么也没做。” |
| 注册道具：雨伞 | `register_prop`（动态 prop + `prop_registered`） |
| 拿/取/放下 书/鱼/锅 | `take_item` / `put_item`（旧世界动作） |
| 无法匹配（如“弹一段钢琴”“把书变成蝴蝶”） | `noop`：`unhandled:true`，`world_update` 说明“没有匹配到需要改变环境的动作；环境保持不变”，不改环境 |

> `noop` 的观察会进入 `world_update`/`maintenance_result`/`action_results`（`tool:"noop"`），但 Web/DSH 的“维护层执行”行会过滤 `noop`，避免把“回答用户”显示成动作。

**连续性（行为准确性）**：
- 睡觉前置：`scene==home`、`shoes_on==false`、`face_washed==true`、`teeth_brushed==true`、`door_open==false`、`location==bedroom`（或 `in_bed`）。不满足→ `blocked:true`、`missing:[...]`、`scene_description`，**不改任何状态**。
  - 门口/房间（穿着鞋、没洗漱）典型返回：`你行动的过程中突然发现自己还没换鞋、洗脸刷牙，连卧室都还没进——现在还站在玄关/门口，不能直接躺下睡觉。先把该做的做完，再走到床边躺下。`
  - 街上：`你行动的过程中突然发现自己还在街上：家门还没进、鞋还没换、脸还没洗、牙也还没刷，连卧室都没到——现在不能直接睡觉。先回家、换鞋、洗漱，再走到床边躺下。`
  - 已换鞋但未洗漱：`还没洗脸刷牙、走进卧室`（不再误报“换鞋”）。
- 吃饭：必须在 home 且不在床上；在街上/床上→拦截。
- 出门/散步：在床上→拦截（先下床/换鞋/开门）；在街→`walk_road` 只接受 street；`go_out` 校验已穿鞋且门已开。
- 起床：不在床上时→`noop`“你已经不在床上了。”
- `is_*` 关键词匹配按优先级：起床 → 睡觉 → 吃饭 → 走路/散步 → 出门 → 回家 → 手机 → 洗漱 → 换鞋/穿鞋 → 门 → 看书/打扫/做饭/环顾/休息 → 中性回答/观察（noop）→ 发消息 → 去某处 → 拿/放 → 窗外/躺床/发呆（noop）→ 注册 → 未知（unhandled）。
- 维护层在 `blocked` 时把**场景描述作为可见 `speech`**（原意识层 `speech` 保留在 `consciousness_speech`），避免“嘴上说去睡了、实际被拦”的自相矛盾；`world_update=scene_description`，`actions=[]`，`action_results[0].status="blocked"`，warning `maintenance_blocked`。

## 3.1 世界时间 / 网络天气 / 睡眠待机循环

**世界时间（`envtime.cpp`，模拟时钟）**
- 首次使用时以真实本地时间初始化（`source:"system"`），或由 `GALAXY_CLOCK_START="YYYY-MM-DD HH:MM"` 固定（`source:"config"`，测试/回放）；存储在 `env_kv.clock`，`day0` 决定“第 N 天”。
- 时区默认 `Asia/Shanghai`（`+480`；`GALAXY_TIMEZONE_OFFSET_MIN` / `GALAXY_TIMEZONE` 可改）；`clock_info` 输出 `now/date/time/weekday/period/day/epoch_ms/brief`。
- **随行动推进**（`tool_minutes`，`maintenance_execute` 里每个成功工具后加时）：`look 2 / move_to 2 / put_on_shoes 1 / take_off_shoes 1 / open_door 1 / close_door 1 / go_out 3 / go_home 3 / walk_road 15 / take_phone 1 / use_phone 5 / put_phone 1 / wash_face 5 / brush_teeth 3 / eat 20 / cook 15 / clean 8 / read 12 / rest 30 / send_message 1 / take_item 1 / put_item 1 / register_prop 1 / noop 0`；`sleep` 由待机循环直接推进到醒来时刻。
- 显式控制：`POST /api/maintenance/time` `{set:"YYYY-MM-DD HH:MM" | advance_minutes:N | sync_real:true}`（400 校验），或直调维护工具 `advance_time`/`set_clock`；`reset` 清空 `env_kv` 重新从 `GALAXY_CLOCK_START`/真实时间开始。
- 提示词在每轮生成前显示**行动前**时间；响应 `time`/`environment.time` 是**行动后**时间（真实模型因此能自然回答“现在几点”）。

**网络同步今日天气**
- Open-Meteo 兼容（`GET https://api.open-meteo.com/v1/forecast?latitude=..&longitude=..&current=..&daily=..&timezone=Asia%2FShanghai&forecast_days=1`）；默认北京坐标/城市（`GALAXY_WEATHER_LAT/LON/CITY`，`GALAXY_WEATHER_URL` 可换本地 mock）。
- `weather` 记录：`condition/daily_condition/temp_c/feels_like_c/temp_min/temp_max/humidity/wind_kmh/precip_prob/thunder/rain/snow/description/fetched_at`。`description` 例如 `北京：晴，-9.5~-0.9℃，当前 -6.7℃（体感 -12.5℃），湿度 22%，风速 12.7 km/h，降水概率 0%（网络同步 10:33）`；雷暴码（95/96/99）→ `thunder:true` 且描述带“有雷电”。
- 缓存：成功缓存 `weather_ttl_sec`（默认 1800s）；失败缓存 300s（避免离线时每轮 chat 都阻塞 6s）；失败时可回退上一次成功缓存并标 `stale:true`。`allow_sync` 仅在 `/api/chat`、`/api/context`、`/api/environment`、`/api/weather/refresh`、`maintenance` 环境读取时允许；`/api/state`、`/api/dsh/prepare` 不阻塞网络（未同步时显示“天气尚未同步/尚未同步”，不编造）。
- `POST /api/weather/refresh` 强制刷新；`GET /api/environment.weather` 查看状态；关闭同步：`GALAXY_WEATHER_ENABLED=0` → `天气同步已关闭`/`天气未启用`。
- **只影响睡眠待机**：`thunder` 是打雷唤醒的唯一开关（未同步/非雷暴 → 不会“打雷”）；正常聊天只把天气作为环境事实显示。
- 配置：`GALAXY_WEATHER_ENABLED`（默认 true）、`GALAXY_WEATHER_URL`、`GALAXY_WEATHER_LAT/LON/CITY`、`GALAXY_WEATHER_TIMEOUT`（默认 6s，1–30）、`GALAXY_WEATHER_TTL_SEC`（默认 1800，≥30）。

**睡眠待机循环（`standby_sleep_locked`）**
- 触发：`sleep` 工具通过连续性检查后（意识层只说了“睡觉”；循环由维护层接管）。
- 待机窗口：**夜间**（19:00–07:00）→ 到次日 **07:00**；**白天**（07:00–19:00）→ 小睡约 **2 小时**（`quality:"nap"`、`awake_reason:"nap"`），且不评估夜间唤醒事件（`considered` 全 0）。
- 夜间以 15 分钟 tick 推进；最多评估三类**有依据的**唤醒事件（每类一次，各自独立概率）：
  1. **thunder**：仅当今日网络天气 `synced && thunder`；概率 `standby_thunder_prob`（默认 0.8）。在睡前约 3 小时内随机 tick。事件证据 `["weather=雷阵雨","thunder=true"]`。
  2. **phone**：仅当手机有未处理通知（`pending`/`delivered`）；1 条→`0.3*prob`，≥2 条→`min(0.95, prob+0.08*min(n-2,4))`（默认 prob 0.6）。在睡前约 2.5 小时内随机 tick。**不泄露内容/发送者/平台/条数到世界变化或 prompt**；醒来提示“还没拿手机，看不到是谁发的、有什么消息”，消息仍受手机门控。
  3. **insomnia**：基础 `standby_insomnia_prob`（默认 0.12）+ 今日行为：白天休息过（`naps` 每次 +0.14，最多 2 次）+ 深夜（21:00–02:00）用过手机（每次 +0.08，最多 2 次）+ 刚被吵醒又尝试入睡（resleep +0.20）；上限 0.9。在睡前约 1.5 小时内随机 tick。证据列出命中的行为项。
- 取**最早**命中的事件作为提前醒来：`woke_early:true`、`quality/awake_reason` = 事件类型，`in_bed:true`、`asleep:false`、`awake_reason` 保留，时间推进到该 tick；`world_update` 说明“你 X 躺下睡了。夜里 Y，……”+“你还在床上，没下床。”（失眠：`你 X 躺下，躺了 N 分钟，翻来覆去、越想睡越睡不着——失眠了，还醒着躺在床上。`）。
- 无事件→自然醒：`quality:"morning"`、`awake_reason:"morning"`、`in_bed:false`，时间 07:00，`world_update` “一觉睡到早上 07:00 自然醒。天亮了，新的一天开始了。”+ 依据天气补充“窗外还下着雨/飘着雪/天阴着…”；白天小睡→`nap`。
- 记录与事件：`standby_loop` 事件（payload：`started_at/planned_wake_at/woke_at/woke_early/awake_reason/quality/sleep_minutes/ticks/events/considered/weather/behavior/world_update`）；timeline epistemic `executed`（roleplay→`roleplay`），summary `待机到早上：…` / `待机唤醒：…`；`today.counts.sleeps`+1、`today.last_night`（跨午夜时挂到新一天）；`env.sleep` 投影 `brief/last`。
- 再睡：醒来后 `睡眠` 仍满足连续性（在卧室、鞋已换、已洗漱、门关着），`继续睡`/`再睡`/`睡觉` 可再次进入待机（`resleep` 计入失眠概率）；`起床` 清 `in_bed/awake_reason`。
- 概率与可复现：`GALAXY_STANDBY_THUNDER_PROB` / `GALAXY_STANDBY_MESSAGE_PROB` / `GALAXY_STANDBY_INSOMNIA_PROB`（0–1），`GALAXY_STANDBY_SEED`（0=真随机；非 0 固定 splitmix64 序列，测试可复现）。测试默认把三个概率设为 0 + 固定 `GALAXY_CLOCK_START`，因此既有分层契约测试不会随机提前醒。
- 提示词/意识层：`【睡眠】` 与 `【当前时间】` 描述醒来状态；`world_update` 说明原因；next turn 意识层据此回应（“刚才被雷声吵醒…”），不自行虚构打雷/消息/时间。
- 已知边界：待机是**同步**在 `sleep` 工具内一次性计算（不是后台真实时间线程）；不做真实睡眠时长等待；事件概率为手写规则；`rng` 序列在 `reset` 后清空；真实网络不可用→无打雷；手机消息数量阈值/概率为启发式。

## 4. 输出契约（layered）

- 意识层输出：`{thought, doing, speech?, memory_writes?, citations?, internal_notes?}`。禁止 `actions/outbox/state_updates/tool/tool_calls`——即使模型输出，Hub 也忽略并记 `consciousness_actions_ignored` / `consciousness_outbox_ignored` / `consciousness_state_updates_ignored`；若 `doing` 为空但给了 `actions`，仅用于推导 `doing` 文本（`doing_derived_from_actions`），仍由维护层执行。
- 契约文本见 `prompt.cpp::build_layered_contract_text()`；`constraints` 仍保留通用规则（新增第 11 条 时间/天气/睡眠），但分层契约优先于其中关于 actions/outbox/state_updates 的写法。
- 时间与待机规则写进分层契约：以【当前时间】【今日天气】【睡眠】【今天】为准；各动作耗时不同；`睡觉` 通过后待机到次日 07:00（白天 2h），可能因打雷/手机响/失眠提前醒；醒来后按 `world_update`/环境继续，不虚构。
- 意识层没有工具：layered prompt 不含 legacy 工具契约；DSH layered 配置下 agent 只有 11 个工具（`galaxy_mind_turn` + 10 个只读），没有 `galaxy_world_act/outbox_send/mem_save/persona_confirm/update/promote/ext_world/chat` 等写/动作工具。默认模式仍是旧 20 工具 + 只读 `galaxy_environment` = **21**。
- **speech 与 world_update 的时序**：意识层在维护层执行前生成 `speech`；若维护层随后拦截→`speech` 用场景描述覆盖（原话存 `consciousness_speech`）。若维护层执行成功但产生意外世界变化（如睡下后被雷提前叫醒），`speech` 仍是睡前那句（如“晚安”），**`world_update` 才是醒来的事实**；Web/DSH 同时展示世界变化/睡眠待机，下一轮意识层会读到【睡眠】并如实回应。不再回头让模型改写已生成的 speech。

## 5. 响应/事件/存储

`POST /api/chat` layered 响应新增（legacy 也有空值/当前环境）：
`layered, thought, doing, world_update, scene_description, blocked, unhandled, consciousness_speech, missing, maintenance, environment, time, weather, sleep`。
- `sleep`：本轮维护层运行了待机循环时为**待机记录**（`ran/from/to/planned_wake_at/woke_early/quality/awake_reason/sleep_minutes/events/considered/behavior/weather/simulated`）；否则为**当前睡眠视图**（`asleep/in_bed/awake_reason/brief/last`）——`environment.sleep` 始终是睡眠视图。
- `actions` 为维护层实际执行列表（`{intent,target,params,kind:"world|maintenance",tool,simulated}`）；`action_results` 含 `tool/kind/simulated`，blocked 时含 `blocked:true`；`outbox` 含维护层 `send_message` 入队项与原 `phone_reply` 项。
- 维护层 `maintenance` 对象：`{ok,blocked,unhandled,doing,thought,missing,tools,world_update,scene_description,event_id,environment,simulated,roleplay,sleep?}`。

`/api/maintenance/act` 响应：`{ok,blocked,unhandled,doing,missing,tools,world_update,scene_description,environment,actions,action_results,outbox,warnings,event_ids,time,sleep,maintenance}`（`sleep` = 本轮待机记录或 null；`environment.sleep` 为睡眠视图）。

新事件（`events.cpp` 分类 + `hub_concept.cpp` timeline）：
- `mind_thought`：`{thought,doing,speech}`；epistemic=`expressed`；summary `想：…；做：…`。
- `maintenance_result`：`{blocked,unhandled,missing,simulated,tools,world_update,scene_description,environment,thought,doing,action_ids,prop_ids,sleep?}`；epistemic：blocked→`pending`、unhandled→`record`、成功→`executed`；summary `维护层：…`/`维护层拦截：…`/`维护层未匹配：…`（模拟附“（角色扮演模拟）”）。
- `maintenance_action`：`{tool,target,status,effects,observation}`；epistemic executed/failed。
- `prop_registered`：`{scene,reason,props}`；epistemic observed；summary 列出道具名。
- `standby_loop`：见 §3.1；epistemic executed（roleplay→roleplay）；summary `待机到早上：…`/`待机唤醒：…`；state_delta 含 `started_at/planned_wake_at/woke_at/woke_early/awake_reason/quality/sleep_minutes/events/world_update`。
- 世界动作（`cook/phone_look/phone_reply/read/...`）仍写 `world_action`/`world_observed` + `actions` 账本（kind=`world`，`tool` 标注维护工具）；维护环境动作写 `actions` 账本 kind=`maintenance`；roleplay 动作/事件全部标 `roleplay:true`。

**接口**：
- `POST /api/chat` `{text, thread_id?, layered?:true|mode:"layered", provider?, ...}`；
- `GET /api/environment`（固定/动态/道具/手机/时间/天气/睡眠/今日/最近待机）；`POST /api/maintenance/act` `{doing}` 或 `{tool, params}`（含 `advance_time`/`sync_weather`/`set_clock`）或 `{reset:true}`；`GET /api/maintenance/tools`；`POST /api/maintenance/time` `{set|advance_minutes|sync_real}`；`POST /api/weather/refresh`；
- `POST /api/context` 支持 `layered:true`；`/api/state`、`/api/context`、`/api/dsh/prepare`、`/api/chat` 带 `environment`（及时间/天气/睡眠/今日）；`/api/dsh/prepare` body `layered:true` 时用分层契约并返回 `layered:true`（不阻塞网络天气同步）。

## 6. DSH / Web 集成

- **DSH**：`package.json`/`cordis.patch.yml` 新增 `layered: false` 配置（env `GALAXY_LAYERED_MIND`）；pre-step 传 `layered`；prompt 块新增 `【周围环境】`（含 时间/天气/睡眠/今天 + 固定布局 + 动态身体/手机）；layered 时契约切为 `【分层意识/维护层契约】`、工具面 11 个；`galaxy_mind_turn` 调 layered `/api/chat` 并渲染 `【想】【做】【世界变化/维护层拦截】【时间】【天气】【睡眠待机】【周围环境】【维护层执行（过滤 noop）】【回应】`；`galaxy_environment` 只读环境（含 当前时间/今日天气/睡眠/今天，会触发天气缓存刷新）；`client.js` 世界页“周围环境（维护层）”卡新增 `当前时间/今日天气/睡眠/今天` 徽标与行。旧模式 21 工具、旧行为不变。
- **独立 Web UI**：世界页“周围环境（维护层）”卡（`env-root`）新增 时间/天气/睡眠 徽标、当前时间/今日天气/睡眠/今天 行、`刷新天气` 按钮（`POST /api/weather/refresh` + toast）；对话输入“分层意识/维护层 layered”勾选；回执“分层意识 / 维护层”区块新增 时间/天气、`睡眠待机`（from→to/原因/是否提前/分钟数）+ `夜间事件`、角色扮演模拟提示、过滤 noop 的“维护层执行”；事件/时间线/回执识别 `mind_thought`/`maintenance_result`/`maintenance_action`/`prop_registered`/`standby_loop`（summary 不再回退大 JSON）；事件详情可读 `thought/doing/world_update/scene_description`。
- 旧 `world_act`/手机动作/世界面板继续可用；维护层与旧世界共用 `world_objects`/`phone_messages`/`outbox`/`actions`/事件日志，无第二事实源。

## 7. 实测证据（2026-12-25，真实模型 + 真实浏览器）

- **自动化**：`tests/test_layered_mind.py` **11 项**（原 9 + 中性回答/观察 noop 不误发消息 + 角色扮演分层模拟不改环境/时间/道具/手机/Outbox）；`tests/test_time_weather_standby.py` **7 项**（世界时钟/动作耗时/跨日/时间 API/tools 28/reset；本地 mock 天气同步/URL/缓存/刷新/失败 503 回退与恢复；自然早醒 07:00+跨日+次日；打雷提前醒+晴天不触发打雷+床上被拦截出门+起床；手机响提前醒 0.95 且不泄露内容/发送者、无通知不触发、手机门控与看手机揭示；失眠 0.42=0.2+0.14+0.08、证据列今日行为、再睡 0.62；白天小睡 2h 不评估夜间事件 + 多夜 seed 42 概率混合）；另 `tests/test_program_details.py` **17 项**（规划器/连续性/天气/时间/解析/认识论/直调工具/AI 视图/v1/幂等键逐细节）与 `tests/test_ui_regression.py` **2 项**（Playwright 真实 Chromium 世界卡+layered 回执+拦截+待机+刷新天气）；后端合计 **140 项**；DSH **27 项**（含 layered 11 工具、`galaxy_mind_turn`、`galaxy_environment`、`【周围环境】`+分层契约、standby 睡眠待机渲染、`当前时间/今日天气/睡眠/今天`、GALAXY_LAYERED_MIND 覆盖、工具后 prompt 段刷新）；`--selftest` 14 组 ALL PASSED。逐细节映射与已知边界见 `PROGRAM_DETAIL_REGRESSION.md`。
- **真实 `deepseek-flash` @ `api.deepseek.com`（key 运行时从会话缓存读入 env，不打印/不落盘）**：
  - 真实 Open-Meteo 同步：`POST /api/weather/refresh` → `北京：晴，-9.5~-0.9℃，当前 -6.7℃（体感 -12.5℃），湿度 22%，风速 12.7 km/h，降水概率 0%（网络同步 10:33）`；真实模型问“现在几点了？外面天气怎么样？”→ **“现在 22:30，周一晚上。北京今天是晴天，气温 -9.5~-0.9℃，现在 -6.7℃，体感大概 -12.5℃，风 12.7 km/h，湿度 22%，降水概率 0%。冷得很干爽……”**，prompt 中 `【当前时间】/【今日天气】` 生效、`prompt_chars≈8370/11000` 未截断。
  - 本地 mock 雷暴天气 + 真实模型睡前：`换鞋/洗脸/刷牙/去卧室` 准备后（22:47），“我困了，先睡了，晚安”→ 想“现在在卧室，床就在旁边，直接睡吧”；做“去卧室睡觉”；维护层 `sleep` → 待机 → **23:32 被雷声吵醒**（`woke_early:true, quality/awake_reason:"thunder", sleep_minutes:45`；`world_update`：`你 22:47 躺下睡了。夜里 23:32，外面的雷一直打，把你吵醒了……你还在床上，没下床。`）；`speech` 仍是睡前“晚安，好好睡一觉。”（时序见 §4）。
  - 下一轮“刚才怎么了？现在几点了？”→ prompt `【当前时间】2026-12-21 23:32…`、`【今日天气】测试城：雷阵雨…有雷电`、`【睡眠】夜里 22:47 睡下，23:32 被雷声吵醒，还躺在床上没起来；现在躺在床上醒着`；想“环境里写着 23:32 被雷声吵醒，还躺在床上”；做“继续躺在床上”→ `noop`：“你正躺在床上，没有起身。”（无 unhandled 警告）；回应 **“刚才被雷声吵醒了，外面在打雷下雨。现在 23:32，还早，你也没睡吧？”**
  - “起床吧，今天还有什么没做的？”→ 想“今天洗漱、刷牙都做过了，就是饭还没吃”；做“从床上起来”→ `get_up`；回应 **“行，起来吧。今天洗漱、刷牙都做过了，就剩一件——饭还没吃……”**（读到了 `【今天】`）。
  - 残留：`deepseek-flash` 偶发 `reasoning_only=true` 空 content→回退 mock（如某次“今天几号、星期几？”在 8192 预算下仍 reasoning-only；单独或另一线程同问成功）——非分层/时间功能特有，诊断 `provider_error` 可见，已在 §4.9 记录。
- **真实浏览器（Playwright + 真实后端 + `deepseek-flash` + mock 雷暴，0 页面错误）**：
  - 世界页环境卡显示 `时间 2026-12-21 22:30 | 天气 测试城 雷阵雨 -1℃ | 睡眠 醒着` 与 `当前时间/今日天气（…有雷电）/睡眠：还没睡过/今天：还没做什么特别的事`；点击 `刷新天气` → toast `天气已同步：测试城：雷阵雨…`，网络请求 2 次。
  - 勾选 layered 发送“我困了，直接睡觉吧”→ 回执 `想 | 做 | 时间 2026-12-21 23:32（深夜）· 天气 测试城：雷阵雨… | 睡眠待机 2026-12-21 22:47 → 2026-12-21 23:32（被雷声吵醒，提前醒来，还在床上；睡了 45 分钟）| 夜间事件：thunder(1) | 世界变化 | 维护层执行：sleep | 周围环境：家·卧室；…在床上醒着`。
  - 第二轮“刚才怎么了？现在几点了？”→ 聊天气泡/事件流显示 `维护动作 noop · executed：你正躺在床上，没有起身。`、`维护层结果：维护层：你正躺在床上，没有起身。`，回应提及雷声与“快十一点半”；世界页环境卡更新 `时间 2026-12-21 23:32 | 睡眠 在床上`、`当前时间：2026-12-21 23:32（周一，深夜；第 1 天）`、`睡眠：夜里 22:47 睡下，23:32 被雷声吵醒，还躺在床上没起来`、`今天：洗漱 2 次、换鞋 1 次、走动 4 次`、`床: 在床上`。

## 8. 边界与下一步

- 维护层 `doing` 解析是**关键词规则 planner**，不是通用规划器/LLM 工具调用；未匹配短语会 `unhandled` 并保持环境不变（不猜、不乱动）。已覆盖看手机/吃饭/出门/走路/回家/换鞋/洗漱/睡觉/起床/发消息/拿放/注册道具，以及真实模型常说的“回答用户/待在…/看一眼时间/望向窗外/躺在床上/发呆”等中性 noop。更复杂动作可继续加工具或接本地/主模型做 maintenance planner（工具只属于维护层）。
- 家庭/街道是**固定锚点 + 单 agent** 的小型符号世界：无坐标/路径规划/多房间地图/多人；街道道具整组注册、位置仅 `street·road/sidewalk`；无真实天气影响体感/出行/物品，天气只驱动环境描述与打雷唤醒；无真实物理。
- 世界时间是**模拟时钟**（随行动/待机推进，不是真实流逝的墙钟）；`sync_real` 可对齐真实时间；不会后台自动流逝；`sleep` 的待机是同步一次性计算（不是真实等待/后台线程）。
- 天气依赖外部 Open-Meteo（可通过 `GALAXY_WEATHER_URL` 指向本地/其他兼容服务）；离线/被墙时显示“天气尚未同步”，不编造、不阻塞普通聊天（失败缓存 5 分钟）；`/api/state`、`/api/dsh/prepare` 不主动联网。
- 待机唤醒概率/睡眠时长/失眠行为权重为手写规则（默认 0.8/0.6/0.12、07:00 醒、白天 2h、15 分钟 tick）；非真实睡眠医学模型；真实模型可能在同轮 `speech` 里仍说“晚安”而世界已在待机后醒来（处理见 §4）。
- 手机屏幕是结构化文本（主屏/聊天/应用/屏幕行），不是真实 OS/真实 App；外部消息仍走手机门控与 Outbox 适配器；手机响唤醒不泄露内容/发送者。
- `GET /api/environment` 是观察视图（人类/调试，会触发天气同步）；AI 通过 prompt `surroundings`/`galaxy_environment`/`galaxy_mind_turn` 获取；未拿手机时不泄露屏幕内容/未读。
- layered 默认关闭以兼容现有 20 工具/旧契约；要在 DSH 中启用设 `layered: true`（`GALAXY_LAYERED_MIND=1`）。
- 真实 DSH 宿主内的 layered + 时间/天气/待机实跑与面板视觉未做（登录态 401）；由 27 mock + 真实后端渲染/浏览器/真实模型覆盖。
