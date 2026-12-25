# 程序细节刻画与回归（2026-12-25 第三轮）

目标：对 Galaxy 插件做一次**逐个程序细节**的盘点与回归——覆盖分层意识/维护层/执行层、世界时间/天气/睡眠待机、Hub/L4/手机门控/安全、DSH 适配与 Web UI、打包产物；把每个细节映射到「代码位置 → 行为/边界 → 回归证据 → 结果」，修复发现的问题，并如实记录未修项与未覆盖面。

本轮以两份**只读独立审计**（`core-detail-audit`：核心 C++ Hub 三路；`layered-detail-audit`：分层世界 + DSH/Web/打包）的逐行盘点为对照，再由实现侧补测试/修复/验证。审计未改动任何文件；行号为审计时快照，本轮修复后以函数名/测试名为准。

## 1. 盘点口径与总量

| 层 | 文件/入口 | 说明 |
|---|---|---|
| C++ 核心 | `src/{main,config,util,db,events,persona,memory,l4_gate,world,phone,providers,prompt,hub,hub_chat,hub_concept,api,selftest}.cpp` | 27 张 SQLite 表、36 个事件 topic、15 个 prompt section（含 `surroundings`）、约 50 条 HTTP/OpenAI 路由；`--selftest` 由 13 组扩为 **14 组** |
| 分层与时间 | `src/maintenance.cpp`（规划器 28 工具 + 连续性 + 待机 + 角色扮演快照 + 环境构建）、`src/envtime.cpp`（时钟/天气/缓存/stale） | `tool_minutes` 表、`standby_sleep_locked`、`weather_refresh/info`、`parse_local` 等细节见 §2–§3 |
| DSH 适配 | `dsh-galaxy-person/{index.js,client.js,cordis.patch.yml,package.json,bin/*}` | 默认 21 工具 / layered 11 工具；pre-step 缓存 + prompt 段刷新；observe/幂等；代理同源/admin；autoStart 哈希固定；client 环境卡 |
| 独立 Web | `web/index.html`（约 50 万字节，单文件无 CDN） | 世界页环境卡/刷新天气、layered 聊天勾选与回执、事件流/详情、standby_loop 摘要 |
| 自动化 | `tests/`：分层 11、时间/天气/待机 7、程序细节 17、真实浏览器 2、既有 80+5+6+6+6；DSH 27；`--selftest` 14 组 | 后端合计 **140 passed**；DSH **27 passed**；全仓 **1527 passed / 2 skipped / 1 failed**（失败为并行 `natlife` 工作，见 §6） |
| 打包 | `scripts/package_zip.py` → `dist/` 3 个 zip + 校验 | `SHA256SUMS` 现覆盖**每个打包文件**（含生成的 README/INSTALL）；新增 `--skip-verify` 实际实现校验 |

只读审计确认的确定性疑点中，本轮修复 **24 项**（§4）、记录为已知边界/后续项 **20+ 项**（§5）。未把审计清单里的每条都当作必修：与分层/时间/天气/角色扮演/打包直接相关的优先修，既有核心模块的深层历史问题如实列为技术债并给证据。

## 2. 逐细节映射：核心 Hub（存量 + 本轮回归）

| ID | 细节 | 代码 | 行为/边界 | 回归证据 | 结果 |
|---|---|---|---|---|---|
| CORE-01 | CLI/配置 | `main.cpp`、`config.cpp` | `--selftest/--home/--host/--port/--print-config/--version`；非法参数 exit 2；env 覆盖 config.json；Windows 中文 env 走 `_wgetenv`+UTF-8；`timezone_label` 非默认统一 `UTC±HH:MM` | selftest 全组；`test_program_details::test_timezone_offset_non_default_and_time_edges`；`--selftest` 直接校验 | 通过 |
| CORE-02 | 存储/事务 | `db.cpp`、`db.hpp` | WAL/FULLMUTEX/递归锁；嵌套 `SAVEPOINT` 内回滚/提交/外回滚；`events.seq=rowid`；幂等键 UNIQUE | selftest「storage: nested transactions...」 | 通过 |
| CORE-03 | 事件与幂等 | `events.cpp` | 36 topic/分类/`q`/`before_seq`/`topic*`；`append` 同 key 先查后插；未知 topic 归 `system` | `test_galaxy_plugin.py` 事件分页/过滤；`test_program_details::test_dsh_prepare_observe_shared_key_does_not_collide` | 通过（跨 topic 复用已修，见 §4-17） |
| CORE-04 | 提示词编译/预算 | `prompt.cpp` | 15 section（含 `surroundings` 保底 160）；裁剪顺序与硬上限；`layered` 切换输出契约；`sections` 哈希/版本 | `test_program_details::test_parser_aliases_derived_doing_defaults_and_prompt_contract`；selftest prompt/budget；`test_galaxy_plugin.py` 预算 900 | 通过 |
| CORE-05 | 解析/别名 | `prompt.cpp` | `想/做/think/act`、`thought/doing`、actions 派生 doing、空 doing 默认「看看周围」、字面 noop；非 JSON/未知键回退 | `test_program_details::test_parser_aliases...`；selftest parser | 通过 |
| CORE-06 | 人格/记忆/L4/Phone | `persona.cpp`、`memory.cpp`、`l4_gate.cpp`、`phone.cpp` | 核心变更需人工 `X-Galaxy-Admin`；记忆敏感拒绝/隔离；L4 渐开/高低功耗/绑定；手机门控（未持机不泄露/送达/回复→Outbox） | `test_galaxy_plugin.py`、`test_l4_gate.py`(5)、`test_phone_gate.py`(6)、`test_capability_details.py`(6)、`test_architecture.py`(6) | 通过（已知 L4 深层疑点见 §5） |
| CORE-07 | 世界/动作/Outbox | `world.cpp`、`hub.cpp` | 房间对象/容器/动作校验；roleplay 不改世界；`put` 到表面位置规范化；Outbox 投递/死信/幂等；本轮：`put` 观察文案本地化（pot→锅、fridge→冰箱） | `test_galaxy_plugin.py` world/outbox；`test_program_details::test_planner_cook_eat_clean_and_fish_transfers`（`把鱼放进了锅/冰箱`） | 通过（已修本地化） |
| CORE-08 | 概念投影/时间线 | `hub_concept.cpp` | `event_epistemic/summary/delta`；AI 视图遮蔽；`world_observed` 读取 `observation`（回退 `text`）；`mind_thought`/`prop_registered` 的 roleplay→`roleplay`；手机 AI 视图按 target 遮蔽世界动作/感知 | `test_program_details::test_recent_changes_timestamps_roleplay_exclusion_and_timeline_epistemics`、`test_world_observed_timeline_summary_and_phone_ai_mask`；`test_architecture.py` AI 视图 | 通过（4 处已修，见 §4） |
| CORE-09 | OpenAI `/v1` 代理 | `hub_chat.cpp` | 首轮历史不再重复当前 user；system→extra_system；SSE 合成；不暴露 internal_notes；`galaxy` 覆盖 thread/role/roleplay/include_prompt | `test_program_details::test_v1_first_turn_history_has_single_current_user`；`test_galaxy_plugin.py` v1 测试 | 通过（首轮重复已修） |
| CORE-10 | DSH 桥 | `hub_chat.cpp` | prepare/observe 幂等；跨 topic 复用同一 key 时派生 `:user`/`:assistant` 命名空间，避免 UNIQUE 冲突且保持重复幂等 | `test_program_details::test_dsh_prepare_observe_shared_key_does_not_collide`；`test_dsh_plugin.mjs` | 通过（已修） |
| CORE-11 | 安全守卫 | `api.cpp`、`dsh index.js` | Host 白名单、同源 CORS、非 JSON 415、4 MiB 413、Bearer/X-Galaxy-Key、admin 头只用于核心确认/回滚/角色提升；DSH 代理同源守卫不合成 admin；autoStart 哈希固定/最小 env | `test_architecture.py`、`test_galaxy_plugin.py` 安全组、`test_dsh_plugin.mjs` 同源/admin/hash | 通过 |

## 3. 逐细节映射：分层/时间/天气/待机/角色扮演（本轮重点）

| ID | 细节 | 代码 | 行为/边界 | 回归证据 | 结果 |
|---|---|---|---|---|---|
| LAY-01 | 规划器分支全表 | `maintenance.cpp` planner | 起床/睡觉/吃饭/走路/出门/回家/手机/洗漱/换鞋穿鞋/开门关门/阅读/打扫/做饭/环顾/休息/中性/发消息/移动/拿放/窗外躺床发呆/注册/未匹配 | `test_program_details::test_planner_cook_eat_clean_and_fish_transfers`、`test_planner_door_out_walk_home_and_home_moves`、`test_noop_lie_in_bed_register_prop_and_repeat_actions`；`test_layered_mind.py` | 通过；本轮修 `put` 目标/容器判定、`放进/放入/搁`、鱼回冰箱、锅-书容器、`看天气`、`回应他` |
| LAY-02 | 动作耗时表 | `tool_minutes` | look2/move2/鞋门手机1/出门回家3/走15/饭20/厨15/打扫8/读12/休息30/消息1/拿放1/注册1；sleep 由待机；eat 内含 clean 不叠加 | `test_program_details` 多处精确时间（22:30→22:47→23:07→23:15 等）；`test_time_weather_standby.py` | 通过 |
| LAY-03 | 连续性/拦截 | `is_sleep` 前置 + `missing/scene_description` | 街上 missing 5 项；家中 `关门/换鞋/洗脸/刷牙/走到卧室床边`；描述按「关门、换鞋、洗脸刷牙、走进卧室」合并；床上拦截吃/走/出门；move_to（含去卧室）清 `in_bed`；`rest` 置 `in_bed` | `test_program_details::test_sleep_continuity_missing_steps_and_in_bed_coherence`；`test_layered_mind.py` 门口/房间/街上；`test_time_weather_standby.py` 雷醒后又睡/起床 | 通过（本轮补 `关门` 描述与 `多场景 missing`） |
| LAY-04 | 环境/道具/手机 | `surroundings_locked`、`ensure_props`、`phone` | 家 10 锚点/街 7 道具；动态道具幂等；手机屏幕（主屏/聊天/待机）；固定+动态+最近变化；`recent_changes` 现取 `occurred_at` 且排除 roleplay | `test_program_details::test_recent_changes...`、`test_noop...`、`test_planner_door...`；`test_layered_mind.py` | 通过（时间戳/roleplay 过滤已修） |
| LAY-05 | 中性/回答/观察 | `noop` 分支 | `回答/回应/待在/看时间/看天气/聊天/陪/窗外/躺床/发呆/noop` 归 noop + 对应文案；显式消息动词/冒号载荷仍走发消息；`回复用户：好的` 不被误当外部回复 | `test_program_details::test_noop_lie_in_bed...`、`test_reply_without_payload_weather_neutral_and_parse_local_strict`；`test_layered_mind.py` 中性；真实模型 noop | 通过（本轮修 `回复用户` 与 `回应他`） |
| LAY-06 | 发消息路由 | `send_message` | 手机在手+回/ reply 且非「发给/告诉/通知」且非「回复用户/回用户/回复你/回你」→最新 delivered 走 `phone_reply`→Outbox(platform/sender)；否则通用 Outbox；`给<to>` 解析收件人；直调工具 `channel/to/content` 保留 | `test_program_details::test_send_message_user_reply_external_reply_and_generic_outbox`、`test_direct_tools_preserve_params_and_message_routing`；`test_layered_mind.py`；`test_phone_gate.py` | 通过（本轮修直调丢参/用户回复） |
| LAY-07 | 直调工具映射 | `maintenance_act` | 28 工具映射；`send_message`（channel/to）、`put_item`（target/container）、`take_item`、`register_prop`（name/location）、`advance_time/set_clock/sync_weather`；非法参数 400；reset 保持 legacy 手机与 body holding/phone_screen 一致且不联网 | `test_program_details::test_direct_tools_preserve_params_and_message_routing`、`test_maintenance_act_validation_direct_tools_and_reset_coherence` | 通过（本轮修参数保留/reset 一致性） |
| LAY-08 | 时钟/时区/边界 | `envtime.cpp` | `GALAXY_CLOCK_START` 或真实时间；默认 +480；非默认 `UTC±HH:MM`；`第 N 天` 从 day0；`T`/`:SS` 接受，尾部杂字符拒绝；advance 0..7 天截断；`set` 阴性/非法 400；时间 API/直调工具**不触发网络** | `test_program_details::test_timezone_offset_non_default_and_time_edges`、`test_reply...parse_local_strict`、`test_weather...`（时间控制 0 请求）；`test_time_weather_standby.py` | 通过（本轮修严格解析/UTC 标签/不联网） |
| LAY-09 | 天气解析 | `weather_refresh` | Open-Meteo 兼容 URL、坐标 8 位精度、WMO 雷 95/96/99、雨/雪/未知；`rain` 含 thunder；daily 各字段独立要求数值（null→null，不再 0~0℃）；daily-only thunder → thunder+rain；current/daily 条件分离 | `test_program_details::test_weather_parsing_edges_stale_backoff_and_no_fetch_paths`；`test_time_weather_standby.py` | 通过（本轮修 null daily） |
| LAY-10 | 天气缓存/stale/退避 | `weather_info`、`weather_refresh` | 成功 TTL 1800s/失败 TTL 300s；自动刷新失败保留旧好缓存 `stale:true,error`，回写 `failed_ms/last_error` 后 5 分钟内退避；显式刷新失败按契约覆盖为失败（不保留旧缓存）；无缓存文案 `天气尚未同步`；关闭/禁用/URL 失败/坏 JSON 不编造 | 同上（含 stale 退避/恢复、显式失败语义、无缓存文案） | 通过（本轮新增退避/回写） |
| LAY-11 | 待机循环 | `standby_sleep_locked` | 夜窗 19–07→次日 07:00/白天 2h `nap`；15 分钟 tick；thunder 仅 synced（±3h, pick≤12）、phone（±2.5h, pick≤10, 1 条 0.3×/≥2 条 0.08×4 上限 0.95）、insomnia（±1.5h, pick≤6, base 0.12+0.14 naps+0.08 late_phone+0.20 resleep 上限 0.9）；最早 tick 胜；固定 seed splitmix64；`standby_loop` 载荷/记录/跨日 last_night/日结；roleplay 待机不联网 | `test_time_weather_standby.py` 7 项（晨醒/雷醒/晴天负控/手机醒/失眠/白天小睡/多夜）；`test_program_details::test_recent...` 待机事件；selftest 待机窗口；真实模型雷暴醒来 | 通过（本轮 roleplay 不联网） |
| LAY-12 | 角色扮演模拟 | 快照/回滚 | 快照 env_agent/env_props/env_kv/**phone 整行**；世界动作 simulated；Outbox 不写；两次回滚（含 env 读取物化）；事件/账本保留但 roleplay；时间线 epistemic roleplay；`recent_changes` 排除 | `test_layered_mind.py` roleplay；`test_program_details::test_recent...`（含 phone 整行/时间/道具/最近变化不变）；selftest roleplay | 通过（本轮修 phone version/updated_at 污染） |
| LAY-13 | 睡眠视图/描述 | `sleep_view`、prompt | 自然早醒/白天小睡/雷/手机/失眠 brief；`rest` 后床上醒着显示「现在躺在床上醒着（还没睡着）」不误报昨夜；prompt 不重复追加「；现在躺在床上醒着」 | `test_program_details::test_rest_lie_in_bed_brief_and_prompt_dedupe`；`test_time_weather_standby.py` | 通过（本轮修） |
| LAY-14 | 分层契约/响应 | `hub_chat.cpp`、`prompt.cpp` | 意识层无工具；actions/outbox/state 忽略+warning；doing 空派生/默认；blocked 时 speech=场景描述+保留 consciousness_speech；响应 time/weather/sleep 优先级（待机记录优先→视图）；prompt 时间合并时区 | `test_layered_mind.py`；`test_program_details::test_parser...`/`test_recent...`；selftest | 通过 |

## 4. 本轮发现并修复（18 项，均带回归）

| # | 问题 | 修复 | 回归 |
|---|---|---|---|
| 1 | 手机在手且有待回复外部消息时，`回复用户：好的` 被误路由为 `phone_reply` 发给外部联系人 | 回复分支排除 `回复用户/回用户/回复你/回你`，改走通用 Outbox web→user | `test_send_message_user_reply_external_reply_and_generic_outbox` |
| 2 | `recent_changes.at` 恒空（读了不存在的 `at`，事件字段是 `occurred_at`） | 改读 `occurred_at`，并排除 roleplay 审计事件 | `test_recent_changes...` |
| 3 | `reset` 后若手机仍在手，body `holding` 为空、与 legacy 手机不一致；且 reset 触发网络天气 | 重建 body 时同步 `holding/phone_screen`；`surroundings_locked(false)` | `test_maintenance_act_validation...`、`test_weather...` |
| 4 | 角色扮演待机/环境读取会联网刷新天气 | 待机 `weather_info(..., !roleplay)`；`recent_changes` 过滤 roleplay；锁屏/环境读取按 roleplay 回滚 | `test_weather...`（roleplay 0 请求）、`test_recent...` |
| 5 | 天气 `daily` 首值为 null/非数值时仍按 0 填充 →「-0~0℃」 | 每个 daily 字段独立数值判定；`temp_min/max/precip_prob` 可 null | `test_weather_parsing_edges...` |
| 6 | 自动 stale 刷新失败后立即退化成「尚未同步」且每次重试 | 失败时回写旧缓存+`failed_ms/last_error`，5 分钟退避；显式 refresh 失败语义保持 | 同上 |
| 7 | 无缓存时文案「天气尚未同步（尚未同步）」 | 无缓存统一「天气尚未同步」；失败保留原因 | 同上、`test_parser...prompt_contract` |
| 8 | 门口+开门时睡觉拦截描述漏掉「关门」（`missing` 有、描述无） | `need` 加入 `关门`，描述合并「关门、换鞋、洗脸刷牙、走进卧室」 | `test_sleep_continuity...` |
| 9 | 角色扮演 `use_phone/put_phone` 后真实 phone 行 `version/updated_at` 被推进 | 快照 `SELECT *` 手机整行；恢复 location/state/version/updated_at | `test_recent...`（对比 `/api/world` phone 整行） |
| 10 | 直调 `send_message` 丢 `channel/to`、`put_item` 丢 `container`、`register_prop` 丢 `location`、`take_item` 英文 target | 直调映射把参数编码进 doing/`@loc`；planner 解析 `给<to>`、容器、`@loc`；`put` 目标判定修正（鱼→书→锅），容器仅当 target≠锅；鱼→锅/冰箱 | `test_direct_tools_preserve_params_and_message_routing` |
| 11 | `回应他` 无载荷被当 answer-only noop；`回应他：…` 内容错 | `has_msg_verb` 加 `回应他/她`；`after_colon` 命中动词后返回剩余（空→默认「好的」） | `test_reply_without_payload...` |
| 12 | `看天气/看看天气` 未识别为中性 → unhandled | `is_neutral` 增补天气观察短语→noop「你留意了一下天气…」 | 同上 |
| 13 | `parse_local` 接受 `10:00xyz`/`:5` 等尾部杂字符 | `%n` + 仅允许空或 `:SS` 尾部 | 同上 |
| 14 | `/api/maintenance/time` 与直调 `advance_time/set_clock` 会触发网络天气同步 | 三处改 `surroundings_locked(false)`；`/api/environment` 仍可同步 | `test_weather...`（时间控制 0 请求） |
| 15 | `休息` 后 `sleep.brief` 仍显示「还没睡过/昨夜…自然醒」，prompt 再追加「现在躺在床上醒着」 | 新增 `in_bed` 且无夜间唤醒原因分支→「现在躺在床上醒着（还没睡着）」；prompt 避免重复追加 | `test_rest_lie_in_bed_brief_and_prompt_dedupe` |
| 16 | `world_observed` 的 timeline summary/delta 读 `text`（多数事件写 `observation`）→「感知：」空；AI 视图未遮蔽 take 的「N 条新消息」/phone_look 观察 | summary/delta 读 `observation` 回退 `text`；AI 视图按 target=phone 遮蔽全部手机世界动作与感知 | `test_world_observed_timeline_summary_and_phone_ai_mask` |
| 17 | DSH `prepare`/`observe` 共用同一幂等键会撞 UNIQUE 或复用错事件 | 冲突时派生 `:user`/`:assistant` 命名空间并保持重复幂等 | `test_dsh_prepare_observe_shared_key_does_not_collide` |
| 18 | `/v1` 首轮当前 user 在 external_history 与 compile 中各出现一次（两条相同 user） | 选中当前 user 后从 non_system 移除 | `test_v1_first_turn_history_has_single_current_user` |
| 19 | DSH 工具（mind_turn/environment）更新世界后，同一 turn 后续模型步的 prompt 段仍是旧环境 | `refreshSlotFromTurn` 用工具返回 environment/time/weather/sleep 重建缓存段（best-effort） | `test_dsh_plugin.mjs`（23:45/睡眠/卧室/床=床上刷新）、27 项 |
| 20 | 打包 `SHA256SUMS` 漏生成 README/INSTALL；`--skip-verify` 未实现；新测试未入包 | 校验和纳入生成文件；实现 verify（CRC/逐文件哈希/路径/密钥样式扫描）；`OUR_TEST_FILES` 纳入程序细节与 UI | `python galaxy_plugin/scripts/package_zip.py` 输出 `verified:`；解压复测见 §6 |
| 21 | 文档漂移：DSH 工具数 20/14、LAYERED 前置「或 in_bed」、显式/自动 stale 语义、sleep 描述等 | package/index/README/测试名改为 21 默认 / 11 layered；LAYERED_MIND 精确化前置与 stale/缓存语义；本报告 | 文档审阅 + 测试断言 |
| 22 | 真实模型中性 doing 的否定句被当正动作：`待在原地，没有躺下` 命中 is_rest → 走去卧室+躺下；`没有出门/不睡觉/没有看手机` 同类 | `positive_any` 否定感知匹配（同一分句内「没有/没/不/别/未/无」+ 无标点边界）；动作标志改用它；中性列表补否定短语 | `test_negated_doing_is_noop_not_action`（7 个否定 doing → noop 且环境/时间不变；`不困，想睡觉` 仍为正向 sleep 拦截） |
| 23 | 真实模型「躺到床上准备睡觉/准备睡觉」被当完整入睡→直接待机到 07:00，下一轮解释与事实错位 | `rest_prep` 限定词（准备睡/打算睡/躺到床上…）排除出 `is_sleep`，归入 `rest`（走到卧室+躺下、`in_bed:true`、不跑待机） | 同上（`准备睡觉`→move+rest +32min、brief 床上醒着、`sleep.last` 空）；真实模型 T3 复测 |
| 24 | 真实模型观察类 doing 变体 unhandled：`走到窗边看看外面`、`坐在书桌旁，抬头看了一眼时间`、`看了一眼时间` | 窗边/看外面/望向外面 → noop 观察（区分走到窗边/床上/普通窗外）；`看了一眼时间` 等时间观察变体与 `坐在/坐着` 归中性；保留 unhandled 可见告警给未覆盖新说法 | `test_program_details`（窗边两态、`看了一眼时间`、`坐在书桌旁…`）；真实模型 3 轮复测 0 warnings |

> 说明：#1–#21 为审计/本轮新增；#22–#24 由最终真实模型复测暴露并即时修复；清单计数按「独立问题」合并（如 #8/#15 均为连续性/视图描述）。

## 5. 审计发现但本轮未修（如实记录为技术债/已知边界）

**安全/数据边界**
- 手机门控：`ingress` 不按 `external_message_id` 去重；`phone_reply` 无幂等/已回复守卫（同一消息可重复回复出多条 Outbox，`enqueue` 幂等键传空）；`phone_reply` 无效 `message_id` 抛 400 导致整轮已落 user/L4/prompt 事件但无 assistant/动作（非原子）；`world_action take` 的 `effects.message_ids`/`outbox_enqueued` 回复正文在 AI 视图仍有暴露面；`self_core/world_model/pulse` 无 `ai_view`，`world_model` 暴露手机 `unread/last_reply`；`phone` 统计/prompt 全局而非按线程。
- 手机/世界：`move` 不维护容器 inventory；`move phone to held` 绕过 take 的送达/亮屏；roleplay 的 `WorldStore::execute` 在校验后直接短路成功，未知 intent/未持机 phone_look 也 simulated 成功；`ext_world` roleplay 仍写 `world_.observe` 现实观察；ingress `auto_outbox`+roleplay 不回复。
- 守卫：`Content-Type` 用 substring 判断（`application/jsonp` 可能误放行）；空/loopback Host 恒通；`X-Galaxy-Admin` 仅头、本机可伪造（文档已声明本机信任模型）；`/v1` 405 code 为 `not_found` 而 `/api` 为 `method_not_allowed`。
- 模型/记忆：含未知键的 JSON 被原文当 speech；记忆 `correct` 可空 gist/改已删行；`/api/memory` 任意 kind 不去重；巩固读取 roleplay 记忆却以 `roleplay=false` 存储；`world_observed` 已修但 `ext_world` 的 observation 分支写 `text`（兼容读取）。

**功能/一致性**
- L4：`bound_ids` 恒空（读取早于赋值）；首轮高功耗与低功耗 L3 命中路径存在死/半死分支；低功耗 `L4-opening` 但 `l4_quota=0`；GET `bound_total` 只计 top20 与 prepare COUNT 不一致。
- timeline：`has_more` 在 `before_seq` 尾页/遮蔽窗下不准确；`event_epistemic` 永不产出 `predicted`（与注释/文档不符，仅 world_model 分支用）；`timeline view=ai` 仅按 target=phone 遮蔽，`self_core/world_model/pulse` 另行暴露。
- chat/入口：`/api/chat` 忽略 `extra_system/external_history`（仅 context/dsh/v1 支持）；layered 入口不一致（chat 认 `layered`/`mode:"mind"`，context 只认 `layered`，v1 不读）；`roleplay:false`+active role 仍注入角色段而动作按现实执行；`phone` 段无预算保底；`prompt_versions.provider` 记 primary 而非实际 fallback。
- DSH：`galaxy_mind_turn` 渲染未单测 `warnings/unhandled/roleplay` 全分支；client 世界页无刷新天气/时间设置（独立 Web 有）；autoStart 优先仓库内旧 bin 的运维风险由每轮同步 bin+`.sha256` 规避；真实 DSH 面板视觉仍依赖登录态。
- v1：已有线程标题被固定改名为「OpenAI 代理」（写 `thread_renamed`）；未走 `extra_system`? 已走；`mode` 入口未统一。
- 打包：`--skip-verify` 已实现；generate README/INSTALL 校验和已修；真实平台投递（Outbox 适配器）仍无。
- 其他：`meta`/`world_ticks` 表只建不读写；无 schema 迁移（旧库缺列不会补）；同线程并发 chat 无 turn 队列；persona/world/phone 多步写入非事务；`jint/jnum` 接受 `"12abc"` 前缀；`url_decode` 把 `+` 变空格；`sanitize_id` 空→`x` 当 `generic`。

**未做验证**
- `natlife.dialogue_chain` 未跑（非同一运行栈：训练/调度/memory/role/chat-page 属 `natlife` 本地运行时；本插件用真实模型+真实 Chromium+全量测试验证）。
- 真实 DSH 宿主内 layered/时间/天气/待机的实跑与面板视觉未复测（DSH Web 登录态 401，不绕过）；由 27 项 mock + 真实后端渲染 + Chromium + 真实 `deepseek-flash` 分层实跑覆盖。
- 真实模型 `deepseek-flash` 偶发 `reasoning_only=true` 空 content → 诊断可见的 mock 回退（模型侧偶发，非静默、未放宽断言）。
- 真实外部平台（QQ/Bilibili/微信…）网络投递仍为模拟/入 Outbox 等适配器。

## 6. 回归结果（2026-12-25）

| 项 | 命令/方式 | 结果 |
|---|---|---|
| C++ selftest | `galaxy_plugin/build/galaxy_person.exe --selftest` | **14 组 ALL PASSED**（新增 layered world：surroundings/连续性/时钟/待机/重置/角色扮演组） |
| 后端 pytest（插件相关全量） | `python -m pytest tests/test_galaxy_plugin.py tests/test_layered_mind.py tests/test_time_weather_standby.py tests/test_program_details.py tests/test_ui_regression.py tests/test_l4_gate.py tests/test_phone_gate.py tests/test_capability_details.py tests/test_architecture.py -q` | **140 passed**（约 100s；含 Playwright 真实 Chromium 2 项） |
| 程序细节专项 | `pytest tests/test_program_details.py -q` | **17 passed** |
| 真实浏览器 UI | `pytest tests/test_ui_regression.py -q` | **2 passed**（headless Chromium：环境卡/刷新天气/回执/拦截/待机/醒后刷新/0 pageerror；无 Playwright 自动 skip） |
| DSH mock | `node --test tests/test_dsh_plugin.mjs` | **27 passed, 0 failed**（含 `GALAXY_LAYERED_MIND` 覆盖、prompt 段刷新） |
| 全仓 pytest | `python -m pytest tests -q --disable-warnings` | **1527 passed, 2 skipped, 1 failed, 10352 subtests**（232.05s）；唯一失败 `tests/test_frame_projection.py::test_release_encoder_only_during_hold` → `natlife/initiative_runtime.py:689 AttributeError`（并行 `natlife` 工作，与本插件无关；插件 140 项全过） |
| 打包 | `python galaxy_plugin/scripts/package_zip.py` | 3 zip 重建；`verified: zip CRC, per-file SHA256SUMS (incl. generated README/INSTALL), paths, no key-like secrets`；full `0110a8df…81b2`（14,826,014 B，99 文件/98 校验项）、DSH `c1d69bec…7c39`（2,043,698 B，17/16）、hub `743682b2…3ec7`（1,975,904 B，12/11）；exe `fc4d8792…b153`（3,829,760 B） |
| 解压包复测 | 最终包解压到 `.tmp_verify/`：完整包 → selftest 14 组 + 后端 140 pytest + DSH 27；hub 包 → selftest + 启动 smoke；DSH 包 → 随包 exe 哈希比对 | 完整包 **ALL PASSED / 140 passed（100.76s）/ 27 passed**；hub **ALL PASSED** + `/health` ok、`/` 509,259 B、`看手机` ok、28 工具；DSH 随包 exe 哈希 `fc4d8792…b153` 与 `.sha256` 一致；zip 内校验项与文件逐项一致 |
| 真实模型 | `deepseek-flash` @ `api.deepseek.com`（运行时从会话缓存取 key，不打印/不落盘；真实 Open-Meteo） | 最终 3 轮复测（0 warnings，最终 exe）：T1“现在几点了？外面天气怎么样？”→ `doing=抬头望向窗外`→noop，回答“22:30，周五晚上；北京晴，当前 -5.9℃，体感 -11.6℃，全天 -9.5~-0.9℃，湿度 18%，风 12 km/h，降水概率 0%”；T2“我困了，先睡了，晚安”→`doing=上床睡觉`→待机 `22:47→次日 07:00`（493 分钟、morning、`in_bed:false`）；T3“刚才睡得怎么样？现在几点了？”→`doing=在床上坐起来，准备起床`→`get_up` 幂等 noop“你已经不在床上了”，回答“昨夜 22:47 睡下，07:00 自然醒…现在是周六早上 7:00；北京晴…”。前几轮暴露的 `走到窗边看看外面`/`坐在书桌旁，抬头看了一眼时间`/`躺到床上准备睡觉` 已按 #22–#24 修复（见 `GALAXY_PLUGIN_ACCEPTANCE.md` §4.12） |
| `natlife.dialogue_chain` | — | 未跑（非同一运行栈，见 §5） |

## 7. 复现入口

```bash
# 1) 构建（Windows/MSVC）
galaxy_plugin\scripts\build_windows.bat
# 2) selftest
galaxy_plugin/build/galaxy_person.exe --selftest
# 3) 插件相关全量（含 UI；无 Playwright 自动跳过 UI）
python -m pytest tests/test_galaxy_plugin.py tests/test_layered_mind.py tests/test_time_weather_standby.py tests/test_program_details.py tests/test_ui_regression.py tests/test_l4_gate.py tests/test_phone_gate.py tests/test_capability_details.py tests/test_architecture.py -q
# 4) DSH mock
node --test tests/test_dsh_plugin.mjs
# 5) 全仓
python -m pytest tests -q --disable-warnings
# 6) 打包（同步 dsh-galaxy-person/bin 与 .sha256 后）
python galaxy_plugin/scripts/package_zip.py
```

## 8. 本轮结论

- 分层/时间/天气/待机/角色扮演/解析/直调工具/AI 视图/v1/DSH 幂等/打包校验共 **24 处**行为修正或增强，均有自动化回归（17 项程序细节 + 2 项真实浏览器 + 既有 11+7+80+5+6+6+6 + DSH 27 + selftest 14 组）。
- 程序细节的「已知边界」与「未修技术债」已在 §5 逐条列出：本轮不以“全绿”掩盖存量深层问题（尤其 L4 bound_ids、phone_reply 幂等/原子性、ingress 去重、roleplay 校验短路、timeline has_more、AI 视图对 self_core/world_model 的暴露），后续可按优先级继续。
- 真实 DSH 宿主面板视觉与 `natlife.dialogue_chain` 仍未做（原因见 §5），不宣称已验。
