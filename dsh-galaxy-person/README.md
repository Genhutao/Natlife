# dsh-galaxy-person

DeepSeek Harness (DSH) bundle for the local **Galaxy Person Hub** C++ service.
The contract lives in [`../galaxy_plugin/API.md`](../galaxy_plugin/API.md).

## What is in the box

| File | Role |
|---|---|
| `package.json` | bundle manifest: `dsh.bundle.patch`, `dsh.client` (web, immediately, layout/sidebar/locale inject), exports `.`, `./client`, `./locale/*.json`, `./icon` |
| `cordis.patch.yml` | inserts row `id: galaxy-person`, `name: dsh-galaxy-person`, config `{backendUrl, autoStart, binaryPath, home}` |
| `index.js` | Host plugin: `inject = ['tools']`, `apply(ctx, config)`; backend client (`X-Galaxy-Key`), auto-start, `/api/galaxy` prefix proxy, `agent/pre-step` prepare cache, `systemPrompt.section`, `assistant/message` + `session/event` observe, **20** `galaxy_*` tools (chat/state/context/memory/world/actions/persona/outbox + concept-map `self_core`/`timeline`/`world_model` + L4 gate `l4_gate` + phone inbox `phone_inbox` + `ext_world` hook) |
| `client.js` | Client module (`window.__ModuleLoader__.load`, React via `require('react')`): `sidebar.panellist` icon + `main` keyed page with 11 sub-tabs (总览 / 自我核心 / 对话 / 人格 / 事件 / 线索 / 世界 / 动作 / 记忆 / Outbox / 本地 Worker), host `--dsw-alias-*` tokens, polling, proxy→direct fallback; 自我核心 tab includes the L4 记忆入口 · 过思考回路 card; 世界 tab includes the 手机与外部消息 card + phone action presets |
| `locale/en.json`, `locale/zh.json` | `meta.title`, `meta.description`, `meta.detail` (`docs/DETAIL.md`) |
| `docs/DETAIL.md` | usage, features, limitations |
| `icon.svg` | original 36×36 person-hub constellation mark |
| `bin/` | `galaxy_person.exe` (rebuilt C++ Hub binary bundled for zero-config auto-start) + README |
| `../tests/test_dsh_plugin.mjs` | Node ESM mock test (`node:test`, 22 tests) |

## Backend

The plugin expects the Galaxy Person Hub at `http://127.0.0.1:18083` (override with
`GALAXY_PERSON_BACKEND` or `backendUrl`). If `/health` is unreachable and `autoStart` is true,
the Host plugin spawns a discovered binary detached:

1. `config.binaryPath` / `GALAXY_PERSON_BIN` — when either is set, it is the **only** candidate;
2. otherwise `bin/galaxy_person.exe`, `bin/galaxy_person`,
   `../galaxy_plugin/build/galaxy_person.exe`, `../galaxy_plugin/build/Release/galaxy_person.exe`,
   the same without `.exe`, then `galaxy_person(.exe)` on `PATH`.

Spawn arguments: `--home <config.home | GALAXY_PERSON_HOME | <repo>/.galaxy-person>`,
`--port <port from backendUrl>`, and `--host <host>` for non-default hosts. When `home` is not set
and the package is linked from the repository, the auto-started backend uses the workspace-local
`<repo>/.galaxy-person` rather than `~/.galaxy-person` (sandboxed child processes may not be allowed
to write under the user profile). The child runs with `cwd` set to the repository root (or the
package directory) so `galaxy_plugin/web/index.html` resolves. `/health` is polled for up to ~10 s.
Spawn/poll failures never throw into the DSH host.

## API routes, prompt section, bridge

- Proxy: `webServer.register({kind:'prefix', path:'/api/galaxy', auth:'required', handler})`.
  `GET/POST/DELETE /api/galaxy/<rest>` → backend `/api/<rest>`; `/api/galaxy/health` → `/health`.
  Query string is preserved; bodies are buffered up to 2 MiB; `X-Galaxy-Key` is added from config/env;
  backend errors pass through; unreachable backend → `502 {"ok":false,"code":"BACKEND_UNAVAILABLE",...}`.
- `agent/pre-step` (prepend): resolves the current real user message (claimed turn message first,
  else the newest real `user/message` in `agent.session`; plugin/runtime-context messages are
  filtered), maps the DSH session to `thr_dsh_<sha256(sessionId)[:12]>`, and calls
  `POST /api/dsh/prepare` with `idempotency_key: dsh:<sessionId>:<seq>` and a ~900 ms timeout.
  Results are cached per agent/session; failures keep the previous cache and always call `next()`.
- `systemPrompt.section` (`order: 10360`, `interpolate: false`): renders `【Galaxy 人格中枢】`
  from the cached prepare result — persona/identity, **自我核心** (`self_core`: 我/忆/脑/觉/识 +
  emotion/values/time-river/world-model/pulse), relationship/emotion, world/self-state
  (`did`/`failed`/`pending_outbox`), **手机与外部消息** (`phone`: when the phone is not held it
  says where the phone is and that external messages are invisible until `take phone`; when held
  it shows the delivered inbox + “回复用 phone_reply / outbox”), memory evidence
  (`gist [mem_id]`; noted as background/tacit candidates, not must-cite commands), **L4 记忆入口**
  (`l4_gate`: 低功耗表层/高功耗深思 circuit, openness, stage, persistence, intensity, gate size,
  L3/L4, active cue heat, bindings, plus “记忆是背景影响，不是每句必引用”), **L4 默契贴片**
  (`l4.tacit`: 画面/感受/联想 from the subconscious, explicitly “只是贴片不是动机/引用清单；若自然
  对上就像念头自己冒出来一样带出，不解释‘因为L4提示’，不逐条复述；对不上就忽略”, never
  “必须去” directives), L4 operational candidates, role mask / roleplay note, and the tool contract
  (which also states that external messages are phone-gated and must not be claimed seen/replied
  without the phone).
  Trimmed to ~2600 chars; empty when nothing is cached. Section selection is by name (`persona`,
  `self_core`, `relationship`, `world`, `actions`, `phone`, `memory`, `l4`, `role`), so the Hub's
  `self_core` projection and the role mask never get mixed with the relationship section.
- `assistant/message` + `session/event` (`assistant/message` type): extracts text blocks from
  `event.data.message.content` or `event.data.content`, ignores tool-only/empty messages, and
  fire-and-forgets `POST /api/dsh/observe` with `idempotency_key: dsh-assistant:<sessionId>:<seq>`
  (deduped in memory so both listener paths cannot double-record).

## Tools (20)

- **对话与状态 (4)**: `galaxy_chat`, `galaxy_state`, `galaxy_context`, `galaxy_actions_recent`
- **记忆 (2)**: `galaxy_mem_save`, `galaxy_memory_search`
- **世界与扩展 (4)**: `galaxy_world_look`, `galaxy_world_act`, `galaxy_world_model`,
  `galaxy_ext_world`
- **人格 (5)**: `galaxy_persona_get`, `galaxy_persona_propose`, `galaxy_persona_confirm`,
  `galaxy_persona_update`, `galaxy_persona_promote_role`
- **Outbox (1)**: `galaxy_outbox_send`
- **概念图 / 时间河 / L4 门控 (3)**: `galaxy_self_core`, `galaxy_timeline`, `galaxy_l4_gate`
- **手机与外部消息 (1)**: `galaxy_phone_inbox`

The concept-map tools expose the Hub's lightweight 忆·脑·觉·识·我 projections: `galaxy_self_core`
(自我核心) renders 我/忆/脑/觉/识 + emotion/values/time-river/world-model/pulse + feedback loop,
the **L4 记忆入口** (circuit 低功耗表层/高功耗深思, openness, stage, persistence, intensity,
gate size, L3/L4 counts, active cue heat, bound memories) and the **L4 默契贴片** (`core.jue.tacit`:
画面/感受/联想 + note + “自然接住/秒懂，不解释因为L4提示” rule); `galaxy_l4_gate` stays gate-only
(no tacit); `galaxy_timeline` (时间线 / 时间河)
renders chronological entries with epistemic labels
(`executed`/`observed`/`user_said`/`inferred`/`roleplay`/`predicted`/`pending`/`failed`/`record`);
`galaxy_l4_gate` (GET `/api/l4-gate`) renders the cue-linked L4 memory gate / overthinking circuit
state, active cue heat and bound memories for the mapped (or explicitly given) thread;
`galaxy_world_model` (世界模型) contrasts observed facts with predicted branches (never facts) and
points at the extension hook (扩展钩子); `galaxy_ext_world` lets 3D/embodiment/external-world
adapters submit observations/state or report/execute actions. **There is no built-in 3D renderer**
in the plugin or panel; 3D/embodiment adapters connect through `POST /api/ext/world` (list all
hooks with `GET /api/extensions`).

Memory semantics exposed to the model: the L4 gate opens gradually with topic persistence,
intensity and cue heat; most turns stay on the **低功耗表层** (L3 recovery only), and the **高功耗深思**
circuit gradually binds L4 memories; switching topics drops the entry back and decays bindings.
**记忆是背景影响，不是每句必引用** — bound memories are subconscious candidates, not a checklist
to recite, and L3 recovery is not the same as being bound.

### Phone-gated external messages

External platform ingress (`POST /api/ingress/{qq|bilibili|wechat|telegram|discord|slack|phone|group|…}`)
is **phone-gated**: while the phone is not held, a message only lands on the phone inbox
(`queued:true, triggered:false, gated:"phone"`, no AI turn); direct channels (`web`/`dsh`/`openai`/
`cli`/`generic`) are unchanged. `take phone` delivers queued messages and triggers the AI;
`phone_look` / `phone_reply` require the phone to be held, otherwise the action fails with
`phone is not held; take the phone first`; `phone_reply` (`params: {content, message_id?}`) enqueues
an Outbox reply to the platform/sender; `put phone {container:"desk"}` returns it to the desk and
re-queues external messages.

- `galaxy_world_look` includes the phone state and inbox **only when the phone is held**; while it
  is not held it shows the location + queued count + gating rule and masks message content.
- `galaxy_phone_inbox` (GET `/api/phone`) is the explicit inbox/observer view: it renders location,
  held, screen, unread/pending/unanswered, messages (`platform`, `sender`, `kind`, `status`,
  `content`, `reply_outbox_id`, thread/timestamps) plus the gating note and empty state; without an
  explicit `thread_id` it uses the mapped DSH thread and, if that thread has no phone messages
  (phone messages live on platform threads), falls back to the global inbox.
- The prompt block’s `【手机与外部消息】` + tool contract state: **没拿手机时不要声称看到/回复外部消息**;
  reply via `phone_reply` / outbox; do not pretend a speech reply was sent.

Every tool accepts optional `thread_id`; when omitted the plugin uses the galaxy thread mapped to
the calling agent/session (from pre-step or a previous `galaxy_chat`), otherwise omits it and lets
the backend create one. Tools return concise Chinese text, or `失败：...` on backend/arg errors
(they never throw for network/backend failures).

## Tests

```bash
node --test tests/test_dsh_plugin.mjs
```

The 22 tests spin up a mock Hub HTTP server on an ephemeral port and exercise the Host plugin with
a mock Cordis context (tools, effects, inject, systemPrompt, webServer, event listeners), the
`/api/galaxy` proxy (GET/POST/DELETE/health/query/body/502/errors), pre-step caching and prompt
section (including `self_core`, the L4 memory-gate block, the L4 tacit 默契贴片 block, the phone
gating block, and role-mask isolation), assistant observe dedupe, auto-start failure tolerance, all
20 tools including the concept-map endpoints (with `galaxy_self_core` tacit render and gate-only
`galaxy_l4_gate`), the `galaxy_l4_gate` circuit/binding/no-record paths, the phone-gated
`galaxy_phone_inbox` / `world_look` / `world_act` flows and extension hook, manifest/locale/icon/docs
checks, `node --check` on runtime files, and loading `client.js` with a mock `__ModuleLoader__`
and React stub to assert sidebar/main slot registration and the 11 panel tabs.

Additional manual checks performed while building the bundle (not part of the mock suite):

- live Hub smoke against `galaxy_plugin/build/galaxy_person.exe` (temp home/port): first pass
  covered pre-step → prompt block, chat, memory, world act, actions, persona
  propose/confirm/update, outbox, proxy and observe; the concept-map pass (13/13) covered
  `galaxy_self_core`/`timeline`/`world_model`/`ext_world`; the L4-gate pass (8/8) covered the
  prepare prompt block (≈2200–2300 chars incl. 低功耗表层/高功耗深思, cue heat and bound memories),
  `galaxy_l4_gate` (mapped / explicit / no-record / unmapped) and the `galaxy_self_core` gate
  section against the rebuilt binary;
- L4 tacit pass on the rebuilt binary (9/9): `prepare.l4.tacit` + `core.jue.tacit` imagery/feelings/
  associations, prompt block `【L4 默契贴片】` (low-power 2153 chars / high-power 2325 chars, rules
  present, no “必须去”, memory note + `【L4 候选】`/`【L4 记忆入口】`/`【角色面具】`/`【工具契约】`
  retained), `galaxy_self_core` tacit render, and `galaxy_l4_gate` staying gate-only;
- phone-gating pass on the rebuilt binary (15/15): external ingress while phone not held is queued
  (`queued:true, triggered:false, gated:"phone"`), prompt block (not held 2175 / held 2220 chars)
  hides message content when away and shows messages + `phone_reply`/outbox guidance when held,
  `galaxy_phone_inbox` mapped-thread fallback + gating note, `world_look` masking/revealing,
  `phone_look`/`phone_reply` denied while not held, `take phone` delivery, held `phone_reply`
  Outbox reply, and `put phone` re-gating;
- real auto-start smoke: plugin discovered/spawned the built binary with `--home <repo>/.galaxy-person
  --port <free>`, detached, healthy in <1 s, served tools, then was stopped and cleaned up;
- scratch client render smoke with a minimal hook renderer against the live Hub: 39/39 checks
  rendered all 11 tabs including the 自我核心 L4 记忆入口 · 过思考回路 card and the 世界 tab
  手机与外部消息 card, and exercised the phone presets end-to-end (take phone → phone_look →
  phone_reply → put phone) plus thread select, event detail, memory search, outbox delivery and
  worker run/consolidate without component errors; a follow-up 35/35 pass after the tacit addition
  rendered the 自我核心 默契贴片 chips (画面/感受/联想 + rule) and the phone card alongside the
  other tab checks.

## Unverified here

Installation/activation in a real DSH profile, the real Web UI's visual rendering (theme tokens,
icon, plugin detail page, 390 px layout, light/dark), DSH's real `agent/pre-step`/`session/event`
delivery and the `auth: 'required'` route behavior in the installed host are verified by the
installing lead, not by this package's mock tests.
