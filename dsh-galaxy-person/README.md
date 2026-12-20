# dsh-galaxy-person

DeepSeek Harness (DSH) bundle for the local **Galaxy Person Hub** C++ service.
The contract lives in [`../galaxy_plugin/API.md`](../galaxy_plugin/API.md).

## What is in the box

| File | Role |
|---|---|
| `package.json` | bundle manifest: `dsh.bundle.patch`, `dsh.client` (web, immediately, layout/sidebar/locale inject), exports `.`, `./client`, `./locale/*.json`, `./icon` |
| `cordis.patch.yml` | inserts row `id: galaxy-person`, `name: dsh-galaxy-person`, config `{backendUrl, autoStart, binaryPath, home}` |
| `index.js` | Host plugin: `inject = ['tools']`, `apply(ctx, config)`; backend client (`X-Galaxy-Key`), auto-start, `/api/galaxy` prefix proxy, `agent/pre-step` prepare cache, `systemPrompt.section`, `assistant/message` + `session/event` observe, **19** `galaxy_*` tools (chat/state/context/memory/world/actions/persona/outbox + concept-map `self_core`/`timeline`/`world_model` + L4 gate `l4_gate` + `ext_world` hook) |
| `client.js` | Client module (`window.__ModuleLoader__.load`, React via `require('react')`): `sidebar.panellist` icon + `main` keyed page with 11 sub-tabs (总览 / 自我核心 / 对话 / 人格 / 事件 / 线索 / 世界 / 动作 / 记忆 / Outbox / 本地 Worker), host `--dsw-alias-*` tokens, polling, proxy→direct fallback; 自我核心 tab includes the L4 记忆入口 · 过思考回路 card |
| `locale/en.json`, `locale/zh.json` | `meta.title`, `meta.description`, `meta.detail` (`docs/DETAIL.md`) |
| `docs/DETAIL.md` | usage, features, limitations |
| `icon.svg` | original 36×36 person-hub constellation mark |
| `bin/` | `galaxy_person.exe` (rebuilt C++ Hub binary bundled for zero-config auto-start) + README |
| `../tests/test_dsh_plugin.mjs` | Node ESM mock test (`node:test`, 21 tests) |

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
  (`did`/`failed`/`pending_outbox`), memory evidence (`gist [mem_id]`), **L4 记忆入口**
  (`l4_gate`: 低功耗表层/高功耗深思 circuit, openness, stage, persistence, intensity, gate size,
  L3/L4, active cue heat, bindings, plus “记忆是背景影响，不是每句必引用”), L4 candidates, role
  mask / roleplay note, and the tool contract. Trimmed to ~2600 chars; empty when nothing is
  cached. Section selection is by name (`persona`, `self_core`, `relationship`, `world`,
  `actions`, `memory`, `l4`, `role`), so the Hub's `self_core` projection and the role mask never
  get mixed with the relationship section.
- `assistant/message` + `session/event` (`assistant/message` type): extracts text blocks from
  `event.data.message.content` or `event.data.content`, ignores tool-only/empty messages, and
  fire-and-forgets `POST /api/dsh/observe` with `idempotency_key: dsh-assistant:<sessionId>:<seq>`
  (deduped in memory so both listener paths cannot double-record).

## Tools (19)

- **对话与状态 (4)**: `galaxy_chat`, `galaxy_state`, `galaxy_context`, `galaxy_actions_recent`
- **记忆 (2)**: `galaxy_mem_save`, `galaxy_memory_search`
- **世界与扩展 (4)**: `galaxy_world_look`, `galaxy_world_act`, `galaxy_world_model`,
  `galaxy_ext_world`
- **人格 (5)**: `galaxy_persona_get`, `galaxy_persona_propose`, `galaxy_persona_confirm`,
  `galaxy_persona_update`, `galaxy_persona_promote_role`
- **Outbox (1)**: `galaxy_outbox_send`
- **概念图 / 时间河 / L4 门控 (3)**: `galaxy_self_core`, `galaxy_timeline`, `galaxy_l4_gate`

The concept-map tools expose the Hub's lightweight 忆·脑·觉·识·我 projections: `galaxy_self_core`
(自我核心) renders 我/忆/脑/觉/识 + emotion/values/time-river/world-model/pulse + feedback loop
and the **L4 记忆入口** (circuit 低功耗表层/高功耗深思, openness, stage, persistence, intensity,
gate size, L3/L4 counts, active cue heat, bound memories); `galaxy_timeline` (时间线 / 时间河)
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

Every tool accepts optional `thread_id`; when omitted the plugin uses the galaxy thread mapped to
the calling agent/session (from pre-step or a previous `galaxy_chat`), otherwise omits it and lets
the backend create one. Tools return concise Chinese text, or `失败：...` on backend/arg errors
(they never throw for network/backend failures).

## Tests

```bash
node --test tests/test_dsh_plugin.mjs
```

The 21 tests spin up a mock Hub HTTP server on an ephemeral port and exercise the Host plugin with
a mock Cordis context (tools, effects, inject, systemPrompt, webServer, event listeners), the
`/api/galaxy` proxy (GET/POST/DELETE/health/query/body/502/errors), pre-step caching and prompt
section (including `self_core`, the L4 memory-gate block, and role-mask isolation), assistant
observe dedupe, auto-start failure tolerance, all 19 tools including the concept-map endpoints,
the `galaxy_l4_gate` circuit/binding/no-record paths and extension hook, manifest/locale/icon/docs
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
- real auto-start smoke: plugin discovered/spawned the built binary with `--home <repo>/.galaxy-person
  --port <free>`, detached, healthy in <1 s, served tools, then was stopped and cleaned up;
- scratch client render smoke with a minimal hook renderer against the live Hub: rendered all 11
  tabs including the 自我核心 L4 记忆入口 · 过思考回路 card, thread select, event detail, memory
  search, outbox delivery, worker run/consolidate without component errors.

## Unverified here

Installation/activation in a real DSH profile, the real Web UI's visual rendering (theme tokens,
icon, plugin detail page, 390 px layout, light/dark), DSH's real `agent/pre-step`/`session/event`
delivery and the `auth: 'required'` route behavior in the installed host are verified by the
installing lead, not by this package's mock tests.
