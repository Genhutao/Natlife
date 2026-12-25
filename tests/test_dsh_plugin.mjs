/**
 * Mock-driven tests for the dsh-galaxy-person DSH bundle.
 *
 * Run: node --test tests/test_dsh_plugin.mjs
 *
 * Nothing here needs the real C++ backend or a running DSH installation: the
 * Hub API is mocked on an ephemeral localhost port and the Host plugin runs
 * against a minimal mock Cordis context that records tools, effects, routes,
 * system-prompt sections and event listeners.
 */
import { test, before, after } from 'node:test'
import assert from 'node:assert/strict'
import http from 'node:http'
import fs from 'node:fs'
import fsp from 'node:fs/promises'
import os from 'node:os'
import path from 'node:path'
import { fileURLToPath, pathToFileURL } from 'node:url'
import { execFileSync } from 'node:child_process'
import { createHash } from 'node:crypto'

const TEST_DIR = path.dirname(fileURLToPath(import.meta.url))
const REPO_ROOT = path.resolve(TEST_DIR, '..')
const PKG_DIR = path.join(REPO_ROOT, 'dsh-galaxy-person')
const CLIENT_FILE = path.join(PKG_DIR, 'client.js')
const INDEX_FILE = path.join(PKG_DIR, 'index.js')

const EXPECTED_TOOLS = [
  'galaxy_actions_recent',
  'galaxy_chat',
  'galaxy_context',
  'galaxy_environment',
  'galaxy_ext_world',
  'galaxy_l4_gate',
  'galaxy_mem_save',
  'galaxy_memory_search',
  'galaxy_outbox_send',
  'galaxy_persona_confirm',
  'galaxy_persona_get',
  'galaxy_persona_promote_role',
  'galaxy_persona_propose',
  'galaxy_persona_update',
  'galaxy_phone_inbox',
  'galaxy_self_core',
  'galaxy_state',
  'galaxy_timeline',
  'galaxy_world_act',
  'galaxy_world_look',
  'galaxy_world_model',
]

const EXPECTED_TABS = ['总览', '自我核心', '对话', '人格', '事件', '线索', '世界', '动作', '记忆', 'Outbox', '本地 Worker']

const SUPPORTED_SCHEMA_KEYS = new Set([
  'type', 'oneOf', 'properties', 'required', 'additionalProperties', 'items',
  'enum', 'const', 'description', 'title', 'default', 'examples',
])
const SCHEMA_TYPES = new Set(['object', 'array', 'string', 'number', 'integer', 'boolean', 'null'])

const delay = (ms) => new Promise((resolve) => setTimeout(resolve, ms))

async function waitFor(check, timeoutMs = 2000, intervalMs = 20) {
  const deadline = Date.now() + timeoutMs
  while (Date.now() < deadline) {
    try {
      const value = check()
      if (value) return value
    } catch { /* keep waiting */ }
    await delay(intervalMs)
  }
  return null
}

function threadIdFor(sessionId) {
  return `thr_dsh_${createHash('sha256').update(String(sessionId)).digest('hex').slice(0, 12)}`
}

function shortText(value, max = 40) {
  const text = String(value ?? '').replace(/\s+/g, ' ').trim()
  return text.length <= max ? text : `${text.slice(0, Math.max(0, max - 1))}…`
}

// ---------------------------------------------------------------------------
// Mock Galaxy Person Hub backend (contract shapes from galaxy_plugin/API.md)
// ---------------------------------------------------------------------------

const SELF_STATE = {
  did: [
    { action_id: 'act_1', kind: 'speech', intent: 'reply', target: null, status: 'executed', label: '说：你好', result: { text: '你好' }, effect: {}, roleplay: false, created_at: '2026-12-20T10:00:00.000Z' },
  ],
  pending: [],
  failed: [
    { id: 'act_2', action_id: 'act_2', kind: 'world', intent: 'cook', target: 'pot', status: 'failed', error: 'pot is empty', created_at: '2026-12-20T10:00:10.000Z' },
  ],
  pending_outbox: [
    { id: 'out_1', thread_id: 'thr_demo_1', target: { channel: 'web', to: 'user' }, kind: 'proactive', content: '晚安', status: 'pending', created_at: '2026-12-20T10:00:20.000Z' },
  ],
  summary: '说：你好',
}

const L4_GATE_ACTIVE_CUES = [
  { cue: '鱼', heat: 0.91, hits: 4, current: true },
  { cue: '清蒸', heat: 0.73, hits: 2, current: true },
  { cue: '晚饭', heat: 0.42, hits: 1, current: false },
]

const L4_GATE_BINDINGS = [
  { memory_id: 'mem_001', gist: '用户喜欢鱼', strength: 0.86, hits: 3, via_cues: ['鱼', '清蒸'], active: true, kind: 'claim' },
  { memory_id: 'mem_002', gist: '用户习惯晚饭吃鱼', strength: 0.61, hits: 2, via_cues: ['鱼', '晚饭'], active: true, kind: 'episode' },
]

const L4_GATE_NOTE = 'L4 记忆入口：L3 恢复层 → L4 绑定层随话题持续性/强度/线索热度逐渐打开；高/低功耗是过思考回路；多数话只走表层，记忆只是背景影响，不是每句必引用。'

const L4_GATE_STATE = {
  thread_id: 'thr_demo_1',
  openness: 0.72,
  stage: 'L4-deep',
  circuit: 'high_power',
  mode_label: '高功耗深思',
  persistence: 3,
  intensity: 0.68,
  gate_size: 5,
  influence: 0.78,
  turn_count: 4,
  l3_count: 2,
  l4_count: 2,
  admitted: 4,
  bound_total: 2,
  active_cues: L4_GATE_ACTIVE_CUES,
  reason: '话题持续第 4 轮（线索重叠 0.7，强度 0.68）：高功耗回路打开，L4 绑定层启用',
  updated_at: '2026-12-20T10:00:00.000Z',
  note: '记忆入口随话题持续性与强度/线索热度逐渐打开；高/低功耗是过思考回路；多数话只走表层，记忆是背景影响。',
}

const PHONE_NOTE = '外部平台（QQ/Bilibili/微信/Telegram/Discord/Slack/短信/群聊等）的消息先落在手机上；只有 AI 拿到手机（take phone / phone_look）后才会看到内容并触发回复。phone_look/phone_reply 需要手机在手。'

const PHONE_MESSAGES = [
  { id: 'pmsg_001', platform: 'qq', channel: 'qq', sender: 'Alice', user_id: 'alice', content: '在吗？晚上一起吃饭', kind: 'message', status: 'pending', received_at: '2026-12-20T10:00:00.000Z', delivered_at: null, replied_at: null, reply_outbox_id: null, thread_id: 'thr_qq_abc' },
  { id: 'pmsg_002', platform: 'wechat', channel: 'wechat', sender: 'Bob', user_id: 'bob', content: '群通知：明天开会', kind: 'notification', status: 'delivered', received_at: '2026-12-20T10:01:00.000Z', delivered_at: '2026-12-20T10:02:00.000Z', replied_at: null, reply_outbox_id: null, thread_id: 'thr_wechat_def' },
  { id: 'pmsg_003', platform: 'bilibili', channel: 'bilibili', sender: 'Carol', user_id: 'carol', content: '视频更新了', kind: 'message', status: 'replied', received_at: '2026-12-20T09:00:00.000Z', delivered_at: '2026-12-20T09:01:00.000Z', replied_at: '2026-12-20T09:02:00.000Z', reply_outbox_id: 'out_reply_1', thread_id: 'thr_bilibili_ghi' },
]

const L4_TACIT = {
  mode: 'high_power',
  associations: [
    { text: '清蒸', source: 'memory:mem_001', layer: 'L4', strength: 0.86 },
    { text: '鱼', source: 'memory:mem_001', layer: 'L4', strength: 0.72 },
  ],
  imagery: ['「清蒸」的画面'],
  feelings: ['平静、熟悉', '专注、有点想确认'],
  note: '潜意识贴片：只贴画面/感受/联想，不是动机指令；由表层自然接住/秒懂；对不上就忽略。',
}

const PERSONA_GROUPS = {
  core: { identity: 'Galaxy v0.1', values: ['谨慎', '务实', '有温度'], boundaries: ['不虚构执行'] },
  temperament: { mood: 0.1, arousal: 0.4, threat_sensitivity: 0.5 },
  attachment: { style: 'secure', closeness_need: 0.5, trust_default: 0.6 },
  defense: { preferred: [], thresholds: {}, rigidity: 0.5 },
  social: { warmth: 0.5, dominance: 0.5 },
  cognitive: { abstraction: 0.5, rumination: 0.5 },
  expression: { directness: 0.5, warmth: 0.6 },
  drives: { care: 0.7, curiosity: 0.7 },
  plasticity: { core: 0.1, temperament: 0.3, expression: 0.8 },
}

function prepareResponse(body, options = {}) {
  const threadId = body.thread_id || 'thr_prepare_default'
  const huge = String(body.text || '').includes('巨大')
  const dynamicGist = `用户提到：${shortText(body.text || '', 40)}`
  const filler = '人格与世界细节。'.repeat(400)
  const phoneHeld = options.phoneHeld === true
  const phoneField = phoneHeld
    ? {
      held: true, location: 'held', state: { screen: 'on', unread: 0 }, pending: 0, unanswered: 1,
      messages: [PHONE_MESSAGES[1], PHONE_MESSAGES[0]],
      note: PHONE_NOTE,
      gating_note: '手机在手上：以下外部消息已送达；回复请用 phone_reply（params.content + 可选 message_id）或 outbox，不要只靠 speech 假装已发送。',
    }
    : {
      held: false, location: 'desk', state: { screen: 'off', unread: 0 }, pending: null, unanswered: null,
      messages: [], note: PHONE_NOTE,
      gating_note: '手机不在手上：外部消息只在拿到手机后才可见；没拿手机时不要声称看到/回复了外部消息。',
    }
  const phoneSection = phoneHeld
    ? '手机与外部消息（设备门控）：\n手机在手上（held）；屏幕=on；未读=0；待回复=1。\n手机上的外部消息（旧→新；delivered=待回复，replied=已回复，pending=未读）：\n- [pmsg_002] (wechat, from Bob, delivered, 2026-12-20T10:01:00.000Z) 群通知：明天开会\n- [pmsg_001] (qq, from Alice, delivered, 2026-12-20T10:00:00.000Z) 在吗？晚上一起吃饭\n回复外部消息：用 phone_reply（params: {content:"...", message_id?:"pmsg_..."}）或 outbox（channel=平台, to=发送方）；phone_reply 会进入 Outbox 由通道适配器投递，不要只用 speech 假装已发送。手机放回桌上后，新到的外部消息重新排队；未拿手机时 AI 看不到任何消息内容/数量，需再次拿到手机才能查看。'
    : '手机与外部消息（设备门控）：\n手机在desk（未拿在手上）。QQ/Bilibili/微信/Telegram/Discord/Slack/短信/群聊等外部消息只会先落在手机上；没拿到手机时你看不到消息内容，也不知道有没有新消息；不要声称看到、收到或回复了外部消息。被问到就说还没拿手机；想查看就先 take phone（拿到后可 phone_look）。'
  const selfCoreText = '脑以思，忆以承，觉以应，识以知我。\n- 我：identity=Galaxy v0.1；由 PersonHub 统一协调。\n- 忆：本轮检索到 1 条记忆证据；时间河事件数=5。\n- 脑：主模型=auto；推理参考 L4 与动作状态。\n- 觉：L4 worker=heuristic；候选=reply:回应用户。\n- 识：边界=不虚构执行；自我状态=说：你好。\n- 情绪：mood=0，arousal=0.4 → 注意较均衡。\n- 价值观：谨慎、务实；core 变更需用户确认。\n- 脉：发件箱/本地 Worker 异步收发。'
  const sections = [
    { name: 'persona', title: '人格与身份', text: huge ? `身份：Galaxy v0.1；价值观：谨慎、务实、有温度。${filler}` : '身份：Galaxy v0.1；价值观：谨慎、务实、有温度；边界：不虚构执行。' },
    { name: 'self_core', title: '自我核心（忆·脑·觉·识·我）', text: huge ? `${selfCoreText}${filler}` : selfCoreText },
    { name: 'relationship', title: '关系与情绪', text: huge ? `对用户：信任 0.6，亲近 0.5；当前情绪：平静。${filler}` : '对用户：信任 0.6，亲近 0.5；当前情绪：平静' },
    { name: 'world', title: '世界与场景', text: huge ? `场景：房间；锅在厨房；冰箱里有鱼。${filler}` : '场景：房间；锅在厨房；冰箱里有鱼' },
    { name: 'phone', title: '手机与外部消息（设备门控）', text: huge ? `${phoneSection}${filler}` : phoneSection },
    { name: 'actions', title: '自我动作', text: '最近做了：说：你好；失败：cook:pot；待发 1 条：晚安' },
    { name: 'memory', title: '记忆证据', text: huge ? `- 用户喜欢鱼 [mem_001]\n- ${dynamicGist} [mem_dyn]\n- ${filler}` : `- 用户喜欢鱼 [mem_001]\n- ${dynamicGist} [mem_dyn]` },
    { name: 'l4', title: 'L4 候选', text: huge ? `想聊聊做饭；问问晚饭吃什么。${filler}` : '想聊聊做饭；问问晚饭吃什么' },
    { name: 'role', title: '角色面具', text: '当前无角色面具' },
  ].map((section) => ({ ...section, chars: section.text.length, hash: `h_${section.name}` }))
  return {
    ok: true,
    thread_id: threadId,
    user_event_id: 'evt_user_1',
    prompt_event_id: 'evt_prompt_1',
    roleplay: false,
    role: null,
    cues: ['鱼', '做饭'],
    ignored_cues: [],
    sections,
    system: 'SYSTEM PROMPT DUMP MUST NOT BE EMBEDDED WHEN SECTIONS EXIST',
    messages: [{ role: 'user', content: body.text }],
    hash: 'hash_abc123',
    chars: 1234,
    estimated_tokens: 300,
    l4: {
      worker: 'heuristic',
      summary: '潜意识贴片（高功耗，画面/联想，不是动机）：「用户喜欢鱼」',
      candidates: [{ text: '问问晚饭吃什么', kind: 'curiosity', confidence: 0.6 }],
      tacit: L4_TACIT,
    },
    // /api/dsh/prepare returns the flat gate state; bindings are recovered from memory_search.items.
    l4_gate: { ...L4_GATE_STATE, thread_id: threadId, active_cues: L4_GATE_ACTIVE_CUES },
    phone: phoneField,
    layered: body.layered === true,
    environment: environmentFixture(),
    local_worker: { l4: { job_id: 'job_l4', worker: 'heuristic', fallback: false, memory_gate: { ...L4_GATE_STATE, thread_id: threadId, active_cues: L4_GATE_ACTIVE_CUES }, event_id: 'evt_l4' } },
    memory_search: {
      query: body.text,
      cues: ['鱼'],
      items: [
        { id: 'mem_001', gist: '用户喜欢鱼', kind: 'claim', score: 0.9, matched_cues: ['鱼'], bound: true, layer: 'L4', binding_strength: 0.86, via_cues: ['鱼', '清蒸'] },
        { id: 'mem_dyn', gist: dynamicGist, kind: 'episode', score: 0.8, matched_cues: [] },
      ],
      total: 2,
      allow_roleplay: false,
      allow_cross_thread: false,
    },
    memory_writes: [],
    memory_skipped: [],
    self_state: SELF_STATE,
    warnings: [],
  }
}

function environmentFixture() {
  return {
    ok: true,
    position: { scene: 'home', scene_name: '家', location: 'room', place: '房间' },
    fixed: {
      layout: '家：玄关（门、鞋柜、鞋）→ 洗手间（洗手台、镜子、牙刷、毛巾）→ 卧室（床）→ 房间（书桌、书、手机）→ 厨房（冰箱、锅、餐桌、碗筷）；固定锚点位置不变。',
      anchors: [
        { id: 'door', name: '门', kind: 'door', location: 'door' },
        { id: 'sink', name: '洗手台', kind: 'fixture', location: 'bathroom' },
        { id: 'toothbrush', name: '牙刷', kind: 'prop', location: 'bathroom' },
        { id: 'desk', name: '书桌', kind: 'furniture', location: 'room' },
      ],
    },
    dynamic: {
      body: { shoes_on: false, face_washed: false, teeth_brushed: false, door_open: false, in_bed: false, holding: null, ate: false },
      phone: { held: false, location: 'desk', screen: 'home', app: '', screen_text: '未拿在手上（看不到屏幕内容）', screen_lines: [], unread: 0, unanswered: 0 },
      nearby: [{ id: 'door', name: '门', kind: 'door', location: 'door' }, { id: 'desk', name: '书桌', kind: 'furniture', location: 'room' }],
      recent_changes: [],
    },
    props: [{ id: 'door', name: '门', kind: 'door', location: 'door', fixed: true, scene: 'home' }],
    phone: { held: false, location: 'desk', screen: 'home', app: '', screen_text: '未拿在手上（看不到屏幕内容）', screen_lines: [], unread: 0, unanswered: 0 },
    time: { now: '2026-12-21 22:30', date: '2026-12-21', time: '22:30', period: '晚上', weekday: '周一', day: 1, brief: '2026-12-21 22:30（周一，晚上；第 1 天）', timezone: '北京时间（UTC+08:00）' },
    weather: { enabled: true, synced: true, stale: false, city: '北京', condition: '晴', temp_c: -2, temp_min: -6, temp_max: 1, thunder: false, description: '北京：晴，-6~1℃，当前 -2℃（网络同步 22:29）' },
    sleep: { asleep: false, in_bed: false, awake_reason: '', brief: '还没睡过', last: {} },
    today: { date: '2026-12-21', day: 1, summary: '看手机 1 次、走动 2 次', counts: { phone_uses: 1, late_phone: 0, naps: 0, meals: 0, outings: 0, sleeps: 0 } },
    summary: '家·房间；2026-12-21 22:30（晚上）；北京 晴；手机：未拿在手上（看不到屏幕内容）；鞋=没穿，脸=没洗，牙=没刷，门=关着',
    updated_at: '2026-12-20T10:00:00.000Z',
  }
}

function layeredChatResponse(body) {
  const text = String(body.text || '')
  const standby = text.includes('睡到天亮')
  const blocked = !standby && text.includes('睡觉')
  const threadId = body.thread_id || 'thr_layered_1'
  const env = environmentFixture()
  if (standby) {
    env.position = { scene: 'home', scene_name: '家', location: 'bedroom', place: '卧室' }
    env.dynamic.body = { ...env.dynamic.body, in_bed: true, asleep: false, awake_reason: 'thunder' }
    env.time = { ...env.time, now: '2026-12-21 23:45', time: '23:45', brief: '2026-12-21 23:45（周一，深夜；第 1 天）' }
    env.weather = { ...env.weather, condition: '雷阵雨', thunder: true, description: '北京：雷阵雨，-4~1℃，当前 -1℃（网络同步 22:29），有雷电' }
    env.sleep = { asleep: false, in_bed: true, awake_reason: 'thunder', brief: '夜里 22:30 睡下，23:45 被雷声吵醒，还躺在床上没起来', last: { started_at: '2026-12-21 22:30', woke_at: '2026-12-21 23:45', awake_reason: 'thunder', woke_early: true, sleep_minutes: 75 } }
    env.summary = '家·卧室；2026-12-21 23:45（深夜）；北京 雷阵雨；手机：未拿在手上（看不到屏幕内容）；鞋=没穿，脸=洗过，牙=刷过，门=关着，在床上醒着'
  }
  const worldUpdate = standby
    ? '你 22:30 躺下睡了。夜里 23:45，外面的雷一直打，把你吵醒了。你睁开眼，窗外一道闪电，雨点噼里啪啦砸在玻璃上，雷声一阵接一阵。你还在床上，没下床。'
    : (blocked
      ? '你行动的过程中突然发现自己还没换鞋、洗脸刷牙，连卧室都还没进——现在还在门口，不能直接躺下睡觉。'
      : '环顾四周，房间里一切如常。')
  const sleepInfo = standby
    ? { ran: true, from: '2026-12-21 22:30', to: '2026-12-21 23:45', planned_wake_at: '2026-12-22 07:00', woke_early: true, quality: 'thunder', awake_reason: 'thunder', sleep_minutes: 75, events: [{ type: 'thunder', probability: 1, evidence: ['weather=雷阵雨', 'thunder=true'], at: '2026-12-21 23:45' }], world_update: worldUpdate }
    : env.sleep
  return {
    ok: true,
    thread_id: threadId,
    layered: true,
    thought: standby ? '困了，先睡吧' : (blocked ? '天晚了，直接睡吧' : '我想先看看周围，再决定做什么'),
    doing: (blocked || standby) ? '睡觉' : '看看四周',
    speech: standby
      ? ''
      : (blocked
        ? '你行动的过程中突然发现自己还没换鞋、洗脸刷牙，连卧室都还没进——现在还在门口，不能直接躺下睡觉。'
        : '我先看看周围。'),
    consciousness_speech: standby ? '晚安。' : (blocked ? '晚安。' : '我先看看周围。'),
    world_update: worldUpdate,
    scene_description: blocked ? '你行动的过程中突然发现自己还没换鞋、洗脸刷牙，连卧室都还没进——现在还在门口，不能直接躺下睡觉。' : env.summary,
    blocked,
    unhandled: false,
    missing: blocked ? ['换鞋', '洗脸', '刷牙', '走到卧室床边'] : [],
    actions: blocked ? [] : (standby ? [{ intent: 'sleep', target: 'bed', params: {}, kind: 'maintenance', tool: 'sleep' }] : [{ intent: 'look', target: 'room', params: {}, kind: 'world', tool: 'look' }]),
    action_results: blocked
      ? [{ index: 0, intent: 'blocked', target: '', ok: false, status: 'blocked', blocked: true, missing: ['换鞋', '洗脸', '刷牙', '走到卧室床边'], observation: '你行动的过程中突然发现自己还没换鞋、洗脸刷牙，连卧室都还没进——现在还在门口，不能直接躺下睡觉。', error: '', effects: {} }]
      : (standby
        ? [{ index: 0, intent: 'sleep', target: 'bed', ok: true, status: 'executed', simulated: false, roleplay: false, effects: { in_bed: true, asleep: false, wake_reason: 'thunder', woke_early: true }, observation: worldUpdate, error: '', tool: 'sleep', kind: 'maintenance' }]
        : [{ index: 0, intent: 'look', target: 'room', ok: true, status: 'executed', effects: { looked: true }, observation: '环顾四周，房间里一切如常。', error: '', tool: 'look', kind: 'world' }]),
    maintenance: { ok: !blocked, blocked, unhandled: false, world_update: '', missing: blocked ? ['换鞋', '洗脸', '刷牙', '走到卧室床边'] : [], ...(standby ? { sleep: sleepInfo } : {}) },
    sleep: sleepInfo,
    time: standby ? env.time : env.time,
    weather: env.weather,
    environment: env,
    memory_writes: [], memory_skipped: [], outbox: [], state_updates: [], citations: [], citation_details: [], unknown_citations: [],
    provider: { mode: 'mock', model: 'mock-galaxy', fallback: false, fallback_from: null, latency_ms: 3, prompt_tokens: 10, completion_tokens: 8 },
    local_worker: { l4: { worker: 'heuristic', summary: '想先看看周围', candidates: [], job_id: 'job_l4' } },
    prompt: { id: 'prm_1', hash: 'hash_abc123', chars: 1234, estimated_tokens: 300, sections: [], truncated: false },
    self_state: SELF_STATE,
    warnings: blocked ? ['maintenance_blocked'] : [],
  }
}

function chatResponse(body) {
  const roleplay = body.roleplay === true
  const threadId = body.thread_id || 'thr_chat_created'
  return {
    ok: true,
    thread_id: threadId,
    user_event_id: 'evt_chat_user',
    event_id: 'evt_chat_done',
    completion_event_id: 'evt_completion',
    prompt_event_id: 'evt_chat_prompt',
    speech: '好呀，我去做饭。',
    reply: '好呀，我去做饭。',
    internal_notes: '内部备注不应出现在工具输出里',
    roleplay,
    role: body.role ? (typeof body.role === 'string' ? { name: body.role, detail: '' } : body.role) : null,
    cues: ['做饭'],
    ignored_cues: [],
    actions: [{ intent: 'cook', target: 'pot', params: {} }],
    action_results: [{
      index: 0, intent: 'cook', target: 'pot', ok: true, status: 'executed',
      simulated: roleplay, roleplay, effects: { pot: 'cooking' }, observation: '锅里煮着鱼',
      action_id: 'act_cook_1', ledger_status: 'executed', error: null,
    }],
    memory_writes: [{ id: 'mem_chat_1', kind: 'episode', gist: '用户想吃鱼', status: 'stored', origin: 'local_worker' }],
    memory_skipped: [],
    outbox: [{ id: 'out_chat_1', target: { channel: 'web', to: 'user' }, kind: 'proactive', content: '晚安', status: 'pending' }],
    state_updates: [{ group: 'temperament', field: 'mood', applied: true, old: 0, new: 0.02, needs_confirmation: false, action_id: 'act_cook_1', event_id: 'evt_state' }],
    citations: ['mem_001'],
    citation_details: [{ id: 'mem_001', valid: true, gist: '用户喜欢鱼' }],
    unknown_citations: [],
    provider: { mode: body.provider === 'local' ? 'local' : 'mock', model: 'mock-galaxy', fallback: false, fallback_from: null, latency_ms: 3, prompt_tokens: 10, completion_tokens: 8 },
    local_worker: { l4: { worker: 'heuristic', summary: '想聊聊做饭', candidates: [], job_id: 'job_l4' } },
    prompt: { id: 'prm_1', hash: 'hash_abc123', chars: 1234, estimated_tokens: 300, sections: [], truncated: false },
    self_state: SELF_STATE,
    warnings: ['这是测试提示'],
    event_ids: ['evt_chat_done'],
  }
}

function personaResponse() {
  return {
    ok: true,
    profile: {
      id: 'profile_default',
      version: 2,
      digest: 'abcdef0123456789abcdef',
      updated_at: '2026-12-20T10:00:00.000Z',
      updated_by: 'user',
      groups: PERSONA_GROUPS,
      evidence: ['evt_1'],
    },
    history: [
      { version: 2, changed_at: '2026-12-20T10:00:00.000Z', changed_by: 'user', group_name: 'temperament', field: 'mood', old_value: 0, new_value: 0.1, reason: '测试反馈' },
      { version: 1, changed_at: '2026-12-20T09:00:00.000Z', changed_by: 'system', group_name: 'core', field: 'identity', old_value: 'old', new_value: 'Galaxy v0.1', reason: '初始化' },
    ],
    proposals: [
      { id: 'prop_pending', group: 'core', field: 'identity', old_value: 'Galaxy v0.1', new_value: 'Galaxy v0.2', reason: '想改名', evidence: [], mode: 'reflection', status: 'pending', created_at: '2026-12-20T10:00:00.000Z', resolved_at: null },
      { id: 'prop_done', group: 'temperament', field: 'mood', old_value: 0, new_value: 0.1, reason: 'feedback', evidence: [], mode: 'feedback', status: 'approved', created_at: '2026-12-20T09:30:00.000Z', resolved_at: '2026-12-20T09:31:00.000Z' },
    ],
    persistent_roles: [
      { id: 'role_1', role: { name: '长期写作搭档', detail: '陪我改稿', cue: '写作时' }, status: 'active', promoted_at: '2026-12-20T09:00:00.000Z' },
    ],
    history_limit: 30,
    proposal_limit: 50,
  }
}

function contextResponse(body) {
  return {
    ok: true,
    thread_id: body.thread_id || 'thr_ctx_default',
    thread: body.thread_id ? { id: body.thread_id, title: '测试线程' } : null,
    roleplay: body.roleplay === true,
    role: body.role ? { name: String(body.role) } : null,
    text: body.text || '',
    cues: ['鱼'],
    ignored_cues: [],
    system: '## 人格与身份\n身份：Galaxy v0.1；价值观：谨慎、务实。\n## 世界状态\n场景：房间；锅在厨房；冰箱里有鱼。\n## 记忆证据\n用户喜欢鱼 [mem_001]。',
    messages: [{ role: 'user', content: body.text || '' }],
    sections: [
      { name: 'persona', title: '人格与身份', text: '身份：Galaxy v0.1', chars: 10, hash: 'h1' },
      { name: 'self_core', title: '自我核心（忆·脑·觉·识·我）', text: '脑以思，忆以承，觉以应，识以知我。', chars: 18, hash: 'h1b' },
      { name: 'world', title: '世界与场景', text: '场景：房间', chars: 8, hash: 'h2' },
    ],
    hash: 'hash_ctx_1',
    chars: 321,
    estimated_tokens: 80,
    memory_search: { items: [{ id: 'mem_001', gist: '用户喜欢鱼', score: 0.9 }] },
    l4: { summary: '想聊聊做饭', candidates: [{ text: '问问晚饭吃什么' }] },
    self_state: SELF_STATE,
    warnings: [],
  }
}

function timelineFixture(url) {
  const threadId = url?.searchParams?.get('thread_id') || 'thr_demo_1'
  return [
    { seq: 1, id: 'evt_tl_1', at: '2026-12-20T10:00:00.000Z', known_at: '2026-12-20T10:00:00.000Z', thread_id: threadId, topic: 'user_message', producer: 'user', roleplay: false, epistemic: 'user_said', summary: '用户：今晚想吃什么？', state_delta: { text_chars: 7, roleplay: false } },
    { seq: 2, id: 'evt_tl_2', at: '2026-12-20T10:01:00.000Z', known_at: '2026-12-20T10:01:00.000Z', thread_id: threadId, topic: 'world_action', producer: 'model', roleplay: false, epistemic: 'executed', summary: '世界动作 cook:pot → executed（锅里煮着鱼）', state_delta: { action_id: 'act_9', intent: 'cook', target: 'pot', status: 'executed' } },
    { seq: 3, id: 'evt_tl_3', at: '2026-12-20T10:02:00.000Z', known_at: '2026-12-20T10:02:00.000Z', thread_id: threadId, topic: 'world_action', producer: 'model', roleplay: true, epistemic: 'roleplay', summary: '世界动作 cook:pot → executed（角色扮演）', state_delta: { action_id: 'act_10', intent: 'cook', target: 'pot', status: 'executed', simulated: true } },
  ]
}

function createMockBackend() {
  const requests = []
  const state = { delayPrepareMs: 650 }
  let phoneHeld = false
  const phoneMessages = PHONE_MESSAGES.map((message) => ({ ...message }))
  const phonePending = () => phoneMessages.filter((message) => message.status === 'pending').length
  const phoneUnanswered = () => phoneMessages.filter((message) => message.status === 'delivered').length
  const phoneSummary = ({ threadId = '', status = '', limit = 50, view = '' } = {}) => {
    const pending = phonePending()
    const unanswered = phoneUnanswered()
    if (view === 'ai' && !phoneHeld) {
      return {
        ok: true, view: 'ai', held: false, location: 'desk',
        state: { screen: 'off', unread: 0 }, unread: 0, pending: null, unanswered: null,
        messages: [], total: null, note: PHONE_NOTE,
      }
    }
    let messages = phoneMessages.map((message) => ({ ...message }))
    if (threadId) messages = messages.filter((message) => message.thread_id === threadId)
    if (status) messages = messages.filter((message) => message.status === status)
    const max = Number(limit) > 0 ? Math.min(200, Math.trunc(Number(limit))) : 50
    return {
      ok: true,
      view: view === 'ai' ? 'ai' : 'observer',
      held: phoneHeld,
      location: phoneHeld ? 'held' : 'desk',
      state: phoneHeld ? { screen: 'on', unread: 0 } : { screen: 'home', unread: pending },
      unread: pending,
      pending,
      unanswered,
      messages: messages.slice(0, max),
      total: phoneMessages.length,
      note: PHONE_NOTE,
    }
  }
  const phonePrompt = () => {
    const summary = phoneSummary()
    if (phoneHeld) {
      return {
        held: true, location: 'held', state: { screen: 'on', unread: 0 }, pending: 0, unanswered: phoneUnanswered(),
        messages: summary.messages, note: PHONE_NOTE,
        gating_note: '手机在手上：以下外部消息已送达；回复请用 phone_reply（params.content + 可选 message_id）或 outbox，不要只靠 speech 假装已发送。',
      }
    }
    return {
      held: false, location: 'desk', state: { screen: 'off', unread: 0 }, pending: null, unanswered: null,
      messages: [], note: PHONE_NOTE,
      gating_note: '手机不在手上：外部消息只在拿到手机后才可见；没拿手机时不要声称看到/回复了外部消息。',
    }
  }
  const server = http.createServer(async (req, res) => {
    const url = new URL(req.url || '/', 'http://127.0.0.1')
    const pathname = url.pathname
    const method = String(req.method || 'GET').toUpperCase()
    const chunks = []
    for await (const chunk of req) chunks.push(chunk)
    const raw = Buffer.concat(chunks)
    let body = {}
    if (raw.length) {
      try { body = JSON.parse(raw.toString('utf8')) } catch { body = null }
    }
    const record = {
      method,
      path: pathname,
      search: url.search,
      url: req.url,
      headers: req.headers,
      body,
      rawSize: raw.length,
    }
    requests.push(record)

    const send = (status, payload) => {
      try {
        if (res.writableEnded || res.destroyed) return
        const text = typeof payload === 'string' ? payload : JSON.stringify(payload)
        res.writeHead(status, { 'content-type': 'application/json; charset=utf-8', 'content-length': Buffer.byteLength(text) })
        res.end(text)
      } catch { /* client aborted */ }
    }

    if (method === 'GET' && pathname === '/health') {
      return send(200, {
        ok: true, name: 'galaxy-person', version: '1.0.0', time: '2026-12-20T10:00:00.000Z',
        upstream: { configured: false, mode: 'mock', model: 'mock-galaxy' },
        local_worker: { enabled: false, provider_configured: false, mode: 'heuristic', model: 'galaxy-v0.1' },
        threads: 1, events: 2,
      })
    }

    if (method === 'POST' && pathname === '/api/dsh/prepare') {
      if (String(body?.text || '').includes('慢')) await delay(state.delayPrepareMs)
      return send(200, prepareResponse(body || {}, { phoneHeld }))
    }

    if (method === 'POST' && pathname === '/api/dsh/observe') {
      return send(200, {
        ok: true, thread_id: body?.thread_id || 'thr_observe', event_id: 'evt_assistant_1',
        action_id: 'act_speech_1', reused: false, self_state: SELF_STATE,
      })
    }

    if (method === 'GET' && pathname === '/api/state') {
      return send(200, {
        ok: true, version: '1.0.0', time: '2026-12-20T10:00:00.000Z',
        persona: { identity: 'Galaxy v0.1', version: 2, updated_at: '2026-12-20T10:00:00.000Z', digest: 'abcdef0123456789', groups_count: 9, pending_proposals: 1, persistent_roles: 1 },
        counts: { threads: 1, events: 5, memories: 3, active_memories: 3, actions: 2, outbox_pending: 1, outbox_sent: 0, outbox_failed: 0, proposals_pending: 1, local_jobs: 1, prompt_versions: 2, feedback: 0 },
        upstream: { configured: false, mode: 'mock', main_provider: 'auto', base_url: 'https://api.deepseek.com/v1', model: 'mock-galaxy' },
        local_worker: { enabled: false, provider_configured: false, mode: 'heuristic', model: 'galaxy-v0.1', base_url: null, jobs: 1 },
        world: { scene: { id: 'room', name: '房间' }, objects: [], containers: [], observations: [] },
        self_state: SELF_STATE,
        recent_events: [],
        recent_actions: [],
        pending_outbox: SELF_STATE.pending_outbox,
        pending_proposals: [
          { id: 'prop_pending', group: 'core', field: 'identity', old_value: 'Galaxy v0.1', new_value: 'Galaxy v0.2', reason: '想改名', status: 'pending' },
        ],
        threads: [{ id: 'thr_demo_1', title: '测试线程', event_count: 2, active_role: null }],
        cues: [{ cue: '鱼', count: 2, threads: ['thr_demo_1'], last_at: '2026-12-20T10:00:00.000Z' }],
      })
    }

    if (method === 'POST' && pathname === '/api/context') return send(200, contextResponse(body || {}))

    if (method === 'GET' && pathname === '/api/phone') {
      return send(200, phoneSummary({
        threadId: url.searchParams.get('thread_id') || '',
        status: url.searchParams.get('status') || '',
        limit: Number(url.searchParams.get('limit') || 50),
        view: url.searchParams.get('view') || '',
      }))
    }

    if (method === 'GET' && pathname === '/api/world') {
      return send(200, {
        ok: true,
        phone: phoneSummary(),
        scene: { id: 'room', name: '房间', description: '卧室、书桌与厨房一角' },
        objects: [
          { id: 'pot', type: 'object', name: '锅', location: 'kitchen', state: { clean: true, contents: [] }, visibility: 'visible' },
          { id: 'fridge_fish_01', type: 'food', name: '鱼', location: 'fridge', state: { fresh: true }, visibility: 'visible' },
          { id: 'phone', type: 'object', name: '手机', location: 'desk', state: { unread: 1, screen: 'home' }, visibility: 'visible' },
        ],
        containers: [
          { id: 'fridge', location: 'kitchen', name: '冰箱', capacity: 10, inventory: ['fridge_fish_01'] },
          { id: 'pot', location: 'kitchen', name: '锅', capacity: 3, inventory: [] },
        ],
        observations: [
          { id: 'obs_1', text: '冰箱里有鱼', created_at: '2026-12-20T10:00:00.000Z' },
          { id: 'obs_2', text: '锅是干净的', created_at: '2026-12-20T10:01:00.000Z' },
        ],
        ticks: 2,
        self_state: SELF_STATE,
      })
    }

    if (method === 'POST' && pathname === '/api/world/act') {
      const actIntent = String(body?.intent || '')
      const actTarget = String(body?.target || '')
      if ((actIntent === 'take' || actIntent === 'pick') && actTarget === 'phone') {
        for (const message of phoneMessages) {
          if (message.status === 'pending') {
            message.status = 'delivered'
            message.delivered_at = '2026-12-20T10:05:00.000Z'
          }
        }
        phoneHeld = true
        const delivered = phoneMessages
          .filter((message) => message.delivered_at === '2026-12-20T10:05:00.000Z')
          .map((message) => ({ ...message, user_event_id: `evt_${message.id}` }))
        return send(200, {
          ok: true, status: 'executed', simulated: false, roleplay: body?.roleplay === true,
          intent: 'take', target: 'phone',
          effects: { location: 'held', screen: 'on', delivered: delivered.length, unread: 0, message_ids: delivered.map((message) => message.id) },
          observation: delivered.length ? `拿到了手机，屏幕亮起：有 ${delivered.length} 条新消息` : '拿到了手机，屏幕亮起：没有新消息',
          delivered, phone: phoneSummary(), action_id: 'act_take_phone', action: { id: 'act_take_phone', status: 'executed' },
          event_id: 'evt_take_phone', self_state: SELF_STATE,
        })
      }
      if ((actIntent === 'put' || actIntent === 'place') && actTarget === 'phone') {
        phoneHeld = false
        const pending = phonePending()
        return send(200, {
          ok: true, status: 'executed', simulated: false, roleplay: body?.roleplay === true,
          intent: 'put', target: 'phone',
          effects: { from_put: true, location: 'desk', screen: 'home', unread: pending },
          observation: '把手机放回了书桌，屏幕熄了', phone: phoneSummary(),
          action_id: 'act_put_phone', action: { id: 'act_put_phone', status: 'executed' },
          event_id: 'evt_put_phone', self_state: SELF_STATE,
        })
      }
      if (actIntent === 'phone_look' || actIntent === 'phone_reply') {
        if (!phoneHeld) {
          return send(200, {
            ok: false, status: 'failed', simulated: false, roleplay: body?.roleplay === true,
            intent: actIntent, target: 'phone', effects: {}, observation: '',
            error: 'phone is not held; take the phone first', action_id: 'act_phone_fail',
            action: { id: 'act_phone_fail', status: 'failed' }, event_id: 'evt_phone_fail', self_state: SELF_STATE,
          })
        }
        if (actIntent === 'phone_look') {
          return send(200, {
            ok: true, status: 'executed', simulated: false, roleplay: body?.roleplay === true,
            intent: 'phone_look', target: 'phone',
            effects: { screen: 'on', pending: phonePending(), unanswered: phoneUnanswered() },
            observation: `手机屏幕亮起：有 ${phonePending() + phoneUnanswered()} 条外部消息待处理`,
            phone: phoneSummary(), action_id: 'act_phone_look', action: { id: 'act_phone_look', status: 'executed' },
            event_id: 'evt_phone_look', self_state: SELF_STATE,
          })
        }
        const content = String(body?.params?.content || body?.params?.text || '').trim()
        if (!content) return send(400, { ok: false, error: 'phone_reply requires params.content', code: 'bad_request' })
        const messageId = String(body?.params?.message_id || '')
        let target = messageId ? phoneMessages.find((message) => message.id === messageId) : null
        if (messageId && !target) return send(400, { ok: false, error: `phone message not found: ${messageId}`, code: 'bad_request' })
        if (!target) target = phoneMessages.find((message) => message.status === 'delivered') || phoneMessages.find((message) => message.status === 'replied') || null
        if (!target) {
          return send(200, {
            ok: false, status: 'failed', intent: 'phone_reply', target: 'phone', effects: {}, observation: '',
            error: 'no phone message to reply', action_id: 'act_phone_fail', action: { id: 'act_phone_fail', status: 'failed' },
            event_id: 'evt_phone_fail', self_state: SELF_STATE,
          })
        }
        target.status = 'replied'
        target.replied_at = '2026-12-20T10:06:00.000Z'
        target.reply_outbox_id = 'out_reply_1'
        return send(200, {
          ok: true, status: 'executed', simulated: false, roleplay: body?.roleplay === true,
          intent: 'phone_reply', target: 'phone',
          effects: { reply_queued: true, message_id: target.id, outbox_id: 'out_reply_1', channel: target.platform, platform: target.platform, to: target.user_id, content },
          observation: `在手机上回复 ${target.platform} ${target.sender}：${content}`,
          outbox: { id: 'out_reply_1', target: { channel: target.platform, platform: target.platform, to: target.user_id }, status: 'pending', content },
          message: { id: target.id, status: target.status, reply_outbox_id: target.reply_outbox_id, replied_at: target.replied_at },
          phone: phoneSummary(), action_id: 'act_phone_reply', action: { id: 'act_phone_reply', status: 'executed' },
          event_id: 'evt_phone_reply', self_state: SELF_STATE,
        })
      }
      if (body?.target === 'missing' || body?.intent === 'explode') {
        return send(200, {
          ok: false, status: 'failed', simulated: false, roleplay: body?.roleplay === true,
          intent: body?.intent || '', target: body?.target || null, effects: {}, observation: '',
          error: 'object not found: missing', action_id: 'act_world_fail',
          action: { id: 'act_world_fail', status: 'failed' }, event_id: 'evt_world_fail', self_state: SELF_STATE,
        })
      }
      const simulated = body?.roleplay === true
      return send(200, {
        ok: true, status: 'executed', simulated, roleplay: simulated,
        intent: body?.intent || '', target: body?.target || null,
        effects: { pot: 'cooking' }, observation: '锅里煮着鱼',
        action_id: 'act_world_1', action: { id: 'act_world_1', status: 'executed' },
        event_id: 'evt_world_1', self_state: SELF_STATE,
      })
    }

    if (method === 'GET' && pathname === '/api/events') {
      return send(200, { ok: true, events: [], count: 0, total: 0, limit: Number(url.searchParams.get('limit') || 100), has_more: false })
    }

    if (method === 'GET' && pathname === '/api/actions') {
      return send(200, {
        ok: true,
        actions: [
          { id: 'act_9', kind: 'world', intent: 'cook', target: 'pot', status: 'executed', roleplay: false, error: null, result: { observation: '锅里煮着鱼' }, effect: { pot: 'cooking' }, created_at: '2026-12-20T10:02:00.000Z' },
          { id: 'act_8', kind: 'speech', intent: 'reply', target: null, status: 'executed', roleplay: false, error: null, result: { text: '好呀，我去做饭。' }, effect: {}, created_at: '2026-12-20T10:01:00.000Z' },
        ],
        count: 2,
        self_state: SELF_STATE,
      })
    }

    if (method === 'GET' && pathname === '/api/actions/self-state') {
      return send(200, { ok: true, ...SELF_STATE })
    }

    if (method === 'GET' && pathname === '/api/persona') return send(200, personaResponse())

    if (method === 'POST' && pathname === '/api/persona/propose') {
      return send(200, {
        ok: true, needs_confirmation: true, proposal_id: 'prop_new', group: body?.group, field: body?.field,
        old: 'Galaxy v0.1', new: body?.value,
        proposal: { id: 'prop_new', group: body?.group, field: body?.field, old_value: 'Galaxy v0.1', new_value: body?.value, reason: body?.reason || '', status: 'pending' },
        event_id: 'evt_prop_new',
      })
    }

    if (method === 'POST' && pathname === '/api/persona/confirm') {
      if (body?.approved === false) {
        return send(200, { ok: true, approved: false, proposal_id: body?.proposal_id, status: 'rejected', event_id: 'evt_rejected' })
      }
      return send(200, {
        ok: true, approved: true, proposal_id: body?.proposal_id, version: 3, digest: 'digest_confirmed',
        group: 'core', field: 'identity', old: 'Galaxy v0.1', new: 'Galaxy v0.2',
        ...(body?.proposal_id === 'prop_role' || body?.proposal_id === 'prop_role_pending'
          ? { persistent_role: { id: 'role_new', name: '新角色', status: 'active' } } : {}),
        event_id: 'evt_confirmed',
      })
    }

    if (method === 'POST' && pathname === '/api/persona/update') {
      if (body?.group === 'core' && body?.confirmed !== true) {
        return send(200, {
          ok: true, needs_confirmation: true, proposal_id: 'prop_update', group: body?.group, field: body?.field,
          old: 'Galaxy v0.1', new: body?.value,
          proposal: { id: 'prop_update', group: body?.group, field: body?.field, old_value: 'Galaxy v0.1', new_value: body?.value, status: 'pending' },
          event_id: 'evt_update_pending',
        })
      }
      return send(200, {
        ok: true, needs_confirmation: false, applied: true, version: 3, digest: 'digest_applied',
        group: body?.group, field: body?.field, old: 0, new: body?.value, event_id: 'evt_updated',
      })
    }

    if (method === 'POST' && pathname === '/api/persona/rollback') {
      return send(200, { ok: true, version: 4, digest: 'digest_rollback', restored_from: body?.version, roles_updated: 0, event_id: 'evt_rollback' })
    }

    if (method === 'POST' && pathname === '/api/persona/promote-role') {
      if (body?.confirmed !== true) {
        return send(200, {
          ok: true, needs_confirmation: true, role_id: 'role_pending',
          persistent_role: { id: 'role_pending', name: body?.name, detail: body?.detail || '', status: 'pending' },
          proposal: { id: 'prop_role_pending', group: 'core', field: 'identity', status: 'pending' },
          event_ids: ['evt_role_pending', 'evt_prop_role_pending'],
        })
      }
      return send(200, {
        ok: true, needs_confirmation: false, role_id: 'role_active',
        persistent_role: { id: 'role_active', name: body?.name, detail: body?.detail || '', status: 'active' },
        persona: { version: 4, digest: 'digest_role_active' },
        event_ids: ['evt_role_active'],
      })
    }

    if (method === 'GET' && pathname === '/api/memory') {
      return send(200, {
        ok: true,
        items: [
          { id: 'mem_001', kind: 'claim', thread_id: null, gist: '用户喜欢鱼', detail: '', cues: ['鱼'], source: 'user_said', epistemic: 'user_said', status: 'active', roleplay: false, tombstone: false, created_at: '2026-12-20T10:00:00.000Z' },
        ],
        count: 1,
      })
    }

    if (method === 'POST' && pathname === '/api/memory') {
      return send(200, {
        ok: true,
        item: { id: 'mem_new', gist: body?.gist, detail: body?.detail || '', kind: body?.kind || 'episode', cues: body?.cues || [], thread_id: body?.thread_id || null, roleplay: body?.roleplay === true, status: 'active' },
        event_id: 'evt_mem_new', action_id: 'act_mem_new',
      })
    }

    if (method === 'POST' && pathname === '/api/memory/search') {
      const q = String(body?.query || '')
      return send(200, {
        ok: true, query: q, cues: body?.cues || [], ignored_cues: [],
        items: [
          { id: 'mem_001', gist: '用户喜欢鱼', kind: 'claim', score: 0.92, matched_cues: ['鱼'], thread_id: null, roleplay: false },
          { id: 'mem_002', gist: `与“${shortText(q, 20)}”有关的记忆`, kind: 'episode', score: 0.71, matched_cues: [], thread_id: body?.thread_id || null, roleplay: false },
        ],
        total: 2,
        allow_roleplay: body?.allow_roleplay === true,
        allow_cross_thread: body?.allow_cross_thread === true,
      })
    }

    if (method === 'POST' && pathname === '/api/memory/forget') {
      return send(200, { ok: true, id: body?.id, status: 'deleted', tombstone: true, event_id: 'evt_forget' })
    }

    if (method === 'POST' && pathname === '/api/memory/correct') {
      return send(200, { ok: true, id: body?.id, old: { gist: '旧内容' }, new: { gist: body?.gist }, event_id: 'evt_correct' })
    }

    if (method === 'GET' && pathname === '/api/cues') {
      return send(200, {
        ok: true,
        cues: [{ cue: '鱼', count: 2, threads: ['thr_demo_1'], last_at: '2026-12-20T10:00:00.000Z', event_ids: ['evt_1', 'evt_2'] }],
        count: 1,
      })
    }

    if (method === 'GET' && pathname === '/api/threads') {
      return send(200, {
        ok: true,
        threads: [{ id: 'thr_demo_1', kind: 'conversation', title: '测试线程', status: 'active', event_count: 2, updated_at: '2026-12-20T10:00:00.000Z', active_role: null }],
        count: 1,
      })
    }

    if (method === 'GET' && /^\/api\/threads\/[^/]+$/.test(pathname)) {
      const id = decodeURIComponent(pathname.split('/').pop())
      return send(200, {
        ok: true,
        thread: { id, title: '测试线程', kind: 'conversation', status: 'active', event_count: 2, active_role: null },
        events: [
          { id: 'evt_t1', seq: 1, topic: 'user_message', producer: 'user', thread_id: id, payload: { text: '今晚想吃什么？' }, occurred_at: '2026-12-20T10:00:00.000Z', roleplay: false },
          { id: 'evt_t2', seq: 2, topic: 'assistant_message', producer: 'dsh', thread_id: id, payload: { text: '我来看看冰箱。' }, occurred_at: '2026-12-20T10:00:05.000Z', roleplay: false },
        ],
        links: [], cues: [], active_role: null, memory: [],
      })
    }

    if (method === 'POST' && /^\/api\/threads\/[^/]+\/role$/.test(pathname)) {
      return send(200, { ok: true, role: { name: body?.name || '角色', detail: body?.detail || '', cue: body?.cue || '' }, event_id: 'evt_role' })
    }

    if (method === 'DELETE' && /^\/api\/threads\/[^/]+\/role$/.test(pathname)) {
      return send(200, { ok: true, cleared: true, event_id: 'evt_role_cleared' })
    }

    if (method === 'POST' && pathname === '/api/chat') {
      if (body?.layered === true) return send(200, layeredChatResponse(body || {}))
      return send(200, chatResponse(body || {}))
    }

    if (method === 'GET' && pathname === '/api/environment') return send(200, environmentFixture())

    if (method === 'GET' && pathname === '/api/outbox') {
      return send(200, {
        ok: true,
        items: [{ id: 'out_1', thread_id: 'thr_demo_1', target: { channel: 'web', to: 'user' }, kind: 'proactive', content: '晚安', status: 'pending', created_at: '2026-12-20T10:00:20.000Z', sent_at: null, retry_count: 0, error: null, receipt: {} }],
        count: 1,
        by_status: { pending: 1, sent: 0, failed: 0, dead: 0 },
      })
    }

    if (method === 'POST' && pathname === '/api/outbox') {
      return send(200, {
        ok: true,
        item: { id: 'out_new', target: { channel: body?.channel || 'web', to: body?.to || 'user' }, kind: body?.kind || 'reply', content: body?.content, status: 'pending', thread_id: body?.thread_id || null, idempotency_key: body?.idempotency_key || null, created_at: '2026-12-20T10:10:00.000Z' },
        event_id: 'evt_outbox_new',
      })
    }

    if (method === 'POST' && /^\/api\/outbox\/[^/]+\/deliver$/.test(pathname)) {
      const id = decodeURIComponent(pathname.split('/')[3])
      const success = body?.success !== false
      return send(200, {
        ok: success, already_final: false,
        item: { id, status: success ? 'sent' : 'failed', sent_at: success ? '2026-12-20T10:11:00.000Z' : null, error: success ? null : (body?.error || 'delivery failed'), receipt: body?.receipt || {} },
        action: { id: 'act_deliver', kind: 'outbox', status: success ? 'executed' : 'failed' },
        event_id: 'evt_deliver',
      })
    }

    if (method === 'GET' && pathname === '/api/local/worker') {
      return send(200, {
        ok: true,
        status: { enabled: false, provider_configured: false, base_url: null, model: 'galaxy-v0.1', mode: 'heuristic', recent_jobs: 1 },
        jobs: [{ id: 'job_1', kind: 'l4', worker: 'heuristic', model: 'galaxy-v0.1', ms: 3, created_at: '2026-12-20T10:00:00.000Z' }],
        jobs_total: 1,
      })
    }

    if (method === 'GET' && pathname === '/api/local/jobs') {
      return send(200, {
        ok: true,
        jobs: [{ id: 'job_1', kind: 'l4', worker: 'heuristic', model: 'galaxy-v0.1', ms: 3, created_at: '2026-12-20T10:00:00.000Z' }],
        count: 1,
      })
    }

    if (method === 'POST' && pathname === '/api/local/worker') {
      return send(200, {
        ok: true, kind: body?.kind,
        result: { summary: '巩固摘要：用户喜欢鱼', items: [{ gist: '用户喜欢鱼' }], worker: 'heuristic', model: 'galaxy-v0.1', job_id: 'job_new', ms: 2, ...(body?.kind === 'consolidate' ? { memory: { id: 'mem_consolidation_1' } } : {}) },
        job: { id: 'job_new', kind: body?.kind, worker: 'heuristic' },
        event_id: 'evt_job_new',
      })
    }

    if (method === 'GET' && pathname === '/api/self-core') {
      const timelineItems = timelineFixture(url)
      return send(200, {
        ok: true,
        motto: '脑以思，忆以承，觉以应，识以知我。',
        version: '1.0.0',
        time: '2026-12-20T10:00:00.000Z',
        core: {
          wo: { identity: 'Galaxy v0.1', version: 2, active_role: null, persistent_roles: ['长期写作搭档'], note: '我 = 中枢协调与同一性；不是意识宣称。' },
          yi: {
            memories_active: 3, memories_total: 4,
            recent: [{ id: 'mem_001', kind: 'claim', gist: '用户喜欢鱼', epistemic: 'user_said', roleplay: false }],
            cues: ['鱼', '晚饭'],
            time_river: { events: 5, last_at: '2026-12-20T10:00:00.000Z' },
          },
          nao: {
            provider: { configured: false, mode: 'mock', main_provider: 'auto', model: 'mock-galaxy' },
            prompt_versions: 2,
            last_prompt: { id: 'prm_1', version: 1, provider: 'mock', hash: 'hash_abc123', chars: 1234, created_at: '2026-12-20T10:00:00.000Z' },
            planning: { l4_summary: '想聊聊做饭', recent_actions: [{ label: '说：你好' }], pending_outbox: [{ id: 'out_1', content: '晚安' }] },
          },
          jue: {
            worker: { mode: 'heuristic', enabled: false, provider_configured: false, model: 'galaxy-v0.1' },
            candidates: [{ kind: 'reply', text: '回应用户当前问题', confidence: 0.6 }],
            worker_used: 'heuristic',
            memory_gate: { ...L4_GATE_STATE, active_cues: L4_GATE_ACTIVE_CUES },
            gate_bindings: L4_GATE_BINDINGS,
            tacit: L4_TACIT,
            note: '觉：直觉、技能与修复候选；只作候选，不直接执行。L4 门控与线索热度联动；低功耗表层时记忆只是背景影响。',
          },
          shi: {
            values: ['谨慎', '务实'], boundaries: ['不虚构执行'], self_state: SELF_STATE, pending_proposals: 1,
            known_limits: ['不宣称拥有意识', '不虚构执行或记忆'], note: '识：自省与边界。',
          },
        },
        emotion: {
          mood: 0.1, arousal: 0.4, threat_sensitivity: 0.5,
          attention_bias: '注意较均衡，先核验再回应', response_tendency: '中等节奏、先听后说',
          note: '情绪影响注意方向与反应倾向；不是免责或表演借口。',
        },
        values: { values: ['谨慎', '务实', '有温度'], boundaries: ['不虚构执行'], arbitration: ['核心价值/边界参与行动取舍', '角色剧情动作仅模拟'] },
        time_river: {
          now: '2026-12-20T10:00:00.000Z', total_events: 5, last_event_at: '2026-12-20T10:00:00.000Z',
          recent: timelineItems, epistemic_note: '亲历=executed/observed/user_said；预测/角色=roleplay/predicted；推断=inferred；待确认/待发=pending；失败=failed。',
        },
        world_model: {
          observed_counts: { objects: 6, containers: 2, observations: 2 },
          predicted_branches: [{ intent: 'cook', target: 'pot', preconditions_met: true, predicted_effects: { pot_state: 'cooking' }, source: 'world_model', epistemic: 'predicted' }],
          epistemic_rule: 'observed/executed 是亲历；predicted 是推演分支；roleplay/simulated 不入现实。',
          extension_hook: 'POST /api/ext/world',
        },
        pulse: {
          ok: true, now: '2026-12-20T10:00:00.000Z',
          modules: [
            { name: 'self_core', label: '自我核心（忆·脑·觉·识·我）', last_at: '2026-12-20T10:00:00.000Z', count: 3 },
            { name: 'pulse', label: '脉 / 异步通信', last_at: '2026-12-20T10:00:00.000Z', count: 1 },
            { name: 'phone', label: '手机 / 外部消息', last_at: '2026-12-20T10:00:00.000Z', count: 2 },
            { name: 'world', label: '世界模型', last_at: null, count: 0 },
          ],
          outbox: { pending: 1, sent: 0, failed: 0, dead: 0 },
          pending_outbox: 1,
          pending_by_channel: [{ channel: 'web', pending: 1 }],
          local_jobs: 1,
          local_worker_mode: 'heuristic',
          async_note: '脉：各模块可独立收发；所有异步消息经 Outbox/事件日志；动作执行后由感知重新确认结果。',
        },
        feedback_loop: '动作执行后，由感知重新确认结果：world_action → world_observed / action_results → SelfActionState → 下一轮提示词。',
        l4_gate: {
          state: { ...L4_GATE_STATE, active_cues: L4_GATE_ACTIVE_CUES },
          bindings: L4_GATE_BINDINGS,
          active_cues: L4_GATE_ACTIVE_CUES,
          note: L4_GATE_NOTE,
        },
      })
    }

    if (method === 'GET' && pathname === '/api/l4-gate') {
      const tid = url.searchParams.get('thread_id') || ''
      if (tid === 'thr_no_gate') {
        return send(200, {
          ok: true, thread_id: tid, state: null, bindings: [], active_cues: [],
          note: '还没有 L4 门控记录；发起一次对话后开始累积话题持续性与线索热度。',
        })
      }
      return send(200, {
        ok: true,
        thread_id: tid || 'thr_demo_1',
        state: { ...L4_GATE_STATE, thread_id: tid || 'thr_demo_1', active_cues: L4_GATE_ACTIVE_CUES },
        bindings: L4_GATE_BINDINGS,
        active_cues: L4_GATE_ACTIVE_CUES,
        note: L4_GATE_NOTE,
      })
    }

    if (method === 'GET' && pathname === '/api/timeline') {
      const items = timelineFixture(url)
      const threadId = url.searchParams.get('thread_id') || null
      const beforeSeq = url.searchParams.get('before_seq')
      return send(200, {
        ok: true, items, count: items.length, total: 12, has_more: true,
        thread_id: threadId,
        before_seq: beforeSeq === null ? null : Number(beforeSeq),
        span: { first_at: items[0]?.at || null, last_at: items[items.length - 1]?.at || null },
        now: '2026-12-20T10:00:00.000Z',
        epistemic_note: '亲历=executed/observed/user_said；预测/角色=roleplay/predicted；推断=inferred；待确认/待发=pending；失败=failed。',
      })
    }

    if (method === 'GET' && pathname === '/api/world/model') {
      return send(200, {
        ok: true, generated_at: '2026-12-20T10:00:00.000Z',
        observed: {
          scene: { id: 'room', name: '房间', description: '卧室、书桌与厨房一角', epistemic: 'observed' },
          objects: [
            { id: 'pot', type: 'object', name: '锅', location: 'kitchen', state: { clean: true, contents: [] }, epistemic: 'observed' },
            { id: 'fridge_fish_01', type: 'food', name: '鱼', location: 'fridge', state: { fresh: true }, epistemic: 'observed' },
            { id: 'phone', type: 'object', name: '手机', location: 'desk', state: { unread: 1 }, epistemic: 'observed' },
          ],
          containers: [
            { id: 'fridge', location: 'kitchen', capacity: 10, inventory: ['fridge_fish_01'], epistemic: 'observed' },
            { id: 'pot', location: 'kitchen', capacity: 3, inventory: [], epistemic: 'observed' },
          ],
          observations: [{ id: 'obs_1', text: '冰箱里有鱼', epistemic: 'observed' }],
          ticks: 2,
        },
        predicted_branches: [
          { intent: 'cook', target: 'pot', preconditions_met: true, predicted_effects: { pot_state: { clean: false, contents: ['fish'], cooking: true } }, source: 'world_model', epistemic: 'predicted' },
          { intent: 'take', target: 'fridge_fish_01', preconditions_met: true, predicted_effects: { fish_location: 'held' }, source: 'world_model', epistemic: 'predicted' },
          { intent: 'put', target: 'fridge_fish_01', preconditions_met: false, predicted_effects: {}, source: 'world_model', epistemic: 'predicted', reason: 'object is not held' },
        ],
        roleplay_recent: [{ action_id: 'act_rp', kind: 'world', intent: 'cook', target: 'pot', status: 'executed', created_at: '2026-12-20T10:00:00.000Z', epistemic: 'roleplay' }],
        epistemic_rule: 'observed/executed 是亲历；predicted 是推演分支；roleplay/simulated 不入现实。',
        extension: {
          hook: 'POST /api/ext/world', kinds: ['observation', 'action', 'state'],
          description: '3D/embodiment/external-world adapter hook. No built-in 3D renderer; submit observations or report/execute actions, then extend freely.',
          docs: 'galaxy_plugin/API.md',
        },
      })
    }

    if (method === 'GET' && pathname === '/api/extensions') {
      return send(200, {
        ok: true, name: 'galaxy-person', version: '1.0.0',
        hooks: [
          { name: 'world', method: 'POST', path: '/api/ext/world', description: '3D/embodiment/external-world adapter hook (observation/state/action). No built-in 3D renderer.', kinds: ['observation', 'state', 'action'] },
          { name: 'dsh-bridge', method: 'POST', path: '/api/dsh/prepare', description: 'DSH plugin bridge: prepare context and observe replies.' },
          { name: 'outbox', method: 'POST', path: '/api/outbox', description: 'Unified outbox for async channels.' },
        ],
        notes: 'The plugin body is standalone C++; DSH is a thin adapter. Concept-map faculties (忆/脑/觉/识/我) are projections over the same hub, not separate agents.',
      })
    }

    if (method === 'POST' && pathname === '/api/ext/world') {
      const kind = String(body?.kind || 'observation')
      if (!['observation', 'state', 'action'].includes(kind)) {
        return send(400, { ok: false, error: `unknown external world kind: ${kind}`, code: 'bad_request' })
      }
      const source = String(body?.source || 'external')
      if (kind === 'observation' || kind === 'state') {
        const observation = kind === 'observation'
          ? { id: 'obs_ext_1', text: body?.text || '外部世界观察', source: `external:${source}` }
          : null
        return send(200, {
          ok: true, kind, external: true, source,
          thread_id: body?.thread_id || null, event_id: 'evt_ext_obs',
          observation, event_ids: ['evt_ext_obs'], self_state: SELF_STATE,
        })
      }
      if (!body?.intent) return send(400, { ok: false, error: 'intent is required for action kind', code: 'bad_request' })
      if (body?.target === 'missing') {
        return send(200, {
          ok: false, kind: 'action', mode: body?.executed === true ? 'report' : 'execute', external: true, source,
          thread_id: body?.thread_id || null, intent: body.intent, target: 'missing', effects: {},
          observation: '', error: 'object not found: missing', action_id: 'act_ext_fail',
          action: { id: 'act_ext_fail', status: 'failed' }, event_id: 'evt_ext_action_fail',
          observation_row: null, event_ids: ['evt_ext_action_fail'], self_state: SELF_STATE,
        })
      }
      const report = body?.executed === true
      return send(200, {
        ok: true, kind: 'action', mode: report ? 'report' : 'execute', external: true, source,
        thread_id: body?.thread_id || null, intent: body.intent, target: body?.target || null,
        effects: body?.effects || (report ? { external_effect: 'recorded' } : { pot: 'cooking' }),
        observation: body?.observation || (report ? '外部适配器已执行' : '锅里煮着鱼'),
        error: null, action_id: report ? 'act_ext_report' : 'act_ext_exec',
        action: { id: report ? 'act_ext_report' : 'act_ext_exec', status: 'executed' },
        event_id: 'evt_ext_action', observation_row: report ? null : { id: 'obs_ext_2' },
        event_ids: report ? ['evt_ext_action'] : ['evt_ext_action', 'evt_ext_obs_2'], self_state: SELF_STATE,
      })
    }

    if (method === 'GET' && pathname === '/api/fail400') {
      return send(400, { ok: false, error: 'bad request', code: 'bad_request' })
    }

    return send(404, { ok: false, error: 'not found', code: 'not_found' })
  })
  return new Promise((resolve) => {
    server.listen(0, '127.0.0.1', () => {
      const address = server.address()
      resolve({
        url: `http://127.0.0.1:${address.port}`,
        port: address.port,
        requests,
        state,
        resetPhone() {
          phoneHeld = false
          for (let index = 0; index < phoneMessages.length; index += 1) {
            phoneMessages[index] = { ...PHONE_MESSAGES[index] }
          }
        },
        close: () => new Promise((done) => {
          try { server.closeAllConnections?.() } catch { /* noop */ }
          server.close(() => done())
        }),
      })
    })
  })
}

async function closedPortUrl() {
  const probe = http.createServer()
  await new Promise((resolve) => probe.listen(0, '127.0.0.1', resolve))
  const port = probe.address().port
  await new Promise((resolve) => probe.close(resolve))
  return { port, url: `http://127.0.0.1:${port}` }
}

async function hostServerFor(handler) {
  const server = http.createServer((req, res) => {
    Promise.resolve(handler(req, res)).catch((error) => {
      try {
        res.writeHead(500, { 'content-type': 'application/json' })
        res.end(JSON.stringify({ ok: false, error: String(error?.message || error) }))
      } catch { /* noop */ }
    })
  })
  await new Promise((resolve) => server.listen(0, '127.0.0.1', resolve))
  return {
    url: `http://127.0.0.1:${server.address().port}`,
    close: () => new Promise((resolve) => { try { server.closeAllConnections?.() } catch { /* noop */ }; server.close(() => resolve()) }),
  }
}

// ---------------------------------------------------------------------------
// Mock Cordis context
// ---------------------------------------------------------------------------

function createMockCtx({ withWebServer = true, withSystemPrompt = true } = {}) {
  const tools = new Map()
  const sections = []
  const routes = []
  const listeners = new Map()
  const effects = []
  const logs = []
  const ctx = {
    logger: {
      info: (...args) => { logs.push({ level: 'info', text: args.join(' ') }) },
      warn: (...args) => { logs.push({ level: 'warn', text: args.join(' ') }) },
      error: (...args) => { logs.push({ level: 'error', text: args.join(' ') }) },
    },
    effect(fn, label) {
      const disposer = fn()
      effects.push({ label, disposer })
      return typeof disposer === 'function' ? disposer : () => {}
    },
    on(event, handler, opts) {
      if (!listeners.has(event)) listeners.set(event, [])
      const entry = { handler, opts }
      listeners.get(event).push(entry)
      return () => {
        const list = listeners.get(event) || []
        const index = list.indexOf(entry)
        if (index >= 0) list.splice(index, 1)
      }
    },
    tools: {
      register(definition) {
        if (tools.has(definition.name)) throw new Error(`duplicate tool: ${definition.name}`)
        tools.set(definition.name, definition)
        return () => tools.delete(definition.name)
      },
    },
  }
  if (withSystemPrompt) {
    ctx.systemPrompt = {
      section(definition) {
        if (sections.some((item) => item.name === definition.name)) throw new Error('duplicate section')
        sections.push(definition)
        return () => {
          const index = sections.indexOf(definition)
          if (index >= 0) sections.splice(index, 1)
        }
      },
    }
  }
  if (withWebServer) {
    ctx.webServer = {
      register(route) {
        routes.push(route)
        return () => {
          const index = routes.indexOf(route)
          if (index >= 0) routes.splice(index, 1)
        }
      },
    }
  }
  ctx.inject = (deps, callback) => {
    if (!Array.isArray(deps) || !deps.every((dep) => ctx[dep] !== undefined)) return
    const scoped = {
      ...ctx,
      effect: ctx.effect,
      on: ctx.on,
      get: (name) => ctx[name],
      inject: ctx.inject,
    }
    callback(scoped)
  }
  return {
    ctx,
    tools,
    sections,
    routes,
    listeners,
    effects,
    logs,
    emit(event, ...args) {
      for (const { handler } of [...(listeners.get(event) || [])]) handler(...args)
    },
    listener(event) {
      const list = listeners.get(event) || []
      return list.length ? list[list.length - 1].handler : null
    },
  }
}

// ---------------------------------------------------------------------------
// Fixtures and helpers
// ---------------------------------------------------------------------------

function createSession(sessionId, events) {
  return {
    id: sessionId,
    seq: events.length,
    eventAt(index) { return events[index] || null },
    events,
  }
}

function createAgent(sessionId, events = []) {
  return { id: sessionId, session: createSession(sessionId, events) }
}

function userEvent(seq, text, extra = {}) {
  return {
    seq,
    type: 'user/message',
    time: 1766000000000 + seq,
    data: { role: 'user', content: [{ type: 'text', text }], source: { kind: 'user', rpcId: `rpc_${seq}` }, ...extra },
  }
}

const MINIMAL_TOOL_ARGS = {
  galaxy_chat: { text: '你好' },
  galaxy_state: {},
  galaxy_context: { text: '预览上下文' },
  galaxy_mem_save: { gist: '测试记忆' },
  galaxy_memory_search: { query: '鱼' },
  galaxy_world_look: {},
  galaxy_world_act: { intent: 'look' },
  galaxy_actions_recent: {},
  galaxy_persona_get: {},
  galaxy_persona_propose: { group: 'temperament', field: 'mood', value: 0.2 },
  galaxy_persona_confirm: { proposal_id: 'prop_pending', approved: false },
  galaxy_persona_update: { group: 'temperament', field: 'mood', value: 0.2 },
  galaxy_persona_promote_role: { name: '测试角色' },
  galaxy_outbox_send: { content: '测试待发' },
  galaxy_self_core: {},
  galaxy_l4_gate: {},
  galaxy_phone_inbox: {},
  galaxy_timeline: { limit: 10 },
  galaxy_world_model: {},
  galaxy_environment: {},
  galaxy_ext_world: { kind: 'observation', text: '外部观察' },
}

const LAYERED_TOOLS = [
  'galaxy_actions_recent', 'galaxy_context', 'galaxy_environment', 'galaxy_l4_gate',
  'galaxy_mind_turn', 'galaxy_persona_get', 'galaxy_phone_inbox', 'galaxy_self_core',
  'galaxy_state', 'galaxy_timeline', 'galaxy_world_model',
]

function validateSchemaNode(node, location, errors) {
  if (!node || typeof node !== 'object' || Array.isArray(node)) {
    errors.push(`${location}: schema must be an object`)
    return
  }
  for (const key of Object.keys(node)) {
    if (!SUPPORTED_SCHEMA_KEYS.has(key)) errors.push(`${location}: unsupported schema keyword "${key}"`)
  }
  if (Object.hasOwn(node, 'type') && !SCHEMA_TYPES.has(node.type)) errors.push(`${location}: bad type "${node.type}"`)
  if (Object.hasOwn(node, 'type') && Object.hasOwn(node, 'oneOf')) errors.push(`${location}: type and oneOf cannot coexist`)
  if (!Object.hasOwn(node, 'type') && !Object.hasOwn(node, 'oneOf')) {
    for (const key of ['properties', 'required', 'additionalProperties', 'items', 'enum', 'const']) {
      if (Object.hasOwn(node, key)) errors.push(`${location}: ${key} requires type or oneOf`)
    }
  }
  if (Object.hasOwn(node, 'properties')) {
    if (node.type !== 'object') errors.push(`${location}: properties requires type object`)
    if (!node.properties || typeof node.properties !== 'object' || Array.isArray(node.properties)) {
      errors.push(`${location}: properties must be an object`)
    } else {
      for (const [name, child] of Object.entries(node.properties)) validateSchemaNode(child, `${location}.properties.${name}`, errors)
    }
  }
  if (Object.hasOwn(node, 'required')) {
    if (!Array.isArray(node.required) || node.required.some((item) => typeof item !== 'string')) errors.push(`${location}: required must be a string array`)
    else {
      const props = node.properties || {}
      for (const name of node.required) if (!Object.hasOwn(props, name)) errors.push(`${location}: required "${name}" missing from properties`)
    }
  }
  if (Object.hasOwn(node, 'additionalProperties') && typeof node.additionalProperties !== 'boolean') {
    errors.push(`${location}: additionalProperties must be boolean`)
  }
  if (Object.hasOwn(node, 'items')) {
    if (node.type !== 'array') errors.push(`${location}: items requires type array`)
    validateSchemaNode(node.items, `${location}.items`, errors)
  }
  if (Object.hasOwn(node, 'enum')) {
    if (!Array.isArray(node.enum) || node.enum.length === 0) errors.push(`${location}: enum must be non-empty`)
  }
}

// ---------------------------------------------------------------------------
// Shared lifecycle
// ---------------------------------------------------------------------------

let backend
let pluginModule

before(async () => {
  backend = await createMockBackend()
  pluginModule = await import(pathToFileURL(INDEX_FILE).href)
})

after(async () => {
  if (backend) await backend.close()
})

function freshCtx(options) {
  return createMockCtx(options)
}

/** Apply a fresh plugin instance against the mock backend. */
function applyPlugin(config = {}, ctxOptions = {}) {
  const mock = freshCtx(ctxOptions)
  const dispose = pluginModule.apply(mock.ctx, {
    backendUrl: backend.url,
    autoStart: false,
    ...config,
  })
  return { mock, dispose }
}

/** Apply a plugin instance against an arbitrary backendUrl (default dead). */
function applyAgainst(backendUrl, config = {}, ctxOptions = {}) {
  const mock = freshCtx(ctxOptions)
  const dispose = pluginModule.apply(mock.ctx, {
    backendUrl,
    autoStart: false,
    ...config,
  })
  return { mock, dispose }
}

function sectionFrom(mock) {
  const section = mock.sections.find((item) => item.name === 'galaxy-person')
  assert.ok(section, 'galaxy-person systemPrompt section should be registered')
  return section
}

function prepareRequests() {
  return backend.requests.filter((request) => request.method === 'POST' && request.path === '/api/dsh/prepare')
}

function observeRequests() {
  return backend.requests.filter((request) => request.method === 'POST' && request.path === '/api/dsh/observe')
}

const ENV_KEYS = ['GALAXY_PERSON_BACKEND', 'GALAXY_PERSON_BIN', 'GALAXY_PLUGIN_API_KEY', 'GALAXY_PERSON_HOME']
function withEnv(overrides, fn) {
  return async () => {
    const saved = {}
    for (const key of ENV_KEYS) saved[key] = process.env[key]
    try {
      for (const key of ENV_KEYS) {
        if (Object.hasOwn(overrides, key)) {
          if (overrides[key] === undefined) delete process.env[key]
          else process.env[key] = overrides[key]
        }
      }
      return await fn()
    } finally {
      for (const key of ENV_KEYS) {
        if (saved[key] === undefined) delete process.env[key]
        else process.env[key] = saved[key]
      }
    }
  }
}

// ---------------------------------------------------------------------------
// 1. Package manifest, assets, docs
// ---------------------------------------------------------------------------

test('package manifest, cordis patch, locales, docs and icon are valid', async () => {
  const pkg = JSON.parse(await fsp.readFile(path.join(PKG_DIR, 'package.json'), 'utf8'))
  assert.equal(pkg.name, 'dsh-galaxy-person')
  assert.equal(pkg.version, '1.0.0')
  assert.equal(pkg.private, true)
  assert.equal(pkg.type, 'module')
  assert.equal(pkg.exports['.'], './index.js')
  assert.equal(pkg.exports['./client'], './client.js')
  assert.equal(pkg.exports['./locale/*.json'], './locale/*.json')
  assert.equal(pkg.exports['./icon'], './icon.svg')
  // Host compatibility: DSH UI checks top-level engines.dsh; declare the same
  // range in dsh.compatibility for hosts that read the richer block.
  assert.equal(pkg.engines.node, '>=20')
  assert.equal(pkg.engines.dsh, '>=0.2.0-0 || ^0.3.0-0')
  assert.equal(pkg.dsh.compatibility.dsh, '>=0.2.0-0 || ^0.3.0-0')
  assert.equal(pkg.dsh.compatibility.node, '>=20')
  assert.ok(pkg.dsh.compatibility.modes.includes('desktop'))
  assert.equal(pkg.dsh.bundle.patch, './cordis.patch.yml')
  assert.equal(pkg.dsh.client.platform, 'web')
  assert.equal(pkg.dsh.client.immediately, true)
  assert.deepEqual(pkg.dsh.client.inject, [
    '@deepseek-ai/dsh-client-locale',
    '@deepseek-ai/dsh-client-ui-layout',
    '@deepseek-ai/dsh-client-ui-sidebar',
  ])
  assert.ok(Array.isArray(pkg.files))
  for (const expected of ['index.js', 'client.js', 'cordis.patch.yml', 'locale/*.json', 'docs', 'icon.svg', 'bin']) {
    assert.ok(pkg.files.includes(expected), `files should include ${expected}`)
  }
  for (const file of ['index.js', 'client.js', 'cordis.patch.yml', 'locale/en.json', 'locale/zh.json', 'docs/DETAIL.md', 'icon.svg', 'README.md']) {
    assert.ok(fs.existsSync(path.join(PKG_DIR, file)), `missing runtime file ${file}`)
  }
  // Bundled binary must ship with a matching SHA-256 pin (auto-start refuses an
  // unpinned/mismatched bundled exe).
  const bundledExe = path.join(PKG_DIR, 'bin', 'galaxy_person.exe')
  assert.ok(fs.existsSync(bundledExe), 'bundled galaxy_person.exe should exist')
  const pinText = fs.readFileSync(bundledExe + '.sha256', 'utf8').trim()
  const pinned = pinText.split(/\s+/)[0].toLowerCase()
  assert.match(pinned, /^[0-9a-f]{64}$/)
  const actual = createHash('sha256').update(fs.readFileSync(bundledExe)).digest('hex')
  assert.equal(pinned, actual, 'bin/galaxy_person.exe.sha256 must match the bundled binary')

  // Auto-start hardening invariants: no PATH search, pinned hash verification,
  // minimal child environment (never clone the host's full process.env).
  const indexSource = fs.readFileSync(INDEX_FILE, 'utf8')
  assert.ok(!indexSource.includes('pathEnv'), 'binary discovery must not scan PATH')
  assert.ok(!indexSource.includes('delimiter'), 'binary discovery must not split PATH')
  assert.ok(indexSource.includes('CHILD_ENV_ALLOW') && indexSource.includes('buildChildEnv'), 'minimal child env helper')
  assert.ok(!indexSource.includes('{ ...process.env'), 'child env must not clone the full process.env')
  assert.ok(indexSource.includes('verifyBinary') && indexSource.includes('binarySha256'), 'binary hash pin verification')
  assert.ok(indexSource.includes('proxyOriginAllowed'), 'same-origin proxy guard')
  assert.ok(indexSource.includes('x-galaxy-admin'), 'admin gesture header forwarding')

  const patch = await fsp.readFile(path.join(PKG_DIR, 'cordis.patch.yml'), 'utf8')
  assert.match(patch, /^-\s+insert:/m)
  assert.match(patch, /^\s+-\s+id:\s*galaxy-person\s*$/m)
  assert.match(patch, /^\s+name:\s*['"]?dsh-galaxy-person['"]?\s*$/m)
  assert.match(patch, /^\s+config:\s*$/m)
  assert.match(patch, /^\s+backendUrl:\s*['"]?http:\/\/127\.0\.0\.1:18083['"]?\s*$/m)
  assert.match(patch, /^\s+autoStart:\s*true\s*$/m)
  assert.match(patch, /^\s+binaryPath:\s*['"]{2}\s*$/m)
  assert.match(patch, /^\s+home:\s*['"]{2}\s*$/m)
  assert.doesNotMatch(patch, /my-decoration|@local\//)

  for (const locale of ['en', 'zh']) {
    const data = JSON.parse(await fsp.readFile(path.join(PKG_DIR, 'locale', `${locale}.json`), 'utf8'))
    assert.ok(data.meta && typeof data.meta.title === 'string' && data.meta.title.trim(), `${locale} meta.title`)
    assert.ok(typeof data.meta.description === 'string' && data.meta.description.length > 40, `${locale} meta.description`)
    assert.equal(data.meta.detail, 'docs/DETAIL.md')
    assert.doesNotMatch(data.meta.description, /My decoration|template copy/i)
  }
  const zh = JSON.parse(await fsp.readFile(path.join(PKG_DIR, 'locale', 'zh.json'), 'utf8'))
  assert.match(zh.meta.title, /Galaxy/)
  const en = JSON.parse(await fsp.readFile(path.join(PKG_DIR, 'locale', 'en.json'), 'utf8'))
  assert.match(en.meta.description, /galaxy_\*/i)
  assert.match(en.meta.description, /Galaxy 人格/)

  const detail = await fsp.readFile(path.join(PKG_DIR, 'docs', 'DETAIL.md'), 'utf8')
  assert.ok(detail.length > 500, 'DETAIL.md should be a real usage document')
  for (const phrase of ['galaxy_', '/api/galaxy', 'autoStart', '限制', 'Outbox']) assert.ok(detail.includes(phrase), `DETAIL.md should mention ${phrase}`)

  const iconPath = path.join(PKG_DIR, 'icon.svg')
  const icon = await fsp.readFile(iconPath, 'utf8')
  const iconStat = await fsp.stat(iconPath)
  assert.ok(iconStat.size < 256 * 1024, 'icon must be under 256KB')
  assert.match(icon, /^<svg\b[^>]*xmlns="http:\/\/www\.w3\.org\/2000\/svg"/)
  assert.match(icon, /viewBox="0 0 36 36"/)
  assert.match(icon, /width="36"/)
  assert.match(icon, /height="36"/)
  assert.doesNotMatch(icon, /<script|<style|<text|<foreignObject|<image|onload=|onclick=|href="http/i)
  // Lightweight XML tag-balance check (no external parser dependency).
  const tags = icon.match(/<\/?[a-zA-Z][^>]*>/g) || []
  const stack = []
  for (const tag of tags) {
    if (tag.startsWith('</')) {
      const name = tag.slice(2).replace(/\s*>$/, '').trim()
      assert.equal(stack.pop(), name, `icon closing tag </${name}> should match`)
    } else {
      const selfClosing = /\/\s*>$/.test(tag)
      const name = tag.slice(1).match(/^[a-zA-Z][a-zA-Z0-9:-]*/)[0]
      if (!selfClosing) stack.push(name)
    }
  }
  assert.deepEqual(stack, [], 'icon SVG tags should be balanced')
  assert.match(icon, /<circle|<path/, 'icon should contain original geometry')
})

// ---------------------------------------------------------------------------
// 2. Syntax checks
// ---------------------------------------------------------------------------

test('runtime files pass node --check', async () => {
  const files = [INDEX_FILE, CLIENT_FILE, fileURLToPath(import.meta.url)]
  for (const file of files) {
    const result = execFileSync(process.execPath, ['--check', file], { encoding: 'utf8', stdio: ['ignore', 'pipe', 'pipe'] })
    assert.equal(result, '')
  }
})

// ---------------------------------------------------------------------------
// 3. apply(): tools, section, route, listeners
// ---------------------------------------------------------------------------

test('apply registers the 20 tools, prompt section, proxy route and listeners', async () => {
  backend.requests.length = 0
  const { mock, dispose } = applyPlugin()
  assert.deepEqual(pluginModule.inject, ['tools'])
  assert.equal(pluginModule.name, 'dsh-galaxy-person')
  assert.equal(typeof pluginModule.apply, 'function')

  const names = [...mock.tools.keys()].sort()
  assert.deepEqual(names, [...EXPECTED_TOOLS].sort())
  for (const [name, tool] of mock.tools) {
    assert.equal(tool.name, name)
    assert.ok(typeof tool.description === 'string' && tool.description.length > 20, `${name} description`)
    assert.equal(tool.parameters.type, 'object')
    assert.ok(tool.parameters.properties && typeof tool.parameters.properties === 'object')
    assert.ok(Array.isArray(tool.parameters.required))
    const errors = []
    validateSchemaNode(tool.parameters, `${name}.parameters`, errors)
    assert.deepEqual(errors, [], `${name} parameter schema must stay inside DSH's schema subset`)
    assert.deepEqual(tool.output.schema, { type: 'string' })
    const rendered = tool.output.render({}, 'hello')
    assert.deepEqual(rendered, [{ type: 'text', text: 'hello' }])
    assert.equal(typeof tool.execute, 'function')
  }
  // Descriptions that matter for user-approval safety: core confirmation is a
  // human gesture; agent tools cannot approve/confirm it.
  assert.match(mock.tools.get('galaxy_persona_confirm').description, /必须由用户在 Galaxy 面板|不能代用户确认/)
  assert.match(mock.tools.get('galaxy_persona_confirm').description, /驳回|approved:false/)
  assert.match(mock.tools.get('galaxy_persona_update').description, /只会创建待确认提案|不能代确认/)
  assert.match(mock.tools.get('galaxy_persona_promote_role').description, /只创建提案|不能代确认/)
  assert.match(mock.tools.get('galaxy_phone_inbox').description, /view=ai|AI 门控视图/)
  assert.match(mock.tools.get('galaxy_phone_inbox').description, /不返回任何消息内容|不返回消息内容|未拿在手上/)
  assert.match(mock.tools.get('galaxy_outbox_send').description, /只入队，不保证已投递/)
  assert.match(mock.tools.get('galaxy_self_core').description, /五枢|自我核心/)
  assert.match(mock.tools.get('galaxy_timeline').description, /认识论|epistemic/)
  assert.match(mock.tools.get('galaxy_world_model').description, /预测分支|predicted/)
  assert.match(mock.tools.get('galaxy_ext_world').description, /无内置 3D 渲染器/)
  assert.match(mock.tools.get('galaxy_ext_world').description, /observation\/state/)
  assert.match(mock.tools.get('galaxy_l4_gate').description, /L4 记忆入口|过思考回路/)
  assert.match(mock.tools.get('galaxy_l4_gate').description, /低功耗表层|高功耗深思/)
  assert.match(mock.tools.get('galaxy_l4_gate').description, /记忆是背景影响/)
  assert.match(mock.tools.get('galaxy_phone_inbox').description, /手机收件箱|外部消息门控/)
  assert.match(mock.tools.get('galaxy_phone_inbox').description, /手机未拿在手上|手机门控|take phone/)
  assert.match(mock.tools.get('galaxy_world_look').description, /手机门控|手机/)
  assert.match(mock.tools.get('galaxy_world_act').description, /phone_reply/)
  assert.match(mock.tools.get('galaxy_world_act').description, /phone is not held|需要手机在手/)
  assert.match(mock.tools.get('galaxy_world_act').description, /put phone \{container:"desk"\}/)
  assert.match(mock.tools.get('galaxy_world_act').parameters.properties.params.description, /message_id/)
  assert.match(mock.tools.get('galaxy_world_act').parameters.properties.params.description, /container.*desk/)

  assert.equal(mock.sections.length, 1)
  const section = sectionFrom(mock)
  assert.equal(section.order, 10360)
  assert.equal(section.interpolate, false)
  assert.equal(typeof section.text, 'function')
  assert.equal(section.text({}), '')

  assert.equal(mock.routes.length, 1)
  const route = mock.routes[0]
  assert.equal(route.kind, 'prefix')
  assert.equal(route.path, '/api/galaxy')
  assert.equal(route.auth, 'required')
  assert.equal(typeof route.handler, 'function')

  assert.ok(mock.listener('agent/pre-step'), 'agent/pre-step listener')
  assert.ok(mock.listener('assistant/message'), 'assistant/message listener')
  assert.ok(mock.listener('session/event'), 'session/event listener')
  const preStepEntry = mock.listeners.get('agent/pre-step')[0]
  assert.deepEqual(preStepEntry.opts, { prepend: true })
  assert.equal(preStepEntry.handler.length, 2, 'pre-step waterfall listener takes (payload, next)')
  dispose()
})

// ---------------------------------------------------------------------------
// 4. pre-step: session extraction, filtering, cache, section text
// ---------------------------------------------------------------------------

test('agent/pre-step extracts the last real user message, filters plugin/system events, and fills the prompt section', async () => {
  backend.requests.length = 0
  const { mock } = applyPlugin({ apiKey: 'super-secret-key-123' })
  const sessionId = 'sess-prepare-001'
  const expectedThread = threadIdFor(sessionId)
  assert.match(expectedThread, /^thr_dsh_[0-9a-f]{12}$/)
  const events = [
    { seq: 0, type: 'turn/start', time: 1, data: { turn: 1 } },
    userEvent(1, '今晚想吃什么？'),
    { seq: 2, type: 'user/message', time: 3, data: { role: 'user', content: [{ type: 'text', text: '【Galaxy 人格中枢】旧注入' }], source: { kind: 'galaxy-person' } } },
    { seq: 3, type: 'user/message', time: 4, data: { role: 'user', content: [{ type: 'text', text: '【系统】运行时上下文' }], source: { kind: 'runtime-context' } } },
    { seq: 4, type: 'assistant/message', time: 5, data: { message: { role: 'assistant', content: [{ type: 'text', text: '上一轮回复' }], source: { provider: 'deepseek', model: 'deepseek-chat' } } } },
  ]
  const agent = createAgent(sessionId, events)
  const preStep = mock.listener('agent/pre-step')
  let nextCalls = 0
  const sentinel = { kind: 'enter', marker: true }
  const result = await preStep({ agent, messages: [], turn: 2, step: 1, signal: new AbortController().signal }, async () => { nextCalls += 1; return sentinel })
  assert.equal(result, sentinel)
  assert.equal(nextCalls, 1)

  const prepares = prepareRequests()
  assert.equal(prepares.length, 1)
  const request = prepares[0]
  assert.equal(request.headers['x-galaxy-key'], 'super-secret-key-123')
  assert.equal(request.body.thread_id, expectedThread)
  assert.equal(request.body.text, '今晚想吃什么？')
  assert.equal(request.body.user_id, 'dsh')
  assert.equal(request.body.session_id, sessionId)
  assert.equal(request.body.platform, 'dsh')
  assert.equal(request.body.title, 'DSH 对话')
  assert.equal(request.body.idempotency_key, `dsh:${sessionId}:1`)

  const section = sectionFrom(mock)
  const text = section.text({ agent })
  assert.ok(text.startsWith('【Galaxy 人格中枢】'), 'section starts with the required heading')
  assert.ok(text.includes(`线程：${expectedThread}`), 'thread id in section')
  assert.ok(text.includes('Galaxy v0.1'), 'persona identity in section')
  assert.ok(text.includes('价值观'), 'persona values')
  assert.ok(text.includes('信任 0.6'), 'relationship/emotion')
  assert.ok(text.includes('锅在厨房'), 'world state')
  assert.ok(text.includes('说：你好'), 'self-state did label')
  assert.ok(text.includes('失败：cook:pot'), 'self-state failed label')
  assert.ok(text.includes('晚安'), 'pending outbox content')
  assert.ok(text.includes('用户喜欢鱼'), 'memory gist')
  assert.ok(text.includes('[mem_001]'), 'memory id citation')
  assert.ok(text.includes('问问晚饭吃什么'), 'L4 candidate')
  assert.ok(text.includes('角色面具'), 'role mask heading')
  assert.ok(text.includes('【自我核心】'), 'self_core heading (concept map)')
  assert.ok(text.includes('脑以思，忆以承，觉以应，识以知我'), 'self_core motto')
  assert.ok(text.includes('识：边界=不虚构执行'), 'self_core five-faculty 识 content')
  assert.ok(text.includes('脉：'), 'self_core pulse content')
  assert.ok(text.includes('【L4 记忆入口】'), 'L4 gate block heading')
  assert.ok(text.includes('低功耗表层') && text.includes('高功耗深思'), 'overthinking circuit labels')
  assert.ok(text.includes('记忆是背景影响，不是每句必引用'), 'memory-as-background rule')
  assert.ok(text.includes('回路=高功耗深思'), 'current gate circuit in prompt block')
  assert.ok(text.includes('开放度=0.72'), 'gate openness in prompt block')
  assert.ok(text.includes('容量=5（L3 2 / L4 2）'), 'gate size + L3/L4 counts in prompt block')
  assert.ok(text.includes('活跃线索=鱼(0.91/4)'), 'active cue heat/hits in prompt block')
  assert.ok(text.includes('绑定=用户喜欢鱼 [mem_001](0.86)'), 'bound memory evidence in prompt block')
  assert.ok(text.includes('【手机与外部消息】'), 'phone gating block heading')
  assert.ok(text.includes('手机在desk（未拿在手上）'), 'phone state when not held')
  assert.ok(text.includes('没拿手机时不要声称看到/回复外部消息'), 'phone gating rule in prompt block')
  assert.ok(text.includes('take phone') && text.includes('phone_reply') && text.includes('outbox'), 'phone action guidance in prompt block')
  assert.ok(!text.includes('在吗？晚上一起吃饭'), 'queued external message content must not leak while the phone is not held')
  assert.ok(text.includes('外部消息受手机门控') && text.includes('没拿手机时不要声称看到或回复外部消息'), 'tool contract mentions phone gating')
  assert.ok(text.includes('【L4 默契贴片】'), 'L4 tacit block heading')
  assert.ok(text.includes('画面=「清蒸」的画面'), 'tacit imagery in prompt block')
  assert.ok(text.includes('感受=平静、熟悉；专注、有点想确认'), 'tacit feelings in prompt block')
  assert.ok(text.includes('联想=清蒸、鱼'), 'tacit associations in prompt block')
  assert.ok(text.includes('不是动机') && text.includes('也不是引用清单'), 'tacit is not a motive or citation list')
  assert.ok(text.includes('自然接住') && text.includes('秒懂'), 'tacit natural pickup / instant understanding')
  assert.ok(text.includes('不必主动讲解内部 L4 机制') && text.includes('可如实说明'), 'tacit: no proactive mechanism dump, transparent when asked')
  assert.ok(text.includes('对不上就忽略'), 'tacit ignore rule')
  assert.ok(!text.includes('必须去'), 'prompt block must not contain directive 必须去')
  assert.ok(text.includes('不是必须引用的指令'), 'memory candidates are background/tacit, not commands')
  assert.ok(text.includes('【L4 候选】'), 'operational L4 candidates block retained alongside tacit')
  const roleBlock = text.split('【角色面具】')[1] || ''
  assert.ok(roleBlock.includes('角色面具：无'), 'role mask shows none')
  assert.ok(!roleBlock.includes('信任 0.6'), 'relationship section must not leak into the role-mask block')
  assert.ok(text.includes('未调用工具不要声称已执行'), 'tool contract')
  assert.ok(text.includes('内部简报不要原样泄露'), 'internal-briefing rule')
  assert.ok(text.includes('【工具契约】'), 'tool contract heading')
  assert.ok(text.length <= 2600, `section length ${text.length} should be <= 2600`)
  assert.ok(!text.includes('super-secret-key-123'), 'API key must never leak into the prompt section')
  assert.ok(!text.includes('SYSTEM PROMPT DUMP'), 'prepare.system must not be embedded when sections exist')
  assert.equal(section.text({ agent: createAgent('other-session', []) }), '', 'other sessions get no section')

  // A second pre-step for the same turn (e.g. after a tool call) reuses the cache.
  const moreEvents = [...events, { seq: 5, type: 'tool/result', time: 6, data: { message: { role: 'tool', content: [], source: { kind: 'tool', callId: 'call_1' } } } }]
  const agent2 = createAgent(sessionId, moreEvents)
  nextCalls = 0
  await preStep({ agent: agent2, messages: [], turn: 2, step: 2, signal: new AbortController().signal }, async () => { nextCalls += 1; return sentinel })
  assert.equal(nextCalls, 1, 'next() is always called')
  assert.equal(prepareRequests().length, 1, 'same turn must not call prepare twice')

  // A fresh claimed user message starts a new prepare, same galaxy thread.
  nextCalls = 0
  await preStep({
    agent: agent2,
    messages: [
      { role: 'user', id: 'msg_claim_2', content: [{ type: 'text', text: '系统注入' }], source: { kind: 'runtime-context' } },
      { role: 'user', id: 'msg_claim_2', content: [{ type: 'text', text: '再帮我记一下' }], source: { kind: 'user', rpcId: 'rpc_2' } },
    ],
    turn: 3,
    step: 1,
    signal: new AbortController().signal,
  }, async () => { nextCalls += 1; return sentinel })
  assert.equal(nextCalls, 1)
  const prepares2 = prepareRequests()
  assert.equal(prepares2.length, 2)
  assert.equal(prepares2[1].body.text, '再帮我记一下')
  assert.equal(prepares2[1].body.thread_id, expectedThread)
  assert.match(prepares2[1].body.idempotency_key, new RegExp(`^dsh:${sessionId}:`))
  const text2 = section.text({ agent: agent2 })
  assert.ok(text2.includes('用户提到：再帮我记一下'), 'cache refreshes after the new turn')
  assert.ok(text2.length <= 2600)
})

test('pre-step handles data.text user messages, claimed current messages, huge context trimming and slow prepare', async () => {
  backend.requests.length = 0
  const { mock } = applyPlugin({ prepareTimeoutMs: 250 })
  const preStep = mock.listener('agent/pre-step')

  // 1) user/message event using data.text (no content array) + idempotency from event seq.
  const sidText = 'sess-data-text'
  const agentText = createAgent(sidText, [{ seq: 0, type: 'user/message', time: 1, data: { role: 'user', text: '用 text 字段的消息', source: { kind: 'user' } } }])
  await preStep({ agent: agentText, messages: [], turn: 1, step: 1 }, async () => 'next')
  let prepares = prepareRequests()
  assert.equal(prepares.length, 1)
  assert.equal(prepares[0].body.text, '用 text 字段的消息')
  assert.equal(prepares[0].body.idempotency_key, `dsh:${sidText}:0`)

  // 2) Claimed messages (the current turn message is not yet in the session log).
  const sidClaim = 'sess-claim'
  const agentClaim = createAgent(sidClaim, [{ seq: 0, type: 'turn/start', time: 1, data: { turn: 1 } }])
  const claimResult = await preStep({
    agent: agentClaim,
    messages: [
      { role: 'user', content: [{ type: 'text', text: '【Galaxy 人格中枢】旧简报' }], source: { kind: 'runtime-context' } },
      { role: 'user', id: 'm_claim', content: [{ type: 'text', text: '巨大' }], source: { kind: 'user', rpcId: 'rpc_c' } },
    ],
    turn: 1,
    step: 1,
  }, async () => 'next')
  assert.equal(claimResult, 'next')
  prepares = prepareRequests()
  assert.equal(prepares.length, 2)
  assert.equal(prepares[1].body.text, '巨大')
  assert.equal(prepares[1].body.thread_id, threadIdFor(sidClaim))
  assert.equal(prepares[1].body.idempotency_key, `dsh:${sidClaim}:1`)
  const hugeSection = sectionFrom(mock).text({ agent: agentClaim })
  assert.ok(hugeSection.startsWith('【Galaxy 人格中枢】'))
  assert.ok(hugeSection.includes('【工具契约】'), 'tool contract survives trimming')
  assert.ok(hugeSection.includes('未调用工具不要声称已执行'))
  assert.ok(hugeSection.length <= 2600, `trimmed section length ${hugeSection.length} <= 2600`)

  // 3) A slow prepare times out (~250ms) and never blocks the turn; no cache is written.
  const sidSlow = 'sess-slow'
  const agentSlow = createAgent(sidSlow, [])
  const started = Date.now()
  const slowResult = await preStep({ agent: agentSlow, messages: [{ role: 'user', content: [{ type: 'text', text: '慢一点' }], source: { kind: 'user' } }], turn: 1, step: 1 }, async () => 'next')
  const elapsed = Date.now() - started
  assert.equal(slowResult, 'next')
  assert.ok(elapsed < 1200, `slow prepare must not block the turn (took ${elapsed}ms)`)
  assert.equal(sectionFrom(mock).text({ agent: agentSlow }), '', 'timed-out prepare leaves no cached section')
  // Minimal buildPromptBlock edge cases (exported helper).
  assert.equal(pluginModule.buildPromptBlock(null), '')
  const emptyBlock = pluginModule.buildPromptBlock({})
  assert.ok(emptyBlock.includes('【Galaxy 人格中枢】'))
  assert.ok(emptyBlock.includes('【工具契约】'))
  assert.ok(emptyBlock.length <= 2600)
  await delay(750) // let the delayed mock handler finish before later tests
})

// ---------------------------------------------------------------------------
// 5. assistant/message + session/event -> observe
// ---------------------------------------------------------------------------

test('assistant/message and session/event record observe fire-and-forget with dedupe and text extraction', async () => {
  backend.requests.length = 0
  const { mock } = applyPlugin()
  const sessionId = 'sess-observe-001'
  const agent = createAgent(sessionId, [userEvent(1, '今晚想吃什么？')])
  const preStep = mock.listener('agent/pre-step')
  await preStep({ agent, messages: [], turn: 1, step: 1 }, async () => 'next')
  await waitFor(() => prepareRequests().length === 1)
  const expectedThread = threadIdFor(sessionId)

  const emitAssistant = mock.listener('assistant/message')
  const emitSessionEvent = mock.listener('session/event')

  // 1) event.data.message.content text + tool-call block (only text is recorded).
  const assistantEvent = {
    seq: 7,
    type: 'assistant/message',
    data: {
      turn: 1, step: 1,
      message: {
        role: 'assistant',
        content: [
          { type: 'text', text: '我来看看冰箱。' },
          { type: 'tool-call', id: 'call_1', name: 'galaxy_world_look', arguments: '{}' },
        ],
        source: { provider: 'deepseek', model: 'deepseek-chat' },
      },
    },
  }
  emitAssistant({ session: { id: sessionId }, event: assistantEvent })
  await waitFor(() => observeRequests().length === 1, 2000)
  let observes = observeRequests()
  assert.equal(observes.length, 1)
  assert.equal(observes[0].body.thread_id, expectedThread)
  assert.equal(observes[0].body.text, '我来看看冰箱。')
  assert.equal(observes[0].body.model, 'deepseek-chat')
  assert.equal(observes[0].body.provider, 'deepseek')
  assert.equal(observes[0].body.session_id, sessionId)
  assert.equal(observes[0].body.idempotency_key, `dsh-assistant:${sessionId}:7`)
  assert.ok(!observes[0].body.text.includes('galaxy_world_look'), 'tool calls are not assistant speech')
  assert.equal(observes[0].body.roleplay, false, 'roleplay copied from cached prepare')

  // 2) Re-emitting the same event through either path is deduped.
  emitAssistant({ session: { id: sessionId }, event: assistantEvent })
  emitSessionEvent({ id: sessionId }, assistantEvent)
  await delay(150)
  assert.equal(observeRequests().length, 1, 'same assistant event must be observed once')

  // 3) Tool-only assistant message is ignored.
  emitAssistant({
    session: { id: sessionId },
    event: {
      seq: 8, type: 'assistant/message',
      data: { message: { role: 'assistant', content: [{ type: 'tool-call', id: 'call_2', name: 'galaxy_state', arguments: '{}' }], source: { provider: 'deepseek', model: 'deepseek-chat' } } },
    },
  })
  await delay(150)
  assert.equal(observeRequests().length, 1, 'tool-only messages must not be observed')

  // 4) session/event path with data.content (no nested message), including a text block plus a reasoning block.
  emitSessionEvent({ id: sessionId }, {
    seq: 9,
    type: 'assistant/message',
    data: {
      content: [
        { type: 'reasoning', text: '内部思考不应记录' },
        { type: 'text', text: '直接 content 文本' },
      ],
    },
  })
  await waitFor(() => observeRequests().length === 2, 2000)
  observes = observeRequests()
  assert.equal(observes[1].body.text, '直接 content 文本')
  assert.equal(observes[1].body.idempotency_key, `dsh-assistant:${sessionId}:9`)

  // 5) Plain assistant/message payload shape ({sessionId, seq, data:{message:{content}}}).
  emitAssistant({
    sessionId,
    seq: 10,
    data: { message: { role: 'assistant', content: [{ type: 'text', text: '来自 data.message 的文本' }] } },
  })
  await waitFor(() => observeRequests().length === 3, 2000)
  observes = observeRequests()
  assert.equal(observes[2].body.text, '来自 data.message 的文本')
  assert.equal(observes[2].body.idempotency_key, `dsh-assistant:${sessionId}:10`)

  // 6) Non-assistant role in payload is ignored.
  emitAssistant({ sessionId, seq: 11, data: { role: 'user', content: [{ type: 'text', text: '不是助手消息' }] } })
  await delay(120)
  assert.equal(observeRequests().length, 3)
})

// ---------------------------------------------------------------------------
// 6. webServer prefix proxy
// ---------------------------------------------------------------------------

test('webServer prefix proxy maps /api/galaxy to the backend for GET/POST/DELETE, health, query, auth and errors', async () => {
  backend.requests.length = 0
  const { mock, dispose } = applyPlugin({ apiKey: 'proxy-secret-key' })
  const route = mock.routes.find((item) => item.path === '/api/galaxy')
  assert.ok(route)
  const host = await hostServerFor((req, res) => route.handler(req, res))
  try {
    // GET + query + key + prefix stripping.
    let response = await fetch(`${host.url}/api/galaxy/state?probe=1`)
    assert.equal(response.status, 200)
    let data = await response.json()
    assert.equal(data.ok, true)
    let forwarded = backend.requests.at(-1)
    assert.equal(forwarded.method, 'GET')
    assert.equal(forwarded.path, '/api/state')
    assert.equal(forwarded.search, '?probe=1')
    assert.equal(forwarded.headers['x-galaxy-key'], 'proxy-secret-key')

    // POST + JSON body.
    response = await fetch(`${host.url}/api/galaxy/world/act`, {
      method: 'POST',
      headers: { 'content-type': 'application/json' },
      body: JSON.stringify({ intent: 'cook', target: 'pot', params: { container: 'pot' } }),
    })
    assert.equal(response.status, 200)
    data = await response.json()
    assert.equal(data.status, 'executed')
    forwarded = backend.requests.at(-1)
    assert.equal(forwarded.method, 'POST')
    assert.equal(forwarded.path, '/api/world/act')
    assert.deepEqual(forwarded.body, { intent: 'cook', target: 'pot', params: { container: 'pot' } })
    assert.equal(forwarded.headers['content-type'], 'application/json')

    // DELETE prefix mapping.
    response = await fetch(`${host.url}/api/galaxy/threads/thr_x/role`, { method: 'DELETE' })
    assert.equal(response.status, 200)
    data = await response.json()
    assert.equal(data.cleared, true)
    forwarded = backend.requests.at(-1)
    assert.equal(forwarded.method, 'DELETE')
    assert.equal(forwarded.path, '/api/threads/thr_x/role')

    // Special case: /api/galaxy/health -> /health (open, no /api prefix).
    response = await fetch(`${host.url}/api/galaxy/health`)
    assert.equal(response.status, 200)
    data = await response.json()
    assert.equal(data.name, 'galaxy-person')
    forwarded = backend.requests.at(-1)
    assert.equal(forwarded.path, '/health')

    // Query string survives on another GET.
    response = await fetch(`${host.url}/api/galaxy/events?limit=5&category=world`)
    assert.equal(response.status, 200)
    forwarded = backend.requests.at(-1)
    assert.equal(forwarded.path, '/api/events')
    assert.equal(forwarded.search, '?limit=5&category=world')

    // Concept-map endpoints ride the same prefix proxy.
    response = await fetch(`${host.url}/api/galaxy/self-core`)
    assert.equal(response.status, 200)
    data = await response.json()
    assert.equal(data.motto, '脑以思，忆以承，觉以应，识以知我。')
    forwarded = backend.requests.at(-1)
    assert.equal(forwarded.path, '/api/self-core')

    response = await fetch(`${host.url}/api/galaxy/timeline?limit=2&before_seq=9`)
    assert.equal(response.status, 200)
    forwarded = backend.requests.at(-1)
    assert.equal(forwarded.path, '/api/timeline')
    assert.equal(forwarded.search, '?limit=2&before_seq=9')

    // Backend 404 JSON is passed through with its status.
    response = await fetch(`${host.url}/api/galaxy/nope`)
    assert.equal(response.status, 404)
    data = await response.json()
    assert.equal(data.ok, false)
    assert.equal(data.code, 'not_found')

    // Backend 400 JSON is passed through with its status.
    response = await fetch(`${host.url}/api/galaxy/fail400`)
    assert.equal(response.status, 400)
    data = await response.json()
    assert.equal(data.error, 'bad request')

    // Method not allowed: 405, no backend call.
    const countBefore = backend.requests.length
    response = await fetch(`${host.url}/api/galaxy/state`, { method: 'PUT', body: '{}' })
    assert.equal(response.status, 405)
    data = await response.json()
    assert.equal(data.code, 'METHOD_NOT_ALLOWED')
    assert.equal(backend.requests.length, countBefore, '405 must not reach the backend')

    // Body limit: >2MB is rejected with 413 before reaching the backend.
    response = await fetch(`${host.url}/api/galaxy/world/act`, {
      method: 'POST',
      headers: { 'content-type': 'application/json' },
      body: 'x'.repeat(2 * 1024 * 1024 + 128),
    })
    assert.equal(response.status, 413)
    data = await response.json()
    assert.equal(data.code, 'PAYLOAD_TOO_LARGE')
    assert.equal(backend.requests.length, countBefore, 'oversized body must not reach the backend')
  } finally {
    await host.close()
    dispose()
  }
})

test('proxy enforces same-origin and only forwards the human admin header (never invents it)', async () => {
  backend.requests.length = 0
  const { mock, dispose } = applyPlugin({ apiKey: 'proxy-secret-key' })
  const route = mock.routes.find((item) => item.path === '/api/galaxy')
  const host = await hostServerFor((req, res) => route.handler(req, res))
  try {
    // Cross-origin Origin is rejected before reaching the backend.
    const before = backend.requests.length
    let response = await fetch(`${host.url}/api/galaxy/state`, { headers: { origin: 'https://evil.example' } })
    assert.equal(response.status, 403)
    let data = await response.json()
    assert.equal(data.code, 'ORIGIN_FORBIDDEN')
    assert.equal(backend.requests.length, before, 'cross-origin request must not reach the backend')

    // Cross-origin Referer is rejected too.
    response = await fetch(`${host.url}/api/galaxy/state`, { headers: { referer: 'https://evil.example/page' } })
    assert.equal(response.status, 403)
    assert.equal(backend.requests.length, before)

    // Same-origin Origin is allowed (panel calls the proxy on its own origin).
    response = await fetch(`${host.url}/api/galaxy/state`, { headers: { origin: host.url } })
    assert.equal(response.status, 200)

    // Human admin gesture is forwarded when the panel sends it.
    response = await fetch(`${host.url}/api/galaxy/persona/confirm`, {
      method: 'POST',
      headers: { 'content-type': 'application/json', origin: host.url, 'x-galaxy-admin': '1' },
      body: JSON.stringify({ proposal_id: 'prop_x', approved: true }),
    })
    assert.equal(response.status, 200)
    let forwarded = backend.requests.at(-1)
    assert.equal(forwarded.path, '/api/persona/confirm')
    assert.equal(forwarded.headers['x-galaxy-admin'], '1')

    // Without the header the proxy does NOT synthesize it (agent/tool requests
    // cannot borrow the human gesture; backend will reject approved:true).
    response = await fetch(`${host.url}/api/galaxy/persona/confirm`, {
      method: 'POST',
      headers: { 'content-type': 'application/json', origin: host.url },
      body: JSON.stringify({ proposal_id: 'prop_x', approved: true }),
    })
    assert.equal(response.status, 200)
    forwarded = backend.requests.at(-1)
    assert.equal(forwarded.headers['x-galaxy-admin'], undefined)
  } finally {
    await host.close()
    dispose()
  }
})

test('autoStart refuses a mismatched binary SHA-256 and accepts a correctly pinned explicit binary', async () => {
  const dead = await closedPortUrl()
  const wrong = applyAgainst(dead.url, {
    autoStart: true, binaryPath: process.execPath, binarySha256: '0'.repeat(64),
  })
  try {
    const log = await waitFor(() => wrong.mock.logs.map((item) => item.text).find((text) => text.includes('SHA-256 校验失败')), 2500)
    assert.ok(log, `expected a hash-mismatch log, got: ${wrong.mock.logs.map((i) => i.text).join(' | ')}`)
    assert.ok(!wrong.mock.logs.some((item) => item.text.includes('自动启动后端')), 'mismatched binary must not be spawned')
  } finally {
    wrong.dispose()
  }
  const goodHash = createHash('sha256').update(fs.readFileSync(process.execPath)).digest('hex')
  const right = applyAgainst(dead.url, {
    autoStart: true, binaryPath: process.execPath, binarySha256: goodHash,
  })
  try {
    const log = await waitFor(() => right.mock.logs.map((item) => item.text).find((text) => text.includes('自动启动后端')), 2500)
    assert.ok(log, 'correctly pinned explicit binary should be spawned')
    const done = await waitFor(() => right.mock.logs.map((item) => item.text).find((text) => text.includes('自动启动未就绪')), 3000)
    assert.ok(done)
  } finally {
    right.dispose()
  }
})

test('proxy returns 502 JSON when the backend is unreachable and keeps autoStart failure non-blocking', async () => {
  const dead = await closedPortUrl()
  const tmpDir = await fsp.mkdtemp(path.join(os.tmpdir(), 'galaxy-person-test-'))
  const missingBinary = path.join(tmpDir, 'does-not-exist-galaxy-person.exe')
  const { mock, dispose } = applyAgainst(dead.url, { autoStart: true, binaryPath: missingBinary })
  const route = mock.routes.find((item) => item.path === '/api/galaxy')
  const host = await hostServerFor((req, res) => route.handler(req, res))
  try {
    const started = Date.now()
    const response = await fetch(`${host.url}/api/galaxy/health`)
    const elapsed = Date.now() - started
    assert.equal(response.status, 502)
    const data = await response.json()
    assert.equal(data.ok, false)
    assert.equal(data.code, 'BACKEND_UNAVAILABLE')
    assert.ok(typeof data.error === 'string' && data.error.length > 5)
    assert.ok(elapsed < 3000, `missing explicit binary must fail fast (took ${elapsed}ms)`)
    // The missing explicit binary should be reported, not silently replaced by a build artifact.
    const logText = mock.logs.map((item) => item.text).join('\n')
    assert.match(logText, /未找到可执行文件/)
  } finally {
    await host.close()
    dispose()
    await fsp.rm(tmpDir, { recursive: true, force: true })
  }
})

// ---------------------------------------------------------------------------
// 7. Tools: chat, thread mapping, rendering
// ---------------------------------------------------------------------------

test('galaxy_chat maps threads, renders speech/actions/memory/outbox, and never leaks internal notes', async () => {
  backend.requests.length = 0
  const { mock } = applyPlugin()
  const sessionId = 'sess-chat-001'
  const agent = createAgent(sessionId, [userEvent(1, '做饭吧')])
  await mock.listener('agent/pre-step')({ agent, messages: [], turn: 1, step: 1 }, async () => 'next')
  const exec = { agent }
  const chat = mock.tools.get('galaxy_chat')

  let text = await chat.execute({ text: '做饭吧' }, exec)
  assert.ok(text.startsWith('【Galaxy】好呀，我去做饭。'))
  assert.ok(text.includes('【线程】'))
  assert.ok(text.includes(threadIdFor(sessionId)))
  assert.ok(text.includes('【动作结果】'))
  assert.ok(text.includes('cook pot → 成功'))
  assert.ok(text.includes('锅里煮着鱼'))
  assert.ok(text.includes('【记忆写入】'))
  assert.ok(text.includes('用户想吃鱼'))
  assert.ok(text.includes('mem_chat_1'))
  assert.ok(text.includes('【Outbox】'))
  assert.ok(text.includes('晚安'))
  assert.ok(text.includes('【状态更新】'))
  assert.ok(text.includes('【引用】mem_001'))
  assert.ok(text.includes('【提示】这是测试提示'))
  assert.ok(!text.includes('内部备注不应出现在工具输出里'), 'internal_notes must not be exposed')
  let chatRequest = backend.requests.filter((item) => item.method === 'POST' && item.path === '/api/chat').at(-1)
  assert.equal(chatRequest.body.thread_id, threadIdFor(sessionId))
  assert.equal(chatRequest.body.platform, 'dsh')
  assert.equal(chatRequest.body.text, '做饭吧')

  // Role / roleplay / provider / title options are forwarded, including explicit false.
  text = await chat.execute({ text: '用角色说', role: '电台主播', roleplay: true, provider: 'mock', title: '自定义标题' }, exec)
  chatRequest = backend.requests.filter((item) => item.method === 'POST' && item.path === '/api/chat').at(-1)
  assert.equal(chatRequest.body.role, '电台主播')
  assert.equal(chatRequest.body.roleplay, true)
  assert.equal(chatRequest.body.provider, 'mock')
  assert.ok(text.includes('角色扮演：开'))
  assert.ok(text.includes('角色：电台主播'))
  assert.ok(text.includes('模拟'), 'roleplay action results are marked simulated')
  assert.ok(!text.includes('内部备注不应出现在工具输出里'))

  // A fresh, unmapped session: chat omits thread_id, backend creates one, and later tools reuse it.
  const sidNew = 'sess-chat-new'
  const agentNew = createAgent(sidNew, [])
  const execNew = { agent: agentNew }
  text = await chat.execute({ text: '新会话' }, execNew)
  chatRequest = backend.requests.filter((item) => item.method === 'POST' && item.path === '/api/chat').at(-1)
  assert.equal(chatRequest.body.thread_id, undefined, 'unmapped session omits thread_id so the Hub creates one')
  assert.equal(chatRequest.body.title, 'DSH 对话')
  assert.ok(text.includes('thr_chat_created'))
  const memResult = await mock.tools.get('galaxy_mem_save').execute({ gist: '记住新线程' }, execNew)
  assert.ok(memResult.startsWith('已记住 [mem_new]'))
  const memRequest = backend.requests.filter((item) => item.method === 'POST' && item.path === '/api/memory').at(-1)
  assert.equal(memRequest.body.thread_id, 'thr_chat_created', 'chat-created thread is mapped for later tools')
  // Explicit thread_id wins over the mapping.
  await mock.tools.get('galaxy_mem_save').execute({ gist: '指定线程', thread_id: 'thr_explicit' }, execNew)
  assert.equal(backend.requests.filter((item) => item.method === 'POST' && item.path === '/api/memory').at(-1).body.thread_id, 'thr_explicit')
})

// ---------------------------------------------------------------------------
// 8. Tools: state / context / world / actions
// ---------------------------------------------------------------------------

test('galaxy_state, galaxy_context, galaxy_world_look and galaxy_actions_recent map endpoints and render contract data', async () => {
  backend.requests.length = 0
  const { mock } = applyPlugin()
  const sessionId = 'sess-read-001'
  const agent = createAgent(sessionId, [userEvent(1, '看看状态')])
  await mock.listener('agent/pre-step')({ agent, messages: [], turn: 1, step: 1 }, async () => 'next')
  const exec = { agent }

  let text = await mock.tools.get('galaxy_state').execute({}, exec)
  assert.ok(text.includes('【Galaxy 状态】'))
  assert.ok(text.includes('Galaxy v0.1'))
  assert.ok(text.includes('待发 Outbox（1）'))
  assert.ok(text.includes('待确认人格提案（1）'))
  assert.ok(text.includes('说：你好'))
  assert.ok(text.includes('当前线程：'))
  assert.equal(backend.requests.filter((item) => item.method === 'GET' && item.path === '/api/state').length, 1)
  assert.equal(backend.requests.filter((item) => item.method === 'GET' && item.path === '/api/actions/self-state').at(-1).search, `?thread_id=${encodeURIComponent(threadIdFor(sessionId))}`)

  text = await mock.tools.get('galaxy_context').execute({ text: '预览一下', role: '电台主播', roleplay: true, ensure_thread: true, allow_cross_thread: true }, exec)
  assert.ok(text.includes('【上下文预览】'))
  assert.ok(text.includes('hash_ctx_1'))
  assert.ok(text.includes('段落（3）'))
  assert.ok(text.includes('记忆命中（1）'))
  assert.ok(text.includes('用户喜欢鱼'))
  assert.ok(text.includes('L4：想聊聊做饭'))
  assert.ok(text.includes('锅在厨房'))
  const contextRequest = backend.requests.filter((item) => item.method === 'POST' && item.path === '/api/context').at(-1)
  assert.equal(contextRequest.body.text, '预览一下')
  assert.equal(contextRequest.body.role, '电台主播')
  assert.equal(contextRequest.body.roleplay, true)
  assert.equal(contextRequest.body.ensure_thread, true)
  assert.equal(contextRequest.body.allow_cross_thread, true)
  assert.equal(contextRequest.body.thread_id, threadIdFor(sessionId))

  text = await mock.tools.get('galaxy_world_look').execute({}, exec)
  assert.ok(text.includes('【世界】'))
  assert.ok(text.includes('场景：房间'))
  assert.ok(text.includes('锅[pot]@kitchen'))
  assert.ok(text.includes('冰箱[fridge]@kitchen'))
  assert.ok(text.includes('鱼[fridge_fish_01]'))
  assert.ok(text.includes('最近观察'))
  assert.ok(text.includes('自我状态：'))

  text = await mock.tools.get('galaxy_actions_recent').execute({ limit: 5 }, exec)
  assert.ok(text.includes('【动作账本】'))
  assert.ok(text.includes('act_9'))
  assert.ok(text.includes('cook pot → executed'))
  assert.ok(text.includes('act_8'))
  const actionsRequest = backend.requests.filter((item) => item.method === 'GET' && item.path === '/api/actions').at(-1)
  assert.equal(actionsRequest.search, `?limit=5&thread_id=${encodeURIComponent(threadIdFor(sessionId))}`)
})

test('galaxy_world_act reports executed, simulated and failed domain results', async () => {
  backend.requests.length = 0
  const { mock } = applyPlugin()
  const sessionId = 'sess-world-act'
  const agent = createAgent(sessionId, [userEvent(1, '煮鱼')])
  await mock.listener('agent/pre-step')({ agent, messages: [], turn: 1, step: 1 }, async () => 'next')
  const exec = { agent }
  const act = mock.tools.get('galaxy_world_act')

  let text = await act.execute({ intent: 'cook', target: 'pot', params: { container: 'pot' } }, exec)
  assert.ok(text.includes('已执行：cook pot'))
  assert.ok(text.includes('观察：锅里煮着鱼'))
  assert.ok(text.includes('act_world_1'))
  let request = backend.requests.filter((item) => item.method === 'POST' && item.path === '/api/world/act').at(-1)
  assert.deepEqual(request.body, { intent: 'cook', target: 'pot', params: { container: 'pot' }, thread_id: threadIdFor(sessionId) })

  text = await act.execute({ intent: 'cook', target: 'pot', roleplay: true }, exec)
  assert.ok(text.includes('已执行'))
  assert.ok(text.includes('模拟/角色扮演，未改世界'))
  request = backend.requests.filter((item) => item.method === 'POST' && item.path === '/api/world/act').at(-1)
  assert.equal(request.body.roleplay, true)

  // Domain failure (HTTP 200, ok:false, status:failed): still recorded, never changes world.
  text = await act.execute({ intent: 'cook', target: 'missing' }, exec)
  assert.ok(text.startsWith('失败：cook missing 未执行'), `domain failure text: ${text}`)
  assert.ok(text.includes('object not found: missing'))
  assert.ok(text.includes('act_world_fail'))
  assert.ok(!text.includes('已执行'))

  // Missing required argument is handled without throwing.
  text = await act.execute({}, exec)
  assert.ok(text.startsWith('失败：'))
})

// ---------------------------------------------------------------------------
// 9. Tools: memory / outbox / local worker-facing endpoints (tool coverage)
// ---------------------------------------------------------------------------

test('memory, outbox tools forward contract bodies and render concise Chinese results', async () => {
  backend.requests.length = 0
  const { mock } = applyPlugin()
  const sessionId = 'sess-tools-001'
  const agent = createAgent(sessionId, [userEvent(1, '记住')])
  await mock.listener('agent/pre-step')({ agent, messages: [], turn: 1, step: 1 }, async () => 'next')
  const exec = { agent }

  let text = await mock.tools.get('galaxy_mem_save').execute({ gist: '用户喜欢清蒸鱼', detail: '少盐', kind: 'preference', cues: ['鱼', '晚饭'] }, exec)
  let request = backend.requests.filter((item) => item.method === 'POST' && item.path === '/api/memory').at(-1)
  assert.equal(request.body.gist, '用户喜欢清蒸鱼')
  assert.equal(request.body.detail, '少盐')
  assert.equal(request.body.kind, 'preference')
  assert.deepEqual(request.body.cues, ['鱼', '晚饭'])
  assert.equal(request.body.thread_id, threadIdFor(sessionId))
  assert.ok(text.includes('已记住 [mem_new]'))
  assert.ok(text.includes('用户喜欢清蒸鱼'))

  text = await mock.tools.get('galaxy_memory_search').execute({ query: '鱼', limit: 99, allow_cross_thread: true, allow_roleplay: true }, exec)
  request = backend.requests.filter((item) => item.method === 'POST' && item.path === '/api/memory/search').at(-1)
  assert.equal(request.body.query, '鱼')
  assert.equal(request.body.limit, 20, 'limit clamped to the documented 1-20 range')
  assert.equal(request.body.allow_cross_thread, true)
  assert.equal(request.body.allow_roleplay, true)
  assert.equal(request.body.thread_id, threadIdFor(sessionId))
  assert.ok(text.includes('【记忆检索】'))
  assert.ok(text.includes('[mem_001]'))
  assert.ok(text.includes('score=0.92'))
  assert.ok(text.includes('命中线索：鱼'))

  text = await mock.tools.get('galaxy_memory_search').execute({ query: '不存在' }, exec)
  assert.ok(text.includes('【记忆检索】'))
  // Empty result rendering is covered by the helper; ensure missing query is a graceful failure.
  text = await mock.tools.get('galaxy_memory_search').execute({}, exec)
  assert.ok(text.startsWith('失败：'))

  text = await mock.tools.get('galaxy_outbox_send').execute({ content: '记得吃饭', channel: 'wechat', to: 'alice', kind: 'proactive' }, exec)
  request = backend.requests.filter((item) => item.method === 'POST' && item.path === '/api/outbox').at(-1)
  assert.equal(request.body.content, '记得吃饭')
  assert.equal(request.body.channel, 'wechat')
  assert.equal(request.body.to, 'alice')
  assert.equal(request.body.kind, 'proactive')
  assert.equal(request.body.thread_id, threadIdFor(sessionId))
  assert.ok(text.includes('已加入 Outbox [out_new]'))
  assert.ok(text.includes('wechat→alice'))
  assert.ok(text.includes('尚未投递'))

  // Defaults: channel web, to user, kind reply.
  await mock.tools.get('galaxy_outbox_send').execute({ content: '默认目标' }, exec)
  request = backend.requests.filter((item) => item.method === 'POST' && item.path === '/api/outbox').at(-1)
  assert.equal(request.body.channel, 'web')
  assert.equal(request.body.to, 'user')
  assert.equal(request.body.kind, 'reply')
})

// ---------------------------------------------------------------------------
// 10. Tools: persona workflow
// ---------------------------------------------------------------------------

test('persona tools cover get/propose/confirm/update/promote with approval-aware descriptions and payloads', async () => {
  backend.requests.length = 0
  const { mock } = applyPlugin()
  const sessionId = 'sess-persona-001'
  const agent = createAgent(sessionId, [userEvent(1, '改人格')])
  await mock.listener('agent/pre-step')({ agent, messages: [], turn: 1, step: 1 }, async () => 'next')
  const exec = { agent }

  let text = await mock.tools.get('galaxy_persona_get').execute({ history_limit: 3, proposal_status: 'all', proposal_limit: 5 }, exec)
  let request = backend.requests.filter((item) => item.method === 'GET' && item.path === '/api/persona').at(-1)
  assert.equal(request.search, '?history_limit=3&proposal_status=all&proposal_limit=5')
  assert.ok(text.includes('【Galaxy 人格】'))
  assert.ok(text.includes('Galaxy v0.1'))
  assert.ok(text.includes('价值观：谨慎、务实、有温度'))
  assert.ok(text.includes('待确认提案（1）'))
  assert.ok(text.includes('prop_pending'))
  assert.ok(text.includes('长期写作搭档'))
  assert.ok(text.includes('人格历史'))
  assert.ok(text.includes('测试反馈'))

  text = await mock.tools.get('galaxy_persona_propose').execute({ group: 'core', field: 'identity', value: 'Galaxy v0.2', reason: '想改名', evidence: ['evt_1'], mode: 'reflection' }, exec)
  request = backend.requests.filter((item) => item.method === 'POST' && item.path === '/api/persona/propose').at(-1)
  assert.deepEqual(request.body, { group: 'core', field: 'identity', value: 'Galaxy v0.2', reason: '想改名', evidence: ['evt_1'], mode: 'reflection', thread_id: threadIdFor(sessionId) })
  assert.ok(text.includes('已提交人格提案 [prop_new]'))
  assert.ok(text.includes('Galaxy v0.1'))
  assert.ok(text.includes('Galaxy v0.2'))
  assert.ok(text.includes('等待用户明确确认'))

  // Confirm approved=true is a HARD GATE: the agent tool refuses, never calls the
  // backend, and tells the user to confirm in the Galaxy panel (core changes are a
  // human gesture; the backend also requires X-Galaxy-Admin, which tools never send).
  const confirmsBefore = backend.requests.filter((item) => item.method === 'POST' && item.path === '/api/persona/confirm').length
  text = await mock.tools.get('galaxy_persona_confirm').execute({ proposal_id: 'prop_pending', approved: true }, exec)
  assert.equal(backend.requests.filter((item) => item.method === 'POST' && item.path === '/api/persona/confirm').length, confirmsBefore,
    'agent confirm(approved:true) must not call the backend')
  assert.ok(text.includes('已拒绝'))
  assert.ok(text.includes('必须由用户在 Galaxy 面板'))
  assert.ok(text.includes('未调用后端'))
  assert.ok(!text.includes('已通过并生效'))
  // Even a role proposal cannot be approved by the agent tool.
  text = await mock.tools.get('galaxy_persona_confirm').execute({ proposal_id: 'prop_role', approved: true }, exec)
  assert.equal(backend.requests.filter((item) => item.method === 'POST' && item.path === '/api/persona/confirm').length, confirmsBefore)
  assert.ok(text.includes('已拒绝') && !text.includes('持久角色：新角色'))

  // Confirm approved=false -> rejected, no persona change (allowed; harmless).
  text = await mock.tools.get('galaxy_persona_confirm').execute({ proposal_id: 'prop_pending', approved: false }, exec)
  request = backend.requests.filter((item) => item.method === 'POST' && item.path === '/api/persona/confirm').at(-1)
  assert.equal(request.body.approved, false)
  assert.ok(text.includes('已驳回'))
  assert.ok(text.includes('未修改人格'))

  // Update non-core -> applied immediately.
  text = await mock.tools.get('galaxy_persona_update').execute({ group: 'temperament', field: 'mood', value: 0.3, mode: 'feedback', reason: '开心' }, exec)
  request = backend.requests.filter((item) => item.method === 'POST' && item.path === '/api/persona/update').at(-1)
  assert.equal(request.body.group, 'temperament')
  assert.equal(request.body.field, 'mood')
  assert.equal(request.body.value, 0.3)
  assert.equal(request.body.mode, 'feedback')
  assert.equal(request.body.thread_id, threadIdFor(sessionId))
  assert.ok(text.includes('已更新人格 temperament.mood'))
  assert.ok(text.includes('版本 v3'))

  // Update core without confirmed -> needs user confirmation, not applied.
  text = await mock.tools.get('galaxy_persona_update').execute({ group: 'core', field: 'identity', value: 'Galaxy v0.3' }, exec)
  request = backend.requests.filter((item) => item.method === 'POST' && item.path === '/api/persona/update').at(-1)
  assert.equal(request.body.confirmed, undefined)
  assert.ok(text.includes('需用户确认'))
  assert.ok(text.includes('面板') && text.includes('不能代确认'))

  // Update core with confirmed:true: the tool strips/ignores confirmed and cannot
  // force a core write; backend returns a pending proposal only.
  text = await mock.tools.get('galaxy_persona_update').execute({ group: 'core', field: 'identity', value: 'Galaxy v0.3', confirmed: true }, exec)
  request = backend.requests.filter((item) => item.method === 'POST' && item.path === '/api/persona/update').at(-1)
  assert.equal(request.body.confirmed, undefined, 'agent update must never forward confirmed:true')
  assert.ok(text.includes('需用户确认'))
  assert.ok(text.includes('面板'))
  assert.ok(!text.includes('已更新人格 core.identity'))

  // Promote role -> pending proposal only; text points the user to the panel.
  text = await mock.tools.get('galaxy_persona_promote_role').execute({ name: '长期写作搭档', detail: '陪我改稿', cue: '写作时', reason: '长期需要' }, exec)
  request = backend.requests.filter((item) => item.method === 'POST' && item.path === '/api/persona/promote-role').at(-1)
  assert.equal(request.body.name, '长期写作搭档')
  assert.equal(request.body.confirmed, undefined)
  assert.ok(text.includes('已创建长期角色提案'))
  assert.ok(text.includes('尚未生效'))
  assert.ok(text.includes('面板') && text.includes('不能代确认'))
  assert.ok(text.includes('prop_role_pending'))

  // Promote role with confirmed:true: the tool strips/ignores confirmed; still pending.
  text = await mock.tools.get('galaxy_persona_promote_role').execute({ name: '长期写作搭档', detail: '陪我改稿', confirmed: true }, exec)
  request = backend.requests.filter((item) => item.method === 'POST' && item.path === '/api/persona/promote-role').at(-1)
  assert.equal(request.body.confirmed, undefined, 'agent promote must never forward confirmed:true')
  assert.ok(text.includes('已创建长期角色提案') && text.includes('尚未生效'))
  assert.ok(!text.includes('长期角色已激活'))
})

// ---------------------------------------------------------------------------
// 10b. Concept-map projections: self_core / timeline / world_model / ext_world
// ---------------------------------------------------------------------------

test('concept-map tools render self_core, timeline, world_model and the ext_world hook', async () => {
  backend.requests.length = 0
  const { mock } = applyPlugin()
  const sessionId = 'sess-concept-001'
  const agent = createAgent(sessionId, [userEvent(1, '看看自我核心')])
  await mock.listener('agent/pre-step')({ agent, messages: [], turn: 1, step: 1 }, async () => 'next')
  const exec = { agent }
  const threadId = threadIdFor(sessionId)

  // galaxy_self_core ---------------------------------------------------------
  let text = await mock.tools.get('galaxy_self_core').execute({}, exec)
  assert.equal(backend.requests.filter((r) => r.method === 'GET' && r.path === '/api/self-core').length, 1)
  assert.ok(text.includes('【自我核心】'))
  assert.ok(text.includes('脑以思，忆以承，觉以应，识以知我'))
  for (const heading of ['【我】', '【忆】', '【脑】', '【觉】', '【L4 记忆入口】', '【识】', '【情绪】', '【价值观】', '【时间河】', '【世界模型】', '【脉】']) {
    assert.ok(text.includes(heading), `self_core output includes ${heading}`)
  }
  assert.ok(text.includes('回路：高功耗深思（high_power）'))
  assert.ok(text.includes('开放度 0.72') && text.includes('阶段 L4-deep'))
  assert.ok(text.includes('持续性 3') && text.includes('强度 0.68') && text.includes('容量 5'))
  assert.ok(text.includes('L3 2 / L4 2'))
  assert.ok(text.includes('活跃线索（3）'))
  assert.ok(text.includes('鱼（热度 0.91 / 命中 4 / 当前）'))
  assert.ok(text.includes('绑定记忆（2）'))
  assert.ok(text.includes('用户喜欢鱼 [mem_001]（强度 0.86 / 命中 3 / 线索 鱼、清蒸）'))
  assert.ok(text.includes('说明：L4 记忆入口'))
  assert.ok(text.includes('【L4 默契贴片】'))
  assert.ok(text.includes('模式：高功耗深思（high_power）'))
  assert.ok(text.includes('画面：「清蒸」的画面'))
  assert.ok(text.includes('感受：平静、熟悉；专注、有点想确认'))
  assert.ok(text.includes('联想：清蒸、鱼'))
  assert.ok(text.includes('说明：潜意识贴片：只贴画面/感受/联想，不是动机指令'))
  assert.ok(text.includes('自然接住/秒懂') && text.includes('可如实说明') && text.includes('对不上就忽略'))
  assert.ok(text.includes('活跃记忆 3 / 总 4'))
  assert.ok(text.includes('用户喜欢鱼'))
  assert.ok(text.includes('mem_001'))
  assert.ok(text.includes('长期写作搭档'))
  assert.ok(text.includes('注意较均衡'))
  assert.ok(text.includes('预测分支'))
  assert.ok(text.includes('POST /api/ext/world'))
  assert.ok(text.includes('反馈回路'))

  // galaxy_timeline ----------------------------------------------------------
  text = await mock.tools.get('galaxy_timeline').execute({ limit: 5, before_seq: 100 }, exec)
  let request = backend.requests.filter((r) => r.method === 'GET' && r.path === '/api/timeline').at(-1)
  assert.equal(request.search, `?limit=5&view=ai&thread_id=${encodeURIComponent(threadId)}&before_seq=100`)
  assert.ok(text.includes('【时间河】'))
  assert.ok(text.includes(threadId))
  assert.ok(text.includes('[user_said]'))
  assert.ok(text.includes('[executed]'))
  assert.ok(text.includes('[roleplay]'))
  assert.ok(text.includes('世界动作 cook:pot'))
  assert.ok(text.includes('action=act_9'))
  assert.ok(text.includes('判读规则'))
  assert.ok(text.includes('共 12 条'))
  // Explicit thread_id wins; limit is clamped to 100.
  await mock.tools.get('galaxy_timeline').execute({ thread_id: 'thr_explicit', limit: 500 }, exec)
  request = backend.requests.filter((r) => r.method === 'GET' && r.path === '/api/timeline').at(-1)
  assert.equal(request.search, '?limit=100&view=ai&thread_id=thr_explicit')

  // galaxy_world_model -------------------------------------------------------
  text = await mock.tools.get('galaxy_world_model').execute({}, exec)
  assert.equal(backend.requests.filter((r) => r.method === 'GET' && r.path === '/api/world/model').length, 1)
  assert.ok(text.includes('【世界模型】'))
  assert.ok(text.includes('已观察：对象 3；容器 2；观察记录 1'))
  assert.ok(text.includes('预测分支（3'))
  assert.ok(text.includes('cook → pot'))
  assert.ok(text.includes('条件不足'))
  assert.ok(text.includes('predicted'))
  assert.ok(text.includes('roleplay/simulated 不入现实'))
  assert.ok(text.includes('POST /api/ext/world'))
  assert.ok(text.includes('无内置 3D 渲染器'))
  assert.ok(text.includes('最近角色扮演动作'))

  // galaxy_ext_world ---------------------------------------------------------
  // observation -> world_observed event + observation row
  text = await mock.tools.get('galaxy_ext_world').execute({ kind: 'observation', source: '3d-room', text: '窗外下雨了', payload: { rain: true }, salience: 0.8 }, exec)
  request = backend.requests.filter((r) => r.method === 'POST' && r.path === '/api/ext/world').at(-1)
  assert.equal(request.body.kind, 'observation')
  assert.equal(request.body.source, '3d-room')
  assert.equal(request.body.text, '窗外下雨了')
  assert.deepEqual(request.body.payload, { rain: true })
  assert.equal(request.body.salience, 0.8)
  assert.equal(request.body.thread_id, threadId)
  assert.ok(text.includes('已接入外部世界（observation'))
  assert.ok(text.includes('obs_ext_1'))
  assert.ok(text.includes('外部观察只记录为 observed'))
  assert.ok(text.includes('无内置 3D 渲染器'))

  // action with executed:true -> adapter reports an externally executed action (report mode)
  text = await mock.tools.get('galaxy_ext_world').execute({ kind: 'action', intent: 'cook', target: 'pot', executed: true, effects: { pot: 'hot' }, observation: '外部灶台已点火' }, exec)
  request = backend.requests.filter((r) => r.method === 'POST' && r.path === '/api/ext/world').at(-1)
  assert.equal(request.body.kind, 'action')
  assert.equal(request.body.intent, 'cook')
  assert.equal(request.body.target, 'pot')
  assert.equal(request.body.executed, true)
  assert.deepEqual(request.body.effects, { pot: 'hot' })
  assert.equal(request.body.observation, '外部灶台已点火')
  assert.ok(text.includes('上报已执行（不改内置房间）'))
  assert.ok(text.includes('act_ext_report'))
  assert.ok(text.includes('external=true'))

  // action without executed -> built-in world executor
  text = await mock.tools.get('galaxy_ext_world').execute({ kind: 'action', intent: 'cook', target: 'pot' }, exec)
  request = backend.requests.filter((r) => r.method === 'POST' && r.path === '/api/ext/world').at(-1)
  assert.equal(request.body.executed, undefined)
  assert.ok(text.includes('经内置世界执行器'))
  assert.ok(text.includes('act_ext_exec'))

  // domain failure
  text = await mock.tools.get('galaxy_ext_world').execute({ kind: 'action', intent: 'cook', target: 'missing' }, exec)
  assert.ok(text.startsWith('失败：外部世界动作 cook missing 未完成'))
  assert.ok(text.includes('object not found: missing'))

  // argument validation happens before any HTTP request
  const before = backend.requests.length
  text = await mock.tools.get('galaxy_ext_world').execute({ kind: 'action' }, exec)
  assert.ok(text.startsWith('失败：'))
  assert.equal(backend.requests.length, before, 'missing intent for action fails before any request')
  text = await mock.tools.get('galaxy_ext_world').execute({ kind: 'bogus' }, exec)
  assert.ok(text.startsWith('失败：'))
  assert.equal(backend.requests.length, before, 'unknown kind fails before any request')
})

// ---------------------------------------------------------------------------
// 10c. L4 memory gate / overthinking circuit tool
// ---------------------------------------------------------------------------

test('galaxy_l4_gate returns mapped-thread gate state, bindings, cue heat and a no-record fallback', async () => {
  backend.requests.length = 0
  const { mock } = applyPlugin()
  const sessionId = 'sess-l4-gate-001'
  const agent = createAgent(sessionId, [userEvent(1, '还记得我喜欢吃鱼吗？')])
  await mock.listener('agent/pre-step')({ agent, messages: [], turn: 1, step: 1 }, async () => 'next')
  const exec = { agent }
  const threadId = threadIdFor(sessionId)
  const gateTool = mock.tools.get('galaxy_l4_gate')

  let text = await gateTool.execute({}, exec)
  let request = backend.requests.filter((r) => r.method === 'GET' && r.path === '/api/l4-gate').at(-1)
  assert.equal(request.search, `?thread_id=${encodeURIComponent(threadId)}`)
  assert.ok(text.startsWith('【L4 记忆入口 · 过思考回路】'))
  assert.ok(text.includes(`线程：${threadId}`))
  assert.ok(text.includes('回路：高功耗深思（high_power）'))
  assert.ok(text.includes('开放度 0.72'))
  assert.ok(text.includes('阶段 L4-deep'))
  assert.ok(text.includes('持续性 3'))
  assert.ok(text.includes('强度 0.68'))
  assert.ok(text.includes('容量 5'))
  assert.ok(text.includes('L3 2 / L4 2'))
  assert.ok(text.includes('绑定总数 2'))
  assert.ok(text.includes('影响权重 0.78'))
  assert.ok(text.includes('轮次 4'))
  assert.ok(text.includes('活跃线索（3）：鱼（热度 0.91 / 命中 4 / 当前）；清蒸（热度 0.73 / 命中 2 / 当前）；晚饭（热度 0.42 / 命中 1）'))
  assert.ok(text.includes('绑定记忆（2）：用户喜欢鱼 [mem_001]（强度 0.86 / 命中 3 / 线索 鱼、清蒸）；用户习惯晚饭吃鱼 [mem_002]（强度 0.61 / 命中 2 / 线索 鱼、晚饭）'))
  assert.ok(text.includes('理由：话题持续第 4 轮'))
  assert.ok(text.includes('说明：L4 记忆入口'))
  assert.ok(text.includes('记忆是背景影响，不是每句必引用'))
  assert.ok(text.includes('低功耗表层多数话只走表层，高功耗深思时才逐渐绑定 L4'))
  assert.ok(!text.includes('默契贴片'), 'galaxy_l4_gate stays gate-focused (no tacit block)')

  // Explicit thread_id overrides the mapped thread.
  text = await gateTool.execute({ thread_id: 'thr_explicit_gate' }, exec)
  request = backend.requests.filter((r) => r.method === 'GET' && r.path === '/api/l4-gate').at(-1)
  assert.equal(request.search, '?thread_id=thr_explicit_gate')
  assert.ok(text.includes('线程：thr_explicit_gate'))

  // No gate record yet: still renders a clear empty state + note.
  text = await gateTool.execute({ thread_id: 'thr_no_gate' }, exec)
  assert.ok(text.includes('【L4 记忆入口 · 过思考回路】'))
  assert.ok(text.includes('线程：thr_no_gate'))
  assert.ok(text.includes('状态：暂无 L4 门控记录'))
  assert.ok(text.includes('还没有 L4 门控记录'))
  assert.ok(text.includes('记忆是背景影响，不是每句必引用'))

  // An unmapped session omits thread_id (the Hub returns the latest gate record).
  const fresh = await gateTool.execute({}, {})
  request = backend.requests.filter((r) => r.method === 'GET' && r.path === '/api/l4-gate').at(-1)
  assert.equal(request.search, '')
  assert.ok(fresh.includes('【L4 记忆入口 · 过思考回路】'))
  assert.ok(fresh.includes('回路：高功耗深思（high_power）'))
})

// ---------------------------------------------------------------------------
// 10d. Phone-gated external messages: galaxy_phone_inbox / world_look / world_act
// ---------------------------------------------------------------------------

test('galaxy_phone_inbox AI view and world_look enforce phone gating for external messages', async () => {
  backend.requests.length = 0
  const { mock } = applyPlugin()
  try {
    const sessionId = 'sess-phone-001'
    const agent = createAgent(sessionId, [userEvent(1, '手机放哪了？')])
    const exec = { agent }
    const mapped = threadIdFor(sessionId)
    const inbox = mock.tools.get('galaxy_phone_inbox')
    const worldLook = mock.tools.get('galaxy_world_look')
    const worldAct = mock.tools.get('galaxy_world_act')

    // 1) Not held: world_look masks content AND count; explains the gate.
    let text = await worldLook.execute({}, exec)
    assert.ok(text.includes('手机：位置 desk（未拿在手上）'))
    assert.ok(text.includes('未拿手机时 AI 看不到消息内容/数量'))
    assert.ok(!text.includes('排队待处理'), 'must not leak pending count while not held')
    assert.ok(!text.includes('在吗？晚上一起吃饭'))
    assert.ok(!text.includes('群通知：明天开会'))
    assert.ok(text.includes('手机门控：') && text.includes('take phone'))

    // 2) Not held: galaxy_phone_inbox uses the AI view (?view=ai); no content/counts.
    text = await inbox.execute({ thread_id: 'thr_qq_abc', limit: 10 }, exec)
    let request = backend.requests.filter((r) => r.method === 'GET' && r.path === '/api/phone').at(-1)
    assert.equal(request.search, '?limit=10&view=ai&thread_id=thr_qq_abc')
    assert.ok(text.startsWith('【手机与外部消息】'))
    assert.ok(text.includes('手机：位置 desk（未拿在手上）'))
    assert.ok(text.includes('AI 视图不返回任何外部消息内容/数量'))
    assert.ok(!text.includes('在吗？晚上一起吃饭') && !text.includes('群通知：明天开会'))
    assert.ok(!text.includes('pmsg_001') && !text.includes('Alice'))
    assert.ok(!text.includes('未读 1') && !text.includes('待处理 1') && !text.includes('待回复 1'))
    assert.ok(!text.includes('收件箱观察视图'), 'AI view must not claim an observer view')
    assert.ok(text.includes('take phone') && text.includes('phone_look'))
    assert.ok(!text.includes('收件箱为空'), 'masked view must not claim the inbox is empty')

    // 2b) Not held: self_core hides the phone pulse module (no activity/count leak).
    let scText = await mock.tools.get('galaxy_self_core').execute({}, exec)
    assert.ok(!scText.includes('手机 / 外部消息(2)'), 'phone pulse count must be hidden while phone is not held')
    assert.ok(!scText.includes('phone(2)'), 'phone pulse count must be hidden while phone is not held')
    assert.ok(scText.includes('【脉】'))

    // 3) Not held + explicit empty thread: still masked, no global fallback.
    const beforeEmpty = backend.requests.filter((r) => r.method === 'GET' && r.path === '/api/phone').length
    text = await inbox.execute({ thread_id: 'thr_none', limit: 5 }, exec)
    assert.equal(backend.requests.filter((r) => r.method === 'GET' && r.path === '/api/phone').length, beforeEmpty + 1)
    assert.ok(text.includes('未拿在手上') && !text.includes('收件箱为空'))

    // 4) Not held + mapped DSH thread: masked; no fallback request to global inbox.
    await mock.listener('agent/pre-step')({ agent, messages: [], turn: 1, step: 1 }, async () => 'next')
    const beforeMapped = backend.requests.filter((r) => r.method === 'GET' && r.path === '/api/phone').length
    text = await inbox.execute({ limit: 20 }, exec)
    const maskedReqs = backend.requests.filter((r) => r.method === 'GET' && r.path === '/api/phone').slice(beforeMapped)
    assert.equal(maskedReqs.length, 1, 'not held: no global fallback')
    assert.equal(maskedReqs[0].search, `?limit=20&view=ai&thread_id=${encodeURIComponent(mapped)}`)
    assert.ok(!text.includes('pmsg_001') && !text.includes('在吗？晚上一起吃饭'))

    // 5) phone_look / phone_reply fail while the phone is not held.
    text = await worldAct.execute({ intent: 'phone_look', target: 'phone' }, exec)
    assert.ok(text.startsWith('失败：phone_look phone 未执行——phone is not held; take the phone first'), text)
    text = await worldAct.execute({ intent: 'phone_reply', target: 'phone', params: { content: '好呀' } }, exec)
    assert.ok(text.startsWith('失败：phone_reply phone 未执行——phone is not held; take the phone first'), text)

    // 6) take phone delivers queued messages; world_look now shows the inbox.
    text = await worldAct.execute({ intent: 'take', target: 'phone' }, exec)
    let actRequest = backend.requests.filter((r) => r.method === 'POST' && r.path === '/api/world/act').at(-1)
    assert.deepEqual(actRequest.body, { intent: 'take', target: 'phone', thread_id: mapped })
    assert.ok(text.includes('已执行：take phone'))
    assert.ok(text.includes('拿到了手机，屏幕亮起：有 1 条新消息'))
    assert.ok(text.includes('message_ids') && text.includes('pmsg_001'))
    assert.ok(text.includes('act_take_phone'))
    text = await worldLook.execute({}, exec)
    assert.ok(text.includes('手机：位置 held（在手上）'))
    assert.ok(text.includes('手机消息（最新在前）'))
    assert.ok(text.includes('[pmsg_001] qq·Alice（message；delivered）：在吗？晚上一起吃饭'))
    assert.ok(text.includes('[pmsg_002] wechat·Bob（notification；delivered）：群通知：明天开会'))
    assert.ok(text.includes('手机门控：回复外部消息用 phone_reply'))
    // Held: the phone pulse module becomes visible to AI-facing self_core again.
    scText = await mock.tools.get('galaxy_self_core').execute({}, exec)
    assert.ok(scText.includes('phone(2)'), 'phone pulse count should be visible while the phone is held')

    // 7) Held: AI inbox shows full content; mapped thread with no messages falls back to global inbox (2 requests).
    text = await inbox.execute({ thread_id: 'thr_qq_abc', limit: 10 }, exec)
    request = backend.requests.filter((r) => r.method === 'GET' && r.path === '/api/phone').at(-1)
    assert.equal(request.search, '?limit=10&view=ai&thread_id=thr_qq_abc')
    assert.ok(text.includes('手机：位置 held（在手上）'))
    assert.ok(text.includes('屏幕 on'))
    assert.ok(text.includes('[pmsg_001] qq·Alice（message；delivered'))
    const beforeHeld = backend.requests.filter((r) => r.method === 'GET' && r.path === '/api/phone').length
    text = await inbox.execute({ limit: 20 }, exec)
    const heldReqs = backend.requests.filter((r) => r.method === 'GET' && r.path === '/api/phone').slice(beforeHeld)
    assert.equal(heldReqs.length, 2, 'held + mapped empty thread retries without thread_id')
    assert.equal(heldReqs[0].search, `?limit=20&view=ai&thread_id=${encodeURIComponent(mapped)}`)
    assert.equal(heldReqs[1].search, '?limit=20&view=ai')
    assert.ok(text.includes(`当前会话线程 ${mapped} 没有手机消息，已展示全局手机收件箱`))
    assert.ok(text.includes('[pmsg_001]') && text.includes('[pmsg_002]') && text.includes('[pmsg_003]'))
    assert.ok(text.includes('[pmsg_002] wechat·Bob（notification；delivered；delivered='))
    assert.ok(text.includes('[pmsg_003] bilibili·Carol（message；replied；reply_outbox=out_reply_1；replied='))

    // 8) Held pre-step phone block includes messages + reply guidance.
    const session2 = 'sess-phone-held'
    const agent2 = createAgent(session2, [])
    const next = await mock.listener('agent/pre-step')({
      agent: agent2,
      messages: [{ role: 'user', content: [{ type: 'text', text: '看看手机消息' }], source: { kind: 'user' } }],
      turn: 1, step: 1,
    }, async () => 'next')
    assert.equal(next, 'next')
    const block = sectionFrom(mock).text({ agent: agent2 })
    assert.ok(block.includes('【手机与外部消息】'))
    assert.ok(block.includes('手机在手上'))
    assert.ok(block.includes('在吗？晚上一起吃饭'))
    assert.ok(block.includes('phone_reply') && block.includes('outbox'))
    assert.ok(block.includes('手机放回桌上后，新到的外部消息重新排队'))
    assert.ok(block.length <= 2600, `held phone block length ${block.length} <= 2600`)

    // 9) phone_look succeeds; phone_reply queues an Outbox reply; states update.
    text = await worldAct.execute({ intent: 'phone_look', target: 'phone' }, exec)
    assert.ok(text.includes('已执行：phone_look phone'))
    assert.ok(text.includes('手机屏幕亮起：有 2 条外部消息待处理'))
    text = await worldAct.execute({ intent: 'phone_reply', target: 'phone', params: { content: '好呀，晚上见', message_id: 'pmsg_001' } }, exec)
    actRequest = backend.requests.filter((r) => r.method === 'POST' && r.path === '/api/world/act').at(-1)
    assert.deepEqual(actRequest.body, { intent: 'phone_reply', target: 'phone', params: { content: '好呀，晚上见', message_id: 'pmsg_001' }, thread_id: mapped })
    assert.ok(text.includes('已执行：phone_reply phone'))
    assert.ok(text.includes('在手机上回复 qq Alice：好呀，晚上见'))
    assert.ok(text.includes('reply_queued') && text.includes('out_reply_1'))
    assert.ok(text.includes('act_phone_reply'))
    text = await worldLook.execute({}, exec)
    assert.ok(text.includes('[pmsg_001] qq·Alice（message；replied）：在吗？晚上一起吃饭；reply_outbox=out_reply_1'))
    text = await inbox.execute({ status: 'replied' }, exec)
    request = backend.requests.filter((r) => r.method === 'GET' && r.path === '/api/phone').at(-1)
    assert.equal(request.search, '?limit=50&view=ai&status=replied')
    assert.ok(text.includes('[pmsg_001] qq·Alice（message；replied；reply_outbox=out_reply_1'))
    assert.ok(text.includes('replied='))

    // 10) put phone back on desk -> world_look and AI inbox mask content/count again.
    text = await worldAct.execute({ intent: 'put', target: 'phone', params: { container: 'desk' } }, exec)
    actRequest = backend.requests.filter((r) => r.method === 'POST' && r.path === '/api/world/act').at(-1)
    assert.deepEqual(actRequest.body, { intent: 'put', target: 'phone', params: { container: 'desk' }, thread_id: mapped })
    assert.ok(text.includes('已执行：put phone'))
    assert.ok(text.includes('把手机放回了书桌'))
    text = await worldLook.execute({}, exec)
    assert.ok(text.includes('手机：位置 desk（未拿在手上）'))
    assert.ok(!text.includes('在吗？晚上一起吃饭'), 'content is masked again after putting the phone down')
    assert.ok(!text.includes('排队待处理'), 'count is masked again after putting the phone down')
    text = await inbox.execute({ limit: 10 }, exec)
    assert.ok(text.includes('AI 视图不返回任何外部消息内容/数量'))
    assert.ok(!text.includes('在吗？晚上一起吃饭') && !text.includes('pmsg_001'))
  } finally {
    backend.resetPhone?.()
  }
})

// ---------------------------------------------------------------------------
// 10e. Layered consciousness / maintenance mode
// ---------------------------------------------------------------------------

test('layered mode exposes only mind-turn + read-only tools; prompt has surroundings and layered contract', async () => {
  backend.requests.length = 0
  const { mock, dispose } = applyPlugin({ layered: true })
  try {
    // Agent (consciousness) gets no action/phone/world/persona-write tools.
    const names = [...mock.tools.keys()].sort()
    assert.deepEqual(names, [...LAYERED_TOOLS].sort())
    for (const forbidden of ['galaxy_chat', 'galaxy_world_act', 'galaxy_world_look', 'galaxy_outbox_send',
      'galaxy_mem_save', 'galaxy_persona_confirm', 'galaxy_persona_update', 'galaxy_persona_promote_role',
      'galaxy_ext_world', 'galaxy_phone_inbox_raw']) {
      assert.ok(!names.includes(forbidden), `layered mode must not expose ${forbidden}`)
    }
    const sessionId = 'sess-layered-001'
    const agent = createAgent(sessionId, [userEvent(1, '帮我看看现在该做什么')])
    const exec = { agent }

    // pre-step passes layered:true and prepares a prompt block with surroundings +
    // layered contract (no legacy 工具契约; mind-turn is the only action channel).
    await mock.listener('agent/pre-step')({ agent, messages: [], turn: 1, step: 1 }, async () => 'next')
    const prepReq = backend.requests.filter((r) => r.method === 'POST' && r.path === '/api/dsh/prepare').at(-1)
    assert.equal(prepReq.body.layered, true)
    const section = sectionFrom(mock).text({ agent })
    assert.ok(section.includes('【周围环境】'), 'surroundings prompt block')
    assert.ok(section.includes('固定：') && section.includes('动态：'), 'fixed + dynamic surroundings')
    assert.ok(section.includes('手机=') && section.includes('门='), 'body/phone state in surroundings')
    assert.ok(section.includes('时间：2026-12-21 22:30'), 'in-world clock in surroundings')
    assert.ok(section.includes('天气：北京：晴'), 'synced weather in surroundings')
    assert.ok(section.includes('睡眠：还没睡过'), 'sleep state in surroundings')
    assert.ok(section.includes('今天：看手机 1 次'), 'today log in surroundings')
    assert.ok(section.includes('【分层意识/维护层契约】'), 'layered contract block')
    assert.ok(section.includes('galaxy_mind_turn'), 'layered contract points at mind-turn')
    assert.ok(!section.includes('【工具契约】'), 'legacy tool contract must not be used in layered mode')
    assert.ok(section.length <= 2600, `layered prompt block ${section.length} <= 2600`)

    // galaxy_mind_turn: one call runs consciousness 想/做 → maintenance world update.
    let text = await mock.tools.get('galaxy_mind_turn').execute({ text: '帮我看看现在该做什么' }, exec)
    let req = backend.requests.filter((r) => r.method === 'POST' && r.path === '/api/chat').at(-1)
    assert.equal(req.body.layered, true)
    assert.equal(req.body.text, '帮我看看现在该做什么')
    assert.equal(req.body.thread_id, threadIdFor(sessionId))
    assert.ok(text.includes('【想】') && text.includes('我想先看看周围'))
    assert.ok(text.includes('【做】看看四周'))
    assert.ok(text.includes('【世界变化】') && text.includes('环顾四周'))
    assert.ok(text.includes('【时间】2026-12-21 22:30'))
    assert.ok(text.includes('【天气】北京：晴'))
    assert.ok(text.includes('【周围环境】') && text.includes('家·房间'))
    assert.ok(text.includes('【回应】我先看看周围。'))
    assert.ok(text.includes('【维护层执行】look'))

    // Sleep → maintenance standby loop wakes early because of thunder (weather
    // synced) → next turn surfaces sleep record, wake reason, evidential event.
    text = await mock.tools.get('galaxy_mind_turn').execute({ text: '困了，睡到天亮吧' }, exec)
    assert.ok(text.includes('【想】困了，先睡吧') && text.includes('【做】睡觉'))
    assert.ok(text.includes('【世界变化】') && text.includes('雷') && text.includes('吵醒'))
    assert.ok(text.includes('【睡眠待机】2026-12-21 22:30 → 2026-12-21 23:45（被雷声吵醒，提前醒来，还在床上；睡了 75 分钟）'))
    assert.ok(text.includes('夜间事件：thunder(1)'))
    assert.ok(text.includes('【时间】2026-12-21 23:45'))
    assert.ok(text.includes('【天气】北京：雷阵雨'))
    assert.ok(text.includes('【周围环境】') && text.includes('家·卧室'))
    assert.ok(!text.includes('【维护层拦截】'), 'standby wake is not a blocked turn')

    // At the door → 睡觉: maintenance blocks; the tool surfaces the scene description
    // and missing steps instead of pretending sleep succeeded.
    text = await mock.tools.get('galaxy_mind_turn').execute({ text: '我要睡觉了，晚安' }, exec)
    req = backend.requests.filter((r) => r.method === 'POST' && r.path === '/api/chat').at(-1)
    assert.equal(req.body.layered, true)
    assert.ok(text.includes('【维护层拦截】'))
    assert.ok(text.includes('还没换鞋、洗脸刷牙'))
    assert.ok(text.includes('缺少步骤：换鞋、洗脸、刷牙、走到卧室床边'))
    assert.ok(text.includes('环境未改变') || text.includes('不能直接躺下睡觉'))
    assert.ok(!text.includes('【世界变化】'), 'blocked turn has no successful world update')

    // galaxy_environment: read-only surroundings projection.
    text = await mock.tools.get('galaxy_environment').execute({}, exec)
    assert.ok(text.startsWith('【周围环境】'))
    assert.ok(text.includes('当前时间：2026-12-21 22:30（周一，晚上；第 1 天）'))
    assert.ok(text.includes('今日天气：北京：晴'))
    assert.ok(text.includes('睡眠：还没睡过'))
    assert.ok(text.includes('今天：看手机 1 次、走动 2 次'))
    assert.ok(text.includes('位置：家·房间'))
    assert.ok(text.includes('固定：家：玄关'))
    assert.ok(text.includes('固定锚点：') && text.includes('门@door'))
    assert.ok(text.includes('动态：鞋=没穿') && text.includes('门=关着'))
    assert.ok(text.includes('手机：不在手上') && text.includes('主屏') === false || text.includes('未拿在手上'))
    assert.ok(text.includes('附近道具：'))
  } finally {
    dispose()
  }
})

test('default mode keeps legacy 21 tools and still adds surroundings to the prompt', async () => {
  backend.requests.length = 0
  const { mock, dispose } = applyPlugin()
  try {
    assert.equal(mock.tools.size, EXPECTED_TOOLS.length)
    assert.ok(mock.tools.has('galaxy_world_act'))
    assert.ok(mock.tools.has('galaxy_environment'))
    assert.ok(!mock.tools.has('galaxy_mind_turn'))
    const sessionId = 'sess-legacy-surroundings'
    const agent = createAgent(sessionId, [userEvent(1, '看看周围')])
    await mock.listener('agent/pre-step')({ agent, messages: [], turn: 1, step: 1 }, async () => 'next')
    const prepReq = backend.requests.filter((r) => r.method === 'POST' && r.path === '/api/dsh/prepare').at(-1)
    assert.equal(prepReq.body.layered, false)
    const section = sectionFrom(mock).text({ agent })
    assert.ok(section.includes('【周围环境】'))
    assert.ok(section.includes('时间：2026-12-21 22:30') && section.includes('天气：北京：晴'))
    assert.ok(section.includes('【工具契约】'))
    assert.ok(!section.includes('【分层意识/维护层契约】'))
    assert.ok(section.length <= 2600, `legacy prompt block ${section.length} <= 2600`)
  } finally {
    dispose()
  }
})

// ---------------------------------------------------------------------------
// 11. Dead backend: all tools degrade gracefully, pre-step/observe never throw
// ---------------------------------------------------------------------------

test('all tools, pre-step and observe degrade gracefully when the backend is down', async () => {
  const dead = await closedPortUrl()
  const { mock, dispose } = applyAgainst(dead.url, { autoStart: false })
  try {
    const sessionId = 'sess-dead-backend'
    const agent = createAgent(sessionId, [userEvent(1, '后端挂了')])
    let nextCalls = 0
    const result = await mock.listener('agent/pre-step')({ agent, messages: [], turn: 1, step: 1 }, async () => { nextCalls += 1; return 'next' })
    assert.equal(result, 'next')
    assert.equal(nextCalls, 1)
    assert.equal(sectionFrom(mock).text({ agent }), '', 'no cached prepare -> empty prompt section')

    for (const name of EXPECTED_TOOLS) {
      const tool = mock.tools.get(name)
      const output = await tool.execute(MINIMAL_TOOL_ARGS[name] || {}, { agent })
      assert.equal(typeof output, 'string', `${name} returns a string`)
      assert.ok(output.startsWith('失败：'), `${name} should return 失败：..., got: ${output.slice(0, 100)}`)
    }

    // Observe is fire-and-forget: emitting must not throw even though the backend is down.
    assert.doesNotThrow(() => {
      mock.listener('assistant/message')({ session: { id: sessionId }, event: { seq: 3, type: 'assistant/message', data: { message: { role: 'assistant', content: [{ type: 'text', text: '回复' }] } } } })
      mock.listener('session/event')({ id: sessionId }, { seq: 3, type: 'assistant/message', data: { content: [{ type: 'text', text: '回复' }] } })
    })
    await delay(250)
    const logText = mock.logs.map((item) => item.text).join('\n')
    assert.match(logText, /回复写回失败|prepare 未完成/, 'failures are logged (throttled), not thrown')
  } finally {
    dispose()
  }
})

// ---------------------------------------------------------------------------
// 12. autoStart behavior without requiring a real backend
// ---------------------------------------------------------------------------

test('autoStart without a binary and with a failing spawn never crashes the host', async () => {
  const dead = await closedPortUrl()
  const tmpDir = await fsp.mkdtemp(path.join(os.tmpdir(), 'galaxy-person-auto-'))
  try {
    // A) Explicit binaryPath that does not exist: no spawn, fast failure, clear log.
    const missingBinary = path.join(tmpDir, 'no-such-galaxy-person.exe')
    const first = applyAgainst(dead.url, { autoStart: true, binaryPath: missingBinary })
    const firstLogs = await waitFor(() => {
      const text = first.mock.logs.map((item) => item.text).join('\n')
      return text.includes('未找到可执行文件') ? text : null
    }, 2500)
    assert.ok(firstLogs, `expected a missing-binary autoStart log, got: ${first.mock.logs.map((i) => i.text).join(' | ')}`)
    assert.ok(firstLogs.includes(missingBinary))
    // With the backend down and no prepare cache, pre-step + a tool still complete.
    const agent = createAgent('sess-autostart-a', [userEvent(1, '在吗')])
    let nextCalls = 0
    await first.mock.listener('agent/pre-step')({ agent, messages: [], turn: 1, step: 1 }, async () => { nextCalls += 1; return 'next' })
    assert.equal(nextCalls, 1)
    const failed = await first.mock.tools.get('galaxy_state').execute({}, { agent })
    assert.ok(failed.startsWith('失败：'))
    first.dispose()

    // B) Spawn path with a real executable that is not the Hub (node.exe exits
    // immediately on --home/--port). This exercises spawn, exit handling and
    // argument construction without ever starting a real backend process.
    const second = applyAgainst(dead.url, { autoStart: true, binaryPath: process.execPath })
    const spawnLog = await waitFor(() => second.mock.logs.map((item) => item.text).find((text) => text.includes('自动启动后端')), 2500)
    assert.ok(spawnLog, 'expected the spawn attempt to be logged')
    assert.match(spawnLog, /--port\s+\d+/, 'port from backendUrl is passed')
    assert.ok(spawnLog.includes(`--port ${dead.port}`), `spawn log should contain --port ${dead.port}: ${spawnLog}`)
    assert.match(spawnLog, /--home\s+\S+/, 'a home directory is always passed to auto-started backends')
    assert.ok(spawnLog.includes('.galaxy-person'), `default auto-start home should be workspace-local: ${spawnLog}`)
    assert.ok(!spawnLog.includes('--host'), 'default loopback host does not need --host')
    const spawnDone = await waitFor(() => second.mock.logs.map((item) => item.text).find((text) => text.includes('自动启动未就绪')), 3000)
    assert.ok(spawnDone, 'an immediately exiting process resolves to a clean auto-start failure')
    // The host still works after the failed spawn.
    const output = await second.mock.tools.get('galaxy_state').execute({}, {})
    assert.ok(output.startsWith('失败：'))
    second.dispose()
  } finally {
    await fsp.rm(tmpDir, { recursive: true, force: true })
  }
})

test('GALAXY_PERSON_HOME overrides the auto-start --home argument', async () => {
  const dead = await closedPortUrl()
  const home = path.join(os.tmpdir(), `galaxy-home-override-${Date.now()}`)
  await withEnv({ GALAXY_PERSON_HOME: home }, async () => {
    const { mock, dispose } = applyAgainst(dead.url, { autoStart: true, binaryPath: process.execPath })
    try {
      const spawnLog = await waitFor(() => mock.logs.map((item) => item.text).find((text) => text.includes('自动启动后端')), 2500)
      assert.ok(spawnLog)
      assert.ok(spawnLog.includes(`--home ${home}`), `GALAXY_PERSON_HOME should be passed as --home: ${spawnLog}`)
      await waitFor(() => mock.logs.map((item) => item.text).find((text) => text.includes('自动启动未就绪')), 3000)
    } finally {
      dispose()
    }
  })()
})

// ---------------------------------------------------------------------------
// 13. Environment overrides
// ---------------------------------------------------------------------------

test('GALAXY_PERSON_BACKEND and GALAXY_PLUGIN_API_KEY override the row config', async () => {
  backend.requests.length = 0
  const dead = await closedPortUrl()
  await withEnv({ GALAXY_PERSON_BACKEND: backend.url, GALAXY_PLUGIN_API_KEY: 'env-key-42' }, async () => {
    const { mock, dispose } = applyAgainst(dead.url, { backendUrl: dead.url, autoStart: false })
    try {
      const output = await mock.tools.get('galaxy_state').execute({}, {})
      assert.ok(output.startsWith('【Galaxy 状态】'), `env backend should be used, got: ${output.slice(0, 80)}`)
      const request = backend.requests.filter((item) => item.method === 'GET' && item.path === '/api/state').at(-1)
      assert.ok(request, 'request should reach the env-configured backend')
      assert.equal(request.headers['x-galaxy-key'], 'env-key-42')
    } finally {
      dispose()
    }
  })()
})

// ---------------------------------------------------------------------------
// 14. client.js: module loader, slots, static safety checks
// ---------------------------------------------------------------------------

test('client.js loads through mock __ModuleLoader__, requires only react, and registers sidebar + main slots', async () => {
  const source = await fsp.readFile(CLIENT_FILE, 'utf8')
  assert.ok(!/^\s*import\s/m.test(source), 'client.js must not use import')
  assert.ok(!/^\s*export\s/m.test(source), 'client.js must not use export')
  assert.ok(!source.includes('dangerouslySetInnerHTML'), 'no dangerouslySetInnerHTML')
  assert.ok(!source.includes('innerHTML'), 'no innerHTML')
  assert.ok(!source.includes('document.body'), 'must not append to document.body')
  assert.ok(!source.includes('eval('), 'no eval')
  assert.ok(!source.includes('@deepseek-ai/'), 'no direct Harness Client package imports')
  assert.ok(source.includes('window.__ModuleLoader__.load({'))
  assert.ok(source.includes("id: 'dsh-galaxy-person'"))
  assert.ok(source.includes("require('react')"))

  // API fallback + theme tokens + required panel sections.
  assert.ok(source.includes("const PROXY_ROOT = '/api/galaxy'"))
  assert.ok(source.includes("const DIRECT_BASE = 'http://127.0.0.1:18083'"))
  assert.ok(source.includes("`${DIRECT_BASE}/health`"))
  assert.ok(source.includes("`${DIRECT_BASE}/api/${clean}`"))
  const tokenMatches = new Set(source.match(/--dsw-alias-[a-z0-9-]+/g) || [])
  assert.ok(tokenMatches.size >= 10, `expected host theme tokens, found ${tokenMatches.size}`)
  assert.ok(tokenMatches.has('--dsw-alias-label-primary'))
  assert.ok(tokenMatches.has('--dsw-alias-state-error-primary'))
  assert.ok(tokenMatches.has('--dsw-alias-state-success-primary'))
  assert.ok(source.includes('.galaxy-person{'), 'CSS scoped under .galaxy-person')
  assert.doesNotMatch(source, /#[0-9a-fA-F]{3,8}\b/, 'no literal hex colors in JS/CSS')
  for (const label of EXPECTED_TABS) {
    assert.ok(source.includes(`label: '${label}'`), `tab label ${label}`)
  }
  for (const marker of ['Galaxy 人格中枢', 'promote-role', 'rollback', 'memory/search', 'local/worker', 'persona/confirm', 'outbox', 'deliver']) {
    assert.ok(source.includes(marker), `panel should implement ${marker}`)
  }
  for (const marker of ['自我核心', 'self-core', 'timeline', 'world/model', 'extensions', 'ext/world', '无内置 3D 渲染器', '时间河', '世界模型', '忆·脑·觉·识·我']) {
    assert.ok(source.includes(marker), `self-core panel should include ${marker}`)
  }
  for (const marker of ['L4 记忆入口', '过思考回路', '高功耗深思', '低功耗表层', 'l4-gate', '绑定记忆', '活跃线索热度', 'via_cues']) {
    assert.ok(source.includes(marker), `L4 gate panel should include ${marker}`)
  }
  for (const marker of ['手机与外部消息', '手机门控', 'take phone', 'phone_look', 'phone_reply', '拿手机（take phone）', '看手机（phone_look）', '放回书桌（put phone）', '排队/未读', '已送达待回复', '已回复', 'reply_outbox=', '收件箱']) {
    assert.ok(source.includes(marker), `phone panel should include ${marker}`)
  }
  for (const marker of ['默契贴片', '潜意识贴片', '画面 ·', '感受 ·', '联想 ·', '不是动机指令', '可如实说明', '自然接住/秒懂']) {
    assert.ok(source.includes(marker), `tacit panel should include ${marker}`)
  }
  for (const marker of ['周围环境（维护层）', '固定位置 + 动态变化', '固定环境', '手机屏幕', 'api(\'environment\')',
    '当前时间', '今日天气', '睡眠', '今天', 'envTime', 'envWeather', 'envSleep', 'envToday']) {
    assert.ok(source.includes(marker), `surroundings panel should include ${marker}`)
  }
  assert.ok(source.includes('approved'), 'confirm/reject API payloads')
  assert.ok(source.includes('approved: false') || source.includes('approved: true') || source.includes('{ proposal_id: id, approved }'))
  assert.ok(source.includes('/api/galaxy'), 'proxy API base referenced')

  // Execute the client module factory in a sandboxed function with a mock loader.
  let loaded = null
  const windowStub = {
    __ModuleLoader__: { load(definition) { loaded = definition } },
    localStorage: { getItem: () => null, setItem() {}, removeItem() {} },
  }
  const loadClient = new Function('window', source)
  loadClient(windowStub)
  assert.ok(loaded, 'ModuleLoader.load should be called')
  assert.equal(loaded.id, 'dsh-galaxy-person')
  assert.equal(typeof loaded.factory, 'function')

  const requireCalls = []
  const ReactStub = {
    Fragment: Symbol('Fragment'),
    createElement: (...args) => ({ __vnode: true, type: args[0], props: args[1] || {}, children: args.slice(2) }),
    useState: (initial) => [typeof initial === 'function' ? initial() : initial, () => {}],
    useEffect: () => {},
    useMemo: (factory) => factory(),
    useRef: (initial) => ({ current: initial }),
    useCallback: (fn) => fn,
  }
  const plugin = loaded.factory((name) => {
    requireCalls.push(name)
    if (name !== 'react') throw new Error(`unexpected module request: ${name}`)
    return ReactStub
  })
  assert.deepEqual(requireCalls, ['react'], 'only react is required from the host module table')
  assert.deepEqual(plugin.inject, ['slots'])
  assert.equal(typeof plugin.apply, 'function')

  const injected = []
  const registrations = []
  const slotsCtx = {
    slots: {
      inject(ownerKey, callback) {
        injected.push(ownerKey)
        const result = callback()
        return typeof result === 'function' ? result : () => {}
      },
      register(options, component) {
        registrations.push({ options, component })
        return () => {}
      },
    },
  }
  plugin.apply(slotsCtx)
  assert.deepEqual(injected, ['sidebar.panellist', 'main'])
  assert.equal(registrations.length, 2)

  const sidebar = registrations.find((item) => item.options.name === 'sidebar.panellist')
  assert.ok(sidebar, 'sidebar.panellist registration')
  assert.equal(sidebar.options.id, 'galaxy-person')
  assert.equal(sidebar.options.order, 12)
  assert.equal(typeof sidebar.options.label, 'function')
  assert.equal(sidebar.options.label(), 'Galaxy 人格')
  assert.equal(typeof sidebar.component, 'function')

  const main = registrations.find((item) => item.options.name === 'main')
  assert.ok(main, 'main registration')
  assert.equal(main.options.key, 'galaxy-person')
  assert.equal(typeof main.component, 'function')
  assert.notEqual(sidebar.component, main.component)

  // The sidebar icon must render pure SVG (no hooks), safe at row size.
  const iconNode = sidebar.component()
  assert.equal(iconNode.type, 'svg')
  assert.equal(iconNode.props.viewBox, '0 0 18 18')
  assert.equal(iconNode.props.width, 18)
  assert.equal(iconNode.props.height, 18)
})

// ---------------------------------------------------------------------------
// 15. Optional-service resilience
// ---------------------------------------------------------------------------

test('plugin still activates when webServer/systemPrompt are absent (tools + pre-step only)', async () => {
  backend.requests.length = 0
  const { mock, dispose } = applyPlugin({}, { withWebServer: false, withSystemPrompt: false })
  assert.equal(mock.routes.length, 0)
  assert.equal(mock.sections.length, 0)
  assert.equal(mock.tools.size, EXPECTED_TOOLS.length)
  const sessionId = 'sess-minimal'
  const agent = createAgent(sessionId, [userEvent(1, '最小模式')])
  let nextCalls = 0
  await mock.listener('agent/pre-step')({ agent, messages: [], turn: 1, step: 1 }, async () => { nextCalls += 1; return 'next' })
  assert.equal(nextCalls, 1)
  assert.equal(prepareRequests().length, 1)
  const output = await mock.tools.get('galaxy_state').execute({}, { agent })
  assert.ok(output.includes('【Galaxy 状态】'))
  dispose()
})
