"""Regression suite for the C++ Galaxy Person Hub (``galaxy_plugin/API.md`` v1.0).

Run::

    python -m pytest tests/test_galaxy_plugin.py -q

The suite launches the real C++ binary (``GALAXY_PERSON_BIN`` or
``galaxy_plugin/build/galaxy_person.exe``) once per test with an isolated
temporary ``GALAXY_PLUGIN_HOME`` and a free loopback port.  It fails loudly
(never silently skips) when the binary has not been built.  Temp homes and
mock-script files live under ``tests/.tmp/`` (workspace-local) because the
native executable cannot write outside the workspace in the DSH sandbox;
the directory is emptied at session teardown.

Sections (one test class each, matching the acceptance checklist):

1.  :class:`TestHelpers` -- self-checks for the mock servers/client (no binary).
2.  :class:`TestHealthConfigState` -- health/config (masked secrets)/state counts,
    CORS, and the standalone UI HTML contract (sidebar labels, endpoints,
    self-contained asset check) + favicon.
3.  :class:`TestEventsThreadsCues` -- event log filters (thread/topic/category/
    q/before_seq), event detail, thread create/detail/link/role, cues.
4.  :class:`TestMockProviderDefaults` -- deterministic mock provider patterns
    (identity, AI-denial, cook, take, remember, outbox, empathy state update,
    default), event log, action ledger, self-state readback.
5.  :class:`TestMockScriptContract` -- ``GALAXY_MOCK_SCRIPT`` contract objects:
    actions (success/failure/roleplay), memory writes (normal/sensitive/
    duplicate), outbox, state updates (plasticity/core proposal), citations,
    internal notes, underscore stripping, fenced JSON, plain/malformed
    fallbacks, empty speech warning.
6.  :class:`TestWorldActions` -- world defaults, all intents, target
    normalization, failures recorded without mutation, roleplay simulation,
    action ledger + ``POST /api/actions``, self-state readback in next context.
7.  :class:`TestOutbox` -- enqueue/validation/idempotency, list/by_status,
    deliver success/failure/already-final, ledger + event audit.
8.  :class:`TestMemory` -- add/list/search/forget/correct, sensitive rejection,
    roleplay isolation, cross-thread isolation, ignored cues, consolidation.
9.  :class:`TestPersona` -- default 9 groups / Galaxy v0.1, core propose+
    confirm+reject, rollback snapshots, non-core plasticity scaling, long-term
    role promote/confirm/rollback, history/proposals, feedback endpoint.
10. :class:`TestContextPrompt` -- context sections (persona/role/relationship/
    self_core/thread_cues/world/phone/actions/memory/l4/constraints/
    output_contract), prompt versions/hash stability, next-prompt self-state
    readback.
11. :class:`TestOpenAIProxy` -- ``/v1/models``, non-stream + SSE completions,
    messages history, content arrays, system -> extra_system, ``X-Galaxy-Thread``,
    internal notes stripping, auth (401/200), OpenAI error shape.
12. :class:`TestIngressChannels` -- deterministic ingress thread continuity,
    direct vs phone-gated platforms, auto_outbox/auto_deliver, no internal
    notes, channels list + alias.
13. :class:`TestUpstreamProvider` -- mock upstream OpenAICompatProvider:
    Authorization/model/prompt verification, response/usage, fallback to mock
    on upstream 500 with ``provider_fallback``.
14. :class:`TestLocalWorker` -- heuristic mode (disabled), local LLM mock for
    all worker kinds (``worker=="local"``), chat local L4/memory/main
    generation, provider=local, fallback chains, jobs/events.
15. :class:`TestDshBridge` -- ``/api/dsh/prepare`` create/idempotent replay,
    ``/api/dsh/observe`` speech action/idempotency, self_state readback.
16. :class:`TestConcurrency` -- parallel chats on distinct threads, event/
    count consistency.
17. :class:`TestConceptAdditions` -- light smoke for the additive concept-map
    endpoints (`/api/self-core`, `/api/timeline`, `/api/world/model`,
    `/api/pulse`, `/api/extensions`, `POST /api/ext/world`), the extra
    `self_core` prompt section, the additive L4 memory gate
    (`GET/POST/DELETE /api/l4-gate` + its chat/context/self-core projections),
    and the tacit-interaction patch (`l4.tacit` in chat/context/self-core/
    dsh_prepare + the prompt's "L4 潜意识贴片" block; no new endpoint);
    existing shapes must remain intact.
18. :class:`TestPhoneGating` -- phone-gated external messages: external
    platforms (`wechat`/`qq`/`bilibili`/...) land in the `/api/phone` inbox and
    do not trigger the AI while the phone is on the desk; `take phone` delivers
    pending messages; `phone_look`/`phone_reply` require the phone in hand; a
    held phone lets external ingress trigger an AI turn; `put phone` re-gates;
    prompt `phone`/`world` sections mask inbox content while not held; direct
    platforms (`generic`/`web`/`cli`) stay immediate.

Ambiguities in API.md are resolved toward the project's Python reference
prototype (``galaxy_plugin/*.py``) and the lead's written clarifications;
those choices are called out in comments at the relevant assertions.  Known
non-breaking deviations tolerated by the tests (reported to the lead):

* success `action_results[].error` is ``""`` rather than ``null``;
* history rows keep the SQLite column name ``group_name`` (or expose ``group``);
* `promote-role` pending returns the propose() wrapper as ``proposal`` and
  confirm's ``persistent_role`` nests ``{role:{name,...}}`` (pending is flat);
* DSH observe records the speech action actor as ``"DSH"``;
* stored consolidation emits both ``memory_written(kind=consolidation)`` and
  ``memory_consolidated`` (the rebuilt hub emits both; tests assert both);
* `/v1` 401 uses the standard OpenAI ``authentication_error``/``unauthorized``
  variant and 400 carries a non-null ``code`` (tests accept both variants while
  requiring the OpenAI envelope);
* `/api/world/act` takes canonical ids while chat-contract actions normalize
  ``object:``/``container:``/``world:`` prefixes and Chinese aliases;
* external platforms are phone-gated (default: phone on desk → queued response
  with empty reply/speech and `provider.mode:"queued"`; no AI turn), so tests
  that need an immediate external turn call `take phone` first; `generic`/`web`/
  `cli` are direct;
* phone inbox rows expose `delivered_event_id` optionally; the `take phone`
  response's `delivered[]` list always carries it;
* `GET /api/phone` returns newest messages first; `world_observed` events are
  emitted for executed non-roleplay actions with observations (including
  `take phone`/`phone_look`/`phone_reply`).
"""

from __future__ import annotations

import concurrent.futures
import json
import re
import socket
import sys
import time
from pathlib import Path
from typing import Any, Iterable, Mapping

import pytest
import requests

# Import the sibling helper module regardless of pytest import mode.
sys.path.insert(0, str(Path(__file__).resolve().parent))

from galaxy_test_servers import (  # noqa: E402
    GalaxyClient,
    GalaxyServer,
    HttpResponse,
    LocalWorkerResponder,
    MockOpenAIServer,
    MockResponse,
    RecordedRequest,
    ServerFactory,
    find_free_port,
    parse_sse_lines,
    write_mock_script,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture(scope="session")
def server_factory() -> Iterable[ServerFactory]:
    """Session-wide factory; fails loudly here if the C++ binary is missing."""
    factory = ServerFactory()
    try:
        yield factory
    finally:
        factory.close()


@pytest.fixture()
def make_server(server_factory: ServerFactory):
    """Start isolated servers for one test and stop them during teardown."""
    created: list[GalaxyServer] = []

    def _make(**kwargs: Any) -> GalaxyServer:
        srv = server_factory(**kwargs)
        created.append(srv)
        return srv

    yield _make
    for srv in reversed(created):
        try:
            srv.stop()
        except Exception:
            pass


@pytest.fixture()
def server(make_server) -> GalaxyServer:
    """A fresh, isolated Galaxy server with default configuration."""
    return make_server()


@pytest.fixture()
def upstream() -> Iterable[MockOpenAIServer]:
    """Mock upstream (``GALAXY_UPSTREAM_*``) OpenAI-compatible server."""
    with MockOpenAIServer(name="upstream") as mock:
        yield mock


@pytest.fixture()
def local_llm() -> Iterable[tuple[MockOpenAIServer, LocalWorkerResponder]]:
    """Mock local worker endpoint plus its configurable responder."""
    responder = LocalWorkerResponder()
    with MockOpenAIServer(responder=responder, name="local-llm") as mock:
        yield mock, responder


# ---------------------------------------------------------------------------
# Shared assertion helpers
# ---------------------------------------------------------------------------

ALL_PERSONA_GROUPS = {
    "core", "temperament", "attachment", "defense", "social",
    "cognitive", "expression", "drives", "plasticity",
}
CORE_FIELDS = {"identity", "values", "boundaries"}
KNOWN_TOPICS = {
    "thread_created", "thread_linked", "thread_renamed", "role_set", "role_cleared",
    "user_message", "prompt_compiled", "local_worker_job", "world_action",
    "world_observed", "memory_written", "memory_forgotten", "memory_corrected",
    "memory_consolidated", "outbox_enqueued", "outbox_delivered", "persona_proposed",
    "persona_updated", "persona_confirmed", "persona_rejected", "persona_rollback",
    "role_promoted", "action_recorded", "feedback", "assistant_message",
    "chat_completed", "ingress_received", "dsh_prepare", "dsh_observe",
    "phone_message_received", "phone_message_delivered",
}
CATEGORY_TOPICS: dict[str, set[str]] = {
    "conversation": {
        "user_message", "assistant_message", "thread_created", "thread_renamed",
        "thread_linked", "role_set", "role_cleared", "prompt_compiled",
        "chat_completed", "ingress_received", "dsh_prepare", "dsh_observe",
    },
    "persona": {
        "persona_proposed", "persona_updated", "persona_confirmed",
        "persona_rejected", "persona_rollback", "role_promoted",
    },
    "memory": {"memory_written", "memory_forgotten", "memory_corrected", "memory_consolidated"},
    "world": {"world_action", "world_observed", "phone_message_received", "phone_message_delivered"},
    "actions": {"action_recorded"},
    "outbox": {"outbox_enqueued", "outbox_delivered"},
    "local": {"local_worker_job"},
    "feedback": {"feedback"},
}
_ALL_CATEGORISED = set().union(*CATEGORY_TOPICS.values())
EVENT_STATE_KEYS = {
    "id", "seq", "topic", "producer", "thread_id", "parent_event_id",
    "correlation_id", "causal_id", "cues", "roleplay", "priority", "evidence",
    "confidence", "idempotency_key", "failure_policy", "target", "payload",
    "status", "occurred_at", "known_at",
}
THREAD_KEYS = {
    "id", "kind", "title", "status", "summary", "tags", "privacy",
    "created_at", "updated_at", "event_count", "last_event_at", "active_role",
}
OUTBOX_KEYS = {
    "id", "thread_id", "target", "kind", "content", "status", "idempotency_key",
    "evidence", "created_at", "sent_at", "receipt", "retry_count", "error",
}
MEMORY_KEYS = {
    "id", "kind", "thread_id", "gist", "detail", "cues", "source", "epistemic",
    "status", "valid_from", "valid_to", "created_at", "updated_at",
    "deleted_at", "tombstone", "metadata", "roleplay",
}
ACTION_KEYS = {
    "id", "idempotency_key", "thread_id", "actor", "kind", "intent", "target",
    "params", "status", "result", "effect", "evidence", "roleplay",
    "created_at", "executed_at", "error",
}
SECTION_BASE_NAMES = {
    "persona", "relationship", "thread_cues", "world", "phone", "actions", "memory",
    "l4", "constraints", "output_contract",
}
OUTPUT_CONTRACT_KEYS = (
    "speech", "actions", "memory_writes", "outbox", "state_updates",
    "citations", "internal_notes",
)


def assert_api_error(response: HttpResponse, status: int) -> dict[str, Any]:
    """Assert the documented ``/api`` error shape ``{ok:false,error,code}``."""
    assert response.status == status, (
        f"expected HTTP {status}, got {response.status} for {response.url}\n"
        f"body: {response.text[:1200]}"
    )
    data = response.json
    assert isinstance(data, dict), data
    assert data.get("ok") is False, f"not an error body: {data}"
    assert isinstance(data.get("error"), str) and data["error"], f"missing error: {data}"
    assert isinstance(data.get("code"), str) and data["code"], f"missing code: {data}"
    return data


def assert_openai_error(response: HttpResponse, status: int, *,
                        exact_type: str | None = None) -> dict[str, Any]:
    """Assert the OpenAI-style error envelope used by ``/v1/*``.

    API.md documents ``{error:{message,type:"invalid_request_error",param:null,
    code:null}}``.  The C++ implementation uses the standard OpenAI variants
    ``type:"authentication_error"`` + ``code:"unauthorized"`` for 401 and a
    non-null ``code`` (e.g. ``"bad_request"``) for 400; both are accepted here
    while still requiring the OpenAI envelope + null ``param``.  Ambiguity is
    reported in the suite summary.
    """
    assert response.status == status, (
        f"expected HTTP {status}, got {response.status} for {response.url}\n"
        f"body: {response.text[:1200]}"
    )
    data = response.json
    assert isinstance(data, dict), data
    err = data.get("error")
    assert isinstance(err, dict), f"expected OpenAI error object, got {data}"
    assert isinstance(err.get("message"), str) and err["message"], err
    expected_types = {"invalid_request_error"}
    if status == 401:
        expected_types.add("authentication_error")
    if status >= 500:
        expected_types.add("server_error")
    if exact_type is not None:
        assert err.get("type") == exact_type, err
    else:
        assert err.get("type") in expected_types, err
    assert "param" in err and err["param"] is None, err
    assert "code" in err and (err["code"] is None or isinstance(err["code"], str)), err
    return data


def proposal_row(container: Any) -> dict[str, Any]:
    """Return the proposal row from a proposal object or a propose() wrapper.

    ``POST /api/persona/propose`` returns ``proposal`` as the full row, whereas
    ``POST /api/persona/promote-role`` (pending) currently returns the propose()
    wrapper ``{proposal_id, old, new, proposal: {row}}``.  API.md only names the
    field, so the tests accept both shapes.
    """
    assert isinstance(container, Mapping), f"proposal is not an object: {container!r}"
    inner = container.get("proposal")
    if isinstance(inner, Mapping) and ("old_value" in inner or "new_value" in inner):
        row = dict(inner)
        if "proposal_id" in container and "id" not in row:
            row["id"] = container["proposal_id"]
        return row
    return dict(container)


def proposal_id_of(container: Mapping[str, Any]) -> str:
    assert isinstance(container, Mapping), container
    pid = container.get("proposal_id")
    if isinstance(pid, str) and pid:
        return pid
    row = container.get("proposal")
    if isinstance(row, Mapping) and isinstance(row.get("id"), str):
        return row["id"]
    if isinstance(container.get("id"), str):
        return container["id"]
    raise AssertionError(f"no proposal id in {container!r}")


def persistent_role_name(pr: Any) -> str | None:
    """Persistent roles appear flat (pending) or nested under ``role`` (active/rows)."""
    if not isinstance(pr, Mapping):
        return None
    if isinstance(pr.get("name"), str) and pr["name"]:
        return pr["name"]
    role = pr.get("role")
    if isinstance(role, Mapping) and isinstance(role.get("name"), str):
        return role["name"]
    return None


def role_name(role: Any) -> str | None:
    """Normalise a Role (object or bare name) used in responses."""
    if role is None:
        return None
    if isinstance(role, str):
        return role
    if isinstance(role, Mapping):
        name = role.get("name")
        return str(name) if name is not None else None
    return None


def section_map(payload: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    return {s["name"]: s for s in payload.get("sections") or [] if isinstance(s, Mapping)}


def section_text(payload: Mapping[str, Any], name: str) -> str:
    return str(section_map(payload).get(name, {}).get("text", ""))


def cue_names(cues: Any) -> list[str]:
    """Cue lists appear as bare strings or ``{cue,...}`` objects depending on shape."""
    out: list[str] = []
    for item in cues or []:
        if isinstance(item, str):
            out.append(item)
        elif isinstance(item, Mapping) and item.get("cue"):
            out.append(str(item["cue"]))
    return out


def history_group(entry: Mapping[str, Any]) -> Any:
    return entry.get("group", entry.get("group_name"))


def entry_action_id(entry: Mapping[str, Any]) -> str:
    """``self_state.did`` entries use ``action_id``; ``pending``/``failed`` are raw
    action rows keyed by ``id`` (matching the Python prototype)."""
    value = entry.get("action_id")
    if isinstance(value, str) and value:
        return value
    value = entry.get("id")
    if isinstance(value, str) and value:
        return value
    raise AssertionError(f"no action id in {entry!r}")


def history_old(entry: Mapping[str, Any]) -> Any:
    return entry.get("old_value", entry.get("old"))


def history_new(entry: Mapping[str, Any]) -> Any:
    return entry.get("new_value", entry.get("new"))


def profile_identity(profile_or_result: Mapping[str, Any]) -> Any:
    """Extract identity from either a persona profile or an update result."""
    groups = profile_or_result.get("groups")
    if isinstance(groups, Mapping):
        return (groups.get("core") or {}).get("identity")
    if "identity" in profile_or_result:
        return profile_or_result["identity"]
    if "new" in profile_or_result:
        return profile_or_result["new"]
    return None


def persona_groups(client: GalaxyClient) -> dict[str, Any]:
    return client.get("/api/persona")["profile"]["groups"]


def event_by_id(events: Iterable[Mapping[str, Any]], event_id: str) -> dict[str, Any]:
    for event in events:
        if event.get("id") == event_id:
            return dict(event)
    raise AssertionError(f"event {event_id} not found in {[e.get('id') for e in events]}")


def get_events(client: GalaxyClient, **params: Any) -> list[dict[str, Any]]:
    params.setdefault("limit", 500)
    return client.get("/api/events", params=params)["events"]


# ===========================================================================
# 1. Helper self-tests (no binary required)
# ===========================================================================

class TestHelpers:
    """Acceptance: the test harness itself is deterministic and self-contained.

    These tests run even before the C++ binary exists, so they validate the
    mock OpenAI server, SSE parser, script writer and local-worker responder.
    """

    def test_find_free_port_returns_bindable_ephemeral_port(self):
        port = find_free_port()
        assert isinstance(port, int) and 1024 < port < 65536
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            sock.bind(("127.0.0.1", port))

    def test_write_mock_script_roundtrip(self, tmp_path: Path):
        items = [{"speech": "hi", "actions": []}, "plain text", "```json\n{}\n```"]
        path = write_mock_script(tmp_path / "script.json", items)
        assert json.loads(path.read_text(encoding="utf-8")) == items

    def test_parse_sse_lines(self):
        chunks, done = parse_sse_lines([
            "event: message",
            'data: {"id":"chatcmpl-1","choices":[{"delta":{"content":"hi"}}]}',
            "",
            ": keep-alive comment",
            "data: [DONE]",
        ])
        assert done is True
        assert len(chunks) == 1 and chunks[0]["choices"][0]["delta"]["content"] == "hi"
        chunks2, done2 = parse_sse_lines(['data: {"a": 1}', "data: not-json"])
        assert done2 is False and chunks2 == [{"a": 1}]

    def test_mock_openai_server_records_requests_and_switches_modes(self):
        with MockOpenAIServer(default_content={"speech": "来自 mock 的契约"}) as mock:
            url = mock.base_url + "/chat/completions"
            payload = {
                "model": "galaxy-0.1-test",
                "messages": [
                    {"role": "system", "content": "SYS"},
                    {"role": "user", "content": "你好"},
                ],
                "temperature": 0.2,
                "max_tokens": 123,
            }
            response = requests.post(url, json=payload, timeout=10)
            assert response.status_code == 200
            body = response.json()
            assert body["object"] == "chat.completion"
            assert body["model"] == "galaxy-0.1-test"
            content = body["choices"][0]["message"]["content"]
            assert json.loads(content) == {"speech": "来自 mock 的契约"}
            assert body["usage"]["total_tokens"] == (
                body["usage"]["prompt_tokens"] + body["usage"]["completion_tokens"]
            )
            assert mock.request_count() == 1
            record = mock.last_request
            assert record is not None
            assert record.path == "/v1/chat/completions"
            assert record.method == "POST"
            assert record.model == "galaxy-0.1-test"
            assert record.user_text == "你好"
            assert record.system_text == "SYS"
            assert record.body["max_tokens"] == 123

            # Constant responder: a plain string is wrapped as assistant content.
            mock.respond_with("纯文本内容")
            body2 = requests.post(url, json={"model": "m2", "messages": [{"role": "user", "content": "x"}]},
                                  timeout=10).json()
            assert body2["choices"][0]["message"]["content"] == "纯文本内容"
            assert body2["model"] == "m2"

            # Error control: HTTP 500 with OpenAI error body.
            mock.set_error(500, "upstream boom")
            err = requests.post(url, json={"model": "m", "messages": []}, timeout=10)
            assert err.status_code == 500
            assert err.json()["error"]["message"] == "upstream boom"
            assert mock.last_request.response_status == 500

            # Callable responder receives the recorded request.
            mock.set_responder(lambda rec: {"speech": f"echo:{rec.user_text}"})
            echo = requests.post(url, json={"model": "m", "messages": [{"role": "user", "content": "回显"}]},
                                 timeout=10).json()
            assert json.loads(echo["choices"][0]["message"]["content"]) == {"speech": "echo:回显"}

            # Explicit MockResponse for full control (raw body + status).
            mock.respond_with(MockResponse(status=429, json={"error": {"message": "rate limited"}}))
            limited = requests.post(url, json={"model": "m", "messages": []}, timeout=10)
            assert limited.status_code == 429
            assert limited.json()["error"]["message"] == "rate limited"

    def test_mock_openai_server_queue_consumed_in_order(self):
        with MockOpenAIServer() as mock:
            mock.enqueue({"speech": "第一"}, {"speech": "第二"})
            url = mock.base_url + "/chat/completions"
            first = requests.post(url, json={"model": "m", "messages": [
                {"role": "user", "content": "a"}]}, timeout=10).json()
            second = requests.post(url, json={"model": "m", "messages": [
                {"role": "user", "content": "b"}]}, timeout=10).json()
            assert json.loads(first["choices"][0]["message"]["content"]) == {"speech": "第一"}
            assert json.loads(second["choices"][0]["message"]["content"]) == {"speech": "第二"}
            third = requests.post(url, json={"model": "m", "messages": [
                {"role": "user", "content": "c"}]}, timeout=10).json()
            # Queue exhausted -> default contract object.
            assert "speech" in json.loads(third["choices"][0]["message"]["content"])

    def test_local_worker_responder_classifies_and_returns_all_keys(self):
        responder = LocalWorkerResponder(
            main_speech="主生成",
            main_internal_notes="主内部",
            memory_gist="本地记忆",
        )
        cases = [
            ("main", "你是 Galaxy v0.1，你的长期伙伴。\n输出契约：返回 speech/actions/memory_writes/outbox/state_updates/citations/internal_notes JSON。"),
            ("l4", "你是 Galaxy 本地认知 Worker，只输出 JSON。\n请生成 L4 候选。"),
            ("extract_memory", "你是 Galaxy 本地认知 Worker，只输出 JSON。\nextract_memory: 从用户输入抽取记忆 items。"),
            ("validate", "你是 Galaxy 本地认知 Worker，只输出 JSON。\nvalidate 输出，检查 issues。"),
            ("consolidate", "你是 Galaxy 本地认知 Worker，只输出 JSON。\nconsolidate 记忆并给出 summary。"),
            ("sensitive", "你是 Galaxy 本地认知 Worker，只输出 JSON。\nsensitive 检查：我的密码是 hunter2"),
            ("summarize_actions", "你是 Galaxy 本地认知 Worker，只输出 JSON。\nsummarize_actions 摘要。"),
        ]
        for expected, prompt in cases:
            record = RecordedRequest(
                method="POST", path="/v1/chat/completions", headers={},
                body={"model": "local-m", "messages": [
                    {"role": "system", "content": prompt},
                    {"role": "user", "content": prompt},
                ]},
                raw_body="", received_at=time.time(),
            )
            result = responder(record)
            if expected == "main":
                assert result["speech"] == "主生成"
                assert result["internal_notes"] == "主内部"
                assert "candidates" not in result
            else:
                for key in ("candidates", "summary", "items", "ok", "issues",
                            "sensitive", "reason"):
                    assert key in result, (expected, key)
                assert result["sensitive"] is (expected == "sensitive")
            assert responder.calls[-1] == expected, (expected, responder.calls[-1])


# ===========================================================================
# 2. Health / config / state / CORS / UI
# ===========================================================================

class TestHealthConfigState:
    """Acceptance: hub boots isolated, reports health/config (secrets masked)
    and state counts/shapes; UI contract markers; favicon; open CORS."""

    def test_health_reports_default_mock_mode(self, server: GalaxyServer):
        data = server.client.get("/health")
        assert data["ok"] is True
        assert data["name"] == "galaxy-person"
        assert data["version"] == "1.0.0"
        assert isinstance(data["time"], str) and data["time"]
        up = data["upstream"]
        assert up["configured"] is False
        assert up["mode"] == "mock"
        assert up["model"] == "deepseek-chat"
        assert up["base_url"] == "https://api.deepseek.com/v1"
        lw = data["local_worker"]
        assert lw["enabled"] is False
        assert lw["provider_configured"] is False
        assert lw["mode"] == "heuristic"
        assert lw["model"] == "galaxy-v0.1"
        assert data["threads"] == 0
        assert data["events"] == 0

    def test_health_and_ui_stay_open_when_api_key_set(self, make_server):
        srv = make_server(env={"GALAXY_PLUGIN_API_KEY": "hub-secret-abc"})
        anon = srv.client_without_key()
        health = anon.get("/health")
        assert health["ok"] is True
        assert "hub-secret-abc" not in json.dumps(health, ensure_ascii=False)
        page = anon.get_response("/")
        assert page.status == 200
        assert page.content_type.lower().startswith("text/html")
        favicon = anon.get_response("/favicon.ico")
        assert favicon.status == 204, f"favicon should be 204, got {favicon.status}"
        assert favicon.content == b""

    def test_config_default_shape(self, server: GalaxyServer):
        cfg = server.client.get("/api/config")
        assert cfg["ok"] is True
        assert cfg["version"] == "1.0.0"
        assert Path(cfg["home"]).resolve() == server.home.resolve()
        db_path = Path(cfg["db_path"]).resolve()
        assert db_path.is_relative_to(server.home.resolve()), f"db outside home: {db_path}"
        assert db_path.exists(), "SQLite DB should exist under the isolated home"
        assert cfg["host"] == "127.0.0.1"
        assert cfg["port"] == server.port
        up = cfg["upstream"]
        assert up["base_url"] == "https://api.deepseek.com/v1"
        assert up["model"] == "deepseek-chat"
        assert up["api_key_set"] is False
        assert float(up["timeout"]) > 0
        assert 0.0 <= float(up["temperature"]) <= 2.0
        assert int(up["max_tokens"]) > 0
        local = cfg["local"]
        assert local["enabled"] is False
        assert local["base_url"] == "http://127.0.0.1:18081/v1"
        assert local["model"] == "galaxy-v0.1"
        assert local["api_key_set"] is False
        assert float(local["timeout"]) > 0
        assert cfg["main_provider"] == "auto"
        assert isinstance(cfg["kb"], dict) and cfg["kb"].get("enabled") is False
        assert isinstance(cfg["kb"].get("url"), str) and cfg["kb"]["url"]
        assert int(cfg["max_history_turns"]) >= 1
        assert int(cfg["max_history_chars"]) > 0
        assert int(cfg["memory_limit"]) >= 1
        assert int(cfg["action_limit"]) >= 1
        assert int(cfg["prompt_max_chars"]) >= 1000
        assert isinstance(cfg["auto_consolidate"], bool)
        assert isinstance(cfg["strict_roleplay_isolation"], bool)
        assert cfg["api_key_set"] is False

    def test_config_masks_secrets_and_reports_configured_providers(self, make_server):
        upstream_secret = "sk-upstream-secret-12345"
        local_secret = "local-secret-67890"
        hub_key = "hub-secret-key-xyz"
        srv = make_server(env={
            "GALAXY_UPSTREAM_API_KEY": upstream_secret,
            "GALAXY_UPSTREAM_BASE_URL": "http://127.0.0.1:9/v1",
            "GALAXY_UPSTREAM_MODEL": "mask-upstream-model",
            "GALAXY_LOCAL_ENABLED": "1",
            "GALAXY_LOCAL_API_KEY": local_secret,
            "GALAXY_LOCAL_BASE_URL": "http://127.0.0.1:9/v1",
            "GALAXY_LOCAL_MODEL": "mask-local-model",
            "GALAXY_PLUGIN_API_KEY": hub_key,
        })
        client = srv.client
        assert client.api_key == hub_key
        cfg = client.get("/api/config")
        raw = json.dumps(cfg, ensure_ascii=False)
        for secret in (upstream_secret, local_secret, hub_key):
            assert secret not in raw, f"secret leaked in /api/config: {secret}"
        assert cfg["upstream"]["api_key_set"] is True
        assert cfg["upstream"]["model"] == "mask-upstream-model"
        assert cfg["upstream"]["base_url"] == "http://127.0.0.1:9/v1"
        assert cfg["local"]["enabled"] is True
        assert cfg["local"]["api_key_set"] is True
        assert cfg["local"]["model"] == "mask-local-model"
        assert cfg["api_key_set"] is True
        # Any exposed key field must be masked/empty, never raw.
        for key in ("api_key", "upstream_api_key", "local_api_key"):
            if key in cfg:
                assert cfg[key] in ("", None, "***", True)
        health = client.get("/health")
        health_raw = json.dumps(health, ensure_ascii=False)
        for secret in (upstream_secret, local_secret, hub_key):
            assert secret not in health_raw
        assert health["upstream"]["configured"] is True
        assert health["upstream"]["mode"] == "upstream"
        assert health["upstream"]["model"] == "mask-upstream-model"
        assert health["local_worker"]["enabled"] is True
        assert health["local_worker"]["provider_configured"] is True
        assert health["local_worker"]["mode"] == "local+fallback"
        assert health["local_worker"]["model"] == "mask-local-model"

    def test_state_default_shape(self, server: GalaxyServer):
        state = server.client.get("/api/state")
        assert state["ok"] is True
        assert state["version"] == "1.0.0"
        assert isinstance(state["time"], str) and state["time"]
        persona = state["persona"]
        assert persona["identity"] == "Galaxy v0.1"
        assert persona["version"] == 1
        assert isinstance(persona["digest"], str) and len(persona["digest"]) >= 16
        assert isinstance(persona["updated_at"], str) and persona["updated_at"]
        assert persona["groups_count"] == 9
        assert persona["pending_proposals"] == 0
        assert persona["persistent_roles"] == 0
        counts = state["counts"]
        for key in ("threads", "events", "memories", "active_memories", "actions",
                    "outbox_pending", "outbox_sent", "outbox_failed", "proposals_pending",
                    "local_jobs", "prompt_versions", "feedback"):
            assert key in counts, f"counts missing {key}"
            assert isinstance(counts[key], int) and counts[key] == 0, (key, counts[key])
        up = state["upstream"]
        assert up["configured"] is False
        assert up["mode"] == "mock"
        assert up["main_provider"] == "auto"
        assert up["base_url"] == "https://api.deepseek.com/v1"
        assert up["model"] == "deepseek-chat"
        lw = state["local_worker"]
        assert lw["enabled"] is False
        assert lw["provider_configured"] is False
        assert lw["mode"] == "heuristic"
        assert lw["model"] == "galaxy-v0.1"
        assert lw["base_url"] is None
        assert lw["jobs"] == 0
        world = state["world"]
        assert isinstance(world["scene"], dict) and world["scene"].get("id") == "room"
        assert {o["id"] for o in world["objects"]} == {
            "pot", "book", "phone", "desk", "bed", "fridge_fish_01",
        }
        assert {c["id"] for c in world["containers"]} == {"fridge", "pot"}
        assert world["observations"] == []
        self_state = state["self_state"]
        assert self_state["did"] == []
        assert self_state["pending"] == []
        assert self_state["failed"] == []
        assert self_state["pending_outbox"] == []
        assert self_state["summary"] == "还没有动作"
        assert state["recent_events"] == []
        assert state["recent_actions"] == []
        assert state["pending_outbox"] == []
        assert state["pending_proposals"] == []
        assert state["threads"] == []
        assert state["cues"] == []

    def test_state_counts_reflect_activity_and_agree_with_endpoints(self, server: GalaxyServer):
        client = server.client
        thread = client.post("/api/threads", {"title": "状态统计"})["thread"]
        tid = thread["id"]
        # Avoid time words ("今天") so heuristic memory extraction writes nothing.
        client.post("/api/chat", {"text": "你好，随便聊聊天", "thread_id": tid})
        client.post("/api/memory", {"gist": "用户喜欢晴天", "cues": ["晴天"], "thread_id": tid})
        state = client.get("/api/state")
        counts = state["counts"]
        assert counts["threads"] == 1
        assert counts["events"] == client.get("/api/events", params={"limit": 1})["total"]
        assert counts["memories"] == 1
        assert counts["active_memories"] == 1
        assert counts["actions"] >= 2, "speech and memory actions should be in the ledger"
        assert counts["prompt_versions"] == 1
        assert counts["proposals_pending"] == 0
        assert counts["local_jobs"] >= 3, "heuristic chat runs L4 + extraction + validation"
        assert counts["outbox_pending"] == 0
        assert state["persona"]["identity"] == "Galaxy v0.1"
        assert state["persona"]["groups_count"] == 9
        assert [t["id"] for t in state["threads"]] == [tid]
        assert len(state["recent_events"]) == min(12, counts["events"])
        seqs = [e["seq"] for e in state["recent_events"]]
        assert seqs == sorted(seqs, reverse=True), "recent_events must be newest first"
        assert 1 <= len(state["cues"]) <= 12
        assert len(state["world"]["objects"]) == 6
        assert len(state["world"]["containers"]) == 2
        # Counts must agree with the dedicated list endpoints.
        assert counts["threads"] == client.get("/api/threads")["count"]
        assert counts["memories"] == client.get("/api/memory")["count"]
        assert counts["actions"] == client.get("/api/actions", params={"limit": 500})["count"]
        assert counts["prompt_versions"] == client.get("/api/prompts", params={"limit": 100})["count"]
        assert counts["local_jobs"] == client.get("/api/local/jobs", params={"limit": 100})["count"]

    def test_cors_defaults_to_same_origin_only_and_host_allowlist(self, server: GalaxyServer):
        client = server.client

        def lower_headers(resp):
            return {k.lower(): v for k, v in resp.headers.items()}

        # No Origin: no CORS header is emitted (same-origin UI needs none).
        plain = lower_headers(client.get_response("/api/state"))
        assert "access-control-allow-origin" not in plain

        # Cross-origin request from another localhost page is rejected by default
        # too (CORS is same-origin only; loopback is NOT a trust boundary).
        local = client.get_response("/api/state", headers={"Origin": "http://127.0.0.1:61421"})
        lh = lower_headers(local)
        assert "access-control-allow-origin" not in lh
        assert local.status == 403, local.text[:200]
        assert local.json.get("code") == "origin_forbidden"

        # External web page origin is rejected outright (no CORS grant + 403), for
        # reads and writes; it can neither read responses nor trigger side effects.
        evil = client.get_response("/api/state", headers={"Origin": "https://evil.example"})
        eh = lower_headers(evil)
        assert "access-control-allow-origin" not in eh
        assert evil.status == 403, evil.text[:200]
        assert evil.json.get("code") == "origin_forbidden"

        # Same-origin browser requests are allowed without any CORS header (the
        # standalone UI posts from its own origin).
        same = client.get_response("/api/state", headers={"Origin": f"http://127.0.0.1:{server.port}"})
        assert same.status == 200, same.text[:200]
        assert "access-control-allow-origin" not in lower_headers(same)

        # Preflight from a cross-origin loopback page: rejected (403, no ACAO).
        preflight = client.request("OPTIONS", "/api/state", headers={
            "Origin": "http://localhost:5173",
            "Access-Control-Request-Method": "POST",
            "Access-Control-Request-Headers": "content-type,x-galaxy-key,x-galaxy-admin",
        })
        assert preflight.status == 403
        assert "access-control-allow-origin" not in lower_headers(preflight)

        # Preflight from an external origin: rejected (403, no ACAO).
        evil_pre = client.request("OPTIONS", "/api/state", headers={
            "Origin": "https://evil.example",
            "Access-Control-Request-Method": "POST",
            "Access-Control-Request-Headers": "content-type",
        })
        assert evil_pre.status == 403
        assert "access-control-allow-origin" not in lower_headers(evil_pre)

        # CSRF: a cross-origin "simple" POST (text/plain, no preflight) is rejected
        # before the handler runs and must not create a thread/turn.
        events_before = client.get("/api/state")["counts"]["events"]
        threads_before = client.get("/api/state")["counts"]["threads"]
        evil_post = client.request("POST", "/api/ingress/web", data='{"text":"evil injection"}', headers={
            "Origin": "https://evil.example", "Content-Type": "text/plain",
        })
        assert evil_post.status == 403, evil_post.text[:200]
        assert evil_post.json.get("code") == "origin_forbidden"
        # Even without an Origin header, non-JSON bodies are refused (no JSON-looking
        # text/plain/form body can trigger a turn).
        plain_post = client.request("POST", "/api/ingress/web", data='{"text":"evil injection"}', headers={
            "Content-Type": "text/plain",
        })
        assert plain_post.status == 415, plain_post.text[:200]
        assert plain_post.json.get("code") == "unsupported_media_type"
        form_post = client.request("POST", "/api/ingress/web", data='text=%7B%22text%22%3A%22evil%22%7D', headers={
            "Content-Type": "application/x-www-form-urlencoded",
        })
        assert form_post.status == 415
        after_state = client.get("/api/state")
        assert after_state["counts"]["events"] == events_before
        assert after_state["counts"]["threads"] == threads_before
        # Same-origin JSON POST (standalone UI) is accepted; a cross-origin loopback
        # JSON POST is rejected unless the origin is explicitly allowlisted.
        good_post = client.request("POST", "/api/ingress/web", json={"text": "同源正常消息"}, headers={
            "Origin": f"http://127.0.0.1:{server.port}",
        })
        assert good_post.status == 200, good_post.text[:200]
        assert good_post.json["ok"] is True
        cross_post = client.request("POST", "/api/ingress/web", json={"text": "跨源消息"}, headers={
            "Origin": "http://127.0.0.1:61421",
        })
        assert cross_post.status == 403, cross_post.text[:200]
        assert cross_post.json.get("code") == "origin_forbidden"

        # DNS-rebinding guard: a foreign Host header is rejected before routing.
        bad_host = client.request("GET", "/api/state", headers={"Host": "evil.example"})
        assert bad_host.status == 403, bad_host.text[:200]
        assert bad_host.json.get("code") == "invalid_host"
        bad_v1 = client.request("POST", "/v1/chat/completions", json={"messages": []}, headers={"Host": "evil.example"})
        assert bad_v1.status == 403
        assert bad_v1.json["error"]["code"] == "invalid_host"
        # Loopback Host variants stay accepted (use the real listening port; some
        # HTTP clients reject a Host port that differs from the URL port).
        port = server.port
        for host in (f"127.0.0.1:{port}", f"localhost:{port}", f"[::1]:{port}"):
            ok = client.request("GET", "/api/state", headers={"Host": host})
            assert ok.status == 200, (host, ok.status, ok.text[:120])

    def test_ui_html_contract(self, server: GalaxyServer):
        """Acceptance: GET / serves the standalone dark UI with the required
        sidebar labels (11 original panels + additive 自我核心), view containers,
        endpoint hooks (incl. concept-map, L4-gate and phone-gating endpoints /
        markers), tacit-interaction chip markers and no external assets."""
        response = server.client.get_response("/")
        assert response.status == 200, f"GET / failed: HTTP {response.status}"
        assert response.content_type.lower().startswith("text/html"), response.content_type
        html = response.text
        assert 8_000 <= len(html) <= 2_000_000, f"unexpected UI size: {len(html)} chars"
        assert "<html" in html.lower() and "<!doctype html" in html.lower()
        assert "<style" in html.lower()
        # Dark theme + responsive rules.
        assert re.search(r"color-scheme\s*:\s*dark", html, re.I), "UI must declare color-scheme: dark"
        assert re.search(r"#(?:0|1)[0-9a-fA-F]{5}\b", html), "UI should use dark background colors"
        assert "@media" in html, "responsive @media rules expected"
        # Left sidebar with the exact Chinese section labels (11 required panels
        # plus the additive 自我核心 concept-map panel; supersets are fine).
        assert re.search(r"id=[\"']sidebar[\"']", html), "sidebar element with id=sidebar expected"
        for label in ("总览", "对话", "人格", "事件", "线索", "世界", "动作", "记忆",
                      "Outbox", "设置", "自我核心"):
            assert label in html, f"sidebar label missing: {label}"
        # Phone-gating visibility markers (world panel card).
        assert "手机与外部消息" in html, "phone-gating card title missing"
        assert re.search(r"id=[\"']phone-root[\"']", html), "phone-root container missing"
        # Layered consciousness/maintenance markers: surroundings card, 想/做 receipt,
        # blocked scene description, layered-mode toggle.
        for marker in ("周围环境（维护层）", "env-root", "固定环境", "手机屏幕", "chat-layered",
                       "分层意识/维护层", "世界变化", "维护层拦截", "layeredReceiptHtml", "envHtml",
                       # in-world time / weather / sleep standby loop / today log
                       "当前时间", "今日天气", "睡眠待机", "睡眠待机循环", "夜间事件",
                       "待机提前醒来", "待机到早上", "standby_loop", "天气尚未同步"):
            assert marker in html, f"layered UI marker missing: {marker}"
        assert "/api/environment" in html, "UI does not reference /api/environment"
        assert "/api/weather/refresh" in html, "UI does not reference /api/weather/refresh"
        assert "env-weather-refresh" in html, "UI weather refresh button missing"
        assert re.search(r"本地\s*Worker", html), "sidebar label missing: 本地 Worker"
        for view_id in ("view-overview", "view-chat", "view-persona", "view-events",
                        "view-cues", "view-world", "view-actions", "view-memory",
                        "view-outbox", "view-worker", "view-settings", "view-selfcore"):
            assert view_id in html, f"view container missing: {view_id}"
        # JS hooks and key endpoints.
        for hook in ("fetch(", "localStorage", "setInterval", "X-Galaxy-Key", "roleplay"):
            assert hook in html, f"JS hook missing: {hook}"
        for endpoint in (
            "/api/state", "/api/config", "/api/threads", "/api/chat", "/api/events",
            "/api/cues", "/api/persona", "/api/persona/confirm",
            "/api/persona/rollback", "/api/persona/promote-role", "/api/world",
            "/api/world/act", "/api/actions", "/api/memory", "/api/memory/search",
            "/api/memory/forget", "/api/memory/correct", "/api/memory/consolidate",
            "/api/outbox", "/api/local/worker", "/api/prompts", "/api/feedback",
            "/api/channels",
            # additive concept-map panels (自我核心 / 时间河 / 世界模型 / 扩展钩子)
            "/api/self-core", "/api/timeline", "/api/world/model",
            "/api/extensions", "/api/ext/world",
            # additive L4 memory-gate visualization panel
            "/api/l4-gate",
            # additive phone-gating inbox card
            "/api/phone",
        ):
            assert endpoint in html, f"UI does not reference endpoint {endpoint}"
        for phone_topic in ("phone_message_received", "phone_message_delivered"):
            assert phone_topic in html, f"UI does not visualize phone topic {phone_topic}"
        # Tacit-interaction chip markers (L4 subconscious imagery/feelings; no new endpoint).
        for marker in ("默契贴片", "默契贴片（L4 潜意识）", "L4 潜意识", "tacit-block",
                       "receipt-tacit", "我想到了终末地", "不是动机指令"):
            assert marker in html, f"UI tacit marker missing: {marker}"
        assert "/api/outbox/" in html and "deliver" in html, "outbox deliver hook missing"
        for field in ("action_results", "memory_writes", "citations", "warnings", "prompt"):
            assert field in html, f"chat display field hook missing: {field}"
        # Self-contained: no external network assets/CDNs.
        assert not re.search(r"<script[^>]+\bsrc\s*=", html, re.I), "external script tag found"
        assert not re.search(r"<link[^>]+\bhref\s*=\s*[\"']https?://", html, re.I), "external stylesheet found"
        assert not re.search(r"@import", html, re.I), "@import found"
        for bad in ("cdn.", "unpkg", "jsdelivr", "googleapis", "gstatic", "cdnjs", "bootstrapcdn"):
            assert bad not in html.lower(), f"external CDN reference found: {bad}"
        urls = re.findall(r"https?://[^\s\"'`<>)]+", html)
        external = [u for u in urls if not re.match(r"https?://(?:127\.0\.0\.1|localhost)(?::\d+)?(?:/|$)", u)]
        assert not external, f"external URLs found in UI: {external[:5]}"
        # Favicon contract.
        favicon = server.client.get_response("/favicon.ico")
        assert favicon.status == 204


# ===========================================================================
# 3. Events / threads / cues
# ===========================================================================

class TestEventsThreadsCues:
    """Acceptance: event log is the source of truth with working filters and
    pagination; threads carry events/links/roles/cues; cues are indexed."""

    def test_thread_create_list_detail_and_missing_404(self, server: GalaxyServer):
        client = server.client
        created = client.post("/api/threads", {
            "title": "星桥项目讨论",
            "kind": "conversation",
            "tags": ["项目", "星桥"],
            "privacy": "personal",
        })
        assert created["ok"] is True
        thread = created["thread"]
        assert THREAD_KEYS <= set(thread.keys())
        tid = thread["id"]
        assert tid.startswith("thr_"), tid
        assert thread["kind"] == "conversation"
        assert thread["title"] == "星桥项目讨论"
        assert thread["status"] == "active"
        assert thread["summary"] == ""
        assert thread["tags"] == ["项目", "星桥"]
        assert thread["privacy"] == "personal"
        assert isinstance(thread["created_at"], str) and thread["created_at"]
        assert isinstance(thread["updated_at"], str) and thread["updated_at"]
        assert thread["event_count"] == 1
        assert thread["active_role"] is None
        event_id = created["event_id"]
        assert event_id.startswith("evt_")

        # thread_created event exists and carries the thread.
        evt = client.get(f"/api/events/{event_id}")["event"]
        assert evt["topic"] == "thread_created"
        assert evt["thread_id"] == tid
        assert evt["seq"] >= 1

        listing = client.get("/api/threads", params={"limit": 50})
        assert listing["ok"] is True
        assert listing["count"] == len(listing["threads"]) == 1
        assert listing["threads"][0]["id"] == tid

        detail = client.get(f"/api/threads/{tid}", params={"event_limit": 100})
        assert detail["ok"] is True
        assert detail["thread"]["id"] == tid
        events = detail["events"]
        assert [e["topic"] for e in events] == ["thread_created"]
        seqs = [e["seq"] for e in events]
        assert seqs == sorted(seqs), "thread detail events must be chronological"
        assert detail["links"] == []
        assert cue_names(detail["cues"]) == []
        assert detail["active_role"] is None
        assert detail["memory"] == []

        # Explicit thread_id is honoured.
        explicit = client.post("/api/threads", {"thread_id": "thr_explicit_events_01",
                                                "title": "显式线程"})
        assert explicit["thread"]["id"] == "thr_explicit_events_01"
        assert client.get("/api/threads/thr_explicit_events_01")["thread"]["title"] == "显式线程"

        missing = client.get_response("/api/threads/thr_missing_xyz")
        assert_api_error(missing, 404)

    def test_event_shape_filters_categories_search_and_pagination(self, server: GalaxyServer):
        client = server.client
        tid = client.post("/api/threads", {"title": "事件过滤"})["thread"]["id"]
        marker = "UNIQUE_Q_MARKER_ALPHA"
        chat = client.post("/api/chat", {
            "text": f"我最近在忙星桥项目的预算 {marker}，帮我记住预算十二万",
            "thread_id": tid,
            "cues": ["星桥项目", "预算"],
        })
        assert chat["ok"] is True
        assert chat["user_event_id"].startswith("evt_")
        assert chat["event_id"].startswith("evt_")
        assert chat["completion_event_id"].startswith("evt_")
        assert chat["prompt_event_id"].startswith("evt_")
        assert "星桥项目" in chat["cues"] and "预算" in chat["cues"]

        # Add one event of several categories through the real endpoints.
        memory = client.post("/api/memory", {"gist": "星桥项目预算十二万", "cues": ["星桥项目", "预算"],
                                             "thread_id": tid})
        assert memory["ok"] is True
        world = client.post("/api/world/act", {"intent": "take", "target": "book", "thread_id": tid})
        assert world["ok"] is True
        outbox = client.post("/api/outbox", {"channel": "web", "to": "user", "content": "事件过滤待发",
                                             "thread_id": tid})
        assert outbox["ok"] is True
        persona = client.post("/api/persona/update", {"group": "temperament", "field": "mood",
                                                      "value": 0.2, "reason": "event-filter",
                                                      "thread_id": tid})
        assert persona["applied"] is True
        feedback = client.post("/api/feedback", {"thread_id": tid, "query": "q", "output": "o",
                                                 "text": "event-filter feedback"})
        assert feedback["ok"] is True
        action = client.post("/api/actions", {"kind": "tool", "intent": "probe_action",
                                              "thread_id": tid})
        assert action["ok"] is True

        # Query contains the marker -> finds the user_message.
        found = get_events(client, q="unique_q_marker_alpha")
        assert found, "q filter should match payload text case-insensitively"
        assert any(e["topic"] == "user_message" and marker in json.dumps(e["payload"], ensure_ascii=False)
                   for e in found)
        for evt in found:
            haystack = (evt["topic"] + " " + json.dumps(evt["payload"], ensure_ascii=False)).lower()
            assert "unique_q_marker_alpha" in haystack
        # q also matches topic names.
        topic_q = get_events(client, q="user_message")
        assert any(e["topic"] == "user_message" for e in topic_q)
        for evt in topic_q:
            haystack = (evt["topic"] + " " + json.dumps(evt["payload"], ensure_ascii=False)).lower()
            assert "user_message" in haystack

        # Exact topic filter, prefix filter, thread filter.
        user_msgs = get_events(client, thread_id=tid, topic="user_message")
        assert len(user_msgs) == 1
        assert user_msgs[0]["topic"] == "user_message"
        assert user_msgs[0]["payload"]["text"].startswith("我最近在忙星桥项目")
        assert "星桥项目" in user_msgs[0]["cues"] and "预算" in user_msgs[0]["cues"]
        assert user_msgs[0]["id"] == chat["user_event_id"]
        mem_events = get_events(client, thread_id=tid, topic="memory_*")
        assert mem_events and all(e["topic"].startswith("memory_") for e in mem_events)
        assert any(e["topic"] == "memory_written" for e in mem_events)
        thread_events = get_events(client, thread_id=tid)
        assert thread_events and all(e["thread_id"] == tid for e in thread_events)
        newest = [e["seq"] for e in thread_events]
        assert newest == sorted(newest, reverse=True), "GET /api/events must be newest first"
        # Event shape completeness on a sample of each topic.
        for evt in thread_events:
            assert EVENT_STATE_KEYS <= set(evt.keys()), f"event shape incomplete: {set(evt.keys())}"
            assert evt["topic"] in KNOWN_TOPICS, f"unknown topic {evt['topic']}"
            assert isinstance(evt["seq"], int) and evt["seq"] >= 1
            assert isinstance(evt["cues"], list)
            assert isinstance(evt["payload"], dict)
            assert evt["id"].startswith("evt_")
            assert isinstance(evt["roleplay"], bool)
            assert evt["occurred_at"] and evt["known_at"]
        topics = {e["topic"] for e in thread_events}
        for required in ("thread_created", "user_message", "prompt_compiled", "local_worker_job",
                         "memory_written", "world_action", "outbox_enqueued", "persona_updated",
                         "assistant_message", "chat_completed", "feedback", "action_recorded"):
            assert required in topics, f"expected event topic {required} in thread; got {sorted(topics)}"
        # Event detail by id.
        detail = client.get(f"/api/events/{chat['user_event_id']}")
        assert detail["ok"] is True and detail["event"]["id"] == chat["user_event_id"]
        assert detail["event"]["payload"]["text"].startswith("我最近在忙星桥项目")
        assert_api_error(client.get_response("/api/events/evt_does_not_exist"), 404)

        # Category filters: every event belongs to exactly one category, so the
        # sum of category totals equals the global total.
        total = client.get("/api/events", params={"limit": 1})["total"]
        category_sum = 0
        for category, allowed in CATEGORY_TOPICS.items():
            resp = client.get("/api/events", params={"category": category, "limit": 500})
            assert resp["ok"] is True
            assert resp["count"] == len(resp["events"])
            for evt in resp["events"]:
                assert evt["topic"] in allowed, f"{evt['topic']} not in category {category}"
            category_sum += resp["count"]
            assert resp["total"] == resp["count"] or resp["total"] >= resp["count"]
            if category == "local":
                assert resp["count"] >= 1
        system = client.get("/api/events", params={"category": "system", "limit": 500})
        assert all(e["topic"] not in _ALL_CATEGORISED for e in system["events"])
        category_sum += system["count"]
        assert category_sum == total, f"category partition mismatch: {category_sum} != {total}"
        # The conversation category contains the chat events.
        conv = client.get("/api/events", params={"category": "conversation", "limit": 500})
        conv_topics = {e["topic"] for e in conv["events"]}
        assert {"user_message", "assistant_message", "chat_completed", "prompt_compiled"} <= conv_topics
        world_cat = client.get("/api/events", params={"category": "world", "limit": 500})
        assert {"world_action", "world_observed"} <= {e["topic"] for e in world_cat["events"]}
        outbox_cat = client.get("/api/events", params={"category": "outbox", "limit": 500})
        assert "outbox_enqueued" in {e["topic"] for e in outbox_cat["events"]}
        actions_cat = client.get("/api/events", params={"category": "actions", "limit": 500})
        assert any(e["topic"] == "action_recorded" for e in actions_cat["events"])
        feedback_cat = client.get("/api/events", params={"category": "feedback", "limit": 500})
        assert any(e["topic"] == "feedback" for e in feedback_cat["events"])

        # Pagination: newest first, before_seq strictly older, no overlap, full coverage.
        page = client.get("/api/events", params={"limit": 3})
        assert page["limit"] == 3
        assert page["count"] == len(page["events"]) == 3
        assert page["total"] == total
        assert page["has_more"] is True
        p1 = page["events"]
        assert [e["seq"] for e in p1] == sorted([e["seq"] for e in p1], reverse=True)
        p2 = client.get("/api/events", params={"limit": 3, "before_seq": p1[-1]["seq"]})
        assert all(e["seq"] < p1[-1]["seq"] for e in p2["events"])
        assert not ({e["id"] for e in p1} & {e["id"] for e in p2["events"]})
        seen: list[dict[str, Any]] = []
        cursor: int | None = None
        while True:
            params: dict[str, Any] = {"limit": 4}
            if cursor is not None:
                params["before_seq"] = cursor
            pg = client.get("/api/events", params=params)
            assert pg["count"] == len(pg["events"]) <= 4
            if not pg["events"]:
                break
            seqs = [e["seq"] for e in pg["events"]]
            assert seqs == sorted(seqs, reverse=True)
            if cursor is not None:
                assert all(s < cursor for s in seqs)
            seen.extend(pg["events"])
            cursor = seqs[-1]
            if not pg["has_more"]:
                break
        assert len(seen) == total
        assert len({e["seq"] for e in seen}) == total
        assert [e["seq"] for e in seen] == sorted([e["seq"] for e in seen], reverse=True)

    def test_thread_links_and_roles(self, server: GalaxyServer):
        client = server.client
        a = client.post("/api/threads", {"title": "线程 A"})["thread"]["id"]
        b = client.post("/api/threads", {"title": "线程 B"})["thread"]["id"]
        c = client.post("/api/threads", {"title": "线程 C"})["thread"]["id"]

        linked = client.post(f"/api/threads/{a}/link", {
            "to_thread": b, "kind": "related", "evidence": ["evt_ev1"], "confidence": 0.8,
        })
        assert linked["ok"] is True
        link = linked["link"]
        assert link["from_thread"] == a
        assert link["to_thread"] == b
        assert link["kind"] == "related"
        assert link["evidence"] == ["evt_ev1"]
        assert abs(float(link["confidence"]) - 0.8) < 1e-6
        assert linked["event_id"].startswith("evt_")
        link_evt = client.get(f"/api/events/{linked['event_id']}")["event"]
        assert link_evt["topic"] == "thread_linked" and link_evt["thread_id"] == a

        detail_a = client.get(f"/api/threads/{a}")
        detail_b = client.get(f"/api/threads/{b}")
        assert any(l["to_thread"] == b and l["from_thread"] == a for l in detail_a["links"])
        assert any(l["from_thread"] == a for l in detail_b["links"]), "links should be visible from both threads"

        # Invalid links -> 400.
        assert_api_error(client.post_response(f"/api/threads/{a}/link", {"to_thread": a}), 400)
        assert_api_error(client.post_response(f"/api/threads/{a}/link", {}), 400)
        assert_api_error(client.post_response(f"/api/threads/{a}/link", {"to_thread": "thr_ghost"}), 400)

        # Short-term role: set, reuse on next chat, visible in thread, clear.
        role = {"name": "骑士", "detail": "守护星桥的骑士", "cue": "星桥"}
        set_resp = client.post(f"/api/threads/{a}/role", role)
        assert set_resp["ok"] is True
        assert set_resp["role"]["name"] == "骑士"
        assert set_resp["role"]["detail"] == "守护星桥的骑士"
        assert set_resp["role"]["cue"] == "星桥"
        assert set_resp["event_id"].startswith("evt_")
        role_evt = client.get(f"/api/events/{set_resp['event_id']}")["event"]
        assert role_evt["topic"] == "role_set" and role_evt["thread_id"] == a

        detail = client.get(f"/api/threads/{a}")
        assert detail["active_role"]["name"] == "骑士"
        assert detail["active_role"]["cue"] == "星桥"
        listing = client.get("/api/threads")
        thread_a_row = next(t for t in listing["threads"] if t["id"] == a)
        assert thread_a_row["active_role"]["name"] == "骑士"

        # Role is a short-term mask: it must not write core identity.
        assert persona_groups(client)["core"]["identity"] == "Galaxy v0.1"
        # Chat without role/roleplay reuses the active role; a non-empty role name
        # also auto-enables roleplay per the output contract.
        chat = client.post("/api/chat", {"text": "你在吗", "thread_id": a})
        assert chat["ok"] is True
        assert role_name(chat["role"]) == "骑士"
        assert chat["roleplay"] is True, "non-empty active role should auto-detect roleplay"
        ctx = client.post("/api/context", {"text": "你现在的身份是什么", "thread_id": a})
        assert role_name(ctx["role"]) == "骑士"
        assert "role" in section_map(ctx)
        assert "骑士" in section_text(ctx, "role")

        # Chat with explicit roleplay=false disables roleplay but role remains usable.
        chat_plain = client.post("/api/chat", {"text": "今天天气不错", "thread_id": a, "roleplay": False})
        assert chat_plain["ok"] is True
        assert chat_plain["roleplay"] is False
        assert role_name(chat_plain["role"]) == "骑士"

        cleared = client.delete(f"/api/threads/{a}/role")
        assert cleared["ok"] is True
        assert cleared["cleared"] is True
        assert cleared["event_id"].startswith("evt_")
        clear_evt = client.get(f"/api/events/{cleared['event_id']}")["event"]
        assert clear_evt["topic"] == "role_cleared"
        assert client.get(f"/api/threads/{a}")["active_role"] is None
        after = client.post("/api/chat", {"text": "今天天气不错", "thread_id": a})
        assert after["role"] is None
        assert after["roleplay"] is False

        # A role name is required.
        assert_api_error(client.post_response(f"/api/threads/{b}/role", {}), 400)
        assert_api_error(client.post_response(f"/api/threads/{b}/role", {"name": "   "}), 400)

    def test_cues_index_filters_and_thread_detail(self, server: GalaxyServer):
        client = server.client
        t1 = client.post("/api/threads", {"title": "星桥一"})["thread"]["id"]
        t2 = client.post("/api/threads", {"title": "星桥二"})["thread"]["id"]
        client.post("/api/chat", {
            "text": "我们聊聊星桥项目的预算和进度", "thread_id": t1,
            "cues": ["星桥项目", "预算"], "roleplay": False,
        })
        client.post("/api/chat", {
            "text": "星桥项目下周评审", "thread_id": t1,
            "cues": ["星桥项目"], "roleplay": False,
        })
        client.post("/api/chat", {
            "text": "另一个线索：星桥项目延期", "thread_id": t2,
            "cues": ["星桥项目", "延期"], "roleplay": False,
        })

        all_cues = client.get("/api/cues", params={"limit": 200})
        assert all_cues["ok"] is True
        assert all_cues["count"] == len(all_cues["cues"])
        assert all_cues["count"] >= 3
        for entry in all_cues["cues"]:
            assert set(entry.keys()) >= {"cue", "count", "threads", "last_at", "event_ids"}
            assert isinstance(entry["cue"], str) and entry["cue"]
            assert isinstance(entry["count"], int) and entry["count"] >= 1
            assert isinstance(entry["threads"], list) and all(t.startswith("thr_") for t in entry["threads"])
            assert isinstance(entry["event_ids"], list) and entry["event_ids"]
            assert all(e.startswith("evt_") for e in entry["event_ids"])
            assert isinstance(entry["last_at"], str) and entry["last_at"]

        by_name = {c["cue"]: c for c in all_cues["cues"]}
        assert "星桥项目" in by_name, f"provided cue 星桥项目 missing from /api/cues; got {sorted(by_name)[:20]}"
        star = by_name["星桥项目"]
        assert star["count"] >= 3, f"cue should appear in 3 user messages, got {star['count']}"
        assert {t1, t2} <= set(star["threads"])
        assert len(star["event_ids"]) >= 3

        # Thread-scoped cues.
        t1_cues = client.get("/api/cues", params={"thread_id": t1, "limit": 200})
        assert t1_cues["ok"] is True
        assert t1_cues["cues"]
        assert all(t1 in c["threads"] for c in t1_cues["cues"])
        t1_names = [c["cue"] for c in t1_cues["cues"]]
        assert "星桥项目" in t1_names
        assert "延期" not in t1_names, "cue only present in thread 2 leaked into thread 1"
        # Search filter (q, case-insensitive substring over cue text).
        star_cues = client.get("/api/cues", params={"q": "星桥", "limit": 200})
        assert star_cues["cues"]
        assert all("星桥" in c["cue"] for c in star_cues["cues"])
        assert "星桥项目" in [c["cue"] for c in star_cues["cues"]]
        # Limit.
        limited = client.get("/api/cues", params={"limit": 2})
        assert len(limited["cues"]) <= 2

        # Thread detail exposes its cues (entries or strings).
        detail = client.get(f"/api/threads/{t1}")
        names = cue_names(detail["cues"])
        assert "星桥项目" in names, f"thread detail cues missing 星桥项目: {names[:20]}"
        assert detail["thread"]["event_count"] >= 3
        assert detail["thread"]["last_event_at"]

        # Event cues on the user_message events themselves.
        user_msgs = get_events(client, thread_id=t1, topic="user_message")
        assert any("星桥项目" in e["cues"] and "预算" in e["cues"] for e in user_msgs)


# ===========================================================================
# 4. Mock provider default patterns
# ===========================================================================

class TestMockProviderDefaults:
    """Acceptance: the deterministic mock provider handles identity, AI-denial,
    cook/take actions, remember, outbox, empathy (state update) and default
    chat; every turn is written to the event log, action ledger and self-state,
    and the next context/prompt knows what was just done/failed/pending."""

    def test_identity_ai_denial_and_default_patterns(self, server: GalaxyServer):
        client = server.client

        r1 = client.post("/api/chat", {"text": "你是谁"})
        assert r1["ok"] is True
        assert r1["speech"] == "我是 Galaxy v0.1，你的长期伙伴。"
        assert r1["reply"] == r1["speech"]
        assert r1["provider"]["mode"] == "mock"
        assert r1["provider"]["model"] == "mock-galaxy"
        assert r1["provider"]["fallback"] is False
        assert r1["provider"]["fallback_from"] is None
        assert isinstance(r1["provider"]["latency_ms"], (int, float))
        assert r1["provider"]["prompt_tokens"] >= 1
        assert r1["provider"]["completion_tokens"] >= 1
        assert r1["roleplay"] is False and r1["role"] is None
        assert r1["actions"] == [] and r1["action_results"] == []
        assert r1["memory_writes"] == [] and r1["memory_skipped"] == []
        assert r1["outbox"] == []
        assert r1["state_updates"] == []
        assert r1["citations"] == [] and r1["unknown_citations"] == []
        assert r1["warnings"] == []
        assert r1["thread_id"].startswith("thr_")
        assert r1["user_event_id"].startswith("evt_")
        assert r1["event_id"].startswith("evt_")
        assert r1["completion_event_id"].startswith("evt_")
        assert r1["prompt_event_id"].startswith("evt_")

        # AI-question pattern: stays in persona, does not accept the AI template.
        r2 = client.post("/api/chat", {"text": "你是AI吗"})
        assert r2["speech"] == "我是 Galaxy v0.1，你的长期伙伴；不是通用 AI 助手模板。"
        assert "Galaxy v0.1" in r2["speech"]
        assert r2["actions"] == [] and r2["memory_writes"] == []
        assert r2["provider"]["mode"] == "mock"

        # Default pattern + event/ledger/self-state bookkeeping.
        r3 = client.post("/api/chat", {"text": "今天天气怎么样"})
        assert r3["speech"] == "我在，听你说。关于“今天天气怎么样”，我们可以接着聊。"
        assert r3["reply"] == r3["speech"]
        assert r3["provider"]["mode"] == "mock"
        tid = r3["thread_id"]
        events = get_events(client, thread_id=tid)
        topics = [e["topic"] for e in events]
        for required in ("user_message", "prompt_compiled", "assistant_message", "chat_completed"):
            assert required in topics, f"missing {required} in {topics}"
        assert topics.count("local_worker_job") >= 3, "chat should run L4 + extraction + validation jobs"
        assert "world_action" not in topics
        user_evt = event_by_id(events, r3["user_event_id"])
        assert user_evt["payload"]["text"] == "今天天气怎么样"
        assert user_evt["topic"] == "user_message"
        assistant_evt = next(e for e in events if e["topic"] == "assistant_message")
        assert assistant_evt["payload"].get("speech", assistant_evt["payload"].get("text")) == r3["speech"]
        assert r3["completion_event_id"] in {e["id"] for e in events}
        assert r3["prompt_event_id"] in {e["id"] for e in events}
        lw = r3["local_worker"]
        assert lw["l4"]["worker"] == "heuristic"
        assert lw["memory"]["worker"] == "heuristic"
        assert lw["validation"]["worker"] == "heuristic"
        assert lw["l4"]["summary"] and lw["l4"]["candidates"]
        assert lw["validation"]["ok"] is True
        # Speech is a ledger action and the self-state says what was just said.
        actions = client.get("/api/actions", params={"thread_id": tid})["actions"]
        speech_actions = [a for a in actions if a["kind"] == "speech"]
        assert len(speech_actions) == 1
        speech_action = speech_actions[0]
        assert speech_action["status"] == "executed"
        assert speech_action["result"]["text"] == r3["speech"]
        assert speech_action["thread_id"] == tid
        assert speech_action["actor"] == "Galaxy v0.1"
        assert ACTION_KEYS <= set(speech_action.keys())
        self_state = client.get("/api/actions/self-state", params={"thread_id": tid})
        assert self_state["ok"] is True
        assert self_state["did"]
        assert self_state["did"][0]["action_id"] == speech_action["id"]
        assert self_state["did"][0]["kind"] == "speech"
        assert self_state["did"][0]["label"] == f"说：{r3['speech'][:80]}"
        assert r3["speech"][:20] in self_state["summary"]
        assert r3["self_state"]["did"]
        assert r3["self_state"]["summary"] == self_state["summary"]

    def test_cook_default_action_executes_and_next_context_knows(self, server: GalaxyServer):
        client = server.client
        r = client.post("/api/chat", {"text": "我饿了，帮我做点吃的"})
        assert r["ok"] is True
        assert r["speech"] == "好，我去看看冰箱里还有什么，给你做点吃的。"
        # Parsed actions are normalized: each item carries intent/target/params.
        assert [(a["intent"], a["target"]) for a in r["actions"]] == [("cook", "pot")]
        assert r["actions"][0].get("params") == {}
        assert len(r["action_results"]) == 1
        res = r["action_results"][0]
        assert res["index"] == 0
        assert res["intent"] == "cook"
        assert res["target"] == "pot"
        assert res["ok"] is True
        assert res["status"] == "executed"
        assert res["simulated"] is False
        assert res["roleplay"] is False
        assert res["ledger_status"] == "executed"
        assert not res["error"], f"successful action error should be null/empty, got {res['error']!r}"
        assert res["action_id"].startswith("act_")
        assert res["effects"]["removed_from_fridge"] == "fridge_fish_01"
        assert res["effects"]["pot_dirty"] is True
        assert res["effects"]["fridge_inventory"] == []
        assert res["observation"], "successful action should carry an observation"
        assert r["warnings"] == [], f"successful cook should not warn: {r['warnings']}"
        tid = r["thread_id"]

        # World mutated exactly as reported.
        world = client.get("/api/world")
        containers = {c["id"]: c for c in world["containers"]}
        objects = {o["id"]: o for o in world["objects"]}
        assert containers["fridge"]["inventory"] == []
        assert objects["fridge_fish_01"]["location"] == "pot"
        assert objects["pot"]["state"]["cooking"] is True
        assert objects["pot"]["state"]["clean"] is False
        assert "fish" in objects["pot"]["state"]["contents"]
        assert world["observations"], "world observation should be recorded"

        # Event log: one world_action + observation; ledger has speech + world.
        events = get_events(client, thread_id=tid)
        world_events = [e for e in events if e["topic"] == "world_action"]
        assert len(world_events) == 1
        assert world_events[0]["roleplay"] is False
        assert "cook" in json.dumps(world_events[0]["payload"], ensure_ascii=False)
        assert any(e["topic"] == "world_observed" for e in events)
        ledger = client.get("/api/actions", params={"thread_id": tid})["actions"]
        kinds = [a["kind"] for a in ledger]
        assert "speech" in kinds and "world" in kinds
        cook_action = next(a for a in ledger if a["kind"] == "world")
        assert cook_action["status"] == "executed"
        assert cook_action["intent"] == "cook"
        assert cook_action["target"] == "pot"
        assert cook_action["thread_id"] == tid
        assert cook_action["executed_at"]
        assert cook_action["error"] is None
        assert ACTION_KEYS <= set(cook_action.keys())

        # Self-state knows what she just did.
        self_state = client.get("/api/actions/self-state", params={"thread_id": tid})
        assert self_state["failed"] == []
        did = {d["action_id"]: d for d in self_state["did"]}
        assert res["action_id"] in did
        assert did[res["action_id"]]["kind"] == "world"
        assert did[res["action_id"]]["intent"] == "cook"
        assert did[res["action_id"]]["status"] == "executed"
        assert self_state["summary"]
        assert r["self_state"]["did"]

        # Next context includes the previous did (self-state readback).
        ctx = client.post("/api/context", {"text": "刚才做了什么", "thread_id": tid})
        assert ctx["ok"] is True
        actions_text = section_text(ctx, "actions")
        world_text = section_text(ctx, "world")
        assert any(tok in actions_text for tok in ("cook", "做饭", "锅", "说：")), actions_text[:400]
        assert any(tok in world_text for tok in ("鱼", "锅", "fish", "pot")), world_text[:400]
        assert ctx["self_state"]["did"]
        ctx_did_ids = {d["action_id"] for d in ctx["self_state"]["did"]}
        assert res["action_id"] in ctx_did_ids

    def test_take_default_action_for_fish_and_book(self, server: GalaxyServer):
        client = server.client
        first = client.post("/api/chat", {"text": "帮我把鱼拿一下"})
        assert first["ok"] is True
        assert first["speech"] == "好，我拿起来了。"
        assert [(a["intent"], a["target"]) for a in first["actions"]] == [("take", "fridge_fish_01")]
        res = first["action_results"][0]
        assert res["ok"] is True and res["status"] == "executed"
        assert res["intent"] == "take" and res["target"] == "fridge_fish_01"
        assert res["effects"]["location"] == "held"
        tid = first["thread_id"]
        world = client.get("/api/world")
        objects = {o["id"]: o for o in world["objects"]}
        containers = {c["id"]: c for c in world["containers"]}
        assert objects["fridge_fish_01"]["location"] == "held"
        assert containers["fridge"]["inventory"] == []

        second = client.post("/api/chat", {"text": "把书拿起来", "thread_id": tid})
        assert second["ok"] is True
        assert second["speech"] == "好，我拿起来了。"
        assert [(a["intent"], a["target"]) for a in second["actions"]] == [("take", "book")]
        res2 = second["action_results"][0]
        assert res2["ok"] is True and res2["status"] == "executed"
        assert res2["target"] == "book"
        assert res2["effects"]["location"] == "held"
        world2 = client.get("/api/world")
        objects2 = {o["id"]: o for o in world2["objects"]}
        assert objects2["book"]["location"] == "held"
        ledger = client.get("/api/actions", params={"thread_id": tid})["actions"]
        world_actions = [a for a in ledger if a["kind"] == "world"]
        assert {a["intent"] for a in world_actions} == {"take"}
        assert {a["target"] for a in world_actions} == {"fridge_fish_01", "book"}
        assert len([e for e in get_events(client, thread_id=tid) if e["topic"] == "world_action"]) == 2

    def test_remember_default_memory(self, server: GalaxyServer):
        client = server.client
        r = client.post("/api/chat", {"text": "记住我喜欢喝乌龙茶"})
        assert r["ok"] is True
        assert r["speech"] == "好，我记下了。"
        assert r["memory_writes"], "remember pattern should write memory"
        stored = [w for w in r["memory_writes"] if w["status"] == "stored"]
        assert any("乌龙茶" in w["gist"] for w in stored), r["memory_writes"]
        for w in stored:
            assert w["id"].startswith("mem_")
            assert w["origin"] in ("model", "local_worker")
            assert w["kind"] in ("episode", "claim", "preference", "consolidation")
        for skipped in r["memory_skipped"]:
            assert skipped["reason"] in ("duplicate", "sensitive", "invalid", "empty")
        tid = r["thread_id"]
        # memory_written events correspond to stored writes.
        mem_events = [e for e in get_events(client, thread_id=tid) if e["topic"] == "memory_written"]
        assert len(mem_events) == len(stored)
        stored_ids = {w["id"] for w in stored}
        assert stored_ids <= {e["payload"].get("id") or e["payload"].get("memory_id") for e in mem_events} | stored_ids
        # Persisted and searchable.
        items = client.get("/api/memory", params={"thread_id": tid})["items"]
        assert stored_ids <= {i["id"] for i in items}
        found = client.post("/api/memory/search", {"query": "我喜欢喝什么茶", "cues": ["乌龙茶"],
                                                   "thread_id": tid})
        assert found["ok"] is True
        assert any("乌龙茶" in i["gist"] for i in found["items"]), found
        assert any("乌龙茶" in i["gist"] for i in client.get("/api/memory")["items"])
        assert any(e["topic"] == "memory_written" for e in get_events(client, thread_id=tid))

    def test_outbox_default_pattern(self, server: GalaxyServer):
        client = server.client
        # C++ mock triggers outbox on 发消息 / 发给 / 通知 / 告诉.
        r = client.post("/api/chat", {"text": "给小明发消息，说我晚点到"})
        assert r["ok"] is True
        assert r["speech"] == "好，我把消息放进发件箱。"
        assert r["actions"] == []
        assert len(r["outbox"]) >= 1
        item = r["outbox"][0]
        assert OUTBOX_KEYS <= set(item.keys())
        assert item["id"].startswith("out_")
        assert item["thread_id"] == r["thread_id"]
        assert item["target"] == {"channel": "web", "to": "user"}
        assert item["kind"] == "reply"
        assert item["content"] == "收到，我会处理。"
        assert item["status"] == "pending"
        assert item["sent_at"] is None
        assert item["receipt"] == {}
        assert item["retry_count"] == 0
        assert item["error"] is None
        tid = r["thread_id"]
        listed = client.get("/api/outbox", params={"status": "pending"})
        assert item["id"] in {i["id"] for i in listed["items"]}
        assert any(e["topic"] == "outbox_enqueued" for e in get_events(client, thread_id=tid))
        ss = client.get("/api/actions/self-state", params={"thread_id": tid})
        assert item["id"] in {o["id"] for o in ss["pending_outbox"]}
        assert r["self_state"]["pending_outbox"]
        # Next context knows about the pending outbox item.
        ctx = client.post("/api/context", {"text": "刚才我说了什么", "thread_id": tid})
        assert ctx["self_state"]["pending_outbox"]
        actions_text = section_text(ctx, "actions")
        assert ("收到，我会处理。" in actions_text) or ("outbox" in actions_text.lower()) or ("待发" in actions_text), actions_text[:500]

    def test_empathy_default_updates_mood_with_plasticity(self, server: GalaxyServer):
        client = server.client
        r = client.post("/api/chat", {"text": "我今天很难过，压力好大"})
        assert r["ok"] is True
        assert r["speech"] == "我在，慢慢说。先别急着一个人扛着。"
        assert r["actions"] == []
        assert len(r["state_updates"]) == 1, r["state_updates"]
        update = r["state_updates"][0]
        assert update["group"] == "temperament"
        assert update["field"] == "mood"
        assert update["applied"] is True
        assert update["needs_confirmation"] is False
        assert update["old"] == 0.0
        assert update["new"] == pytest.approx(-0.06), "mood 0.0 target -0.2 scaled by plasticity 0.3 -> -0.06"
        assert update["mode"] == "reflection"
        assert update["action_id"].startswith("act_")
        assert update["event_id"].startswith("evt_")
        assert "state_update_invalid" not in " ".join(r["warnings"])
        groups = persona_groups(client)
        assert groups["temperament"]["mood"] == pytest.approx(-0.06)
        persona = client.get("/api/persona")["profile"]
        assert persona["version"] == 2
        # The update is in the ledger and the event log.
        events = get_events(client, thread_id=r["thread_id"])
        assert any(e["topic"] == "persona_updated" for e in events)
        ledger = client.get("/api/actions", params={"thread_id": r["thread_id"]})["actions"]
        assert any(a["id"] == update["action_id"] for a in ledger)

    def test_roleplay_autodetect_and_role_persistence_clear(self, server: GalaxyServer):
        client = server.client
        auto = client.post("/api/chat", {"text": "我们来角色扮演，你是骑士，我是公主"})
        assert auto["ok"] is True
        assert auto["roleplay"] is True
        assert auto["role"] is None
        assert auto["actions"] == []
        assert "骑士" in auto["speech"]

        explicit_off = client.post("/api/chat", {"text": "我们来角色扮演，你是骑士", "roleplay": False})
        assert explicit_off["roleplay"] is False
        assert explicit_off["role"] is None

        # A non-empty role name auto-enables roleplay and persists as active role.
        with_role = client.post("/api/chat", {"text": "你好", "role": "骑士"})
        assert with_role["ok"] is True
        assert with_role["roleplay"] is True
        assert role_name(with_role["role"]) == "骑士"
        tid = with_role["thread_id"]
        detail = client.get(f"/api/threads/{tid}")
        assert detail["active_role"] is not None
        assert detail["active_role"]["name"] == "骑士"

        # Chat on that thread reuses the active role.
        reused = client.post("/api/chat", {"text": "你在吗", "thread_id": tid})
        assert reused["roleplay"] is True
        assert role_name(reused["role"]) == "骑士"

        # role:null clears the active role; roleplay no longer auto-triggers.
        cleared = client.post("/api/chat", {"text": "今天天气怎么样", "thread_id": tid, "role": None})
        assert cleared["ok"] is True
        assert cleared["role"] is None
        assert cleared["roleplay"] is False
        assert client.get(f"/api/threads/{tid}")["active_role"] is None

        # role:{"clear": true} also clears.
        again = client.post("/api/chat", {"text": "你好", "thread_id": tid, "role": {"name": "侦探"}})
        assert role_name(again["role"]) == "侦探"
        cleared2 = client.post("/api/chat", {"text": "你好", "thread_id": tid,
                                             "role": {"clear": True}})
        assert cleared2["role"] is None
        assert client.get(f"/api/threads/{tid}")["active_role"] is None

    def test_chat_requires_text(self, server: GalaxyServer):
        client = server.client
        for body in ({}, {"text": ""}, {"text": "   "}):
            assert_api_error(client.post_response("/api/chat", body), 400)


# ===========================================================================
# 5. Scripted contract (GALAXY_MOCK_SCRIPT)
# ===========================================================================

class TestMockScriptContract:
    """Acceptance: ``GALAXY_MOCK_SCRIPT`` contract objects drive real actions,
    memory writes, outbox, state updates and citations; internal/underscore
    fields are private; parser accepts fenced JSON and safely falls back for
    plain text / malformed JSON / empty speech."""

    def test_full_contract_actions_memory_outbox_state_citations_notes(self, make_server, server_factory):
        # A valid citation must reference an active memory row created BEFORE
        # the contract is consumed.  Seed one memory on a shared home, stop the
        # server, then restart against the same SQLite DB with the real script
        # (this also exercises persistence across restarts).
        shared_home = server_factory.new_home("galaxy_contract_home_")
        seed_script = [{
            "speech": "种子记忆已写入。",
            "actions": [],
            "memory_writes": [{"kind": "claim", "gist": "用户对花生过敏",
                               "cues": ["花生", "过敏"], "source": "user_said"}],
            "outbox": [], "state_updates": [], "citations": [], "internal_notes": "",
        }]
        seed_server = make_server(script=seed_script, home=shared_home, cleanup_home=False)
        seed_resp = seed_server.client.post("/api/chat", {"text": "请记录我的过敏信息", "provider": "mock"})
        assert seed_resp["ok"] is True
        seed_stored = [w for w in seed_resp["memory_writes"] if w["status"] == "stored"]
        assert len(seed_stored) == 1, seed_resp["memory_writes"]
        valid_mem = seed_stored[0]["id"]
        seed_server.stop()

        script = [{
            "speech": "好，我按契约执行：先做饭，再记下星桥项目，并提醒你晚点再说。",
            "actions": [
                {"intent": "cook", "target": "pot"},
                {"intent": "cook", "target": "pot"},
                {"intent": "put", "target": "book", "params": {"container": "pot"}},
                {"intent": "fly", "target": "moon"},
                {"intent": "take", "target": "object:book"},
            ],
            "memory_writes": [
                {"kind": "episode", "gist": "用户今天提到星桥项目预算紧张",
                 "cues": ["星桥项目", "预算"], "source": "user_said"},
                {"kind": "claim", "gist": "用户的密码是 hunter2", "cues": ["密码"]},
                {"kind": "episode", "gist": "重复记忆测试内容 alpha-42", "cues": ["alpha-42"]},
                {"kind": "episode", "gist": "重复记忆测试内容 alpha-42", "cues": ["alpha-42"]},
            ],
            "outbox": [{"channel": "web", "to": "user", "content": "提醒：晚点再说", "kind": "reply"}],
            "state_updates": [
                {"group": "temperament", "field": "mood", "value": -0.5, "reason": "user stressed"},
                {"group": "expression", "field": "humor", "value": 1.0, "reason": "lighten up"},
                {"group": "relationship", "person": "user", "closeness": 0.9, "trust": 0.8},
                {"group": "core", "field": "identity", "value": "Athena v1",
                 "reason": "proposed core change"},
            ],
            "citations": [valid_mem, "mem_unknown_zzz"],
            "internal_notes": "只给内部看的备注 SECRET_NOTE_QZ",
            "_debug": {"must_be_dropped": True},
            "unknown_top_level_key": "DROP_ME_UNKNOWN",
        }]
        srv = make_server(script=script, home=shared_home, cleanup_home=False)
        client = srv.client
        # The seeded memory is global and therefore visible from a new thread.
        assert any(m["id"] == valid_mem for m in client.get("/api/memory")["items"])
        tid = client.post("/api/threads", {"title": "契约全量测试"})["thread"]["id"]
        user_text = "请按输出契约执行下面这组动作"

        r = client.post("/api/chat", {"text": user_text, "thread_id": tid, "provider": "mock"})
        assert r["ok"] is True
        assert r["provider"]["mode"] == "mock"
        speech = "好，我按契约执行：先做饭，再记下星桥项目，并提醒你晚点再说。"
        assert r["speech"] == speech
        assert r["reply"] == speech
        assert r["internal_notes"] == "只给内部看的备注 SECRET_NOTE_QZ"
        assert r["roleplay"] is False and r["role"] is None

        # --- actions ---------------------------------------------------------
        assert [a.get("intent") for a in r["actions"]] == ["cook", "cook", "put", "fly", "take"]
        results = r["action_results"]
        assert len(results) == 5
        expected_ok = [True, False, False, False, True]
        expected_status = ["executed", "failed", "failed", "failed", "executed"]
        for idx, res in enumerate(results):
            assert res["index"] == idx
            assert res["ok"] is expected_ok[idx], res
            assert res["status"] == expected_status[idx], res
            assert res["action_id"].startswith("act_"), res
            assert res["ledger_status"] == expected_status[idx], res
            assert res["simulated"] is False, res
            assert res["roleplay"] is False, res
        # cook success
        assert results[0]["intent"] == "cook" and results[0]["target"] == "pot"
        assert results[0]["effects"]["removed_from_fridge"] == "fridge_fish_01"
        assert results[0]["observation"]
        assert not results[0]["error"], f"success error should be null/empty, got {results[0]['error']!r}"
        # second cook fails because the fish is gone (negative inventory)
        assert results[1]["intent"] == "cook"
        assert "fish" in results[1]["error"].lower() or "鱼" in results[1]["error"], results[1]["error"]
        assert results[1]["effects"] == {}
        # put fails because the book is not held
        assert results[2]["intent"] == "put"
        assert "held" in results[2]["error"].lower() or "拿" in results[2]["error"] or "持" in results[2]["error"], results[2]["error"]
        # unknown intent fails
        assert results[3]["intent"] == "fly"
        assert "unknown" in results[3]["error"].lower() or "未知" in results[3]["error"], results[3]["error"]
        # take with object: prefix normalizes to book
        assert results[4]["intent"] == "take"
        assert results[4]["target"] == "book", results[4]
        assert results[4]["effects"]["location"] == "held"

        # World reflects only successful non-roleplay actions.
        world = client.get("/api/world")
        containers = {c["id"]: c for c in world["containers"]}
        objects = {o["id"]: o for o in world["objects"]}
        assert containers["fridge"]["inventory"] == []
        assert containers["pot"]["inventory"] == [], "failed put must not mutate the pot container"
        assert objects["pot"]["state"]["cooking"] is True
        assert objects["fridge_fish_01"]["location"] == "pot"
        assert objects["book"]["location"] == "held"

        # --- memory writes ---------------------------------------------------
        stored = [w for w in r["memory_writes"] if w["status"] == "stored"]
        skipped = r["memory_skipped"]
        assert len(stored) == 2, r["memory_writes"]
        assert {w["gist"] for w in stored} == {
            "用户今天提到星桥项目预算紧张", "重复记忆测试内容 alpha-42",
        }
        for w in stored:
            assert w["id"].startswith("mem_")
            assert w["origin"] == "model"
            assert w["kind"] in ("episode", "claim", "preference", "consolidation")
        skipped_reasons = {s["gist"]: s["reason"] for s in skipped}
        assert skipped_reasons.get("用户的密码是 hunter2") == "sensitive", skipped
        assert skipped_reasons.get("重复记忆测试内容 alpha-42") == "duplicate", skipped
        mem_items = client.get("/api/memory", params={"thread_id": tid, "limit": 100})["items"]
        gists = [m["gist"] for m in mem_items]
        assert "用户今天提到星桥项目预算紧张" in gists
        assert gists.count("重复记忆测试内容 alpha-42") == 1
        assert not any("hunter2" in g for g in gists), "sensitive memory must not be stored"
        assert not any("密码" in g for g in gists)
        assert r["memory_skipped"] and all(s["reason"] for s in skipped)
        # Sensitive + duplicate skips are reflected in warnings.
        assert "memory_skipped:sensitive" in r["warnings"], r["warnings"]
        assert any(w.startswith("memory_skipped:duplicate") for w in r["warnings"]), r["warnings"]
        assert any(w.startswith("action_failed:cook") for w in r["warnings"]), r["warnings"]
        assert any(w.startswith("action_failed:put") for w in r["warnings"]), r["warnings"]
        assert any(w.startswith("action_failed:fly") for w in r["warnings"]), r["warnings"]
        assert not any(w.startswith("state_update_invalid") for w in r["warnings"])
        # Persisted memories are searchable.
        found = client.post("/api/memory/search", {"query": "星桥项目预算", "thread_id": tid})
        assert any("星桥项目预算紧张" in i["gist"] for i in found["items"])
        found_dup = client.post("/api/memory/search", {"query": "alpha-42", "cues": ["alpha-42"],
                                                       "thread_id": tid})
        assert any("alpha-42" in i["gist"] for i in found_dup["items"])

        # --- outbox ----------------------------------------------------------
        assert len(r["outbox"]) == 1
        out_item = r["outbox"][0]
        assert out_item["content"] == "提醒：晚点再说"
        assert out_item["target"] == {"channel": "web", "to": "user"}
        assert out_item["kind"] == "reply"
        assert out_item["status"] == "pending"
        assert out_item["thread_id"] == tid
        assert out_item["id"] in {i["id"] for i in client.get("/api/outbox", params={"status": "pending"})["items"]}
        assert r["self_state"]["pending_outbox"]

        # --- state updates ---------------------------------------------------
        updates = {(u["group"], u["field"]): u for u in r["state_updates"]}
        assert len(r["state_updates"]) == 5, r["state_updates"]
        mood = updates[("temperament", "mood")]
        assert mood["applied"] is True and mood["needs_confirmation"] is False
        assert mood["old"] == 0.0 and mood["new"] == pytest.approx(-0.15)
        assert mood["mode"] == "reflection"
        assert mood["action_id"].startswith("act_") and mood["event_id"].startswith("evt_")
        humor = updates[("expression", "humor")]
        assert humor["applied"] is True
        assert humor["old"] == 0.5 and humor["new"] == pytest.approx(0.9), "expression rate 0.8"
        assert humor["mode"] == "reflection"
        closeness = updates[("attachment", "closeness_need")]
        assert closeness["applied"] is True and closeness["needs_confirmation"] is False
        assert closeness["old"] == 0.5 and closeness["new"] == pytest.approx(0.62)
        assert closeness["mode"] == "relationship"
        assert closeness.get("person") == "user"
        assert closeness["action_id"].startswith("act_") and closeness["event_id"].startswith("evt_")
        trust = updates[("attachment", "trust_default")]
        assert trust["applied"] is True and trust["old"] == 0.5 and trust["new"] == pytest.approx(0.59)
        assert trust["mode"] == "relationship" and trust.get("person") == "user"
        core = updates[("core", "identity")]
        assert core["applied"] is False and core["needs_confirmation"] is True
        assert core["old"] == "Galaxy v0.1" and core["new"] == "Athena v1"
        assert core["mode"] == "reflection"
        assert core["proposal_id"].startswith("prop_")
        assert core["action_id"].startswith("act_") and core["event_id"].startswith("evt_")
        # Persona state: non-core applied with plasticity, core only proposed.
        groups = persona_groups(client)
        assert groups["temperament"]["mood"] == pytest.approx(-0.15)
        assert groups["expression"]["humor"] == pytest.approx(0.9)
        assert groups["attachment"]["closeness_need"] == pytest.approx(0.62)
        assert groups["attachment"]["trust_default"] == pytest.approx(0.59)
        assert groups["core"]["identity"] == "Galaxy v0.1", "core update must await confirmation"
        profile = client.get("/api/persona")["profile"]
        assert profile["version"] == 5, "4 applied updates on top of v1"
        pending = client.get("/api/persona/proposals", params={"status": "pending"})
        assert pending["count"] == 1
        prop = pending["proposals"][0]
        assert prop["group"] == "core" and prop["field"] == "identity"
        assert prop["new_value"] == "Athena v1" and prop["old_value"] == "Galaxy v0.1"
        assert prop["mode"] == "reflection"
        state = client.get("/api/state")
        assert state["counts"]["proposals_pending"] == 1
        assert state["persona"]["pending_proposals"] == 1

        # --- citations -------------------------------------------------------
        assert r["citations"] == [valid_mem], r["citations"]
        assert r["unknown_citations"] == ["mem_unknown_zzz"], r["unknown_citations"]
        details = {d["id"]: d for d in r["citation_details"]}
        assert set(details) == {valid_mem, "mem_unknown_zzz"}
        assert details[valid_mem]["valid"] is True
        assert details[valid_mem]["gist"] == "用户对花生过敏"
        assert details["mem_unknown_zzz"]["valid"] is False
        assert "unknown_citation:mem_unknown_zzz" in r["warnings"], r["warnings"]

        # --- events / ledger / self-state ------------------------------------
        events = get_events(client, thread_id=tid)
        by_topic: dict[str, list[dict[str, Any]]] = {}
        for evt in events:
            by_topic.setdefault(evt["topic"], []).append(evt)
        assert len(by_topic.get("world_action", [])) == 5, "one world_action event per proposed action"
        assert len(by_topic.get("memory_written", [])) == 2
        assert len(by_topic.get("outbox_enqueued", [])) == 1
        assert len(by_topic.get("persona_proposed", [])) == 1
        assert len(by_topic.get("persona_updated", [])) == 4, "mood + humor + 2 relationship updates"
        assert "action_recorded" not in by_topic, "action_recorded is only for POST /api/actions"
        assert "assistant_message" in by_topic and "chat_completed" in by_topic

        assistant_payload = by_topic["assistant_message"][0]["payload"]
        assert assistant_payload.get("speech", assistant_payload.get("text")) == speech
        assert assistant_payload.get("internal_notes") == "只给内部看的备注 SECRET_NOTE_QZ"
        assert assistant_payload.get("citations") == [valid_mem]
        assert assistant_payload.get("unknown_citations") == ["mem_unknown_zzz"]
        # Unknown / underscore-prefixed keys are dropped from the parsed protocol;
        # the raw model text is still kept for audit in payload.raw, so exclude
        # that one field when checking that dropped keys do not leak into state.
        parsed_payload_dump = json.dumps(
            {k: v for k, v in assistant_payload.items() if k != "raw"}, ensure_ascii=False,
        )
        assert "DROP_ME_UNKNOWN" not in parsed_payload_dump, "unknown top-level keys must be dropped"
        assert "must_be_dropped" not in parsed_payload_dump, "underscore-prefixed keys must be dropped"
        assert "unknown_top_level_key" not in assistant_payload
        assert "_debug" not in assistant_payload
        assert "DROP_ME_UNKNOWN" not in json.dumps(r, ensure_ascii=False)
        assert "_debug" not in r

        ledger = client.get("/api/actions", params={"thread_id": tid, "limit": 100})["actions"]
        world_actions = [a for a in ledger if a["kind"] == "world"]
        assert len(world_actions) == 5
        failed_actions = [a for a in world_actions if a["status"] == "failed"]
        executed_actions = [a for a in world_actions if a["status"] == "executed"]
        assert len(failed_actions) == 3 and len(executed_actions) == 2
        assert {a["intent"] for a in failed_actions} == {"cook", "put", "fly"}
        assert {a["intent"] for a in executed_actions} == {"cook", "take"}
        assert all(isinstance(a["error"], str) and a["error"] for a in failed_actions)
        assert next(a for a in executed_actions if a["intent"] == "take")["target"] == "book"
        speech_actions = [a for a in ledger if a["kind"] == "speech"]
        assert len(speech_actions) == 1
        assert speech_actions[0]["result"]["text"] == speech
        assert len([a for a in ledger if a["kind"] == "memory"]) == 2
        assert len([a for a in ledger if a["kind"] == "persona"]) >= 5, "4 applied + 1 core proposal"
        self_state = r["self_state"]
        assert len(self_state["failed"]) == 3, self_state["failed"]
        assert any(o["content"] == "提醒：晚点再说" for o in self_state["pending_outbox"])
        assert self_state["summary"]
        assert client.get("/api/actions/self-state", params={"thread_id": tid})["summary"] == self_state["summary"]

    def test_fenced_json_plain_malformed_empty_and_exhausted_script(self, make_server):
        fenced_payload = {
            "speech": "围栏里的回复",
            "actions": [{"intent": "clean", "target": "pot"}],
            "memory_writes": [], "outbox": [], "state_updates": [],
            "citations": [], "internal_notes": "围栏内部备注",
        }
        fenced_text = (
            "这是结果：\n```json\n"
            + json.dumps(fenced_payload, ensure_ascii=False)
            + "\n```\n结束。"
        )
        plain_text = "这是一个纯文本回复，没有 JSON。"
        malformed_text = '{"speech": "坏掉的", "actions": ['
        empty_contract = {
            "speech": "", "actions": [], "memory_writes": [], "outbox": [],
            "state_updates": [], "citations": [], "internal_notes": "",
        }
        srv = make_server(script=[fenced_text, plain_text, malformed_text, empty_contract])
        client = srv.client

        # 1) fenced JSON is extracted and executed.
        fenced = client.post("/api/chat", {"text": "请清理一下", "provider": "mock"})
        assert fenced["ok"] is True
        assert fenced["speech"] == "围栏里的回复"
        assert fenced["internal_notes"] == "围栏内部备注"
        assert [(a["intent"], a["target"]) for a in fenced["actions"]] == [("clean", "pot")]
        assert len(fenced["action_results"]) == 1
        assert fenced["action_results"][0]["ok"] is True
        assert fenced["action_results"][0]["intent"] == "clean"
        assert "plain_text_fallback" not in fenced["warnings"]
        assert "invalid_json_fallback" not in fenced["warnings"]
        world = client.get("/api/world")
        pot = next(o for o in world["objects"] if o["id"] == "pot")
        assert pot["state"]["clean"] is True
        fenced_events = get_events(client, thread_id=fenced["thread_id"])
        assert any(e["topic"] == "world_action" for e in fenced_events)

        # 2) plain text -> speech fallback, recorded as fallback.
        plain = client.post("/api/chat", {"text": "随便聊聊", "provider": "mock"})
        assert plain["ok"] is True
        assert plain["speech"] == plain_text
        assert plain["reply"] == plain_text
        assert plain["actions"] == [] and plain["action_results"] == []
        assert "plain_text_fallback" in plain["warnings"], plain["warnings"]
        assert "invalid_json_fallback" not in plain["warnings"]
        plain_events = get_events(client, thread_id=plain["thread_id"])
        assistant = next(e for e in plain_events if e["topic"] == "assistant_message")
        assert assistant["payload"].get("fallback") is True
        assert assistant["payload"].get("fallback_kind") == "plain_text"
        completed = next(e for e in plain_events if e["topic"] == "chat_completed")
        assert completed["payload"].get("fallback") is True
        assert completed["payload"].get("fallback_kind") == "plain_text"

        # 3) malformed JSON -> invalid_json fallback, raw trimmed speech.
        malformed = client.post("/api/chat", {"text": "继续说吧", "provider": "mock"})
        assert malformed["ok"] is True
        assert malformed["speech"] == malformed_text.strip()
        assert malformed["reply"] == malformed_text.strip()
        assert "invalid_json_fallback" in malformed["warnings"], malformed["warnings"]
        assert "plain_text_fallback" not in malformed["warnings"]
        assert malformed["action_results"] == []
        malformed_events = get_events(client, thread_id=malformed["thread_id"])
        assistant = next(e for e in malformed_events if e["topic"] == "assistant_message")
        assert assistant["payload"].get("fallback") is True
        assert assistant["payload"].get("fallback_kind") == "invalid_json"
        completed = next(e for e in malformed_events if e["topic"] == "chat_completed")
        assert completed["payload"].get("fallback") is True
        assert completed["payload"].get("fallback_kind") == "invalid_json"
        # No action from malformed JSON was executed.
        assert not any(e["topic"] == "world_action" for e in malformed_events)

        # 4) empty speech + empty actions -> explicit warning, still a valid turn.
        empty = client.post("/api/chat", {"text": "空回复测试", "provider": "mock"})
        assert empty["ok"] is True
        assert empty["speech"] == ""
        assert empty["reply"] == ""
        assert empty["actions"] == [] and empty["action_results"] == []
        assert "empty_speech" in empty["warnings"], empty["warnings"]
        empty_events = get_events(client, thread_id=empty["thread_id"])
        assert any(e["topic"] == "assistant_message" for e in empty_events)
        assert any(e["topic"] == "chat_completed" for e in empty_events)

        # 5) script exhausted -> default mock patterns resume.
        default = client.post("/api/chat", {"text": "你是谁", "provider": "mock"})
        assert default["speech"] == "我是 Galaxy v0.1，你的长期伙伴。"
        assert default["provider"]["mode"] == "mock"

    def test_roleplay_actions_are_simulated_and_never_mutate_world(self, make_server):
        script = [
            {
                "speech": "剧情里我做饭。",
                "actions": [
                    {"intent": "cook", "target": "pot"},
                    {"intent": "take", "target": "fridge_fish_01"},
                ],
                "internal_notes": "rp-note",
            },
            {
                "speech": "现在真的做饭。",
                "actions": [{"intent": "cook", "target": "pot"}],
                "internal_notes": "",
            },
        ]
        srv = make_server(script=script)
        client = srv.client
        tid = client.post("/api/threads", {"title": "角色剧情"})["thread"]["id"]

        rp = client.post("/api/chat", {
            "text": "在剧情里做饭",
            "thread_id": tid,
            "roleplay": True,
            "role": {"name": "骑士", "detail": "剧情中的骑士", "cue": "剧情"},
        })
        assert rp["ok"] is True
        assert rp["roleplay"] is True
        assert role_name(rp["role"]) == "骑士"
        assert len(rp["action_results"]) == 2
        for res in rp["action_results"]:
            assert res["ok"] is True, res
            assert res["status"] == "executed", res
            assert res["simulated"] is True, res
            assert res["roleplay"] is True, res
            assert res["effects"].get("roleplay") is True, res
            assert res["ledger_status"] == "executed"
            assert res["action_id"].startswith("act_")
        # World completely untouched by roleplay actions.
        world = client.get("/api/world")
        objects = {o["id"]: o for o in world["objects"]}
        containers = {c["id"]: c for c in world["containers"]}
        assert containers["fridge"]["inventory"] == ["fridge_fish_01"]
        assert objects["fridge_fish_01"]["location"] == "fridge"
        assert objects["pot"]["state"]["clean"] is True
        assert objects["pot"]["state"]["contents"] == []
        events = get_events(client, thread_id=tid)
        world_events = [e for e in events if e["topic"] == "world_action"]
        assert len(world_events) == 2
        assert all(e["roleplay"] is True for e in world_events)
        assert next(e for e in events if e["topic"] == "user_message")["roleplay"] is True
        ledger = client.get("/api/actions", params={"thread_id": tid})["actions"]
        world_actions = [a for a in ledger if a["kind"] == "world"]
        assert len(world_actions) == 2 and all(a["roleplay"] is True for a in world_actions)
        assert all(a["status"] == "executed" for a in world_actions)

        # A later non-roleplay turn still finds the fish and can really cook it.
        real = client.post("/api/chat", {"text": "现在真的做饭", "thread_id": tid, "roleplay": False})
        assert real["roleplay"] is False
        res = real["action_results"][0]
        assert res["ok"] is True and res["status"] == "executed"
        assert res["simulated"] is False and res["roleplay"] is False
        world2 = client.get("/api/world")
        objects2 = {o["id"]: o for o in world2["objects"]}
        containers2 = {c["id"]: c for c in world2["containers"]}
        assert containers2["fridge"]["inventory"] == []
        assert objects2["pot"]["state"]["cooking"] is True
        assert objects2["fridge_fish_01"]["location"] == "pot"


    def test_chat_action_target_normalization(self, make_server):
        """Acceptance: chat-contract actions normalize target aliases/prefixes.

        ``object:`` / ``container:`` / ``world:`` prefixes are stripped and
        鱼/fish→fridge_fish_01, 书→book, 锅→pot, 手机→phone, 冰箱→fridge; the
        normalized ids are what the ledger and world see.  (``/api/world/act``
        takes canonical ids directly.)  This covers lead clarification #15.
        """
        script = [{
            "speech": "别名归一化测试。",
            "actions": [
                {"intent": "take", "target": "object:鱼"},
                {"intent": "put", "target": "鱼", "params": {"container": "container:pot"}},
                {"intent": "take", "target": "world:书"},
                {"intent": "move", "target": "书", "params": {"to": "kitchen"}},
            ],
            "memory_writes": [], "outbox": [], "state_updates": [], "citations": [],
            "internal_notes": "",
        }]
        srv = make_server(script=script)
        client = srv.client
        r = client.post("/api/chat", {"text": "请执行归一化动作", "provider": "mock"})
        assert r["ok"] is True
        results = r["action_results"]
        assert len(results) == 4, results
        assert all(x["ok"] is True for x in results), results
        assert [x["target"] for x in results] == ["fridge_fish_01", "fridge_fish_01", "book", "book"]
        assert results[1]["effects"]["container"] == "pot"
        assert results[1]["effects"]["inventory"] == ["fridge_fish_01"]
        world = client.get("/api/world")
        objects = {o["id"]: o for o in world["objects"]}
        containers = {c["id"]: c for c in world["containers"]}
        assert containers["fridge"]["inventory"] == []
        assert containers["pot"]["inventory"] == ["fridge_fish_01"]
        assert objects["fridge_fish_01"]["location"] == "pot"
        assert objects["book"]["location"] == "kitchen"
        ledger = client.get("/api/actions", params={"thread_id": r["thread_id"], "limit": 100})["actions"]
        world_actions = [a for a in ledger if a["kind"] == "world"]
        assert len(world_actions) == 4
        assert {a["target"] for a in world_actions} == {"fridge_fish_01", "book"}
        put_action = next(a for a in world_actions if a["intent"] == "put")
        assert put_action["params"]["container"] == "pot", put_action["params"]
        events = get_events(client, thread_id=r["thread_id"])
        assert len([e for e in events if e["topic"] == "world_action"]) == 4


# ===========================================================================
# 6. World actions / action ledger / self-state
# ===========================================================================

def world_act(client: GalaxyClient, intent: Any, target: Any = None,
              params: Mapping[str, Any] | None = None, **extra: Any) -> dict[str, Any]:
    body: dict[str, Any] = {"intent": intent}
    if target is not None:
        body["target"] = target
    if params is not None:
        body["params"] = dict(params)
    body.update(extra)
    return client.post("/api/world/act", body)


def world_fingerprint(client: GalaxyClient) -> str:
    """Canonical snapshot of mutable world state (locations + states + inventories)."""
    world = client.get("/api/world")
    snap = {
        "objects": {
            o["id"]: {"location": o["location"], "state": o["state"]}
            for o in world["objects"]
        },
        "containers": {c["id"]: c["inventory"] for c in world["containers"]},
    }
    return json.dumps(snap, ensure_ascii=False, sort_keys=True)


class TestWorldActions:
    """Acceptance: only successful non-roleplay actions mutate the world;
    failures are recorded in the ledger with status failed, emit one
    world_action event each, and never mutate state; self-state is injected
    into the next context/prompt; arbitrary tool actions go through
    POST /api/actions."""

    def test_world_defaults(self, server: GalaxyServer):
        world = server.client.get("/api/world")
        assert world["ok"] is True
        scene = world["scene"]
        assert scene["id"] == "room"
        assert scene["name"] == "房间"
        objects = {o["id"]: o for o in world["objects"]}
        assert set(objects) == {"pot", "book", "phone", "desk", "bed", "fridge_fish_01"}
        assert objects["pot"]["name"] == "锅"
        assert objects["pot"]["location"] == "kitchen"
        assert objects["pot"]["type"] == "object"
        assert objects["pot"]["state"]["clean"] is True
        assert objects["pot"]["state"]["contents"] == []
        assert objects["pot"]["lifecycle"] == "active"
        assert objects["book"]["name"] == "书"
        assert objects["book"]["location"] == "desk"
        assert objects["book"]["state"]["open"] is False
        assert objects["phone"]["name"] == "手机"
        assert objects["phone"]["location"] == "desk"
        assert objects["phone"]["state"]["unread"] == 0
        assert objects["phone"]["state"]["screen"] == "home"
        assert objects["bed"]["location"] == "bedroom"
        assert objects["bed"]["state"]["made"] is True
        assert objects["fridge_fish_01"]["name"] == "鱼"
        assert objects["fridge_fish_01"]["location"] == "fridge"
        assert objects["fridge_fish_01"]["state"]["fresh"] is True
        containers = {c["id"]: c for c in world["containers"]}
        # Containers expose id/location/capacity/inventory (no name column in the schema).
        assert containers["fridge"]["location"] == "kitchen"
        assert containers["fridge"]["capacity"] == 10
        assert containers["fridge"]["inventory"] == ["fridge_fish_01"]
        assert containers["pot"]["location"] == "kitchen"
        assert containers["pot"]["capacity"] == 3
        assert containers["pot"]["inventory"] == []
        assert world["observations"] == []
        assert isinstance(world["ticks"], list)
        assert world["self_state"]["summary"] == "还没有动作"

    def test_all_intents_target_normalization_and_mutation(self, server: GalaxyServer):
        client = server.client
        tid = client.post("/api/threads", {"title": "世界动作"})["thread"]["id"]

        # take: Chinese alias 鱼 normalizes to fridge_fish_01 (also covered for
        # chat-contract actions in test_chat_action_target_normalization).
        take = world_act(client, "take", "鱼", thread_id=tid)
        assert take["ok"] is True and take["status"] == "executed"
        assert take["roleplay"] is False and not take.get("simulated", False)
        assert take["target"] == "fridge_fish_01"
        assert take["effects"]["location"] == "held"
        assert take["observation"]
        assert take["action_id"].startswith("act_") and take["event_id"].startswith("evt_")
        assert take["action"]["target"] == "fridge_fish_01"
        assert take["action"]["kind"] == "world" and take["action"]["status"] == "executed"
        assert take["action"]["thread_id"] == tid
        assert take["self_state"]["did"]
        world = client.get("/api/world")
        objects = {o["id"]: o for o in world["objects"]}
        containers = {c["id"]: c for c in world["containers"]}
        assert objects["fridge_fish_01"]["location"] == "held"
        assert containers["fridge"]["inventory"] == []
        evt = client.get(f"/api/events/{take['event_id']}")["event"]
        assert evt["topic"] == "world_action" and evt["thread_id"] == tid
        assert evt["roleplay"] is False
        assert "take" in json.dumps(evt["payload"], ensure_ascii=False)

        # put: container: prefix is stripped/normalized.
        put = world_act(client, "put", "fridge_fish_01", {"container": "container:pot"}, thread_id=tid)
        assert put["ok"] is True and put["status"] == "executed"
        assert put["effects"]["container"] == "pot"
        assert put["effects"]["inventory"] == ["fridge_fish_01"]
        assert put["action"]["params"]["container"] == "pot"
        world = client.get("/api/world")
        objects = {o["id"]: o for o in world["objects"]}
        containers = {c["id"]: c for c in world["containers"]}
        assert objects["fridge_fish_01"]["location"] == "pot"
        assert containers["pot"]["inventory"] == ["fridge_fish_01"]

        # move
        move = world_act(client, "move", "book", {"to": "kitchen"}, thread_id=tid)
        assert move["ok"] is True and move["status"] == "executed"
        assert move["effects"]["location"] == "kitchen"
        world = client.get("/api/world")
        objects = {o["id"]: o for o in world["objects"]}
        assert objects["book"]["location"] == "kitchen"

        # read
        read = world_act(client, "read", "book", thread_id=tid)
        assert read["ok"] is True and read["effects"].get("book_open") is True
        world = client.get("/api/world")
        objects = {o["id"]: o for o in world["objects"]}
        assert objects["book"]["state"]["open"] is True

        # rest
        rest = world_act(client, "rest", "bed", thread_id=tid)
        assert rest["ok"] is True and rest["effects"].get("rested") is True
        world = client.get("/api/world")
        objects = {o["id"]: o for o in world["objects"]}
        assert objects["bed"]["state"]["made"] is False
        assert objects["bed"]["state"]["rested"] is True

        # phone_look requires the phone in hand: take it first.
        take_phone = world_act(client, "take", "phone", thread_id=tid)
        assert take_phone["ok"] is True and take_phone["effects"].get("location") == "held"
        # phone_look
        look = world_act(client, "phone_look", thread_id=tid)
        assert look["ok"] is True and look["status"] == "executed"
        assert look["effects"].get("unread") == 0
        world = client.get("/api/world")
        objects = {o["id"]: o for o in world["objects"]}
        assert objects["phone"]["state"]["screen"] == "on"

        # phone_reply
        reply = world_act(client, "phone_reply", params={"content": "好的，马上到"}, thread_id=tid)
        assert reply["ok"] is True and reply["status"] == "executed"
        assert reply["effects"]["reply_queued"] is True
        assert reply["effects"]["content"] == "好的，马上到"
        assert "好的，马上到" in reply["observation"]
        world = client.get("/api/world")
        objects = {o["id"]: o for o in world["objects"]}
        assert objects["phone"]["state"]["last_reply"] == "好的，马上到"
        assert objects["phone"]["state"]["screen"] == "chat"

        # clean
        clean = world_act(client, "clean", "pot", thread_id=tid)
        assert clean["ok"] is True and clean["effects"].get("pot_clean") is True
        world = client.get("/api/world")
        objects = {o["id"]: o for o in world["objects"]}
        assert objects["pot"]["state"]["clean"] is True
        assert objects["pot"]["state"]["cooking"] is False

        # pick alias -> takes the book (object: prefix normalized); the book is
        # currently in the kitchen/room, not held.
        pick = world_act(client, "pick", "object:书", thread_id=tid)
        assert pick["ok"] is True and pick["status"] == "executed"
        assert pick["effects"]["location"] == "held"
        world = client.get("/api/world")
        objects = {o["id"]: o for o in world["objects"]}
        assert objects["book"]["location"] == "held"

        # place alias -> puts the held book into the pot
        place = world_act(client, "place", "book", {"to": "pot"}, thread_id=tid)
        assert place["ok"] is True and place["status"] == "executed"
        assert place["effects"]["container"] == "pot"
        world = client.get("/api/world")
        objects = {o["id"]: o for o in world["objects"]}
        containers = {c["id"]: c for c in world["containers"]}
        assert set(containers["pot"]["inventory"]) == {"fridge_fish_01", "book"}
        assert objects["book"]["location"] == "pot"

        # Ledger + events + self-state agree: 11 actions (incl. take phone) -> 11 world_action events.
        ledger = client.get("/api/actions", params={"thread_id": tid, "limit": 100})["actions"]
        world_actions = [a for a in ledger if a["kind"] == "world"]
        assert len(world_actions) == 11
        assert all(a["status"] == "executed" for a in world_actions)
        assert all(a["error"] is None for a in world_actions)
        events = get_events(client, thread_id=tid)
        world_events = [e for e in events if e["topic"] == "world_action"]
        assert len(world_events) == 11, "exactly one world_action event per executed action"
        assert any(e["topic"] == "world_observed" for e in events)
        world = client.get("/api/world")
        assert world["observations"], "observations should accumulate"
        ss = client.get("/api/actions/self-state", params={"thread_id": tid, "limit": 20})
        assert ss["failed"] == [] and ss["pending"] == []
        assert len(ss["did"]) == 11
        assert all(d["status"] == "executed" for d in ss["did"])
        assert ss["summary"] == "；".join(d["label"] for d in ss["did"][:4])
        assert take["action_id"] in {d["action_id"] for d in ss["did"]}

    def test_failures_are_recorded_without_mutating_world(self, server: GalaxyServer):
        client = server.client
        tid = client.post("/api/threads", {"title": "失败动作"})["thread"]["id"]

        def act_fails(intent: Any, target: Any = None, params: Mapping[str, Any] | None = None,
                      *, expect_error_tokens: tuple[str, ...] = ()) -> dict[str, Any]:
            resp = world_act(client, intent, target, params, thread_id=tid)
            assert resp["ok"] is False, resp
            assert resp["status"] == "failed", resp
            assert isinstance(resp["error"], str) and resp["error"], resp
            assert resp["effects"] == {}, resp
            assert resp["action_id"].startswith("act_")
            assert resp["event_id"].startswith("evt_")
            action = resp["action"]
            assert action["id"] == resp["action_id"]
            assert action["kind"] == "world" and action["status"] == "failed"
            assert action["error"] == resp["error"]
            assert resp["self_state"]["failed"], "failed action must appear in self_state.failed"
            if expect_error_tokens:
                lowered = resp["error"].lower()
                assert any(tok in lowered or tok in resp["error"] for tok in expect_error_tokens), resp["error"]
            return resp

        # 1) put an object that is not held
        fp0 = world_fingerprint(client)
        f_put = act_fails("put", "book", {"container": "pot"},
                          expect_error_tokens=("held", "拿", "持"))
        assert world_fingerprint(client) == fp0

        # 2) take a missing object
        f_take = act_fails("take", "ghost_object", expect_error_tokens=("not found", "不存在", "unknown"))
        assert world_fingerprint(client) == fp0

        # 3) take book (success), then put into a missing container
        taken = world_act(client, "take", "book", thread_id=tid)
        assert taken["ok"] is True
        fp_held = world_fingerprint(client)
        f_container = act_fails("put", "book", {"container": "ghost_box"},
                                expect_error_tokens=("container", "容器", "not found"))
        assert world_fingerprint(client) == fp_held, "failed put must leave the book held"

        # 4) move without target location
        f_move = act_fails("move", "book", expect_error_tokens=("to", "location", "目标", "位置"))
        assert world_fingerprint(client) == fp_held

        # 5) cook once (success), then cook again with the fish gone
        cooked = world_act(client, "cook", "pot", thread_id=tid)
        assert cooked["ok"] is True and cooked["status"] == "executed"
        fp_after_cook = world_fingerprint(client)
        f_cook = act_fails("cook", "pot", expect_error_tokens=("fish", "鱼", "negative", "冰箱"))
        assert world_fingerprint(client) == fp_after_cook, "failed cook must not re-mutate pot/fridge"
        f_use = act_fails("use", "pot", expect_error_tokens=("fish", "鱼", "negative", "冰箱"))
        assert world_fingerprint(client) == fp_after_cook

        # 6) unknown intent
        f_unknown = act_fails("teleport", "moon", expect_error_tokens=("unknown", "未知", "intent"))
        assert world_fingerprint(client) == fp_after_cook

        # 7) phone_reply without content; phone actions require the phone in hand
        f_phone = act_fails("phone_reply", expect_error_tokens=("content", "内容", "text"))
        assert world_fingerprint(client) == fp_after_cook
        f_phone_look = act_fails("phone_look", expect_error_tokens=("held", "拿", "手机"))
        assert world_fingerprint(client) == fp_after_cook
        f_phone_held = act_fails("phone_reply", params={"content": "没拿手机也想回"},
                                 expect_error_tokens=("held", "拿", "手机"))
        assert world_fingerprint(client) == fp_after_cook

        # Missing/blank intent is a request error (400), not a domain failure.
        assert_api_error(client.post_response("/api/world/act", {}), 400)
        assert_api_error(client.post_response("/api/world/act", {"intent": "   "}), 400)

        # 12 act calls total: 2 executed + 10 failed.
        events = get_events(client, thread_id=tid)
        world_events = [e for e in events if e["topic"] == "world_action"]
        assert len(world_events) == 12, f"one event per proposed action, got {len(world_events)}"
        failed_payloads = [e for e in world_events
                           if "failed" in json.dumps(e["payload"], ensure_ascii=False)]
        assert len(failed_payloads) == 10, "failed world actions must be recorded as failed events"
        ledger = client.get("/api/actions", params={"thread_id": tid, "limit": 100})["actions"]
        world_actions = [a for a in ledger if a["kind"] == "world"]
        assert len(world_actions) == 12
        failed_ledger = [a for a in world_actions if a["status"] == "failed"]
        executed_ledger = [a for a in world_actions if a["status"] == "executed"]
        assert len(failed_ledger) == 10 and len(executed_ledger) == 2
        failed_ids = {a["id"] for a in failed_ledger}
        for resp in (f_put, f_take, f_container, f_move, f_cook, f_use, f_unknown, f_phone, f_phone_look, f_phone_held):
            assert resp["action_id"] in failed_ids
        assert all(a["error"] for a in failed_ledger)

        # Self-state exposes all 10 failures and the next context reads them back.
        ss = client.get("/api/actions/self-state", params={"thread_id": tid, "limit": 20})
        assert len(ss["failed"]) == 10, ss["failed"]
        assert failed_ids <= {entry_action_id(d) for d in ss["failed"]}
        assert ss["pending"] == []
        ctx = client.post("/api/context", {"text": "刚才怎么了", "thread_id": tid})
        assert ctx["ok"] is True
        assert len(ctx["self_state"]["failed"]) == 10
        actions_text = section_text(ctx, "actions")
        assert any(tok in actions_text for tok in ("put", "book", "cook", "失败", "ghost")), actions_text[:600]
        # World section reflects the real post-failure state: pot cooking, fish gone, book held.
        world = client.get("/api/world")
        objects = {o["id"]: o for o in world["objects"]}
        containers = {c["id"]: c for c in world["containers"]}
        assert objects["book"]["location"] == "held"
        assert containers["fridge"]["inventory"] == []
        assert objects["pot"]["state"]["cooking"] is True
        world_text = section_text(ctx, "world")
        assert any(tok in world_text for tok in ("鱼", "锅", "pot", "fish")), world_text[:400]

    def test_roleplay_world_act_is_simulated_and_never_mutates(self, server: GalaxyServer):
        client = server.client
        tid = client.post("/api/threads", {"title": "世界剧情"})["thread"]["id"]
        before = world_fingerprint(client)

        rp1 = world_act(client, "cook", "pot", thread_id=tid, roleplay=True)
        assert rp1["ok"] is True
        assert rp1["status"] == "executed"
        assert rp1["simulated"] is True
        assert rp1["roleplay"] is True
        assert rp1["effects"].get("roleplay") is True
        assert rp1["action"]["roleplay"] is True
        assert rp1["action"]["status"] == "executed"
        assert world_fingerprint(client) == before, "roleplay cook must not mutate the world"
        rp2 = world_act(client, "take", "fridge_fish_01", thread_id=tid, roleplay=True)
        assert rp2["ok"] is True and rp2["simulated"] is True and rp2["roleplay"] is True
        assert world_fingerprint(client) == before, "roleplay take must not mutate the world"
        world = client.get("/api/world")
        assert world["observations"] == [], "roleplay actions must not create real-world observations"

        events = get_events(client, thread_id=tid)
        world_events = [e for e in events if e["topic"] == "world_action"]
        assert len(world_events) == 2
        assert all(e["roleplay"] is True for e in world_events)
        assert not any(e["topic"] == "world_observed" for e in events)
        ss = client.get("/api/actions/self-state", params={"thread_id": tid})
        assert any(d["roleplay"] is True for d in ss["did"])
        assert ss["failed"] == []

        # The real world still has the fish: a non-roleplay cook succeeds.
        real = world_act(client, "cook", "pot", thread_id=tid)
        assert real["ok"] is True and real["status"] == "executed"
        assert not real.get("simulated", False), "non-roleplay success omits simulated (or sets false)"
        assert real["roleplay"] is False
        world = client.get("/api/world")
        containers = {c["id"]: c for c in world["containers"]}
        objects = {o["id"]: o for o in world["objects"]}
        assert containers["fridge"]["inventory"] == []
        assert objects["pot"]["state"]["cooking"] is True
        assert len(world["observations"]) == 1

    def test_action_ledger_and_post_actions_endpoint(self, server: GalaxyServer):
        client = server.client
        tid = client.post("/api/threads", {"title": "动作账本"})["thread"]["id"]
        read = world_act(client, "read", "book", thread_id=tid)
        assert read["ok"] is True and read["action_id"].startswith("act_")
        world_action_id = read["action_id"]

        payload = {
            "kind": "tool",
            "intent": "web_search",
            "target": "weather",
            "params": {"q": "上海天气"},
            "result": {"summary": "晴"},
            "effect": {"cached": False},
            "thread_id": tid,
            "roleplay": False,
            "evidence": ["evt_evidence_1"],
            "idempotency_key": "tool-idem-1",
        }
        created = client.post("/api/actions", payload)
        assert created["ok"] is True
        action = created["action"]
        assert ACTION_KEYS <= set(action.keys())
        assert action["id"].startswith("act_")
        assert action["id"] != world_action_id
        assert action["kind"] == "tool"
        assert action["intent"] == "web_search"
        assert action["target"] == "weather"
        assert action["params"] == {"q": "上海天气"}
        assert action["status"] == "executed", "default status for POST /api/actions is executed"
        assert action["result"] == {"summary": "晴"}
        assert action["effect"] == {"cached": False}
        assert action["evidence"] == ["evt_evidence_1"]
        assert action["thread_id"] == tid
        assert action["actor"] == "Galaxy v0.1"
        assert action["idempotency_key"] == "tool-idem-1"
        assert action["roleplay"] is False
        assert action["error"] is None
        assert action["created_at"] and action["executed_at"]
        event_id = created["event_id"]
        assert event_id.startswith("evt_")
        evt = client.get(f"/api/events/{event_id}")["event"]
        assert evt["topic"] == "action_recorded"
        assert evt["thread_id"] == tid
        assert evt["producer"] == "hub" or isinstance(evt["producer"], str)
        assert action["id"] in json.dumps(evt["payload"], ensure_ascii=False)
        action_events = get_events(client, thread_id=tid, topic="action_recorded")
        assert len(action_events) == 1

        # Idempotent replay returns the same action and emits no second event.
        replay = client.post("/api/actions", payload)
        assert replay["ok"] is True
        assert replay["action"]["id"] == action["id"]
        assert replay["action"].get("idempotent_replay") is True or replay.get("idempotent_replay") is True
        assert len(get_events(client, thread_id=tid, topic="action_recorded")) == 1
        assert [a["id"] for a in client.get("/api/actions", params={"limit": 200})["actions"]
                if a["idempotency_key"] == "tool-idem-1"] == [action["id"]]

        # Pending + failed actions feed self_state.pending / self_state.failed.
        pending = client.post("/api/actions", {"kind": "tool", "intent": "await_approval",
                                               "status": "pending", "thread_id": tid})
        assert pending["ok"] is True
        pa = pending["action"]
        assert pa["status"] == "pending" and pa["executed_at"] is None
        failed = client.post("/api/actions", {"kind": "tool", "intent": "send_email",
                                              "status": "failed", "error": "smtp down",
                                              "thread_id": tid})
        assert failed["ok"] is True
        fa = failed["action"]
        assert fa["status"] == "failed" and fa["error"] == "smtp down"
        # Defaults for arbitrary autonomous actions.
        auto = client.post("/api/actions", {"kind": "autonomous", "intent": "stretch"})
        assert auto["ok"] is True
        assert auto["action"]["status"] == "executed"
        assert auto["action"]["executed_at"]
        assert auto["action"]["thread_id"] is None
        assert auto["action"]["actor"] == "Galaxy v0.1"
        assert len(get_events(client, thread_id=tid, topic="action_recorded")) == 3

        listing = client.get("/api/actions", params={"thread_id": tid, "limit": 50})
        assert listing["ok"] is True
        assert listing["count"] == len(listing["actions"]) == 4
        assert all(a["thread_id"] == tid for a in listing["actions"])
        seqs = [a["created_at"] for a in listing["actions"]]
        assert seqs == sorted(seqs, reverse=True)
        assert {a["id"] for a in listing["actions"]} == {world_action_id, action["id"], pa["id"], fa["id"]}
        assert "self_state" in listing
        limited = client.get("/api/actions", params={"limit": 2})
        assert len(limited["actions"]) == 2
        assert limited["actions"][0]["id"] == auto["action"]["id"], "actions must be newest first"

        ss = client.get("/api/actions/self-state", params={"thread_id": tid, "limit": 8})
        assert ss["ok"] is True
        assert [d["intent"] for d in ss["did"]] == ["send_email", "await_approval", "web_search", "read"]
        for entry in ss["did"]:
            assert {"action_id", "kind", "intent", "target", "status", "label",
                    "result", "effect", "roleplay", "created_at"} <= set(entry.keys())
            assert entry["action_id"].startswith("act_")
        assert [entry_action_id(p) for p in ss["pending"]] == [pa["id"]]
        assert [entry_action_id(f) for f in ss["failed"]] == [fa["id"]]
        assert ss["failed"][0]["error"] == "smtp down"
        assert ss["summary"] == "；".join(d["label"] for d in ss["did"])


# ===========================================================================
# 7. Outbox
# ===========================================================================

class TestOutbox:
    """Acceptance: outbox enqueue validates + dedupes by idempotency key;
    delivery records success/failure, is idempotent once final, writes an
    outbox action to the ledger and emits outbox events."""

    def test_enqueue_validation_listing_and_idempotency(self, server: GalaxyServer):
        client = server.client
        tid = client.post("/api/threads", {"title": "发件箱"})["thread"]["id"]
        body = {
            "channel": "web", "to": "alice", "content": "你好 Alice",
            "kind": "proactive", "thread_id": tid, "idempotency_key": "out-idem-1",
            "evidence": ["evt_ev1"],
        }
        created = client.post("/api/outbox", body)
        assert created["ok"] is True
        item = created["item"]
        assert OUTBOX_KEYS <= set(item.keys())
        assert item["id"].startswith("out_")
        assert item["thread_id"] == tid
        assert item["target"] == {"channel": "web", "to": "alice"}
        assert item["kind"] == "proactive"
        assert item["content"] == "你好 Alice"
        assert item["status"] == "pending"
        assert item["idempotency_key"] == "out-idem-1"
        assert item["evidence"] == ["evt_ev1"]
        assert item["created_at"] and item["sent_at"] is None
        assert item["receipt"] == {}
        assert item["retry_count"] == 0 and item["error"] is None
        assert created["event_id"].startswith("evt_")
        evt = client.get(f"/api/events/{created['event_id']}")["event"]
        assert evt["topic"] == "outbox_enqueued" and evt["thread_id"] == tid
        assert item["id"] in json.dumps(evt["payload"], ensure_ascii=False)

        # Idempotency key deduplicates both the row and the event.
        replay = client.post("/api/outbox", body)
        assert replay["ok"] is True
        assert replay["item"]["id"] == item["id"]
        assert replay["item"].get("idempotent_replay") is True or replay.get("idempotent_replay") is True
        rows = [i for i in client.get("/api/outbox", params={"limit": 200})["items"]
                if i["idempotency_key"] == "out-idem-1"]
        assert len(rows) == 1
        assert len(get_events(client, thread_id=tid, topic="outbox_enqueued")) == 1

        # Optional `to` works; target.channel is mandatory.
        minimal = client.post("/api/outbox", {"channel": "qq", "content": "hi"})
        assert minimal["ok"] is True
        assert minimal["item"]["target"]["channel"] == "qq"
        assert minimal["item"]["status"] == "pending"

        # Validation errors -> 400.
        assert_api_error(client.post_response("/api/outbox", {"content": "x"}), 400)
        assert_api_error(client.post_response("/api/outbox", {"channel": "web"}), 400)
        assert_api_error(client.post_response("/api/outbox", {"channel": "web", "content": "   "}), 400)
        assert_api_error(client.post_response("/api/outbox", {"channel": "", "content": "x"}), 400)

        # List + status filters + by_status + limit.
        listing = client.get("/api/outbox", params={"limit": 50})
        assert listing["ok"] is True
        assert listing["count"] == len(listing["items"]) == 2
        assert listing["by_status"] == {"pending": 2, "sent": 0, "failed": 0, "dead": 0}
        pending = client.get("/api/outbox", params={"status": "pending"})
        assert pending["count"] == 2 and all(i["status"] == "pending" for i in pending["items"])
        sent = client.get("/api/outbox", params={"status": "sent"})
        assert sent["count"] == 0 and sent["items"] == []
        assert len(client.get("/api/outbox", params={"limit": 1})["items"]) == 1
        got = client.get(f"/api/outbox/{item['id']}")
        assert got["ok"] is True and got["item"]["id"] == item["id"]
        assert_api_error(client.get_response("/api/outbox/out_missing"), 404)

    def test_deliver_success_failure_idempotency_and_already_final(self, server: GalaxyServer):
        client = server.client
        tid = client.post("/api/threads", {"title": "投递"})["thread"]["id"]

        def outbox_events(out_id: str) -> list[dict[str, Any]]:
            return [e for e in get_events(client, topic="outbox_delivered", limit=500)
                    if out_id in json.dumps(e["payload"], ensure_ascii=False)]

        def outbox_actions(out_id: str) -> list[dict[str, Any]]:
            return [a for a in client.get("/api/actions", params={"limit": 500})["actions"]
                    if a["kind"] == "outbox"
                    and (a["result"].get("outbox_id") == out_id
                         or out_id in json.dumps(a.get("result", {}), ensure_ascii=False))]

        # --- success ---------------------------------------------------------
        item_a = client.post("/api/outbox", {"channel": "web", "to": "alice",
                                             "content": "A 消息", "thread_id": tid})["item"]
        assert item_a["status"] == "pending"
        ss = client.get("/api/actions/self-state", params={"thread_id": tid})
        assert item_a["id"] in {o["id"] for o in ss["pending_outbox"]}
        delivered = client.post(f"/api/outbox/{item_a['id']}/deliver", {
            "success": True, "receipt": {"message_id": "m-1", "transport": "web"},
        })
        assert delivered["ok"] is True
        assert not delivered.get("already_final")
        sent = delivered["item"]
        assert sent["id"] == item_a["id"]
        assert sent["status"] == "sent"
        assert sent["sent_at"]
        assert sent["receipt"] == {"message_id": "m-1", "transport": "web"}
        assert sent["retry_count"] == 0 and sent["error"] is None
        assert delivered["action"]["kind"] == "outbox"
        assert delivered["action"]["status"] == "executed"
        assert delivered["action"]["result"]["outbox_id"] == item_a["id"]
        assert delivered["action"]["thread_id"] == tid
        assert delivered["event_id"].startswith("evt_")
        evt = client.get(f"/api/events/{delivered['event_id']}")["event"]
        assert evt["topic"] == "outbox_delivered"
        assert item_a["id"] in json.dumps(evt["payload"], ensure_ascii=False)
        assert len(outbox_events(item_a["id"])) == 1
        assert len(outbox_actions(item_a["id"])) == 1
        ss = client.get("/api/actions/self-state", params={"thread_id": tid})
        assert item_a["id"] not in {o["id"] for o in ss["pending_outbox"]}
        assert client.get(f"/api/outbox/{item_a['id']}")["item"]["status"] == "sent"

        # Already final -> ok true + already_final true, no extra audit rows.
        again = client.post(f"/api/outbox/{item_a['id']}/deliver", {"success": True})
        assert again["ok"] is True
        assert again["already_final"] is True
        assert again["item"]["status"] == "sent"
        assert len(outbox_events(item_a["id"])) == 1
        assert len(outbox_actions(item_a["id"])) == 1

        # --- failure then retry then already-final ---------------------------
        item_b = client.post("/api/outbox", {"channel": "wechat", "to": "bob",
                                             "content": "B 消息", "thread_id": tid})["item"]
        failed = client.post(f"/api/outbox/{item_b['id']}/deliver", {
            "success": False, "error": "connection refused",
        })
        assert failed["ok"] is False, "ok reflects delivery success"
        assert not failed.get("already_final")
        fb = failed["item"]
        assert fb["status"] == "failed"
        assert fb["retry_count"] == 1
        assert fb["error"] == "connection refused"
        assert fb["sent_at"] is None
        assert failed["action"]["status"] == "failed"
        assert failed["action"]["error"] == "connection refused"
        assert len(outbox_events(item_b["id"])) == 1
        assert len(outbox_actions(item_b["id"])) == 1
        assert client.get("/api/outbox", params={"status": "failed"})["count"] == 1
        ss = client.get("/api/actions/self-state", params={"thread_id": tid})
        assert item_b["id"] not in {o["id"] for o in ss["pending_outbox"]}
        failed_outbox_actions = [a for a in ss["failed"] if a["kind"] == "outbox"]
        assert any(a["id"] == failed["action"]["id"] for a in failed_outbox_actions)

        retried = client.post(f"/api/outbox/{item_b['id']}/deliver", {
            "success": True, "receipt": {"message_id": "m-2"},
        })
        assert retried["ok"] is True
        assert not retried.get("already_final")
        rb = retried["item"]
        assert rb["status"] == "sent"
        assert rb["sent_at"]
        assert rb["retry_count"] == 1, "successful re-delivery keeps the previous retry count"
        assert rb["error"] is None
        assert rb["receipt"] == {"message_id": "m-2"}
        assert retried["action"]["status"] == "executed"
        assert len(outbox_events(item_b["id"])) == 2
        assert len(outbox_actions(item_b["id"])) == 2
        final = client.post(f"/api/outbox/{item_b['id']}/deliver", {"success": True})
        assert final["ok"] is True and final["already_final"] is True
        assert len(outbox_events(item_b["id"])) == 2

        # --- default success + unknown id ------------------------------------
        item_c = client.post("/api/outbox", {"channel": "web", "content": "C 消息"})["item"]
        default_ok = client.post(f"/api/outbox/{item_c['id']}/deliver", {})
        assert default_ok["ok"] is True
        assert default_ok["item"]["status"] == "sent"
        assert default_ok["item"]["receipt"] == {}
        assert_api_error(client.post_response("/api/outbox/out_missing/deliver", {}), 404)

        by_status = client.get("/api/outbox")["by_status"]
        assert by_status == {"pending": 0, "sent": 3, "failed": 0, "dead": 0}
        # /api/state counters mirror the outbox table.
        counts = client.get("/api/state")["counts"]
        assert counts["outbox_pending"] == 0
        assert counts["outbox_sent"] == 3
        assert counts["outbox_failed"] == 0


# ===========================================================================
# 8. Memory
# ===========================================================================

class TestMemory:
    """Acceptance: memory add/list/search/forget/correct with provenance and
    deletion propagation; sensitive content rejected; roleplay and cross-thread
    memories isolated unless explicitly allowed; cues are retrieval seeds with
    ignored cues reported; heuristic consolidation and store:true work."""

    def test_memory_add_shape_list_filters_and_validation(self, server: GalaxyServer):
        client = server.client
        tid = client.post("/api/threads", {"title": "记忆主线程"})["thread"]["id"]
        tid2 = client.post("/api/threads", {"title": "记忆其他线程"})["thread"]["id"]
        valid_from = "2026-01-01T00:00:00.000Z"
        added = client.post("/api/memory", {
            "gist": "用户喜欢喝乌龙茶",
            "detail": "无糖",
            "kind": "preference",
            "cues": ["乌龙茶", "饮料"],
            "thread_id": tid,
            "source": "user_said",
            "epistemic": "user_said",
            "metadata": {"note": "test"},
            "valid_from": valid_from,
        })
        assert added["ok"] is True
        item = added["item"]
        assert MEMORY_KEYS <= set(item.keys())
        assert item["id"].startswith("mem_")
        assert item["kind"] == "preference"
        assert item["thread_id"] == tid
        assert item["gist"] == "用户喜欢喝乌龙茶"
        assert item["detail"] == "无糖"
        assert "乌龙茶" in item["cues"] and "饮料" in item["cues"]
        assert item["source"] == "user_said"
        assert item["epistemic"] == "user_said"
        assert item["status"] == "active"
        assert item["valid_from"] == valid_from
        assert item["valid_to"] is None
        assert item["created_at"] and item["updated_at"]
        assert item["deleted_at"] is None
        assert item["tombstone"] is False
        assert item["metadata"]["note"] == "test"
        assert item["metadata"]["roleplay"] is False
        assert item["roleplay"] is False
        assert added["event_id"].startswith("evt_")
        assert added["action_id"].startswith("act_")
        evt = client.get(f"/api/events/{added['event_id']}")["event"]
        assert evt["topic"] == "memory_written"
        assert evt["thread_id"] == tid
        ledger_action = next(a for a in client.get("/api/actions", params={"limit": 100})["actions"]
                             if a["id"] == added["action_id"])
        assert ledger_action["kind"] == "memory"
        assert ledger_action["status"] == "executed"

        # Global memory and another thread's memory for list/filter isolation.
        glob = client.post("/api/memory", {"gist": "全局记忆：用户对花生过敏", "kind": "claim",
                                           "cues": ["花生", "过敏"]})["item"]
        other = client.post("/api/memory", {"gist": "其他线程的记忆：用户喜欢爬山", "kind": "claim",
                                            "cues": ["爬山"], "thread_id": tid2})["item"]
        assert glob["thread_id"] is None
        assert other["thread_id"] == tid2

        listing = client.get("/api/memory", params={"limit": 100})
        assert listing["ok"] is True
        assert listing["count"] == len(listing["items"]) == 3
        ids = [m["id"] for m in listing["items"]]
        assert ids == [other["id"], glob["id"], item["id"]], "memory list must be newest first"

        # thread_id returns that thread + global rows only.
        scoped = client.get("/api/memory", params={"thread_id": tid, "limit": 100})
        assert {m["id"] for m in scoped["items"]} == {item["id"], glob["id"]}
        assert other["id"] not in {m["id"] for m in scoped["items"]}
        # kind filter
        prefs = client.get("/api/memory", params={"kind": "preference"})
        assert prefs["count"] == 1 and [m["id"] for m in prefs["items"]] == [item["id"]]
        episodes = client.get("/api/memory", params={"kind": "episode"})
        assert episodes["count"] == 0 and episodes["items"] == []
        # limit
        limited = client.get("/api/memory", params={"limit": 1})
        assert len(limited["items"]) == 1 and limited["items"][0]["id"] == other["id"]

        # Validation: empty and sensitive content are rejected (400) with no writes.
        before_count = client.get("/api/memory")["count"]
        before_events = client.get("/api/events", params={"limit": 1})["total"]
        for bad in (
            {"gist": ""},
            {"gist": "   "},
            {"gist": "我的密码是 hunter2"},
            {"gist": "api_key=sk-abcdef123456"},
            {"gist": "身份证号 110101199001011234"},
            {"gist": "用户备注", "detail": "银行卡 6222021234567890"},
            {"gist": "token: abc123"},
        ):
            assert_api_error(client.post_response("/api/memory", bad), 400)
        assert client.get("/api/memory")["count"] == before_count
        assert client.get("/api/events", params={"limit": 1})["total"] == before_events

    def test_memory_search_cues_ignored_and_get_variant(self, server: GalaxyServer):
        client = server.client
        t1 = client.post("/api/threads", {"title": "检索线程一"})["thread"]["id"]
        t2 = client.post("/api/threads", {"title": "检索线程二"})["thread"]["id"]
        m_a = client.post("/api/memory", {"gist": "星桥项目的预算是十二万",
                                          "cues": ["星桥项目", "预算"], "thread_id": t1})["item"]
        m_b = client.post("/api/memory", {"gist": "用户喜欢喝乌龙茶",
                                          "cues": ["乌龙茶"], "thread_id": t1})["item"]
        m_c = client.post("/api/memory", {"gist": "用户对花生过敏",
                                          "cues": ["花生", "过敏"]})["item"]
        m_d = client.post("/api/memory", {"gist": "星桥项目第二阶段计划",
                                          "cues": ["星桥项目"], "thread_id": t2})["item"]

        found = client.post("/api/memory/search", {
            "query": "星桥项目预算怎么样",
            "cues": ["星桥项目", "预算", "火星殖民地"],
            "thread_id": t1,
            "limit": 5,
        })
        assert found["ok"] is True
        assert found["query"] == "星桥项目预算怎么样"
        assert "星桥项目" in found["cues"] and "预算" in found["cues"]
        assert "火星殖民地" in found["cues"]
        assert "火星殖民地" in found["ignored_cues"], found["ignored_cues"]
        assert "星桥项目" not in found["ignored_cues"]
        assert found["allow_roleplay"] is False
        assert found["allow_cross_thread"] is False
        assert found["total"] >= 1
        assert found["items"], found
        top = found["items"][0]
        assert top["id"] == m_a["id"]
        assert 0.0 < top["score"] <= 1.0
        assert isinstance(top["matched_cues"], list)
        assert set(top["matched_cues"]) & {"星桥项目", "预算"}
        scores = [i["score"] for i in found["items"]]
        assert scores == sorted(scores, reverse=True)
        assert m_d["id"] not in {i["id"] for i in found["items"]}, "cross-thread memory must be isolated"
        assert m_c["id"] not in {i["id"] for i in found["items"]}, "unrelated memory should not score"

        # Query-only search (query cues are extracted automatically).
        tea = client.post("/api/memory/search", {"query": "乌龙茶", "thread_id": t1})
        assert tea["ok"] is True
        assert m_b["id"] in {i["id"] for i in tea["items"]}, tea
        tea_item = next(i for i in tea["items"] if i["id"] == m_b["id"])
        assert tea_item["score"] > 0
        assert any("乌龙茶" in mc for mc in tea_item["matched_cues"])
        # Global memory reachable.
        peanut = client.post("/api/memory/search", {"query": "花生过敏", "cues": ["花生"], "thread_id": t1})
        assert m_c["id"] in {i["id"] for i in peanut["items"]}
        # limit respected.
        one = client.post("/api/memory/search", {"query": "星桥项目", "cues": ["星桥项目"],
                                                 "thread_id": t1, "limit": 1})
        assert len(one["items"]) <= 1 and one["total"] >= 1
        # allow_cross_thread explicitly re-enables thread 2 memory.
        cross = client.post("/api/memory/search", {"query": "星桥项目", "cues": ["星桥项目"],
                                                   "thread_id": t1, "allow_cross_thread": True})
        assert cross["allow_cross_thread"] is True
        assert m_d["id"] in {i["id"] for i in cross["items"]}, cross
        # Without thread_id, nothing is cross-thread isolated.
        unscoped = client.post("/api/memory/search", {"query": "星桥项目", "cues": ["星桥项目"]})
        assert {m_a["id"], m_d["id"]} <= {i["id"] for i in unscoped["items"]}

        # GET variant returns the same shape and parses boolean query flags.
        via_get = client.get("/api/memory/search", params={
            "query": "乌龙茶", "thread_id": t1, "limit": 2,
            "allow_roleplay": "false", "allow_cross_thread": "false",
        })
        assert via_get["ok"] is True
        assert via_get["query"] == "乌龙茶"
        assert via_get["allow_roleplay"] is False
        assert via_get["allow_cross_thread"] is False
        assert m_b["id"] in {i["id"] for i in via_get["items"]}
        assert len(via_get["items"]) <= 2
        get_cross = client.get("/api/memory/search", params={
            "query": "星桥项目", "cues": "星桥项目", "thread_id": t1,
            "allow_cross_thread": "true",
        })
        assert get_cross["ok"] is True
        assert get_cross["allow_cross_thread"] is True
        assert m_d["id"] in {i["id"] for i in get_cross["items"]}

    def test_memory_forget_correct_and_deletion_propagation(self, server: GalaxyServer):
        client = server.client
        tid = client.post("/api/threads", {"title": "记忆更正"})["thread"]["id"]
        m1 = client.post("/api/memory", {"gist": "星桥项目预算十二万",
                                         "cues": ["星桥项目", "预算"], "thread_id": tid})["item"]
        m2 = client.post("/api/memory", {"gist": "用户喜欢喝乌龙茶",
                                         "cues": ["乌龙茶"], "thread_id": tid})["item"]
        # Baseline: both findable.
        hit = client.post("/api/memory/search", {"query": "星桥项目预算", "cues": ["星桥项目"],
                                                 "thread_id": tid})
        assert m1["id"] in {i["id"] for i in hit["items"]}

        # forget -> tombstone, excluded from list/search/thread detail.
        forgotten = client.post("/api/memory/forget", {"id": m1["id"], "reason": "用户要求忘记"})
        assert forgotten["ok"] is True
        assert forgotten["id"] == m1["id"]
        assert forgotten["status"] == "deleted"
        assert forgotten["tombstone"] is True
        assert forgotten["event_id"].startswith("evt_")
        fevt = client.get(f"/api/events/{forgotten['event_id']}")["event"]
        assert fevt["topic"] == "memory_forgotten"
        assert m1["id"] in json.dumps(fevt["payload"], ensure_ascii=False)
        assert m1["id"] not in {m["id"] for m in client.get("/api/memory")["items"]}
        with_deleted = client.get("/api/memory", params={"include_deleted": "true"})
        deleted_row = next(m for m in with_deleted["items"] if m["id"] == m1["id"])
        assert deleted_row["status"] == "deleted"
        assert deleted_row["tombstone"] is True
        assert deleted_row["deleted_at"]
        # Deletion propagates to search: no longer returned.
        after_search = client.post("/api/memory/search", {"query": "星桥项目预算",
                                                          "cues": ["星桥项目", "预算"],
                                                          "thread_id": tid})
        assert m1["id"] not in {i["id"] for i in after_search["items"]}
        # ...and to thread detail memory.
        detail = client.get(f"/api/threads/{tid}")
        assert m1["id"] not in {m["id"] for m in detail["memory"]}
        assert m2["id"] in {m["id"] for m in detail["memory"]}
        assert_api_error(client.post_response("/api/memory/forget", {"id": "mem_missing"}), 404)

        # correct: updates gist/cues/detail, records correction metadata + event.
        corrected = client.post("/api/memory/correct", {
            "id": m2["id"], "gist": "用户喜欢喝咖啡", "cues": ["咖啡"],
            "detail": "每天早上一杯", "evidence": ["evt_ev_correct"],
        })
        assert corrected["ok"] is True
        assert corrected["id"] == m2["id"]
        assert corrected["old"]["gist"] == "用户喜欢喝乌龙茶"
        new = corrected["new"]
        assert new["gist"] == "用户喜欢喝咖啡"
        assert new["detail"] == "每天早上一杯"
        assert "咖啡" in new["cues"] and "乌龙茶" not in new["cues"]
        corrections = new["metadata"]["corrections"]
        assert len(corrections) == 1
        corr = corrections[0]
        assert corr["old_gist"] == "用户喜欢喝乌龙茶"
        assert corr["new_gist"] == "用户喜欢喝咖啡"
        assert corr["evidence"] == ["evt_ev_correct"]
        assert corr["at"]
        assert corrected["event_id"].startswith("evt_")
        cevt = client.get(f"/api/events/{corrected['event_id']}")["event"]
        assert cevt["topic"] == "memory_corrected"
        # Search reflects correction: old term gone, new term hits.  Queries omit
        # thread_id here: a same-thread memory always gets +0.18 thread bonus
        # (above the 0.12 threshold), so thread-scoped search would still list it
        # with matched_cues=[] and the old term in ignored_cues; unscoped search
        # isolates the content index itself.
        old_term = client.post("/api/memory/search", {"query": "乌龙茶", "cues": ["乌龙茶"]})
        assert m2["id"] not in {i["id"] for i in old_term["items"]}
        assert "乌龙茶" in old_term["ignored_cues"]
        new_term = client.post("/api/memory/search", {"query": "咖啡", "cues": ["咖啡"]})
        assert m2["id"] in {i["id"] for i in new_term["items"]}
        # Thread-scoped search still reports the old cue as ignored for m2.
        scoped_old = client.post("/api/memory/search", {"query": "乌龙茶", "cues": ["乌龙茶"],
                                                        "thread_id": tid})
        m2_row = next((i for i in scoped_old["items"] if i["id"] == m2["id"]), None)
        if m2_row is not None:
            assert "乌龙茶" not in m2_row["matched_cues"]
        assert "乌龙茶" in scoped_old["ignored_cues"]
        listed = {m["id"]: m for m in client.get("/api/memory")["items"]}
        assert listed[m2["id"]]["gist"] == "用户喜欢喝咖啡"

        # Correcting only the gist re-derives cues from the new text.
        recorrected = client.post("/api/memory/correct", {"id": m2["id"], "gist": "用户喜欢喝绿茶"})
        assert recorrected["ok"] is True
        assert recorrected["new"]["gist"] == "用户喜欢喝绿茶"
        assert "绿茶" in recorrected["new"]["cues"]
        assert len(recorrected["new"]["metadata"]["corrections"]) == 2
        # Sensitive correction rejected; unknown id 404.
        assert_api_error(client.post_response("/api/memory/correct", {
            "id": m2["id"], "gist": "我的密码是 hunter2"}), 400)
        assert client.get("/api/memory")["items"]
        assert next(m for m in client.get("/api/memory")["items"] if m["id"] == m2["id"])["gist"] == "用户喜欢喝绿茶"
        assert_api_error(client.post_response("/api/memory/correct", {
            "id": "mem_missing", "gist": "x"}), 404)

    def test_memory_roleplay_and_cross_thread_isolation(self, server: GalaxyServer):
        client = server.client
        t1 = client.post("/api/threads", {"title": "隔离一"})["thread"]["id"]
        t2 = client.post("/api/threads", {"title": "隔离二"})["thread"]["id"]
        m_t1 = client.post("/api/memory", {"gist": "星桥项目预算十二万",
                                           "cues": ["星桥项目", "预算"], "thread_id": t1})["item"]
        m_t2 = client.post("/api/memory", {"gist": "星桥项目第二阶段预算",
                                           "cues": ["星桥项目"], "thread_id": t2})["item"]
        m_global = client.post("/api/memory", {"gist": "星桥项目通用资料",
                                               "cues": ["星桥项目"]})["item"]
        rp = client.post("/api/memory", {
            "gist": "角色剧情：骑士把星辉钥匙藏在城堡",
            "cues": ["星辉", "骑士", "城堡"],
            "thread_id": t1,
            "roleplay": True,
        })["item"]
        assert rp["roleplay"] is True
        assert rp["metadata"]["roleplay"] is True

        # Normal search: roleplay memory excluded by default.
        normal = client.post("/api/memory/search", {
            "query": "星辉钥匙 城堡", "cues": ["星辉", "骑士", "城堡"], "thread_id": t1,
        })
        assert normal["allow_roleplay"] is False
        assert rp["id"] not in {i["id"] for i in normal["items"]}
        allowed = client.post("/api/memory/search", {
            "query": "星辉钥匙 城堡", "cues": ["星辉", "骑士", "城堡"], "thread_id": t1,
            "allow_roleplay": True,
        })
        assert allowed["allow_roleplay"] is True
        assert rp["id"] in {i["id"] for i in allowed["items"]}, allowed
        rp_item = next(i for i in allowed["items"] if i["id"] == rp["id"])
        assert rp_item["roleplay"] is True
        assert rp_item["score"] > 0
        # GET variant honours allow_roleplay=true.
        via_get = client.get("/api/memory/search", params={
            "query": "星辉钥匙 城堡", "thread_id": t1, "allow_roleplay": "true",
        })
        assert rp["id"] in {i["id"] for i in via_get["items"]}

        # Cross-thread isolation for normal memory.
        isolated = client.post("/api/memory/search", {"query": "星桥项目",
                                                      "cues": ["星桥项目"], "thread_id": t1})
        ids = {i["id"] for i in isolated["items"]}
        assert m_t1["id"] in ids and m_global["id"] in ids
        assert m_t2["id"] not in ids
        cross = client.post("/api/memory/search", {"query": "星桥项目", "cues": ["星桥项目"],
                                                   "thread_id": t1, "allow_cross_thread": True})
        assert m_t2["id"] in {i["id"] for i in cross["items"]}
        # Both flags at once.
        both = client.post("/api/memory/search", {"query": "星桥项目", "cues": ["星桥项目"],
                                                  "thread_id": t1,
                                                  "allow_cross_thread": True,
                                                  "allow_roleplay": True})
        assert both["allow_roleplay"] is True and both["allow_cross_thread"] is True
        # List scoping: thread + global only.
        scoped = client.get("/api/memory", params={"thread_id": t1, "limit": 100})
        scoped_ids = {m["id"] for m in scoped["items"]}
        assert m_t1["id"] in scoped_ids and m_global["id"] in scoped_ids
        assert m_t2["id"] not in scoped_ids

    def test_roleplay_chat_memory_write_is_isolated(self, make_server):
        script = [{
            "speech": "剧情里我记下了。",
            "memory_writes": [{"kind": "episode", "gist": "角色剧情：骑士的剑叫星辉",
                               "cues": ["星辉", "骑士"], "source": "user_said"}],
            "outbox": [], "state_updates": [], "citations": [], "internal_notes": "",
        }]
        srv = make_server(script=script)
        client = srv.client
        tid = client.post("/api/threads", {"title": "角色记忆"})["thread"]["id"]
        r = client.post("/api/chat", {
            "text": "在剧情里记住我的剑叫星辉",
            "thread_id": tid,
            "roleplay": True,
            "role": {"name": "骑士", "detail": "剧情角色"},
        })
        assert r["ok"] is True and r["roleplay"] is True
        stored = [w for w in r["memory_writes"] if w["status"] == "stored"]
        assert len(stored) == 1, r["memory_writes"]
        assert stored[0]["gist"] == "角色剧情：骑士的剑叫星辉"
        # Heuristic extraction is skipped in roleplay (lead decision #8), so no
        # extra heuristic memory is written for "记住...".
        items = client.get("/api/memory", params={"thread_id": tid})["items"]
        roleplay_items = [m for m in items if m["id"] == stored[0]["id"]]
        assert len(roleplay_items) == 1
        rp_item = roleplay_items[0]
        assert rp_item["roleplay"] is True
        assert rp_item["metadata"]["roleplay"] is True
        # memory_written event references the stored roleplay memory.
        mem_evt = next(e for e in get_events(client, thread_id=tid)
                       if e["topic"] == "memory_written"
                       and rp_item["id"] in json.dumps(e["payload"], ensure_ascii=False))
        assert mem_evt["thread_id"] == tid
        # Normal search excludes it; allow_roleplay=true includes it.
        normal = client.post("/api/memory/search", {"query": "星辉 剑", "cues": ["星辉"],
                                                    "thread_id": tid})
        assert rp_item["id"] not in {i["id"] for i in normal["items"]}
        allowed = client.post("/api/memory/search", {"query": "星辉 剑", "cues": ["星辉"],
                                                     "thread_id": tid, "allow_roleplay": True})
        assert rp_item["id"] in {i["id"] for i in allowed["items"]}

    def test_memory_consolidation_heuristic_and_store(self, server: GalaxyServer):
        client = server.client
        tid = client.post("/api/threads", {"title": "巩固线程"})["thread"]["id"]
        client.post("/api/memory", {"gist": "用户喜欢喝乌龙茶", "cues": ["乌龙茶"], "thread_id": tid})
        client.post("/api/memory", {"gist": "用户对花生过敏", "cues": ["花生", "过敏"], "thread_id": tid})

        dry = client.post("/api/memory/consolidate", {"thread_id": tid, "limit": 20, "store": False})
        assert dry["ok"] is True
        assert isinstance(dry["summary"], str) and dry["summary"]
        assert any(tok in dry["summary"] for tok in ("乌龙茶", "花生", "用户")), dry["summary"]
        assert isinstance(dry["items"], list) and len(dry["items"]) >= 2
        assert dry["worker"] == "heuristic"
        assert dry.get("model") is None
        assert dry["job_id"].startswith("job_")
        assert isinstance(dry["ms"], (int, float)) and dry["ms"] >= 0
        assert isinstance(dry["event_ids"], list)
        assert not dry.get("memory"), "store:false must not persist a consolidation memory"
        assert client.get("/api/memory", params={"kind": "consolidation"})["count"] == 0
        jobs = client.get("/api/local/jobs", params={"limit": 50})["jobs"]
        job = next(j for j in jobs if j["id"] == dry["job_id"])
        assert job["kind"] == "consolidate"
        assert job["worker"] == "heuristic" and job["status"] == "done"
        assert any(e["topic"] == "local_worker_job" for e in get_events(client, thread_id=tid))

        stored = client.post("/api/memory/consolidate", {"thread_id": tid, "store": True})
        assert stored["ok"] is True
        assert stored["worker"] == "heuristic"
        memory = stored.get("memory")
        assert isinstance(memory, dict), stored
        assert memory["id"].startswith("mem_")
        assert memory["kind"] == "consolidation"
        assert memory["source"] == "consolidation"
        assert memory["status"] == "active"
        assert memory["roleplay"] is False
        assert any(tok in memory["gist"] for tok in ("乌龙茶", "花生", "用户")), memory["gist"]
        assert len(stored["event_ids"]) >= 3, "store:true links job + memory_written + memory_consolidated events"
        assert all(e.startswith("evt_") for e in stored["event_ids"])
        thread_events = get_events(client, thread_id=tid)
        # Both audit rows are emitted: memory_written(kind=consolidation) and the
        # API.md-documented memory_consolidated topic.
        written = [e for e in thread_events if e["topic"] == "memory_written"
                   and memory["id"] in json.dumps(e["payload"], ensure_ascii=False)]
        assert len(written) == 1, "store:true keeps the memory_written audit row"
        consolidated = [e for e in thread_events if e["topic"] == "memory_consolidated"]
        assert len(consolidated) == 1, "store:true must emit a memory_consolidated event"
        assert memory["id"] in json.dumps(consolidated[0]["payload"], ensure_ascii=False)
        assert consolidated[0]["payload"].get("kind") == "consolidation"
        assert consolidated[0]["id"] in stored["event_ids"]
        kind_list = client.get("/api/memory", params={"kind": "consolidation"})
        assert kind_list["count"] == 1 and kind_list["items"][0]["id"] == memory["id"]
        assert memory["id"] in {m["id"] for m in client.get("/api/memory")["items"]}
        # Consolidation memory is searchable via its content/cues.
        token = next(tok for tok in ("乌龙茶", "花生", "用户") if tok in memory["gist"])
        search = client.post("/api/memory/search", {"query": token, "cues": [token],
                                                    "thread_id": tid})
        assert memory["id"] in {i["id"] for i in search["items"]}, search
        # Both consolidate jobs are recorded.
        jobs2 = client.get("/api/local/jobs", params={"limit": 50})["jobs"]
        assert len([j for j in jobs2 if j["kind"] == "consolidate" and j["worker"] == "heuristic"]) == 2


# ===========================================================================
# 9. Persona
# ===========================================================================

#: Lead clarification #5 said ``group``; the C++ builder emitted ``group_name``
#: (SQLite column) and later exposes ``group``; accept either via history_group().
HISTORY_KEYS = {
    "id", "version", "changed_at", "changed_by", "field",
    "old_value", "new_value", "reason", "evidence", "mode", "snapshot",
    "thread_id",
}
PROPOSAL_KEYS = {
    "id", "group", "field", "old_value", "new_value", "reason", "evidence",
    "mode", "thread_id", "status", "created_at", "resolved_at",
}


class TestPersona:
    """Acceptance: 9-group persona defaults to Galaxy v0.1; core changes need
    proposal+confirm/audit/rollback; non-core updates apply immediately with
    plasticity-scaled feedback/relationship moves; long-term role promotion
    creates a pending proposal, confirmation activates the persistent role, and
    rollback deactivates roles whose identity no longer matches."""

    def test_default_nine_groups_and_read_endpoints(self, server: GalaxyServer):
        client = server.client
        persona = client.get("/api/persona")
        assert persona["ok"] is True
        for key in ("profile", "history", "proposals", "persistent_roles",
                    "history_limit", "proposal_limit"):
            assert key in persona, f"/api/persona missing {key}"
        profile = persona["profile"]
        assert {"id", "version", "digest", "updated_at", "updated_by", "groups", "evidence"} <= set(profile)
        assert profile["id"] == "personal"
        assert profile["version"] == 1
        assert isinstance(profile["digest"], str) and len(profile["digest"]) >= 16
        assert profile["updated_at"]
        assert profile["updated_by"] == "system"
        assert profile["evidence"] == []
        groups = profile["groups"]
        assert set(groups) == ALL_PERSONA_GROUPS
        core = groups["core"]
        assert core["identity"] == "Galaxy v0.1"
        assert isinstance(core["values"], list) and len(core["values"]) >= 3
        assert "谨慎" in core["values"] and "务实" in core["values"]
        assert isinstance(core["boundaries"], list) and len(core["boundaries"]) >= 3
        assert groups["temperament"] == {
            "mood": 0.0, "arousal": 0.4, "threat_sensitivity": 0.5,
            "novelty_seeking": 0.5, "impulse_control": 0.5, "recovery_speed": 0.5,
        }
        assert groups["attachment"] == {
            "style": "secure", "closeness_need": 0.5,
            "abandonment_sensitivity": 0.5, "trust_default": 0.5,
        }
        assert groups["defense"]["preferred"] == []
        assert groups["defense"]["thresholds"] == {}
        assert groups["defense"]["rigidity"] == 0.5
        assert set(groups["defense"]["available"]) == {
            "reaction_formation", "rationalization", "projection",
            "displacement", "repression",
        }
        assert groups["social"] == {
            "warmth": 0.5, "dominance": 0.5, "conformity": 0.5, "shame": 0.5, "guilt": 0.5,
        }
        assert groups["cognitive"] == {
            "abstraction": 0.5, "rumination": 0.5, "ambiguity_tolerance": 0.5,
            "source_confidence": 0.5,
        }
        assert groups["expression"] == {
            "directness": 0.5, "verbosity": 0.5, "humor": 0.5, "warmth": 0.5, "profanity": 0.0,
        }
        assert groups["drives"] == {k: 0.5 for k in (
            "sex", "touch", "aggression", "care", "play", "rest", "exploration",
            "dominance", "curiosity",
        )}
        assert groups["plasticity"] == {"core": 0.1, "temperament": 0.3, "expression": 0.8}
        assert persona["history"] == []
        assert persona["proposals"] == []
        assert persona["persistent_roles"] == []
        assert persona["history_limit"] == 50
        assert persona["proposal_limit"] == 50

        history = client.get("/api/persona/history")
        assert history["ok"] is True and history["history"] == [] and history["count"] == 0
        proposals = client.get("/api/persona/proposals", params={"status": "pending"})
        assert proposals["ok"] is True and proposals["proposals"] == [] and proposals["count"] == 0
        all_props = client.get("/api/persona/proposals", params={"status": "all"})
        assert all_props["proposals"] == [] and all_props["count"] == 0

    def test_core_propose_confirm_reject_and_confirmed_update(self, server: GalaxyServer):
        client = server.client
        initial_digest = client.get("/api/persona")["profile"]["digest"]

        proposed = client.post("/api/persona/propose", {
            "group": "core", "field": "identity", "value": "Nova v1",
            "reason": "用户希望改名", "evidence": ["evt_ev1"],
        })
        assert proposed["ok"] is True
        assert proposed["needs_confirmation"] is True
        prop_id = proposed["proposal_id"]
        assert prop_id.startswith("prop_")
        assert proposed["group"] == "core" and proposed["field"] == "identity"
        assert proposed["old"] == "Galaxy v0.1" and proposed["new"] == "Nova v1"
        prop = proposed["proposal"]
        assert PROPOSAL_KEYS <= set(prop.keys())
        assert prop["id"] == prop_id
        assert prop["group"] == "core" and prop["field"] == "identity"
        assert prop["old_value"] == "Galaxy v0.1" and prop["new_value"] == "Nova v1"
        assert prop["reason"] == "用户希望改名"
        assert prop["evidence"] == ["evt_ev1"]
        assert prop["mode"] == "user_edit"
        assert prop["thread_id"] is None
        assert prop["status"] == "pending" and prop["resolved_at"] is None
        assert proposed["event_id"].startswith("evt_")
        pevt = client.get(f"/api/events/{proposed['event_id']}")["event"]
        assert pevt["topic"] == "persona_proposed"
        assert prop_id in json.dumps(pevt["payload"], ensure_ascii=False)
        # Core is untouched until confirmation.
        profile = client.get("/api/persona")["profile"]
        assert profile["version"] == 1
        assert profile["groups"]["core"]["identity"] == "Galaxy v0.1"
        assert client.get("/api/state")["persona"]["pending_proposals"] == 1
        pending = client.get("/api/persona/proposals", params={"status": "pending"})
        assert pending["count"] == 1 and pending["proposals"][0]["id"] == prop_id
        assert client.get("/api/persona", params={"proposal_status": "pending"})["proposals"][0]["id"] == prop_id

        # Hard human-gesture gate: requests without X-Galaxy-Admin (the path used
        # by agent tools) cannot approve core proposals, force a confirmed core
        # update, promote a role as confirmed, or roll back the persona.
        for path, body in (
            ("/api/persona/confirm", {"proposal_id": prop_id, "approved": True}),
            ("/api/persona/update", {"group": "core", "field": "identity", "value": "Hacked", "confirmed": True}),
            ("/api/persona/promote-role", {"name": "篡位者", "confirmed": True}),
            ("/api/persona/rollback", {"version": 1}),
        ):
            forbidden = client.post_response(path, body)
            assert forbidden.status == 403, (path, forbidden.status, forbidden.text[:200])
            assert forbidden.json.get("code") == "admin_confirmation_required", forbidden.json
        # Rejected attempts changed nothing.
        assert client.get("/api/persona")["profile"]["version"] == 1
        assert client.get("/api/persona")["profile"]["groups"]["core"]["identity"] == "Galaxy v0.1"
        assert client.get("/api/persona/proposals", params={"status": "pending"})["count"] == 1
        assert client.get("/api/persona", params={"roles": "active"})["persistent_roles"] == []

        # Confirm -> applied, audited, snapshot recorded, event emitted.
        confirmed = client.admin_post("/api/persona/confirm", {
            "proposal_id": prop_id, "approved": True, "actor": "tester",
        })
        assert confirmed["ok"] is True
        assert confirmed["approved"] is True
        assert confirmed["proposal_id"] == prop_id
        assert confirmed["version"] == 2
        assert confirmed["digest"] != initial_digest
        assert confirmed["group"] == "core" and confirmed["field"] == "identity"
        assert confirmed["old"] == "Galaxy v0.1" and confirmed["new"] == "Nova v1"
        assert confirmed["event_id"].startswith("evt_")
        assert not confirmed.get("persistent_role")
        cevt = client.get(f"/api/events/{confirmed['event_id']}")["event"]
        assert cevt["topic"] == "persona_confirmed"
        profile = client.get("/api/persona")["profile"]
        assert profile["version"] == 2
        assert profile["digest"] == confirmed["digest"]
        assert profile["groups"]["core"]["identity"] == "Nova v1"
        assert profile["updated_by"] == "tester"
        assert client.get("/api/state")["persona"]["pending_proposals"] == 0
        approved_props = client.get("/api/persona/proposals", params={"status": "approved"})
        assert approved_props["count"] == 1
        assert approved_props["proposals"][0]["id"] == prop_id
        assert approved_props["proposals"][0]["status"] == "approved"
        assert approved_props["proposals"][0]["resolved_at"]
        history = client.get("/api/persona/history")
        assert history["count"] == 1
        entry = history["history"][0]
        assert HISTORY_KEYS <= set(entry.keys()), f"history shape: {set(entry.keys())}"
        assert "group" in entry or "group_name" in entry
        assert entry["version"] == 2
        assert entry["changed_by"] == "tester"
        assert history_group(entry) == "core" and entry["field"] == "identity"
        assert entry["old_value"] == "Galaxy v0.1" and entry["new_value"] == "Nova v1"
        assert entry["reason"] == "用户希望改名"
        assert entry["evidence"] == ["evt_ev1"]
        assert entry["mode"] == "user_edit"
        assert entry["thread_id"] is None
        assert entry["snapshot"]["core"]["identity"] == "Galaxy v0.1", "snapshot must be the state before the change"
        assert "persona_proposed" in {e["topic"] for e in get_events(client)}
        assert "persona_confirmed" in {e["topic"] for e in get_events(client)}

        # Already resolved -> 409; unknown -> 404.
        assert_api_error(client.admin_post_response("/api/persona/confirm", {
            "proposal_id": prop_id, "approved": True}), 409)
        assert_api_error(client.admin_post_response("/api/persona/confirm", {
            "proposal_id": "prop_missing", "approved": True}), 404)

        # Reject flow.
        prop2 = client.post("/api/persona/propose", {
            "group": "core", "field": "identity", "value": "Rejected v9",
        })["proposal_id"]
        assert client.get("/api/state")["persona"]["pending_proposals"] == 1
        # Rejecting a proposal is allowed without the admin header (harmless; no mutation).
        rejected = client.post("/api/persona/confirm", {"proposal_id": prop2, "approved": False})
        assert rejected["ok"] is True
        assert rejected["approved"] is False
        assert rejected["proposal_id"] == prop2
        assert rejected["status"] == "rejected"
        assert rejected["event_id"].startswith("evt_")
        assert client.get(f"/api/events/{rejected['event_id']}")["event"]["topic"] == "persona_rejected"
        profile = client.get("/api/persona")["profile"]
        assert profile["version"] == 2
        assert profile["groups"]["core"]["identity"] == "Nova v1"
        assert client.get("/api/state")["persona"]["pending_proposals"] == 0
        rejected_props = client.get("/api/persona/proposals", params={"status": "rejected"})
        assert rejected_props["count"] == 1
        assert rejected_props["proposals"][0]["id"] == prop2
        assert rejected_props["proposals"][0]["resolved_at"]
        assert_api_error(client.admin_post_response("/api/persona/confirm", {
            "proposal_id": prop2, "approved": True}), 409)

        # Core update without confirmation becomes a proposal; unchanged state.
        unconfirmed = client.post("/api/persona/update", {
            "group": "core", "field": "identity", "value": "Unconfirmed v2",
        })
        assert unconfirmed["ok"] is True
        assert unconfirmed["needs_confirmation"] is True
        assert unconfirmed["proposal_id"].startswith("prop_")
        assert unconfirmed["old"] == "Nova v1" and unconfirmed["new"] == "Unconfirmed v2"
        assert unconfirmed["group"] == "core" and unconfirmed["field"] == "identity"
        assert unconfirmed.get("applied") is not True
        assert client.get("/api/persona")["profile"]["version"] == 2
        assert persona_groups(client)["core"]["identity"] == "Nova v1"
        assert client.get("/api/state")["persona"]["pending_proposals"] == 1

        # Core update with confirmed:true applies immediately and is audited.
        applied = client.admin_post("/api/persona/update", {
            "group": "core", "field": "identity", "value": "Nova v2",
            "confirmed": True, "actor": "tester",
        })
        assert applied["ok"] is True
        assert applied["needs_confirmation"] is False
        assert applied["applied"] is True
        assert applied["version"] == 3
        assert applied["digest"] != confirmed["digest"]
        assert applied["group"] == "core" and applied["field"] == "identity"
        assert applied["old"] == "Nova v1" and applied["new"] == "Nova v2"
        assert applied["event_id"].startswith("evt_")
        profile = client.get("/api/persona")["profile"]
        assert profile["version"] == 3
        assert profile["groups"]["core"]["identity"] == "Nova v2"
        assert profile["updated_by"] == "tester"
        history = client.get("/api/persona/history")
        assert history["count"] == 2
        newest = history["history"][0]
        assert newest["version"] == 3 and newest["changed_by"] == "tester"
        assert newest["old_value"] == "Nova v1" and newest["new_value"] == "Nova v2"
        assert newest["mode"] == "user_edit"
        assert newest["snapshot"]["core"]["identity"] == "Nova v1"
        assert "persona_updated" in {e["topic"] for e in get_events(client)}
        # The still-pending Unconfirmed v2 proposal is untouched by the direct update.
        pending = client.get("/api/persona/proposals", params={"status": "pending"})
        assert pending["count"] == 1 and pending["proposals"][0]["new_value"] == "Unconfirmed v2"

        # Invalid propose/update requests -> 400 and no state change.
        for bad in (
            {"group": "soul", "field": "identity", "value": "x"},
            {"group": "core", "field": "soul", "value": "x"},
            {"group": "core", "field": "identity", "value": ""},
            {"group": "temperament", "field": "mood", "value": "not-a-number"},
            {"group": "attachment", "field": "style", "value": "weird"},
        ):
            assert_api_error(client.post_response("/api/persona/propose", bad), 400)
        assert_api_error(client.post_response("/api/persona/update", {
            "group": "soul", "field": "x", "value": 1}), 400)
        assert_api_error(client.post_response("/api/persona/update", {
            "group": "temperament", "field": "mood", "value": "abc"}), 400)
        assert client.get("/api/persona")["profile"]["version"] == 3
        assert client.get("/api/persona/proposals", params={"status": "pending"})["count"] == 1

    def test_noncore_plasticity_scaling_and_bounds(self, server: GalaxyServer):
        client = server.client

        def update(group: str, field: str, value: Any, mode: str | None = None) -> dict[str, Any]:
            body: dict[str, Any] = {"group": group, "field": field, "value": value}
            if mode is not None:
                body["mode"] = mode
            return client.post("/api/persona/update", body)

        # user_edit applies directly.
        direct = update("temperament", "mood", 0.8)
        assert direct["ok"] is True and direct["applied"] is True and direct["needs_confirmation"] is False
        assert direct["version"] == 2
        assert direct["old"] == 0.0 and direct["new"] == 0.8
        assert direct["group"] == "temperament" and direct["field"] == "mood"
        assert direct["digest"] and direct["event_id"].startswith("evt_")
        # feedback mode moves only a plasticity-scaled fraction (temperament rate 0.3).
        feedback = update("temperament", "mood", 0.2, "feedback")
        assert feedback["applied"] is True and feedback["version"] == 3
        assert feedback["old"] == 0.8 and feedback["new"] == pytest.approx(0.62)
        # reflection mode on expression uses plasticity.expression = 0.8.
        reflected = update("expression", "humor", 1.0, "reflection")
        assert reflected["applied"] is True and reflected["version"] == 4
        assert reflected["old"] == 0.5 and reflected["new"] == pytest.approx(0.9)
        # relationship mode on attachment uses temperament rate 0.3.
        relationship = update("attachment", "trust_default", 1.0, "relationship")
        assert relationship["applied"] is True and relationship["version"] == 5
        assert relationship["old"] == 0.5 and relationship["new"] == pytest.approx(0.65)
        groups = persona_groups(client)
        assert groups["temperament"]["mood"] == pytest.approx(0.62)
        assert groups["expression"]["humor"] == pytest.approx(0.9)
        assert groups["attachment"]["trust_default"] == pytest.approx(0.65)

        # Bounds clamp numeric values.
        clamped = update("social", "warmth", 99)
        assert clamped["applied"] is True and clamped["new"] == 1.0 and clamped["version"] == 6
        clamped_low = update("temperament", "mood", -9)
        assert clamped_low["applied"] is True and clamped_low["new"] == -1.0 and clamped_low["version"] == 7

        # Core is never applied unconfirmed, even for feedback mode.
        core_fb = update("core", "identity", "Feedback Name", "feedback")
        assert core_fb["needs_confirmation"] is True
        assert core_fb["proposal_id"].startswith("prop_")
        assert core_fb.get("applied") is not True
        assert persona_groups(client)["core"]["identity"] == "Galaxy v0.1"
        assert client.get("/api/persona/proposals", params={"status": "pending"})["count"] == 1

        # History records the mode for each applied change.
        history = client.get("/api/persona/history", params={"limit": 20})["history"]
        by_version = {h["version"]: h for h in history}
        assert by_version[2]["mode"] == "user_edit"
        assert by_version[3]["mode"] == "feedback"
        assert by_version[4]["mode"] == "reflection"
        assert by_version[5]["mode"] == "relationship"
        assert by_version[3]["old_value"] == 0.8 and by_version[3]["new_value"] == pytest.approx(0.62)

    def test_rollback_restores_snapshot(self, server: GalaxyServer):
        client = server.client
        initial = client.get("/api/persona")["profile"]
        d1 = initial["digest"]
        assert initial["version"] == 1

        u1 = client.post("/api/persona/update", {"group": "temperament", "field": "mood", "value": 0.8})
        assert u1["version"] == 2
        d2 = u1["digest"]
        u2 = client.admin_post("/api/persona/update", {"group": "core", "field": "identity",
                                                       "value": "Nova v1", "confirmed": True})
        assert u2["version"] == 3
        u3 = client.post("/api/persona/update", {"group": "expression", "field": "humor",
                                                 "value": 1.0, "mode": "reflection"})
        assert u3["version"] == 4
        assert persona_groups(client)["core"]["identity"] == "Nova v1"
        assert persona_groups(client)["temperament"]["mood"] == pytest.approx(0.8)
        assert persona_groups(client)["expression"]["humor"] == pytest.approx(0.9)

        # rollback to version 2 -> restores the snapshot stored before change 2 (v1 state).
        rb = client.admin_post("/api/persona/rollback", {"version": 2, "reason": "回到最初", "actor": "tester"})
        assert rb["ok"] is True
        assert rb["version"] == 5
        assert rb["restored_from"] == 2
        assert rb["digest"] == d1
        assert rb["roles_updated"] == 0
        assert rb["event_id"].startswith("evt_")
        rb_evt = client.get(f"/api/events/{rb['event_id']}")["event"]
        assert rb_evt["topic"] == "persona_rollback"
        profile = client.get("/api/persona")["profile"]
        assert profile["version"] == 5
        assert profile["digest"] == d1
        assert profile["updated_by"] == "tester"
        groups = profile["groups"]
        assert groups["core"]["identity"] == "Galaxy v0.1"
        assert groups["temperament"]["mood"] == 0.0
        assert groups["expression"]["humor"] == 0.5
        history = client.get("/api/persona/history", params={"limit": 10})
        assert history["count"] == 4
        newest = history["history"][0]
        assert newest["version"] == 5
        assert history_group(newest) == "all" and newest["field"] == "rollback"
        assert newest["mode"] == "rollback"
        assert newest["reason"] == "回到最初"
        assert isinstance(newest["snapshot"], dict)
        if isinstance(newest["old_value"], dict) and "core" in newest["old_value"]:
            assert newest["old_value"]["core"]["identity"] == "Nova v1"
        if isinstance(newest["new_value"], dict) and "core" in newest["new_value"]:
            assert newest["new_value"]["core"]["identity"] == "Galaxy v0.1"

        # rollback to version 3 -> restores the snapshot stored before change 3 (v2 state).
        rb2 = client.admin_post("/api/persona/rollback", {"version": 3})
        assert rb2["ok"] is True
        assert rb2["version"] == 6
        assert rb2["restored_from"] == 3
        assert rb2["digest"] == d2
        assert rb2["roles_updated"] == 0
        groups = persona_groups(client)
        assert groups["core"]["identity"] == "Galaxy v0.1"
        assert groups["temperament"]["mood"] == pytest.approx(0.8)
        assert groups["expression"]["humor"] == 0.5
        assert len([e for e in get_events(client) if e["topic"] == "persona_rollback"]) == 2

        # Unknown versions -> 404 (version 1 has no history row).
        assert_api_error(client.admin_post_response("/api/persona/rollback", {"version": 99}), 404)
        assert_api_error(client.admin_post_response("/api/persona/rollback", {"version": 1}), 404)

    def test_promote_role_pending_confirm_activates_and_rollback(self, server: GalaxyServer):
        client = server.client
        tid = client.post("/api/threads", {"thread_id": "thr_role_promo", "title": "角色晋升"})["thread"]["id"]
        promoted = client.post("/api/persona/promote-role", {
            "name": "星桥守护者", "detail": "守护星桥项目的人", "cue": "星桥",
            "thread_id": tid, "reason": "用户长期设定", "evidence": ["evt_role_ev"],
        })
        assert promoted["ok"] is True
        assert promoted["needs_confirmation"] is True
        role_id = promoted["role_id"]
        assert role_id.startswith("role_")
        pr = promoted["persistent_role"]
        assert pr["id"] == role_id
        assert pr["name"] == "星桥守护者"
        assert pr["detail"] == "守护星桥项目的人"
        assert pr["status"] == "pending"
        prop_wrapper = promoted["proposal"]
        prop = proposal_row(prop_wrapper)
        proposal_id = proposal_id_of(prop_wrapper)
        assert proposal_id.startswith("prop_")
        assert PROPOSAL_KEYS <= set(prop.keys())
        assert prop["group"] == "core" and prop["field"] == "identity"
        assert prop["old_value"] == "Galaxy v0.1" and prop["new_value"] == "星桥守护者"
        assert prop["mode"] == "long_term_role"
        assert prop["status"] == "pending"
        assert prop["thread_id"] == tid
        assert isinstance(promoted["event_ids"], list) and len(promoted["event_ids"]) >= 2
        assert all(e.startswith("evt_") for e in promoted["event_ids"])
        # Still Galaxy v0.1 until confirmation.
        assert persona_groups(client)["core"]["identity"] == "Galaxy v0.1"
        assert client.get("/api/persona")["profile"]["version"] == 1
        all_roles = client.get("/api/persona")["persistent_roles"]
        pending_role = next(r for r in all_roles if r["id"] == role_id)
        assert pending_role["status"] == "pending"
        assert persistent_role_name(pending_role) == "星桥守护者"
        active_only = client.get("/api/persona", params={"roles": "active"})["persistent_roles"]
        assert role_id not in {r["id"] for r in active_only}
        assert client.get("/api/persona/proposals", params={"status": "pending"})["count"] == 1
        events = get_events(client)
        role_events = [e for e in events if e["topic"] == "role_promoted"]
        assert len(role_events) == 1
        assert role_events[0]["payload"].get("status") == "pending"
        assert role_events[0]["payload"].get("role_id") == role_id
        assert any(e["topic"] == "persona_proposed" for e in events)

        # Confirm -> identity + persistent role activated.
        confirmed = client.admin_post("/api/persona/confirm", {
            "proposal_id": proposal_id, "approved": True, "actor": "user",
        })
        assert confirmed["ok"] is True
        assert confirmed["approved"] is True
        assert confirmed["version"] == 2
        assert confirmed["group"] == "core" and confirmed["field"] == "identity"
        assert confirmed["old"] == "Galaxy v0.1" and confirmed["new"] == "星桥守护者"
        assert confirmed["event_id"].startswith("evt_")
        activated = confirmed.get("persistent_role")
        assert isinstance(activated, dict), confirmed
        assert activated["id"] == role_id
        assert persistent_role_name(activated) == "星桥守护者"
        assert activated["status"] == "active"
        profile = client.get("/api/persona")["profile"]
        assert profile["version"] == 2
        assert profile["groups"]["core"]["identity"] == "星桥守护者"
        roles = {r["id"]: r for r in client.get("/api/persona")["persistent_roles"]}
        assert roles[role_id]["status"] == "active"
        active_only = client.get("/api/persona", params={"roles": "active"})["persistent_roles"]
        assert [r["id"] for r in active_only] == [role_id]
        assert client.get("/api/persona/proposals", params={"status": "pending"})["count"] == 0
        history = client.get("/api/persona/history")["history"]
        assert history[0]["version"] == 2
        assert history[0]["mode"] == "long_term_role"
        assert history_group(history[0]) == "core" and history[0]["field"] == "identity"
        assert history[0]["old_value"] == "Galaxy v0.1" and history[0]["new_value"] == "星桥守护者"
        events = get_events(client)
        assert any(e["topic"] == "persona_confirmed" for e in events)
        role_events = [e for e in events if e["topic"] == "role_promoted"]
        assert len(role_events) == 2, "one role_promoted (pending) + one on activation (active)"
        active_evt = next(e for e in role_events if e["payload"].get("status") == "active")
        assert active_evt["payload"].get("role_id") == role_id
        # Prompt now uses the promoted long-term identity.
        ctx = client.post("/api/context", {"text": "你是谁"})
        persona_text = section_text(ctx, "persona")
        assert "星桥守护者" in persona_text, persona_text[:400]
        assert ctx["thread_id"] is None

        # Rollback to version 2 restores Galaxy v0.1 and deactivates the role.
        rolled = client.admin_post("/api/persona/rollback", {"version": 2, "reason": "撤销角色晋升"})
        assert rolled["ok"] is True
        assert rolled["version"] == 3
        assert rolled["restored_from"] == 2
        assert rolled["roles_updated"] == 1
        groups = persona_groups(client)
        assert groups["core"]["identity"] == "Galaxy v0.1"
        roles = {r["id"]: r for r in client.get("/api/persona")["persistent_roles"]}
        assert roles[role_id]["status"] == "rolled_back"
        assert client.get("/api/persona", params={"roles": "active"})["persistent_roles"] == []
        ctx2 = client.post("/api/context", {"text": "你是谁"})
        persona_text2 = section_text(ctx2, "persona")
        assert "Galaxy v0.1" in persona_text2
        assert "星桥守护者" not in persona_text2
        assert any(e["topic"] == "persona_rollback" for e in get_events(client))

    def test_confirmed_promote_role_and_rollback_matching(self, server: GalaxyServer):
        client = server.client
        tid = client.post("/api/threads", {"title": "确认晋升"})["thread"]["id"]
        promoted = client.admin_post("/api/persona/promote-role", {
            "name": "远航者", "detail": "负责远航任务", "cue": "远航",
            "thread_id": tid, "reason": "用户确认长期角色", "confirmed": True,
        })
        assert promoted["ok"] is True
        assert promoted["needs_confirmation"] is False
        role_id = promoted["role_id"]
        assert role_id.startswith("role_")
        assert promoted["persistent_role"]["status"] == "active"
        persona_result = promoted["persona"]
        assert set(persona_result.keys()) >= {"version", "old", "new", "group", "field"}
        assert persona_result["group"] == "core" and persona_result["field"] == "identity"
        assert persona_result["old"] == "Galaxy v0.1" and persona_result["new"] == "远航者"
        assert persona_result["version"] == 2
        assert persona_result.get("applied") is True
        assert persona_result.get("mode") == "long_term_role"
        assert all(e.startswith("evt_") for e in promoted["event_ids"])
        profile = client.get("/api/persona")["profile"]
        assert profile["version"] == 2
        assert profile["groups"]["core"]["identity"] == "远航者"
        assert client.get("/api/persona/proposals", params={"status": "pending"})["count"] == 0
        roles = {r["id"]: r for r in client.get("/api/persona")["persistent_roles"]}
        assert roles[role_id]["status"] == "active"
        topics = [e["topic"] for e in get_events(client)]
        assert "role_promoted" in topics
        active_evt = next(e for e in get_events(client, topic="role_promoted")
                          if e["payload"].get("status") == "active")
        assert active_evt["payload"].get("role_id") == role_id

        # A later change snapshots state at v2 (identity 远航者).  Rolling back to
        # that version keeps the identity matching the active role.
        mood = client.post("/api/persona/update", {"group": "temperament", "field": "mood",
                                                   "value": 0.5, "mode": "reflection"})
        assert mood["version"] == 3
        keep = client.admin_post("/api/persona/rollback", {"version": 3, "reason": "只回滚情绪"})
        assert keep["ok"] is True
        assert keep["version"] == 4
        assert keep["restored_from"] == 3
        assert keep["roles_updated"] == 0, "role whose name matches restored identity stays active"
        groups = persona_groups(client)
        assert groups["core"]["identity"] == "远航者"
        assert groups["temperament"]["mood"] == 0.0
        roles = {r["id"]: r for r in client.get("/api/persona")["persistent_roles"]}
        assert roles[role_id]["status"] == "active"
        assert [r["id"] for r in client.get("/api/persona", params={"roles": "active"})["persistent_roles"]] == [role_id]

        # Rolling back to version 2 restores Galaxy v0.1 -> role mismatches and is
        # deactivated (rolled_back), roles_updated counts it.
        drop = client.admin_post("/api/persona/rollback", {"version": 2, "reason": "撤销长期角色"})
        assert drop["ok"] is True
        assert drop["version"] == 5
        assert drop["restored_from"] == 2
        assert drop["roles_updated"] == 1
        groups = persona_groups(client)
        assert groups["core"]["identity"] == "Galaxy v0.1"
        assert groups["temperament"]["mood"] == 0.0
        roles = {r["id"]: r for r in client.get("/api/persona")["persistent_roles"]}
        assert roles[role_id]["status"] == "rolled_back"
        assert client.get("/api/persona", params={"roles": "active"})["persistent_roles"] == []
        assert len([e for e in get_events(client) if e["topic"] == "persona_rollback"]) == 2

    def test_noncore_propose_creates_pending_proposal_and_confirm_applies(self, server: GalaxyServer):
        client = server.client
        proposed = client.post("/api/persona/propose", {
            "group": "temperament", "field": "mood", "value": 0.9,
            "reason": "non-core proposal",
        })
        assert proposed["ok"] is True
        assert proposed["needs_confirmation"] is True, "propose always creates a pending proposal, even non-core"
        assert proposed["proposal_id"].startswith("prop_")
        assert proposed["group"] == "temperament" and proposed["field"] == "mood"
        assert proposed["old"] == 0.0 and proposed["new"] == 0.9
        assert persona_groups(client)["temperament"]["mood"] == 0.0, "propose must not apply immediately"
        assert client.get("/api/persona/proposals", params={"status": "pending"})["count"] == 1
        assert "persona_proposed" in {e["topic"] for e in get_events(client)}
        confirmed = client.admin_post("/api/persona/confirm", {
            "proposal_id": proposed["proposal_id"], "approved": True,
        })
        assert confirmed["ok"] is True and confirmed["approved"] is True
        assert confirmed["group"] == "temperament" and confirmed["field"] == "mood"
        assert confirmed["old"] == 0.0 and confirmed["new"] == 0.9
        assert confirmed["version"] == 2
        assert persona_groups(client)["temperament"]["mood"] == pytest.approx(0.9)
        history = client.get("/api/persona/history")["history"]
        assert history[0]["version"] == 2
        assert history_group(history[0]) == "temperament" and history[0]["field"] == "mood"
        assert history[0]["mode"] == "user_edit"
        assert history[0]["old_value"] == 0.0 and history[0]["new_value"] == pytest.approx(0.9)
        assert history[0]["snapshot"]["temperament"]["mood"] == 0.0
        assert "persona_confirmed" in {e["topic"] for e in get_events(client)}

    def test_history_and_proposals_endpoints(self, server: GalaxyServer):
        client = server.client
        client.post("/api/persona/update", {"group": "temperament", "field": "mood", "value": 0.3})
        prop_x = client.post("/api/persona/propose", {"group": "core", "field": "identity",
                                                      "value": "Prop X"})["proposal_id"]
        prop_y = client.post("/api/persona/propose", {"group": "core", "field": "values",
                                                      "value": ["谨慎", "务实"]})["proposal_id"]
        client.admin_post("/api/persona/confirm", {"proposal_id": prop_y, "approved": False})
        client.post("/api/persona/update", {"group": "expression", "field": "humor", "value": 0.6})

        hist_all = client.get("/api/persona/history", params={"limit": 50})
        assert hist_all["ok"] is True
        assert hist_all["count"] == 2
        assert [h["version"] for h in hist_all["history"]] == [3, 2], "history newest first"
        hist_one = client.get("/api/persona/history", params={"limit": 1})
        assert hist_one["count"] == 1 and len(hist_one["history"]) == 1
        assert hist_one["history"][0]["version"] == 3

        pending = client.get("/api/persona/proposals", params={"status": "pending"})
        assert pending["count"] == 1 and pending["proposals"][0]["id"] == prop_x
        rejected = client.get("/api/persona/proposals", params={"status": "rejected"})
        assert rejected["count"] == 1 and rejected["proposals"][0]["id"] == prop_y
        approved = client.get("/api/persona/proposals", params={"status": "approved"})
        assert approved["count"] == 0 and approved["proposals"] == []
        every = client.get("/api/persona/proposals", params={"status": "all"})
        assert every["count"] == 2
        assert {p["id"] for p in every["proposals"]} == {prop_x, prop_y}
        assert every["proposals"][0]["id"] == prop_y, "newest proposal first"
        limited = client.get("/api/persona/proposals", params={"status": "all", "limit": 1})
        assert limited["count"] == 1 and len(limited["proposals"]) == 1
        assert limited["proposals"][0]["id"] == prop_y

        combined = client.get("/api/persona", params={
            "history_limit": 1, "proposal_status": "all", "proposal_limit": 1,
        })
        assert combined["history_limit"] == 1 and combined["proposal_limit"] == 1
        assert len(combined["history"]) == 1
        assert len(combined["proposals"]) == 1
        assert combined["profile"]["version"] == 3
        only_pending = client.get("/api/persona", params={"proposal_status": "pending"})
        assert [p["id"] for p in only_pending["proposals"]] == [prop_x]

    def test_feedback_adjustments_relationship_and_list(self, server: GalaxyServer):
        client = server.client
        tid = client.post("/api/threads", {"title": "反馈"})["thread"]["id"]
        payload = {
            "thread_id": tid,
            "query": "今天心情怎么样",
            "output": "我很好",
            "target": "reply",
            "verified": True,
            "rating": 5,
            "text": "回答很贴心",
            "adjustments": [
                {"group": "temperament", "field": "mood", "value": 0.6, "reason": "positive feedback"},
                {"group": "expression", "field": "humor", "value": 1.0},
                {"group": "core", "field": "identity", "value": "Core From Feedback"},
            ],
            "relationship": {
                "person": "user", "closeness": 0.9, "trust": 0.8,
                "abandonment_sensitivity": 0.7,
            },
            "evidence": ["evt_feedback_ev"],
        }
        resp = client.post("/api/feedback", payload)
        assert resp["ok"] is True
        feedback_id = resp["feedback_id"]
        assert isinstance(feedback_id, str) and feedback_id
        assert resp["event_id"].startswith("evt_")
        assert isinstance(resp["warnings"], list)
        assert not any(w.startswith("state_update_invalid") for w in resp["warnings"])

        adjustments = {(a["group"], a["field"]): a for a in resp["adjustments"]}
        assert set(adjustments) == {
            ("temperament", "mood"), ("expression", "humor"), ("core", "identity"),
        }
        mood = adjustments[("temperament", "mood")]
        assert mood["value"] == 0.6 and mood["mode"] == "feedback"
        assert mood["event_id"].startswith("evt_")
        mood_result = mood["result"]
        assert mood_result["applied"] is True and mood_result["needs_confirmation"] is False
        assert mood_result["group"] == "temperament" and mood_result["field"] == "mood"
        assert mood_result["old"] == 0.0 and mood_result["new"] == pytest.approx(0.18)
        assert mood_result["version"] == 2
        humor = adjustments[("expression", "humor")]
        assert humor["result"]["applied"] is True
        assert humor["result"]["old"] == 0.5 and humor["result"]["new"] == pytest.approx(0.9)
        assert humor["result"]["version"] == 3
        core_adj = adjustments[("core", "identity")]
        assert core_adj["mode"] == "feedback"
        assert core_adj["result"]["needs_confirmation"] is True
        assert core_adj["result"].get("applied") is not True
        assert core_adj["result"]["proposal_id"].startswith("prop_")
        assert core_adj["event_id"].startswith("evt_")

        rel = resp["relationship"]
        assert rel["person"] == "user"
        assert isinstance(rel["event_ids"], list) and len(rel["event_ids"]) == 3
        assert all(e.startswith("evt_") for e in rel["event_ids"])
        updated = {u["field"]: u for u in rel["updated"]}
        assert set(updated) == {"closeness_need", "trust_default", "abandonment_sensitivity"}
        assert updated["closeness_need"]["group"] == "attachment"
        assert updated["closeness_need"]["old"] == 0.5
        assert updated["closeness_need"]["new"] == pytest.approx(0.62)
        assert updated["closeness_need"]["mode"] == "relationship"
        assert updated["closeness_need"]["applied"] is True
        assert updated["closeness_need"]["needs_confirmation"] is False
        assert updated["trust_default"]["old"] == 0.5
        assert updated["trust_default"]["new"] == pytest.approx(0.59)
        assert updated["abandonment_sensitivity"]["old"] == 0.5
        assert updated["abandonment_sensitivity"]["new"] == pytest.approx(0.56)
        for u in updated.values():
            assert u["event_id"].startswith("evt_")

        # Persona state after feedback: applied adjustments + relationship scaled,
        # core still proposed only.
        profile = client.get("/api/persona")["profile"]
        groups = profile["groups"]
        assert groups["temperament"]["mood"] == pytest.approx(0.18)
        assert groups["expression"]["humor"] == pytest.approx(0.9)
        assert groups["attachment"]["closeness_need"] == pytest.approx(0.62)
        assert groups["attachment"]["trust_default"] == pytest.approx(0.59)
        assert groups["attachment"]["abandonment_sensitivity"] == pytest.approx(0.56)
        assert groups["core"]["identity"] == "Galaxy v0.1"
        assert profile["version"] == 6, "2 adjustments + 3 relationship moves on v1"
        assert client.get("/api/state")["persona"]["pending_proposals"] == 1
        pending_props = client.get("/api/persona/proposals", params={"status": "pending"})["proposals"]
        assert pending_props[0]["group"] == "core" and pending_props[0]["new_value"] == "Core From Feedback"
        assert pending_props[0]["mode"] == "feedback"

        # Events: one feedback + 5 persona_updated + 1 persona_proposed.
        events = get_events(client)
        topics = [e["topic"] for e in events]
        assert topics.count("feedback") == 1
        assert topics.count("persona_updated") == 5
        assert topics.count("persona_proposed") == 1
        fevt = next(e for e in events if e["topic"] == "feedback")
        assert fevt["thread_id"] == tid
        assert feedback_id in json.dumps(fevt["payload"], ensure_ascii=False)
        feedback_events = client.get("/api/events", params={"category": "feedback", "limit": 100})
        assert feedback_events["count"] == 1

        # GET /api/feedback exposes the stored row.
        listed = client.get("/api/feedback", params={"limit": 50})
        assert listed["ok"] is True
        assert listed["count"] == 1 and len(listed["items"]) == 1
        item = listed["items"][0]
        assert {"id", "thread_id", "event_id", "query", "output", "target",
                "verified", "created_at"} <= set(item.keys())
        assert item["id"] == feedback_id
        assert item["thread_id"] == tid
        assert item["event_id"] == resp["event_id"]
        assert item["query"] == "今天心情怎么样"
        assert item["output"] == "我很好"
        assert item["target"] == "reply"
        assert item["verified"] in (True, 1)
        assert item["created_at"]
        assert len(client.get("/api/feedback", params={"limit": 1})["items"]) == 1

        # Minimal text-only feedback is accepted and recorded.
        minimal = client.post("/api/feedback", {"text": "仅文字反馈"})
        assert minimal["ok"] is True
        assert minimal["feedback_id"]
        assert minimal["event_id"].startswith("evt_")
        assert client.get("/api/feedback")["count"] == 2
        assert client.get("/api/state")["counts"]["feedback"] == 2


# ===========================================================================
# 10. Context / prompt versions
# ===========================================================================

class TestContextPrompt:
    """Acceptance: /api/context previews the compiled prompt with the required
    sections (persona/role/relationship/self_core/thread_cues/world/phone/
    actions/memory/l4/constraints/output_contract + extra_system), has
    deterministic hashes, appends no events and stores no prompt version; chat
    stores prompt versions with full detail endpoints; budget truncation warns;
    the next prompt knows previous did/failed/pending."""

    def test_context_sections_hashes_no_side_effects_and_role(self, server: GalaxyServer):
        client = server.client
        tid = client.post("/api/threads", {"title": "上下文"})["thread"]["id"]
        memory = client.post("/api/memory", {
            "gist": "用户正在做星桥项目预算", "cues": ["星桥项目", "预算"], "thread_id": tid,
        })["item"]
        act = world_act(client, "take", "book", thread_id=tid)
        assert act["ok"] is True
        outbox = client.post("/api/outbox", {"channel": "web", "to": "user",
                                             "content": "待发提醒内容ABC", "thread_id": tid})["item"]
        chat = client.post("/api/chat", {"text": "之前聊过星桥项目的进展", "thread_id": tid})
        assert chat["ok"] is True
        speech = chat["speech"]

        events_before = client.get("/api/events", params={"limit": 1})["total"]
        prompts_before = client.get("/api/prompts")["count"]
        thread_events_before = len(client.get(f"/api/threads/{tid}")["events"])

        input_text = "星桥项目的预算现在怎么样？"
        ctx = client.post("/api/context", {
            "text": input_text, "thread_id": tid,
            "cues": ["星桥项目", "预算", "火星殖民地"],
        })
        assert ctx["ok"] is True
        assert ctx["thread_id"] == tid
        assert ctx["thread"]["id"] == tid
        assert ctx["roleplay"] is False
        assert ctx["role"] is None
        assert ctx["text"] == input_text
        assert "星桥项目" in ctx["cues"] and "预算" in ctx["cues"]
        assert "火星殖民地" in ctx["cues"]
        # ignored_cues comes from memory_search: unknown cue absent from memory.
        assert "火星殖民地" in ctx["ignored_cues"], ctx["ignored_cues"]
        assert "星桥项目" not in ctx["ignored_cues"]
        assert "预算" not in ctx["ignored_cues"]

        # Sections: exact required names, role absent without a role, no extra_system.
        names = [s["name"] for s in ctx["sections"]]
        assert SECTION_BASE_NAMES <= set(names), f"missing sections: {SECTION_BASE_NAMES - set(names)}; got {names}"
        assert "role" not in names
        assert "extra_system" not in names
        for section in ctx["sections"]:
            assert {"name", "title", "text", "chars", "hash"} <= set(section.keys())
            assert isinstance(section["title"], str) and section["title"]
            assert isinstance(section["text"], str) and section["text"]
            assert section["chars"] == len(section["text"]), (
                f"chars must be Unicode code points for {section['name']}: "
                f"{section['chars']} != {len(section['text'])}"
            )
            assert isinstance(section["hash"], str) and section["hash"]

        persona_text = section_text(ctx, "persona")
        assert "Galaxy v0.1" in persona_text
        assert section_text(ctx, "relationship")
        cues_text = section_text(ctx, "thread_cues")
        assert any(tok in cues_text for tok in ("星桥项目", "预算")), cues_text[:300]
        world_text = section_text(ctx, "world")
        assert any(tok in world_text for tok in ("书", "书桌", "锅", "鱼", "房间", "book", "pot", "room")), world_text[:400]
        actions_text = section_text(ctx, "actions")
        assert any(tok in actions_text for tok in ("说：", "book", "书", "待发提醒内容ABC", "read", "take")), actions_text[:500]
        memory_text = section_text(ctx, "memory")
        assert "星桥项目预算" in memory_text
        assert section_text(ctx, "l4")
        assert section_text(ctx, "constraints")
        contract_text = section_text(ctx, "output_contract")
        for key in OUTPUT_CONTRACT_KEYS:
            assert key in contract_text, f"output_contract section missing {key}"

        system = ctx["system"]
        assert "Galaxy v0.1" in system
        assert "internal_notes" in system
        assert "星桥项目预算" in system
        messages = ctx["messages"]
        assert isinstance(messages, list) and messages
        for msg in messages:
            assert msg["role"] in ("system", "user", "assistant")
            assert isinstance(msg["content"], str)
        assert any(m["role"] == "user" and m["content"] == input_text for m in messages)
        assert ctx["hash"]
        expected_chars = len(system) + sum(len(m["content"]) for m in messages)
        assert ctx["chars"] == expected_chars, f"chars mismatch: {ctx['chars']} != {expected_chars}"
        assert ctx["estimated_tokens"] >= 1
        assert abs(ctx["estimated_tokens"] - max(1, expected_chars / 2)) <= 1
        assert ctx["memory_search"] and memory["id"] in {i["id"] for i in ctx["memory_search"]["items"]}
        assert ctx["l4"] and ctx["l4"]["candidates"]
        assert ctx["self_state"]["pending_outbox"] and outbox["id"] in {
            o["id"] for o in ctx["self_state"]["pending_outbox"]
        }
        assert isinstance(ctx["warnings"], list)

        # No side effects: preview appends no events and stores no prompt version.
        assert client.get("/api/events", params={"limit": 1})["total"] == events_before
        assert client.get("/api/prompts")["count"] == prompts_before
        assert len(client.get(f"/api/threads/{tid}")["events"]) == thread_events_before

        # Deterministic hash for identical state + input.
        again = client.post("/api/context", {"text": input_text, "thread_id": tid,
                                             "cues": ["星桥项目", "预算", "火星殖民地"]})
        assert again["hash"] == ctx["hash"]
        assert again["system"] == ctx["system"]
        assert again["sections"] == ctx["sections"]
        # GET variant compiles the same prompt.
        post_plain = client.post("/api/context", {"text": "固定输入", "thread_id": tid})
        get_plain = client.get("/api/context", params={"text": "固定输入", "thread_id": tid})
        assert get_plain["ok"] is True
        assert get_plain["hash"] == post_plain["hash"]
        assert get_plain["system"] == post_plain["system"]
        assert get_plain["text"] == "固定输入"

        # State changes -> hash changes and the new memory appears.  The memory
        # is relevant to the query (cue match) so retrieval deterministically
        # includes it; irrelevant thread-only memories are not injected.
        client.post("/api/memory", {"gist": "星桥项目预算补充：用户喜欢咖啡",
                                    "cues": ["星桥项目", "预算", "咖啡"], "thread_id": tid})
        changed = client.post("/api/context", {"text": input_text, "thread_id": tid,
                                               "cues": ["星桥项目", "预算", "火星殖民地"]})
        assert changed["hash"] != ctx["hash"]
        assert "咖啡" in section_text(changed, "memory")
        assert "咖啡" in changed["system"]
        different_input = client.post("/api/context", {"text": "换一个完全不同的问题", "thread_id": tid})
        assert different_input["hash"] != changed["hash"]

        # Role: set on thread -> role section appears and chat/context reuse it.
        client.post(f"/api/threads/{tid}/role", {"name": "骑士", "detail": "守护星桥的骑士",
                                                 "cue": "星桥项目"})
        ctx_role = client.post("/api/context", {"text": "你现在是谁", "thread_id": tid})
        role_names = [s["name"] for s in ctx_role["sections"]]
        assert "role" in role_names and "extra_system" not in role_names
        assert "骑士" in section_text(ctx_role, "role")
        assert isinstance(ctx_role["role"], dict)
        assert ctx_role["role"]["name"] == "骑士"
        assert ctx_role["role"]["detail"] == "守护星桥的骑士"
        assert ctx_role["role"]["cue"] == "星桥项目"
        assert ctx_role["roleplay"] is True, "non-empty role name auto-enables roleplay"

        # Role/roleplay passed ad hoc without a thread.
        ctx_rp = client.post("/api/context", {
            "text": "我们来角色扮演", "roleplay": True,
            "role": {"name": "侦探", "detail": "负责调查的侦探"},
        })
        assert ctx_rp["ok"] is True
        assert ctx_rp["thread_id"] is None and ctx_rp["thread"] is None
        assert ctx_rp["roleplay"] is True
        assert ctx_rp["role"]["name"] == "侦探"
        assert "role" in [s["name"] for s in ctx_rp["sections"]]
        assert "侦探" in section_text(ctx_rp, "role")

        # extra_system section appears only when caller system text exists.
        ctx_extra = client.post("/api/context", {
            "text": "你好", "thread_id": tid, "extra_system": "EXTRA_SYSTEM_MARKER_XYZ",
        })
        extra_names = [s["name"] for s in ctx_extra["sections"]]
        assert "extra_system" in extra_names
        assert "EXTRA_SYSTEM_MARKER_XYZ" in section_text(ctx_extra, "extra_system")
        assert "EXTRA_SYSTEM_MARKER_XYZ" in ctx_extra["system"]
        assert ctx_extra["hash"] != ctx_role["hash"]

        # ensure_thread: true creates the thread + thread_created event;
        # without a thread id nothing is created.
        events_before_ensure = client.get("/api/events", params={"limit": 1})["total"]
        ctx_ensure = client.get("/api/context", params={
            "text": "你好", "thread_id": "thr_ctx_ensure_1", "ensure_thread": "1",
        })
        assert ctx_ensure["ok"] is True
        assert ctx_ensure["thread_id"] == "thr_ctx_ensure_1"
        assert ctx_ensure["thread"]["id"] == "thr_ctx_ensure_1"
        assert client.get("/api/events", params={"limit": 1})["total"] == events_before_ensure + 1
        assert any(e["topic"] == "thread_created" for e in get_events(client, thread_id="thr_ctx_ensure_1"))
        assert client.get("/api/threads/thr_ctx_ensure_1")["thread"]["id"] == "thr_ctx_ensure_1"
        no_thread = client.post("/api/context", {"text": "无线程预览"})
        assert no_thread["ok"] is True
        assert no_thread["thread_id"] is None and no_thread["thread"] is None
        assert client.get("/api/events", params={"limit": 1})["total"] == events_before_ensure + 1

    def test_chat_stores_prompt_version_and_prompt_endpoints(self, server: GalaxyServer):
        client = server.client
        tid = client.post("/api/threads", {"title": "提示词版本"})["thread"]["id"]
        chat1 = client.post("/api/chat", {"text": "记住我的项目叫星桥", "thread_id": tid})
        assert chat1["ok"] is True
        prompt = chat1["prompt"]
        # API example exposes id/hash/chars/estimated_tokens/sections/truncated
        # in the chat response (version lives on the prompt list/detail endpoints).
        assert {"id", "hash", "chars", "estimated_tokens", "sections", "truncated"} <= set(prompt.keys())
        assert prompt["id"].startswith("prm_")
        assert isinstance(prompt["hash"], str) and prompt["hash"]
        assert prompt["chars"] > 0
        assert prompt["estimated_tokens"] >= 1
        assert prompt["truncated"] is False
        assert prompt["sections"], "prompt should list section summaries"
        for sec in prompt["sections"]:
            assert {"name", "chars"} <= set(sec.keys())
            assert sec["chars"] > 0
            assert "text" not in sec, "full section text only with include_prompt:true"
        assert {"persona", "output_contract"} <= {s["name"] for s in prompt["sections"]}
        assert "system" not in prompt and "messages" not in prompt
        assert chat1["prompt_event_id"].startswith("evt_")
        assert chat1["prompt_event_id"] in {e["id"] for e in get_events(client, thread_id=tid)}

        # List endpoint: summary only, newest first.
        listing = client.get("/api/prompts", params={"limit": 20})
        assert listing["ok"] is True
        assert listing["count"] == len(listing["items"]) == 1
        item = listing["items"][0]
        assert {"id", "version", "provider", "hash", "chars", "created_at", "metrics", "sections"} <= set(item.keys())
        assert item["id"] == prompt["id"]
        assert item["provider"] == "mock"
        assert item["hash"] == prompt["hash"]
        assert item["chars"] == prompt["chars"]
        assert isinstance(item["metrics"], dict)
        for sec in item["sections"]:
            assert {"name", "title", "chars", "hash"} <= set(sec.keys())
            assert "text" not in sec, "prompt list must not embed full section text"

        # Detail endpoint: full sections + system.
        detailed = client.get(f"/api/prompts/{prompt['id']}")
        assert detailed["ok"] is True
        full = detailed["prompt"]
        assert {"id", "version", "provider", "hash", "created_at", "metrics", "sections", "system"} <= set(full.keys())
        assert full["id"] == prompt["id"]
        assert full["hash"] == prompt["hash"]
        assert full["provider"] == "mock"
        assert full["chars"] == prompt["chars"]
        assert isinstance(full["system"], str) and "Galaxy v0.1" in full["system"]
        assert "internal_notes" in full["system"]
        by_name = {s["name"]: s for s in full["sections"]}
        assert {"persona", "output_contract", "l4"} <= set(by_name)
        for name, sec in by_name.items():
            assert {"name", "title", "text", "chars", "hash"} <= set(sec.keys()), name
            assert sec["text"], f"section {name} text empty"
            assert sec["chars"] == len(sec["text"]), f"section {name} chars must equal code-point length"
            assert sec["hash"]
        assert "Galaxy v0.1" in by_name["persona"]["text"]
        for key in OUTPUT_CONTRACT_KEYS:
            assert key in by_name["output_contract"]["text"]
        # List summary chars/hash agree with the detail sections.
        for sec in item["sections"]:
            assert sec["chars"] == by_name[sec["name"]]["chars"]
            assert sec["hash"] == by_name[sec["name"]]["hash"]
        assert_api_error(client.get_response("/api/prompts/prm_missing"), 404)

        # Second chat appends another prompt version; newest first.
        chat2 = client.post("/api/chat", {"text": "第二句", "thread_id": tid})
        prompt2 = chat2["prompt"]
        assert prompt2["id"] != prompt["id"]
        listing2 = client.get("/api/prompts")
        assert listing2["count"] == 2
        assert listing2["items"][0]["id"] == prompt2["id"]
        assert client.get("/api/state")["counts"]["prompt_versions"] == 2

        # Context previews never store prompt versions or events.
        events_before = client.get("/api/events", params={"limit": 1})["total"]
        client.post("/api/context", {"text": "预览", "thread_id": tid})
        assert client.get("/api/prompts")["count"] == 2
        assert client.get("/api/events", params={"limit": 1})["total"] == events_before

        # include_prompt:true returns full system/messages/sections.
        chat3 = client.post("/api/chat", {"text": "第三句", "thread_id": tid, "include_prompt": True})
        prompt3 = chat3["prompt"]
        assert "system" in prompt3 and "messages" in prompt3
        assert "Galaxy v0.1" in prompt3["system"]
        assert isinstance(prompt3["messages"], list) and prompt3["messages"]
        assert prompt3["messages"][-1]["role"] == "user"
        assert prompt3["messages"][-1]["content"] == "第三句"
        for sec in prompt3["sections"]:
            assert "text" in sec and sec["chars"] == len(sec["text"])
            assert sec["hash"]
        total_chars = len(prompt3["system"]) + sum(len(m["content"]) for m in prompt3["messages"])
        assert prompt3["chars"] == total_chars, f"prompt chars mismatch: {prompt3['chars']} != {total_chars}"
        assert abs(prompt3["estimated_tokens"] - max(1, total_chars / 2)) <= 1
        assert prompt3["truncated"] is False
        assert client.get("/api/prompts")["count"] == 3
        assert client.get("/api/prompts")["items"][0]["id"] == prompt3["id"]
        assert client.get("/api/state")["counts"]["prompt_versions"] == 3

    def test_prompt_budget_truncation_warns_and_respects_limit(self, make_server):
        srv = make_server(env={"GALAXY_PLUGIN_PROMPT_MAX_CHARS": "900"})
        client = srv.client
        cfg = client.get("/api/config")
        assert cfg["prompt_max_chars"] == 900
        tid = client.post("/api/threads", {"title": "预算截断"})["thread"]["id"]
        long_a = "星桥项目预算" + "细节说明" * 70
        long_b = "星桥项目进度" + "进展记录" * 70
        client.post("/api/memory", {"gist": long_a, "cues": ["星桥项目", "预算"], "thread_id": tid})
        client.post("/api/memory", {"gist": long_b, "cues": ["星桥项目", "进度"], "thread_id": tid})
        extra_system = "长期约束：" + "必须核验来源。" * 80

        ctx = client.post("/api/context", {
            "text": "预算怎么样", "thread_id": tid, "extra_system": extra_system,
        })
        assert ctx["ok"] is True
        total = len(ctx["system"]) + sum(len(m["content"]) for m in ctx["messages"])
        assert total <= 900, f"context prompt exceeds budget: {total} chars"
        assert ctx["chars"] == total
        assert "prompt_truncated" in ctx["warnings"], ctx["warnings"]
        for sec in ctx["sections"]:
            assert sec["chars"] == len(sec["text"])
        assert ctx["estimated_tokens"] >= 1 and abs(ctx["estimated_tokens"] - max(1, total / 2)) <= 1

        chat = client.post("/api/chat", {
            "text": "预算怎么样" + "很长的补充说明" * 20,
            "thread_id": tid,
            "include_prompt": True,
        })
        assert chat["ok"] is True
        prompt = chat["prompt"]
        assert prompt["truncated"] is True
        assert "prompt_truncated" in chat["warnings"], chat["warnings"]
        msg_chars = len(prompt["system"]) + sum(len(m["content"]) for m in prompt["messages"])
        assert msg_chars <= 900, f"chat prompt exceeds budget: {msg_chars} chars"
        assert prompt["chars"] == msg_chars
        for sec in prompt["sections"]:
            assert sec["chars"] == len(sec["text"])
        assert "Galaxy v0.1" in prompt["system"] or any(
            "Galaxy v0.1" in m["content"] for m in prompt["messages"]
        ), "identity should survive truncation (core trimmed last)"

    def test_next_context_and_chat_prompt_include_previous_did_failed_pending(self, server: GalaxyServer):
        client = server.client
        tid = client.post("/api/threads", {"title": "自我知觉回读"})["thread"]["id"]
        taken = world_act(client, "take", "book", thread_id=tid)
        assert taken["ok"] is True
        failed = world_act(client, "put", "book", {"container": "ghost_box"}, thread_id=tid)
        assert failed["ok"] is False
        pending = client.post("/api/outbox", {"channel": "web", "to": "user",
                                              "content": "待发消息ABC", "thread_id": tid})["item"]

        ctx = client.post("/api/context", {"text": "刚才怎么了", "thread_id": tid})
        assert ctx["ok"] is True
        ss = ctx["self_state"]
        assert ss["did"] and ss["failed"] and ss["pending_outbox"]
        assert taken["action_id"] in {d["action_id"] for d in ss["did"]}
        assert failed["action_id"] in {entry_action_id(d) for d in ss["failed"]}
        assert pending["id"] in {o["id"] for o in ss["pending_outbox"]}
        combined = section_text(ctx, "actions") + "\n" + section_text(ctx, "world")
        assert any(tok in combined for tok in ("take", "book", "书", "说：")), combined[:600]
        assert any(tok in combined for tok in ("put", "ghost", "失败", "container", "容器")), combined[:600]
        assert "待发消息ABC" in combined or "待发" in combined, combined[:800]

        chat = client.post("/api/chat", {"text": "继续吧", "thread_id": tid, "include_prompt": True})
        assert chat["ok"] is True
        system = chat["prompt"]["system"]
        assert "Galaxy v0.1" in system
        assert any(tok in system for tok in ("待发消息ABC", "待发", "outbox", "发件箱")), system[-1200:]
        assert any(tok in system for tok in ("ghost", "put", "失败", "ghost_box")), "failed action must be in next prompt"
        assert any(tok in system for tok in ("take", "book", "说：")), "previous did must be in next prompt"
        assert chat["self_state"]["failed"] and chat["self_state"]["pending_outbox"]
        actions_text = section_text(chat["prompt"], "actions")
        assert any(tok in actions_text for tok in ("待发消息ABC", "待发", "outbox", "发件箱")), actions_text[:600]


# ===========================================================================
# 11. OpenAI-compatible proxy
# ===========================================================================

class TestOpenAIProxy:
    """Acceptance: /v1/models and /v1/chat/completions behave like an OpenAI
    endpoint over the Hub: messages history + system -> extra_system, content
    arrays, thread id via galaxy/header, non-stream + SSE shapes, internal
    notes stripped from content, auth enforced when a key is set, and OpenAI
    error envelopes on failures."""

    def test_models_endpoint(self, server: GalaxyServer):
        data = server.client.get("/v1/models")
        assert data["object"] == "list"
        assert isinstance(data["data"], list) and len(data["data"]) >= 2
        ids = [m["id"] for m in data["data"]]
        assert "galaxy-v0.1" in ids
        assert "galaxy-mock" in ids
        for model in data["data"]:
            assert model["object"] == "model"
            assert isinstance(model["created"], int) and model["created"] > 0
            assert model["owned_by"] == "galaxy-person"

    def test_non_stream_history_content_array_thread_header_and_errors(self, server: GalaxyServer):
        client = server.client
        url = "/v1/chat/completions"
        first = client.post(url, {
            "model": "galaxy-v0.1",
            "messages": [
                {"role": "system", "content": "SYS_MARKER_ALPHA"},
                {"role": "user", "content": "你好"},
            ],
            "temperature": 0.3,
            "max_tokens": 256,
        })
        assert first["id"].startswith("chatcmpl-")
        assert first["object"] == "chat.completion"
        assert isinstance(first["created"], int) and first["created"] > 0
        assert first["model"] == "galaxy-v0.1"
        assert first["choices"] and len(first["choices"]) == 1
        choice = first["choices"][0]
        assert choice["index"] == 0
        assert choice["message"]["role"] == "assistant"
        assert choice["finish_reason"] == "stop"
        speech = choice["message"]["content"]
        assert speech == "我在，听你说。关于“你好”，我们可以接着聊。"
        usage = first["usage"]
        assert usage["prompt_tokens"] >= 1 and usage["completion_tokens"] >= 1
        assert usage["total_tokens"] == usage["prompt_tokens"] + usage["completion_tokens"]
        galaxy = first["galaxy"]
        for key in ("thread_id", "event_id", "citations", "actions", "action_results",
                    "memory_writes", "outbox", "roleplay", "warnings", "provider"):
            assert key in galaxy, f"galaxy missing {key}"
        assert "internal_notes" not in galaxy, "proxy galaxy must never expose raw internal_notes"
        assert galaxy["internal_notes_present"] is False
        assert galaxy["thread_id"].startswith("thr_")
        assert galaxy["event_id"].startswith("evt_")
        assert galaxy["roleplay"] is False
        assert galaxy["provider"]["mode"] == "mock"
        assert galaxy["provider"]["model"] == "mock-galaxy"
        assert galaxy["provider"]["fallback"] is False
        tid = galaxy["thread_id"]

        # Hub-side persistence: thread, events, prompt with extra_system section.
        thread = client.get(f"/api/threads/{tid}")
        ev_topics = [e["topic"] for e in thread["events"]]
        assert "user_message" in ev_topics and "assistant_message" in ev_topics
        assert "prompt_compiled" in ev_topics
        user_evt = next(e for e in thread["events"] if e["topic"] == "user_message")
        assert user_evt["payload"]["text"] == "你好"
        prompts = client.get("/api/prompts")
        assert prompts["count"] >= 1
        latest = client.get(f"/api/prompts/{prompts['items'][0]['id']}")["prompt"]
        extra = {s["name"]: s for s in latest["sections"]}.get("extra_system")
        assert extra is not None, "system message should become an extra_system section"
        assert "SYS_MARKER_ALPHA" in extra["text"]

        # Second turn on the same thread: history is included, include_prompt
        # returns the full prompt, content stays stripped of internal notes.
        second = client.post(url, {
            "model": "galaxy-v0.1",
            "messages": [{"role": "user", "content": "第二句"}],
            "galaxy": {"thread_id": tid, "include_prompt": True},
        })
        assert second["galaxy"]["thread_id"] == tid
        assert second["galaxy"]["internal_notes_present"] is False
        full_prompt = second["galaxy"].get("prompt")
        assert isinstance(full_prompt, dict), "include_prompt should expose galaxy.prompt"
        prompt_dump = json.dumps(full_prompt, ensure_ascii=False)
        assert "你好" in prompt_dump and speech in prompt_dump, "previous turn should be in history"
        assert "第二句" in prompt_dump
        assert "Galaxy v0.1" in full_prompt.get("system", "") or "Galaxy v0.1" in prompt_dump
        thread2 = client.get(f"/api/threads/{tid}")
        users = [e for e in thread2["events"] if e["topic"] == "user_message"]
        assert [e["payload"]["text"] for e in users] == ["你好", "第二句"]
        assert len([e for e in thread2["events"] if e["topic"] == "assistant_message"]) == 2

        # Content arrays (OpenAI multi-part text) for both system and user.
        array_resp = client.post(url, {
            "model": "galaxy-v0.1",
            "messages": [
                {"role": "system", "content": [{"type": "text", "text": "SYS_ARRAY_PART"}]},
                {"role": "user", "content": [{"type": "text", "text": "数组内容测试"}]},
            ],
        })
        assert array_resp["choices"][0]["message"]["content"] == (
            "我在，听你说。关于“数组内容测试”，我们可以接着聊。"
        )
        array_tid = array_resp["galaxy"]["thread_id"]
        array_events = get_events(client, thread_id=array_tid)
        assert any(e["topic"] == "user_message" and e["payload"]["text"] == "数组内容测试"
                   for e in array_events)
        prompts2 = client.get("/api/prompts")
        array_prompt = client.get(f"/api/prompts/{prompts2['items'][0]['id']}")["prompt"]
        array_extra = {s["name"]: s for s in array_prompt["sections"]}.get("extra_system")
        assert array_extra is not None and "SYS_ARRAY_PART" in array_extra["text"]

        # X-Galaxy-Thread header selects/creates the thread; empty model falls
        # back to galaxy-v0.1 while custom models are echoed.
        header_resp = client.post(url, {
            "model": "",
            "messages": [{"role": "user", "content": "从头里来"}],
        }, headers={"X-Galaxy-Thread": "thr_header_xyz"})
        assert header_resp["galaxy"]["thread_id"] == "thr_header_xyz"
        assert header_resp["model"] == "galaxy-v0.1"
        header_events = get_events(client, thread_id="thr_header_xyz")
        assert any(e["topic"] == "user_message" and e["payload"]["text"] == "从头里来"
                   for e in header_events)
        custom = client.post(url, {
            "model": "custom-model-x",
            "messages": [{"role": "user", "content": "自定义模型"}],
        })
        assert custom["model"] == "custom-model-x"
        assert custom["galaxy"]["provider"]["model"] == "mock-galaxy"

        # OpenAI-shaped request errors (missing/empty messages, no user turn, malformed JSON).
        assert_openai_error(client.post_response(url, {"model": "galaxy-v0.1"}), 400)
        assert_openai_error(client.post_response(url, {"model": "galaxy-v0.1", "messages": []}), 400)
        assert_openai_error(client.post_response(url, {
            "model": "galaxy-v0.1", "messages": [{"role": "system", "content": "only system"}],
        }), 400)
        malformed = client.request("POST", url, data="{not valid json",
                                   headers={"Content-Type": "application/json"})
        assert malformed.status == 400, malformed.text[:400]
        err = malformed.json["error"]
        assert isinstance(err["message"], str) and err["message"]

    def test_internal_notes_stripped_and_sse_stream(self, make_server):
        script = [
            {
                "speech": "公开回复内容",
                "actions": [{"intent": "take", "target": "object:book"}],
                "memory_writes": [{"kind": "episode", "gist": "代理写入记忆：用户喜欢白茶",
                                   "cues": ["白茶"], "source": "user_said"}],
                "outbox": [], "state_updates": [], "citations": [],
                "internal_notes": "SECRET_INTERNAL_NOTE_XYZ",
            },
            {
                "speech": "流式公开回复",
                "actions": [{"intent": "read", "target": "book"}],
                "memory_writes": [], "outbox": [], "state_updates": [], "citations": [],
                "internal_notes": "SSE_SECRET_NOTE_ABC",
            },
        ]
        srv = make_server(script=script)
        client = srv.client

        # Non-stream: internal notes are stripped from content; galaxy exposes
        # only internal_notes_present; actions/memory still execute.
        resp = client.post("/v1/chat/completions", {
            "model": "galaxy-v0.1",
            "messages": [{"role": "user", "content": "请执行"}],
        })
        assert resp["choices"][0]["message"]["content"] == "公开回复内容"
        assert "SECRET_INTERNAL_NOTE_XYZ" not in json.dumps(resp, ensure_ascii=False)
        galaxy = resp["galaxy"]
        assert galaxy["internal_notes_present"] is True
        assert "internal_notes" not in galaxy
        assert [(a["intent"], a["target"]) for a in galaxy["actions"]] == [("take", "book")]
        assert len(galaxy["action_results"]) == 1
        assert galaxy["action_results"][0]["ok"] is True
        assert galaxy["action_results"][0]["intent"] == "take"
        assert galaxy["action_results"][0]["target"] == "book"
        assert len(galaxy["memory_writes"]) == 1
        assert galaxy["memory_writes"][0]["gist"] == "代理写入记忆：用户喜欢白茶"
        tid = galaxy["thread_id"]
        world = client.get("/api/world")
        assert next(o for o in world["objects"] if o["id"] == "book")["location"] == "held"
        found = client.post("/api/memory/search", {"query": "白茶", "cues": ["白茶"], "thread_id": tid})
        assert any("白茶" in i["gist"] for i in found["items"])
        events = get_events(client, thread_id=tid)
        assistant = next(e for e in events if e["topic"] == "assistant_message")
        assert assistant["payload"].get("internal_notes") == "SECRET_INTERNAL_NOTE_XYZ"
        assert next(e for e in events if e["topic"] == "world_action")["roleplay"] is False
        assert any(e["topic"] == "memory_written" for e in events)

        # SSE streaming: role chunk -> full content chunk -> finish chunk -> [DONE].
        sse_tid = client.post("/api/threads", {"title": "SSE 线程"})["thread"]["id"]
        sse = client.sse("/v1/chat/completions", {
            "model": "galaxy-v0.1",
            "messages": [{"role": "user", "content": "流式请求"}],
            "stream": True,
            "galaxy": {"thread_id": sse_tid},
        })
        assert sse.status == 200, f"SSE failed: {sse.status} {sse.body_text[:400]}"
        assert sse.content_type.lower().startswith("text/event-stream"), sse.content_type
        assert sse.done is True, f"SSE missing [DONE]; lines={sse.lines}"
        assert "data: [DONE]" in sse.lines
        assert len(sse.chunks) >= 3, sse.chunks
        for chunk in sse.chunks:
            assert chunk["object"] == "chat.completion.chunk", chunk
            assert chunk["id"].startswith("chatcmpl-")
            assert chunk["choices"] and chunk["choices"][0]["index"] == 0
        deltas = [c["choices"][0].get("delta", {}) for c in sse.chunks]
        assert any(d.get("role") == "assistant" for d in deltas), "missing initial role chunk"
        content_parts = [d.get("content") for d in deltas if d.get("content")]
        assert content_parts == ["流式公开回复"], f"expected one full content chunk, got {content_parts}"
        final_choice = sse.chunks[-1]["choices"][0]
        assert final_choice.get("finish_reason") == "stop"
        assert final_choice.get("delta", {}) == {}
        assert "SSE_SECRET_NOTE_ABC" not in "\n".join(sse.lines), "internal notes leaked into SSE stream"
        # Side effects happened before streaming completed.
        thread = client.get(f"/api/threads/{sse_tid}")
        sse_topics = [e["topic"] for e in thread["events"]]
        assert "user_message" in sse_topics and "assistant_message" in sse_topics
        assert "world_action" in sse_topics
        world = client.get("/api/world")
        assert next(o for o in world["objects"] if o["id"] == "book")["state"]["open"] is True
        assistant = next(e for e in thread["events"] if e["topic"] == "assistant_message")
        assert assistant["payload"].get("speech", assistant["payload"].get("text")) == "流式公开回复"
        assert assistant["payload"].get("internal_notes") == "SSE_SECRET_NOTE_ABC"

    def test_proxy_auth_401_and_open_endpoints(self, make_server):
        key = "proxy-secret-key-777"
        srv = make_server(env={"GALAXY_PLUGIN_API_KEY": key})
        anon = srv.client_without_key()
        authed = srv.client  # sends X-Galaxy-Key
        assert authed.api_key == key

        # Open endpoints never require auth.
        assert anon.get("/health")["ok"] is True
        assert anon.get_response("/").status == 200
        assert anon.get_response("/favicon.ico").status == 204

        # Missing key -> 401 with the documented shapes and no side effects.
        state_401 = anon.get_response("/api/state")
        body = assert_api_error(state_401, 401)
        # C++ message is "unauthorized: invalid or missing API key"; code is exact.
        assert "unauthorized" in body["error"].lower() and body["code"] == "unauthorized"
        chat_401 = assert_api_error(anon.post_response("/api/chat", {"text": "hi"}), 401)
        assert "unauthorized" in chat_401["error"].lower() and chat_401["code"] == "unauthorized"
        models_401 = assert_openai_error(anon.get_response("/v1/models"), 401)
        assert models_401["error"]["message"]
        comp_401 = assert_openai_error(anon.post_response("/v1/chat/completions", {
            "model": "galaxy-v0.1", "messages": [{"role": "user", "content": "hi"}],
        }), 401)
        assert comp_401["error"]["message"]
        # Wrong keys are rejected for both header styles.
        assert_api_error(anon.get_response("/api/state", headers={"X-Galaxy-Key": "wrong"}), 401)
        assert_api_error(anon.get_response("/api/state", headers={"Authorization": "Bearer wrong"}), 401)
        assert_openai_error(anon.get_response("/v1/models", headers={"Authorization": "Bearer wrong"}), 401)
        # 401s must not have created threads/events.
        state = authed.get("/api/state")
        assert state["counts"]["threads"] == 0 and state["counts"]["events"] == 0

        # Valid key: X-Galaxy-Key works on /api and /v1; Bearer works on both.
        assert authed.get("/api/state")["ok"] is True
        via_x = anon.post("/v1/chat/completions", {
            "model": "galaxy-v0.1", "messages": [{"role": "user", "content": "X 头认证"}],
        }, headers={"X-Galaxy-Key": key})
        assert via_x["galaxy"]["thread_id"].startswith("thr_")
        via_bearer_api = anon.get("/api/state", headers={"Authorization": f"Bearer {key}"})
        assert via_bearer_api["ok"] is True and via_bearer_api["counts"]["threads"] == 1
        via_bearer_v1 = anon.post("/v1/chat/completions", {
            "model": "galaxy-v0.1", "messages": [{"role": "user", "content": "Bearer 认证"}],
        }, headers={"Authorization": f"Bearer {key}"})
        assert via_bearer_v1["choices"][0]["message"]["content"]
        assert authed.get("/api/state")["counts"]["threads"] == 2
        # Secrets never appear in state/config/auth errors.
        dump = json.dumps(authed.get("/api/config"), ensure_ascii=False)
        assert key not in dump
        assert key not in state_401.text


# ===========================================================================
# 12. Platform ingress / channels
# ===========================================================================

class TestIngressChannels:
    """Acceptance: /api/ingress/{platform} keeps one deterministic thread per
    (platform, channel, user_id), returns the compact platform response (no
    internal_notes/prompt), supports auto_outbox/auto_deliver, and
    /api/channels lists adapters + pending outbox; /api/channels/{channel} is
    an ingress alias with platform=channel.  Direct platforms (`generic`/`web`/
    `cli`) trigger the AI immediately; external platforms (`wechat`/`qq`/...)
    are phone-gated (see TestPhoneGating) and auto_outbox/auto_deliver tests
    take the phone first."""

    def test_ingress_deterministic_thread_continuity_and_shape(self, server: GalaxyServer):
        client = server.client
        first = client.post("/api/ingress/generic", {
            "text": "你好，我是 alice", "user_id": "alice", "channel": "room-1",
            "provider": "auto",
        })
        assert first["ok"] is True
        assert first["platform"] == "generic"
        # generic is a direct-conversation channel: immediate turn, not phone-gated.
        assert first.get("gated") == "direct"
        assert first.get("queued") is False and first.get("triggered") is True
        tid = first["thread_id"]
        assert tid.startswith("thr_")
        assert first["event_id"].startswith("evt_")
        assert first["reply"] == first["speech"] and first["speech"]
        assert first["roleplay"] is False
        for key in ("actions", "action_results", "memory_writes", "outbox", "citations", "warnings"):
            assert isinstance(first[key], list), key
        assert first["provider"]["mode"] == "mock"
        # Ingress responses are platform-facing: no internal notes or prompt.
        assert "internal_notes" not in first
        assert "prompt" not in first
        assert "unknown_citations" not in first

        second = client.post("/api/ingress/generic", {
            "text": "第二句", "user_id": "alice", "channel": "room-1",
        })
        assert second["ok"] is True
        assert second["thread_id"] == tid, "same platform+channel+user_id must keep one thread"
        third = client.post("/api/ingress/generic", {
            "text": "第三句", "user_id": "alice", "channel": "room-1",
        })
        assert third["thread_id"] == tid

        detail = client.get(f"/api/threads/{tid}")
        user_events = [e for e in detail["events"] if e["topic"] == "user_message"]
        assert [e["payload"]["text"] for e in user_events] == ["你好，我是 alice", "第二句", "第三句"]
        assert len([e for e in detail["events"] if e["topic"] == "assistant_message"]) == 3
        ingress_events = [e for e in detail["events"] if e["topic"] == "ingress_received"]
        assert len(ingress_events) == 3
        for evt in ingress_events:
            assert evt["thread_id"] == tid
            assert evt["payload"].get("platform") == "generic"
        assert all(e["thread_id"] == tid for e in detail["events"])

        # Deterministic isolation: user / channel / platform all separate threads.
        other_user = client.post("/api/ingress/generic", {
            "text": "bob 来了", "user_id": "bob", "channel": "room-1",
        })
        other_channel = client.post("/api/ingress/generic", {
            "text": "另一个频道", "user_id": "alice", "channel": "room-2",
        })
        other_platform = client.post("/api/ingress/wechat", {
            "text": "微信来的", "user_id": "alice", "channel": "room-1",
        })
        # wechat is phone-gated: with the phone on the desk the message is only
        # queued (deterministic thread still assigned), no AI turn runs.
        assert other_platform["platform"] == "wechat"
        assert other_platform["queued"] is True and other_platform["triggered"] is False
        assert other_platform["gated"] == "phone"
        assert other_platform["reply"] == "" and other_platform["speech"] == ""
        distinct = {other_user["thread_id"], other_channel["thread_id"], other_platform["thread_id"]}
        assert len(distinct) == 3 and tid not in distinct
        # Same (wechat, room-1, alice) is stable across turns (both queued).
        wechat_again = client.post("/api/ingress/wechat", {
            "text": "微信第二句", "user_id": "alice", "channel": "room-1",
        })
        assert wechat_again["thread_id"] == other_platform["thread_id"]
        assert wechat_again["queued"] is True and wechat_again["gated"] == "phone"
        wechat_thread = client.get(f"/api/threads/{other_platform['thread_id']}")
        wechat_topics = [e["topic"] for e in wechat_thread["events"]]
        assert "phone_message_received" in wechat_topics
        assert "user_message" not in wechat_topics and "assistant_message" not in wechat_topics

        # Platform is any URL-safe name; telegram is also phone-gated.
        telegram = client.post("/api/ingress/telegram", {
            "text": "tg", "user_id": "u", "channel": "c",
        })
        assert telegram["ok"] is True and telegram["platform"] == "telegram"
        assert telegram["thread_id"].startswith("thr_")
        assert telegram["queued"] is True and telegram["gated"] == "phone"

        # Empty/missing text -> 400.
        assert_api_error(client.post_response("/api/ingress/generic", {"user_id": "x", "channel": "c"}), 400)
        assert_api_error(client.post_response("/api/ingress/generic", {"text": "   "}), 400)

    def test_ingress_auto_outbox_auto_deliver_and_no_internal_notes(self, make_server):
        script = [
            {"speech": "自动入箱回复", "internal_notes": "INGRESS_SECRET_XYZ"},
            {"speech": "自动送达回复", "internal_notes": "INGRESS_SECRET_2"},
            {"speech": "混合发件箱回复",
             "outbox": [{"channel": "web", "to": "user", "content": "模型自己入箱"}],
             "internal_notes": "INGRESS_SECRET_3"},
        ]
        srv = make_server(script=script)
        client = srv.client
        # External platforms are phone-gated: take the phone so ingress triggers
        # the AI immediately for this auto_outbox/auto_deliver contract test.
        assert client.post("/api/world/act", {"intent": "take", "target": "phone"})["ok"] is True

        # auto_outbox: enqueue speech, pending, internal notes stripped.
        t1 = client.post("/api/ingress/wechat", {
            "text": "在吗", "user_id": "alice", "channel": "room-7",
            "auto_outbox": True, "outbox_target": {"channel": "wechat", "to": "alice"},
            "provider": "mock",
        })
        assert t1["ok"] is True
        assert t1["speech"] == "自动入箱回复"
        assert "INGRESS_SECRET_XYZ" not in json.dumps(t1, ensure_ascii=False)
        assert "internal_notes" not in t1
        assert len(t1["outbox"]) == 1
        o1 = t1["outbox"][0]
        assert o1["content"] == "自动入箱回复"
        assert o1["target"] == {"channel": "wechat", "to": "alice"}
        assert o1["status"] == "pending"
        assert o1["thread_id"] == t1["thread_id"]
        assert "INGRESS_SECRET_XYZ" not in json.dumps(o1, ensure_ascii=False)
        t1_events = get_events(client, thread_id=t1["thread_id"])
        assistant = next(e for e in t1_events if e["topic"] == "assistant_message")
        assert assistant["payload"].get("internal_notes") == "INGRESS_SECRET_XYZ"
        assert any(e["topic"] == "outbox_enqueued" for e in t1_events)
        assert o1["id"] in {i["id"] for i in client.get("/api/outbox", params={"status": "pending"})["items"]}

        # auto_deliver alone implies enqueue + deliver with an ingress receipt;
        # default target = {channel: platform, to: user_id}.
        t2 = client.post("/api/ingress/qq", {
            "text": "发给我", "user_id": "bob", "channel": "room-8",
            "auto_deliver": True, "provider": "mock",
        })
        assert t2["ok"] is True
        assert t2["speech"] == "自动送达回复"
        assert "INGRESS_SECRET_2" not in json.dumps(t2, ensure_ascii=False)
        assert "internal_notes" not in t2
        assert len(t2["outbox"]) == 1
        o2 = t2["outbox"][0]
        assert o2["content"] == "自动送达回复"
        assert o2["target"] == {"channel": "qq", "to": "bob"}
        assert o2["status"] == "sent"
        assert o2["sent_at"]
        assert o2["receipt"].get("delivered_by") == "ingress"
        assert o2["receipt"].get("platform") == "qq"
        assert o2["thread_id"] == t2["thread_id"]
        t2_events = get_events(client, thread_id=t2["thread_id"])
        assert any(e["topic"] == "outbox_delivered" for e in t2_events)
        assert client.get(f"/api/outbox/{o2['id']}")["item"]["status"] == "sent"
        assert o2["id"] not in {i["id"] for i in client.get("/api/outbox", params={"status": "pending"})["items"]}

        # Model-enqueued outbox + auto speech outbox are both returned.
        t3 = client.post("/api/ingress/wechat", {
            "text": "混合", "user_id": "carol", "channel": "room-9",
            "auto_outbox": True, "outbox_target": {"channel": "wechat", "to": "carol"},
            "provider": "mock",
        })
        assert t3["ok"] is True
        assert t3["speech"] == "混合发件箱回复"
        assert "INGRESS_SECRET_3" not in json.dumps(t3, ensure_ascii=False)
        assert "internal_notes" not in t3
        assert len(t3["outbox"]) == 2, t3["outbox"]
        contents = {i["content"] for i in t3["outbox"]}
        assert contents == {"模型自己入箱", "混合发件箱回复"}
        by_content = {i["content"]: i for i in t3["outbox"]}
        assert by_content["模型自己入箱"]["target"] == {"channel": "web", "to": "user"}
        assert by_content["混合发件箱回复"]["target"] == {"channel": "wechat", "to": "carol"}
        assert all(i["status"] == "pending" for i in t3["outbox"])

        # /api/channels pending_outbox aggregates by channel.
        channels = client.get("/api/channels")
        assert channels["ok"] is True
        pending = {p["channel"]: p["count"] for p in channels["pending_outbox"]}
        assert pending.get("wechat", 0) >= 2, pending  # t1 + t3 auto
        assert "qq" not in pending, "delivered qq outbox should not be pending"

    def test_channels_list_and_alias(self, server: GalaxyServer):
        client = server.client
        channels = client.get("/api/channels")
        assert channels["ok"] is True
        assert channels["ingress_endpoint"] == "/api/ingress/{platform}"
        assert isinstance(channels["channels"], list) and channels["channels"]
        for ch in channels["channels"]:
            assert isinstance(ch["name"], str) and ch["name"]
            assert isinstance(ch["description"], str) and ch["description"]
        names = {ch["name"] for ch in channels["channels"]}
        assert "wechat" in names or "generic" in names, names
        assert isinstance(channels["pending_outbox"], list)

        # External platforms are phone-gated: take the phone first so the
        # wechat/discord alias messages trigger an AI turn in this test.
        assert client.post("/api/world/act", {"intent": "take", "target": "phone"})["ok"] is True
        # /api/channels/{channel} is an ingress alias; body platform is ignored.
        alias = client.post("/api/channels/wechat", {
            "text": "你好", "user_id": "u9", "channel": "room-9",
            "platform": "ignored-platform",
        })
        assert alias["ok"] is True
        assert alias["platform"] == "wechat"
        alias_tid = alias["thread_id"]
        assert alias_tid.startswith("thr_")
        # Same logical (platform=wechat, channel=room-9, user=u9) via ingress
        # maps onto the same deterministic thread.
        via_ingress = client.post("/api/ingress/wechat", {
            "text": "第二句", "user_id": "u9", "channel": "room-9",
        })
        assert via_ingress["thread_id"] == alias_tid
        detail = client.get(f"/api/threads/{alias_tid}")
        assert [e["payload"]["text"] for e in detail["events"] if e["topic"] == "user_message"] == [
            "[wechat u9] 你好", "[wechat u9] 第二句",
        ]
        # Different user / different channel alias -> separate threads.
        other_user = client.post("/api/ingress/wechat", {
            "text": "u10", "user_id": "u10", "channel": "room-9",
        })
        assert other_user["thread_id"] != alias_tid
        discord = client.post("/api/channels/discord", {
            "text": "discord", "user_id": "u9", "channel": "room-9",
        })
        assert discord["ok"] is True and discord["platform"] == "discord"
        assert discord["thread_id"] not in {alias_tid, other_user["thread_id"]}

        # Pending outbox is grouped by target channel.
        client.post("/api/outbox", {"channel": "slack", "to": "x", "content": "slack pending"})
        again = client.get("/api/channels")
        pending = {p["channel"]: p["count"] for p in again["pending_outbox"]}
        assert pending.get("slack") == 1, pending

        # Roleplay flag passes through ingress.
        rp = client.post("/api/ingress/generic", {
            "text": "我们来角色扮演，你是骑士", "user_id": "rp", "channel": "rp-1",
            "roleplay": True,
        })
        assert rp["ok"] is True and rp["roleplay"] is True


# ===========================================================================
# 13. Upstream provider (OpenAICompatProvider + fallback)
# ===========================================================================

UPSTREAM_ENV = {
    "GALAXY_UPSTREAM_API_KEY": "test-upstream-key",
    "GALAXY_UPSTREAM_MODEL": "test-upstream-model",
    "GALAXY_UPSTREAM_TIMEOUT": "8",
}


class TestUpstreamProvider:
    """Acceptance: with GALAXY_UPSTREAM_API_KEY + base_url pointing at a mock
    OpenAI server, provider=auto calls the upstream with Authorization/model and
    the full persona prompt, returns its contract JSON, propagates usage, and
    falls back to mock with provider_fallback warnings on upstream failure."""

    def test_auto_chat_calls_upstream_with_auth_model_prompt_and_readback(self, upstream, make_server):
        responses = [
            {
                "speech": "来自上游的回复",
                "actions": [{"intent": "take", "target": "object:book"}],
                "memory_writes": [{"kind": "episode", "gist": "上游记忆：用户喜欢龙井茶",
                                   "cues": ["龙井茶"], "source": "user_said"}],
                "outbox": [], "state_updates": [], "citations": [],
                "internal_notes": "上游内部备注",
            },
            {
                "speech": "第二轮上游回复",
                "actions": [], "memory_writes": [], "outbox": [],
                "state_updates": [], "citations": [], "internal_notes": "",
            },
        ]

        def responder(rec: RecordedRequest) -> Any:
            idx = upstream.request_count() - 1
            return responses[idx] if 0 <= idx < len(responses) else responses[-1]

        upstream.set_responder(responder)
        env = dict(UPSTREAM_ENV, GALAXY_UPSTREAM_BASE_URL=upstream.base_url)
        srv = make_server(env=env)
        client = srv.client

        health = client.get("/health")
        assert health["upstream"]["configured"] is True
        assert health["upstream"]["mode"] == "upstream"
        assert health["upstream"]["model"] == "test-upstream-model"
        assert health["upstream"]["base_url"] == upstream.base_url
        assert health["local_worker"]["enabled"] is False
        cfg = client.get("/api/config")
        assert cfg["upstream"]["api_key_set"] is True
        assert "test-upstream-key" not in json.dumps(cfg, ensure_ascii=False)

        first = client.post("/api/chat", {
            "text": "请帮我拿书，顺便记住我喜欢龙井茶",
            "provider": "auto",
            "max_tokens": 222,
            "temperature": 0.15,
        })
        assert first["ok"] is True
        assert first["speech"] == "来自上游的回复"
        assert first["reply"] == "来自上游的回复"
        assert first["internal_notes"] == "上游内部备注"
        assert first["provider"]["mode"] == "upstream"
        assert first["provider"]["model"] == "test-upstream-model"
        assert first["provider"]["fallback"] is False
        assert first["provider"]["fallback_from"] is None
        assert first["provider"]["latency_ms"] >= 0
        assert not any(str(w).startswith("provider_fallback") for w in first["warnings"]), first["warnings"]
        # Contract actions/memory from the upstream model are executed by the Hub
        # (targets are normalized by the parser).
        assert [(a["intent"], a["target"]) for a in first["actions"]] == [("take", "book")]
        assert first["action_results"][0]["ok"] is True
        assert first["action_results"][0]["target"] == "book"
        tid = first["thread_id"]
        world = client.get("/api/world")
        assert next(o for o in world["objects"] if o["id"] == "book")["location"] == "held"
        stored = [w for w in first["memory_writes"] if w["status"] == "stored"]
        assert any(w["gist"] == "上游记忆：用户喜欢龙井茶" and w["origin"] == "model" for w in stored), first["memory_writes"]
        # Memory persisted and searchable.
        assert any(m["gist"] == "上游记忆：用户喜欢龙井茶" for m in client.get("/api/memory")["items"])
        # Upstream usage propagates to provider counters.
        up_body = upstream.responses[0].json
        assert first["provider"]["prompt_tokens"] == up_body["usage"]["prompt_tokens"]
        assert first["provider"]["completion_tokens"] == up_body["usage"]["completion_tokens"]
        assert up_body["model"] == "test-upstream-model"

        # Upstream request contract (auth header, model, temperature/max_tokens,
        # persona + output contract + world/memory prompt content).
        req1 = upstream.chat_requests()[0]
        assert req1.method == "POST"
        assert req1.path.endswith("/chat/completions"), req1.path
        assert req1.authorization == "Bearer test-upstream-key"
        assert (req1.header("Content-Type") or "").lower().startswith("application/json")
        assert req1.model == "test-upstream-model"
        assert req1.body["stream"] is False
        assert req1.body["max_tokens"] == 222
        assert abs(float(req1.body["temperature"]) - 0.15) < 1e-6
        assert req1.messages, "upstream request must carry messages"
        system_text = req1.system_text
        assert "Galaxy v0.1" in system_text, "persona must be in the upstream system prompt"
        assert "internal_notes" in system_text and "speech" in system_text
        assert "输出契约" in system_text or "output" in system_text.lower()
        assert any(tok in system_text for tok in ("锅", "鱼", "书", "书桌", "房间", "pot", "fish", "book"))
        assert "请帮我拿书，顺便记住我喜欢龙井茶" in req1.user_text
        assert len(upstream.chat_requests()) == 1, "one upstream call per turn"

        # Second turn: self-state + memory readback in the new upstream prompt.
        # The text mentions 龙井茶 so memory retrieval deterministically hits the
        # stored memory (a bare "刚才你做了什么？" would not match by cue/gram).
        second_text = "刚才你做了什么？还记得我喜欢喝龙井茶吗？"
        second = client.post("/api/chat", {"text": second_text, "thread_id": tid,
                                           "provider": "auto"})
        assert second["ok"] is True
        assert second["speech"] == "第二轮上游回复"
        assert second["provider"]["mode"] == "upstream"
        assert second["provider"]["fallback"] is False
        assert len(upstream.chat_requests()) == 2
        req2 = upstream.chat_requests()[1]
        assert req2.authorization == "Bearer test-upstream-key"
        assert req2.model == "test-upstream-model"
        system2 = req2.system_text
        prompt2 = req2.prompt_text
        assert "龙井茶" in system2, "memory should be injected into the next upstream prompt"
        assert "来自上游的回复" in prompt2, "previous assistant speech should be in history / self-state"
        assert any(tok in system2 for tok in ("book", "书", "take", "拿")), "previous did should be in the next prompt"
        assert second_text in req2.user_text
        assert "Galaxy v0.1" in system2

    def test_upstream_500_falls_back_to_mock_and_recovers(self, upstream, make_server):
        env = dict(UPSTREAM_ENV, GALAXY_UPSTREAM_BASE_URL=upstream.base_url)
        srv = make_server(env=env)
        client = srv.client
        upstream.set_error(500, "upstream boom")

        # provider=auto: upstream fails -> mock default pattern, flagged fallback.
        r1 = client.post("/api/chat", {"text": "你是谁", "provider": "auto"})
        assert r1["ok"] is True
        assert r1["speech"] == "我是 Galaxy v0.1，你的长期伙伴。"
        assert r1["provider"]["mode"] == "mock"
        assert r1["provider"]["model"] == "mock-galaxy"
        assert r1["provider"]["fallback"] is True
        assert r1["provider"]["fallback_from"] == "upstream"
        assert "provider_fallback:upstream->mock" in r1["warnings"], r1["warnings"]
        # Concise fallback diagnostics: warning + provider.fallback_errors (no secrets).
        assert any(str(w).startswith("provider_error:upstream HTTP 500") for w in r1["warnings"]), r1["warnings"]
        assert r1["provider"]["fallback_errors"][0]["from"] == "upstream"
        assert "upstream HTTP 500" in r1["provider"]["fallback_errors"][0]["error"]
        assert "test-upstream-key" not in json.dumps(r1, ensure_ascii=False)
        assert len(upstream.chat_requests()) == 1
        assert upstream.chat_requests()[0].response_status == 500
        assert any(e["topic"] == "assistant_message" for e in get_events(client, thread_id=r1["thread_id"]))

        # Explicit provider=upstream also falls back to mock; the mock's actions
        # still execute end-to-end (cook consumes the fish).
        r2 = client.post("/api/chat", {"text": "我饿了，帮我做点吃的", "provider": "upstream"})
        assert r2["ok"] is True
        assert r2["speech"] == "好，我去看看冰箱里还有什么，给你做点吃的。"
        assert r2["provider"]["mode"] == "mock"
        assert r2["provider"]["fallback"] is True
        assert r2["provider"]["fallback_from"] == "upstream"
        assert "provider_fallback:upstream->mock" in r2["warnings"], r2["warnings"]
        assert r2["action_results"][0]["ok"] is True
        world = client.get("/api/world")
        assert next(c for c in world["containers"] if c["id"] == "fridge")["inventory"] == []
        assert len(upstream.chat_requests()) == 2

        # Recovery: upstream healthy again -> used normally with fallback false.
        upstream.clear_error()
        upstream.respond_with({
            "speech": "恢复后的上游回复", "actions": [], "memory_writes": [], "outbox": [],
            "state_updates": [], "citations": [], "internal_notes": "",
        })
        r3 = client.post("/api/chat", {"text": "恢复了吗", "provider": "auto"})
        assert r3["ok"] is True
        assert r3["speech"] == "恢复后的上游回复"
        assert r3["provider"]["mode"] == "upstream"
        assert r3["provider"]["fallback"] is False
        assert r3["provider"]["fallback_from"] is None
        assert not any(str(w).startswith("provider_fallback") for w in r3["warnings"])
        assert len(upstream.chat_requests()) == 3

    def test_json_mode_whitespace_retries_without_response_format_and_keeps_json_mode(self, upstream, make_server):
        """Real DeepSeek finding: response_format=json_object can return whitespace-only
        content with finish_reason=stop for some meta questions, while the same request
        without JSON mode returns normal text. Retry once without response_format for
        that request, keep global JSON mode enabled for later requests, and never fall
        back to mock for this."""
        seen: list[bool] = []

        def responder(rec: RecordedRequest) -> Any:
            body = rec.body if isinstance(rec.body, dict) else {}
            has_json_mode = isinstance(body.get("response_format"), dict)
            seen.append(has_json_mode)
            if len(seen) == 1:
                assert has_json_mode is True
                return "   \n\t  "  # whitespace-only content, finish_reason=stop
            return {
                "speech": "去掉 JSON 模式后的回复",
                "actions": [], "memory_writes": [], "outbox": [], "state_updates": [],
                "citations": [], "internal_notes": "",
            }

        upstream.set_responder(responder)
        srv = make_server(env=dict(UPSTREAM_ENV, GALAXY_UPSTREAM_BASE_URL=upstream.base_url))
        r = srv.client.post("/api/chat", {"text": "你怎么突然想到终末地的？", "provider": "auto"})
        assert r["ok"] is True
        assert r["speech"] == "去掉 JSON 模式后的回复"
        assert r["provider"]["mode"] == "upstream"
        assert r["provider"]["fallback"] is False
        assert not any(str(w).startswith("provider_fallback") for w in r["warnings"]), r["warnings"]
        assert seen[:2] == [True, False], seen
        reqs = upstream.chat_requests()
        assert len(reqs) == 2
        assert isinstance(reqs[0].body.get("response_format"), dict)
        assert "response_format" not in reqs[1].body, "retry must drop response_format"
        assert reqs[0].body["messages"] == reqs[1].body["messages"], "same prompt, only JSON mode differs"

        # The per-request fallback must not disable JSON mode globally.
        r2 = srv.client.post("/api/chat", {"text": "继续", "provider": "auto"})
        assert r2["speech"] == "去掉 JSON 模式后的回复"
        assert seen[:3] == [True, False, True], seen
        assert len(upstream.chat_requests()) == 3


# ===========================================================================
# 14. Local worker (heuristic vs local LLM mock)
# ===========================================================================

class TestLocalWorker:
    """Acceptance: local worker falls back to deterministic heuristics when
    disabled; when a local endpoint is configured ALL worker kinds
    (l4/extract_memory/validate/consolidate/sensitive/summarize_actions) call
    it and report worker "local"; chat uses local L4 + memory extraction +
    optional local main generation; failures fall back to heuristic/mock with
    warnings; jobs and local_worker_job events are recorded."""

    def test_heuristic_mode_when_disabled(self, server: GalaxyServer):
        client = server.client
        status = client.get("/api/local/worker")
        assert status["ok"] is True
        assert status["status"]["enabled"] is False
        assert status["status"]["provider_configured"] is False
        assert status["status"]["mode"] == "heuristic"
        assert status["status"]["base_url"] is None
        assert status["status"]["model"] == "galaxy-v0.1"
        assert status["status"]["recent_jobs"] == []
        assert status["jobs"] == [] and status["jobs_total"] == 0

        def worker_call(body: Mapping[str, Any]) -> dict[str, Any]:
            resp = client.post("/api/local/worker", dict(body))
            assert resp["ok"] is True, resp
            assert resp["kind"] == body["kind"]
            assert isinstance(resp["result"], dict)
            assert isinstance(resp["job"], dict)
            assert resp["job"]["id"].startswith("job_")
            assert resp["job"]["kind"] == body["kind"]
            assert resp["job"]["status"] == "done"
            assert resp["job"]["worker"] == "heuristic"
            assert resp["job"].get("model") is None
            assert isinstance(resp["warnings"], list) and resp["warnings"] == []
            assert resp["event_id"].startswith("evt_")
            evt = client.get(f"/api/events/{resp['event_id']}")["event"]
            assert evt["topic"] == "local_worker_job"
            return resp

        l4 = worker_call({"kind": "l4", "query": "我饿了想吃鱼"})
        result = l4["result"]
        assert result["worker"] == "heuristic"
        assert result.get("model") is None
        assert result["job_id"] == l4["job"]["id"]
        assert isinstance(result["ms"], (int, float)) and result["ms"] >= 0
        assert isinstance(result["candidates"], list) and result["candidates"]
        assert any(any(tok in c.get("text", "") for tok in ("鱼", "吃", "做饭", "饭"))
                   for c in result["candidates"]), result["candidates"]
        assert isinstance(result["summary"], str) and result["summary"]

        extracted = worker_call({"kind": "extract_memory", "text": "记住我喜欢喝乌龙茶"})
        items = extracted["result"]["items"]
        assert extracted["result"]["worker"] == "heuristic"
        assert isinstance(items, list) and items
        assert any("乌龙茶" in str(i.get("gist", "")) for i in items), items

        bad_validate = worker_call({"kind": "validate", "parsed": {"speech": "", "actions": []}})
        assert bad_validate["result"]["ok"] is False
        assert bad_validate["result"]["issues"], "empty speech + no actions must produce issues"
        assert any("empty" in i.lower() for i in bad_validate["result"]["issues"])
        assert bad_validate["result"]["worker"] == "heuristic"
        good_validate = worker_call({"kind": "validate", "parsed": {"speech": "你好", "actions": []}})
        assert good_validate["result"]["ok"] is True
        assert good_validate["result"]["issues"] == []
        assert good_validate["result"]["worker"] == "heuristic"

        sens = worker_call({"kind": "sensitive", "text": "我的密码是 hunter2"})
        assert sens["result"]["sensitive"] is True
        assert isinstance(sens["result"]["reason"], str) and sens["result"]["reason"]
        assert sens["result"]["worker"] == "heuristic"
        normal = worker_call({"kind": "sensitive", "text": "今天天气很好"})
        assert normal["result"]["sensitive"] is False
        assert normal["result"]["worker"] == "heuristic"

        summary = worker_call({"kind": "summarize_actions"})
        assert isinstance(summary["result"]["summary"], str) and summary["result"]["summary"]
        assert summary["result"]["worker"] == "heuristic"

        tid = client.post("/api/threads", {"title": "巩固任务"})["thread"]["id"]
        client.post("/api/memory", {"gist": "用户喜欢喝乌龙茶", "cues": ["乌龙茶"], "thread_id": tid})
        client.post("/api/memory", {"gist": "用户对花生过敏", "cues": ["花生"], "thread_id": tid})
        cons = worker_call({"kind": "consolidate", "thread_id": tid, "store": True})
        assert cons["result"]["worker"] == "heuristic"
        assert isinstance(cons["result"]["summary"], str) and cons["result"]["summary"]
        assert isinstance(cons["result"]["items"], list) and len(cons["result"]["items"]) >= 2
        assert cons["result"].get("memory") and cons["result"]["memory"]["kind"] == "consolidation"
        cons_mem_id = cons["result"]["memory"]["id"]
        cons_events = [e for e in get_events(client, thread_id=tid) if e["topic"] == "memory_consolidated"]
        assert len(cons_events) == 1, "local-worker consolidate store:true must emit memory_consolidated"
        assert cons_mem_id in json.dumps(cons_events[0]["payload"], ensure_ascii=False)

        # Unknown / missing kind -> 400.
        assert_api_error(client.post_response("/api/local/worker", {"kind": "bogus"}), 400)
        assert_api_error(client.post_response("/api/local/worker", {}), 400)

        # Job listing + events agree with the calls made.
        jobs = client.get("/api/local/jobs", params={"limit": 50})
        assert jobs["ok"] is True
        assert jobs["count"] == len(jobs["jobs"]) == 8
        for job in jobs["jobs"]:
            assert {"id", "kind", "thread_id", "status", "output", "worker", "model",
                    "ms", "created_at", "error"} <= set(job.keys())
            assert job["status"] == "done" and job["worker"] == "heuristic"
            assert job["model"] is None and job["error"] is None
            assert isinstance(job["output"], dict)
        assert {j["kind"] for j in jobs["jobs"]} == {
            "l4", "extract_memory", "validate", "sensitive", "summarize_actions", "consolidate",
        }
        latest_two = client.get("/api/local/jobs", params={"limit": 2})
        assert latest_two["count"] == 2 and len(latest_two["jobs"]) == 2
        assert latest_two["jobs"][0]["id"] == jobs["jobs"][0]["id"]
        worker_status = client.get("/api/local/worker")
        assert worker_status["jobs_total"] == 8
        assert len(worker_status["jobs"]) == 8
        assert len(worker_status["status"]["recent_jobs"]) <= 5
        state = client.get("/api/state")
        assert state["counts"]["local_jobs"] == 8
        assert state["local_worker"]["jobs"] == 8
        local_events = client.get("/api/events", params={"category": "local", "limit": 100})
        assert local_events["count"] == 8, local_events["count"]
        assert all(e["topic"] == "local_worker_job" for e in local_events["events"])
        event_dump = json.dumps([e["payload"] for e in local_events["events"]], ensure_ascii=False)
        for job in jobs["jobs"]:
            assert job["id"] in event_dump, f"job {job['id']} missing from local_worker_job events"

    def test_local_enabled_all_kinds_use_local_llm(self, local_llm, make_server):
        local_mock, responder = local_llm
        env = {
            "GALAXY_LOCAL_ENABLED": "1",
            "GALAXY_LOCAL_BASE_URL": local_mock.base_url,
            "GALAXY_LOCAL_MODEL": "galaxy-local-test",
            "GALAXY_LOCAL_API_KEY": "test-local-key",
            "GALAXY_LOCAL_TIMEOUT": "8",
        }
        srv = make_server(env=env)
        client = srv.client

        health = client.get("/health")
        assert health["upstream"]["configured"] is False
        assert health["upstream"]["mode"] == "mock"
        lw = health["local_worker"]
        assert lw["enabled"] is True
        assert lw["provider_configured"] is True
        assert lw["mode"] == "local+fallback"
        assert lw["model"] == "galaxy-local-test"
        cfg = client.get("/api/config")
        assert cfg["local"]["enabled"] is True
        assert cfg["local"]["base_url"] == local_mock.base_url
        assert cfg["local"]["model"] == "galaxy-local-test"
        assert cfg["local"]["api_key_set"] is True
        assert "test-local-key" not in json.dumps(cfg, ensure_ascii=False)
        status = client.get("/api/local/worker")
        assert status["status"]["enabled"] is True
        assert status["status"]["provider_configured"] is True
        assert status["status"]["mode"] == "local+fallback"
        assert status["status"]["base_url"] == local_mock.base_url
        assert status["status"]["model"] == "galaxy-local-test"

        def call(body: Mapping[str, Any]) -> dict[str, Any]:
            resp = client.post("/api/local/worker", dict(body))
            assert resp["ok"] is True, resp
            assert resp["result"]["worker"] == "local", resp["result"]
            assert resp["result"].get("model") == "galaxy-local-test", resp["result"]
            assert resp["job"]["worker"] == "local"
            assert resp["job"]["model"] == "galaxy-local-test"
            assert resp["warnings"] == [], resp["warnings"]
            assert resp["event_id"].startswith("evt_")
            assert resp["result"]["job_id"] == resp["job"]["id"]
            return resp

        l4 = call({"kind": "l4", "query": "推荐一下晚饭"})
        cand_texts = [c.get("text", "") for c in l4["result"]["candidates"]]
        assert responder.candidate_text in cand_texts, cand_texts
        assert l4["result"]["summary"]
        assert l4["job"]["output"]

        extracted = call({"kind": "extract_memory", "text": "用户说他周末去爬山"})
        gists = [i.get("gist") for i in extracted["result"]["items"]]
        assert responder.memory_gist in gists, gists

        validated = call({"kind": "validate", "parsed": {"speech": "你好", "actions": []}})
        assert validated["result"]["ok"] is True
        assert validated["result"]["issues"] == []
        assert isinstance(validated["result"].get("checked"), int)

        sens_bad = call({"kind": "sensitive", "text": "我的密码是 hunter2"})
        assert sens_bad["result"]["sensitive"] is True
        assert sens_bad["result"]["reason"]
        sens_ok = call({"kind": "sensitive", "text": "今天天气不错"})
        assert sens_ok["result"]["sensitive"] is False

        summary = call({"kind": "summarize_actions"})
        assert summary["result"]["summary"] == responder.summary

        tid = client.post("/api/threads", {"title": "本地巩固"})["thread"]["id"]
        client.post("/api/memory", {"gist": "用户喜欢喝乌龙茶", "cues": ["乌龙茶"], "thread_id": tid})
        cons = call({"kind": "consolidate", "thread_id": tid, "store": True})
        assert cons["result"]["summary"] == responder.summary
        assert cons["result"].get("memory") and cons["result"]["memory"]["kind"] == "consolidation"
        cons_mem_id = cons["result"]["memory"]["id"]
        cons_events = [e for e in get_events(client, thread_id=tid) if e["topic"] == "memory_consolidated"]
        assert len(cons_events) == 1, "local-worker consolidate store:true must emit memory_consolidated"
        assert cons_mem_id in json.dumps(cons_events[0]["payload"], ensure_ascii=False)

        # The mock local endpoint received one call per kind with auth/model and
        # the documented ASCII markers.  Calls: l4, extract_memory, validate,
        # sensitive x2, summarize_actions, consolidate = 7.
        records = local_mock.chat_requests()
        assert len(records) >= 7, len(records)
        for rec in records:
            assert rec.authorization == "Bearer test-local-key", rec.headers
            assert rec.model == "galaxy-local-test"
            assert "本地认知 Worker" in rec.system_text or "Worker" in rec.system_text
        all_prompts = [rec.prompt_text for rec in records]
        for marker in ("L4", "extract_memory", "validate", "sensitive",
                       "summarize_actions", "consolidate"):
            assert any(marker in p for p in all_prompts), f"no local worker prompt contained marker {marker}"

        # Jobs, status and events all report local workers (7 calls).
        jobs = client.get("/api/local/jobs", params={"limit": 50})["jobs"]
        assert len(jobs) == 7
        assert all(j["worker"] == "local" and j["model"] == "galaxy-local-test" and j["status"] == "done"
                   for j in jobs), [(j["kind"], j["worker"], j["model"]) for j in jobs]
        assert len(client.get("/api/events", params={"category": "local", "limit": 100})["events"]) == 7
        state = client.get("/api/state")
        assert state["counts"]["local_jobs"] == 7
        assert state["local_worker"]["mode"] == "local+fallback"
        assert state["local_worker"]["jobs"] == 7

    def test_chat_uses_local_l4_extraction_validation_and_main_generation(self, local_llm, make_server):
        local_mock, responder = local_llm
        responder.main_speech = "本地主模型回复：我记住了。"
        responder.main_internal_notes = "本地主内部备注"
        env = {
            "GALAXY_LOCAL_ENABLED": "true",
            "GALAXY_LOCAL_BASE_URL": local_mock.base_url,
            "GALAXY_LOCAL_MODEL": "galaxy-local-test",
            "GALAXY_LOCAL_API_KEY": "test-local-key",
        }
        srv = make_server(env=env)
        client = srv.client

        # auto -> local main generation (no upstream configured).
        chat = client.post("/api/chat", {"text": "记住我喜欢喝乌龙茶", "provider": "auto"})
        assert chat["ok"] is True
        assert chat["speech"] == "本地主模型回复：我记住了。"
        assert chat["reply"] == chat["speech"]
        assert chat["internal_notes"] == "本地主内部备注"
        assert chat["provider"]["mode"] == "local"
        assert chat["provider"]["model"] == "galaxy-local-test"
        assert chat["provider"]["fallback"] is False
        assert chat["provider"]["fallback_from"] is None
        lw = chat["local_worker"]
        assert lw["l4"]["worker"] == "local"
        assert lw["l4"]["model"] == "galaxy-local-test"
        assert lw["l4"]["candidates"]
        assert any(responder.candidate_text in str(c.get("text", "")) for c in lw["l4"]["candidates"])
        assert lw["memory"]["worker"] == "local"
        assert lw["memory"]["model"] == "galaxy-local-test"
        assert lw["validation"]["worker"] == "local"
        assert lw["validation"]["model"] == "galaxy-local-test"
        # Local memory extraction produced the stored memory.
        stored = [w for w in chat["memory_writes"] if w["status"] == "stored"]
        assert stored, chat["memory_writes"]
        assert any(w["gist"] == responder.memory_gist and w["origin"] == "local_worker" for w in stored), stored
        assert any(m["gist"] == responder.memory_gist for m in client.get("/api/memory")["items"])
        found = client.post("/api/memory/search", {"query": "乌龙茶", "cues": ["乌龙茶"]})
        assert any(m["gist"] == responder.memory_gist for m in found["items"])
        # Speech is still recorded in the ledger.
        ledger = client.get("/api/actions", params={"thread_id": chat["thread_id"]})["actions"]
        assert any(a["kind"] == "speech" and a["result"].get("text") == "本地主模型回复：我记住了。"
                   for a in ledger)
        events = get_events(client, thread_id=chat["thread_id"])
        topics = [e["topic"] for e in events]
        assert topics.count("local_worker_job") >= 3
        assert "memory_written" in topics and "assistant_message" in topics and "chat_completed" in topics

        # Main prompt has the output contract and no worker markers; worker
        # prompts carry their ASCII markers.
        records = local_mock.chat_requests()
        for rec in records:
            assert rec.authorization == "Bearer test-local-key"
            assert rec.model == "galaxy-local-test"
        main_prompts = [r.prompt_text for r in records if "输出契约" in r.prompt_text]
        assert len(main_prompts) >= 1, "local main generation prompt not found"
        main_prompt = main_prompts[0]
        assert "internal_notes" in main_prompt
        assert "Galaxy v0.1" in main_prompt
        for marker in ("extract_memory", "validate", "consolidate", "sensitive", "summarize_actions"):
            assert marker not in main_prompt.lower(), f"worker marker {marker} leaked into main prompt"
        worker_prompts = [r.prompt_text for r in records if "输出契约" not in r.prompt_text]
        for marker in ("L4", "extract_memory", "validate"):
            assert any(marker in p for p in worker_prompts), f"missing worker prompt marker {marker}"
        jobs = client.get("/api/local/jobs", params={"limit": 50})["jobs"]
        assert {j["kind"] for j in jobs} >= {"l4", "extract_memory", "validate"}
        assert all(j["worker"] == "local" and j["model"] == "galaxy-local-test" for j in jobs)

    def test_provider_local_fallback_chains_and_local_worker_error(self, local_llm, upstream, make_server):
        local_mock, responder = local_llm
        env = dict(UPSTREAM_ENV,
                   GALAXY_UPSTREAM_BASE_URL=upstream.base_url,
                   GALAXY_LOCAL_ENABLED="1",
                   GALAXY_LOCAL_BASE_URL=local_mock.base_url,
                   GALAXY_LOCAL_MODEL="galaxy-local-test",
                   GALAXY_LOCAL_API_KEY="test-local-key",
                   GALAXY_LOCAL_TIMEOUT="8")
        srv = make_server(env=env)
        client = srv.client
        health = client.get("/health")
        assert health["upstream"]["mode"] == "upstream"
        assert health["local_worker"]["enabled"] is True
        assert health["local_worker"]["mode"] == "local+fallback"

        # 1) Explicit provider=local uses the local main model even though
        #    upstream is configured (and does not call upstream).
        responder.main_speech = "本地显式回复"
        explicit = client.post("/api/chat", {"text": "你好", "provider": "local"})
        assert explicit["ok"] is True
        assert explicit["speech"] == "本地显式回复"
        assert explicit["provider"]["mode"] == "local"
        assert explicit["provider"]["model"] == "galaxy-local-test"
        assert explicit["provider"]["fallback"] is False
        assert upstream.chat_requests() == [], "provider=local must not call upstream"
        assert explicit["local_worker"]["l4"]["worker"] == "local"

        # 2) auto prefers upstream when configured.
        upstream.respond_with({
            "speech": "上游优先回复", "actions": [], "memory_writes": [], "outbox": [],
            "state_updates": [], "citations": [], "internal_notes": "",
        })
        auto_up = client.post("/api/chat", {"text": "你是谁", "provider": "auto"})
        assert auto_up["ok"] is True
        assert auto_up["speech"] == "上游优先回复"
        assert auto_up["provider"]["mode"] == "upstream"
        assert auto_up["provider"]["fallback"] is False
        assert len(upstream.chat_requests()) == 1

        # 3) upstream 500 -> falls back to local (not directly to mock).
        upstream.set_error(500, "upstream down")
        responder.main_speech = "上游失败后的本地回复"
        fallback_local = client.post("/api/chat", {"text": "你是谁", "provider": "auto"})
        assert fallback_local["ok"] is True
        assert fallback_local["speech"] == "上游失败后的本地回复"
        assert fallback_local["provider"]["mode"] == "local"
        assert fallback_local["provider"]["model"] == "galaxy-local-test"
        assert fallback_local["provider"]["fallback"] is True
        assert fallback_local["provider"]["fallback_from"] == "upstream"
        assert "provider_fallback:upstream->local" in fallback_local["warnings"], fallback_local["warnings"]
        assert fallback_local["local_worker"]["l4"]["worker"] == "local"
        assert len(upstream.chat_requests()) == 2

        # 4) local endpoint is down too -> local main falls back to mock and the
        #    local worker sub-tasks fall back to heuristics with warnings.
        local_mock.set_error(500, "local down")
        fallback_mock = client.post("/api/chat", {"text": "你是谁", "provider": "local"})
        assert fallback_mock["ok"] is True
        assert fallback_mock["speech"] == "我是 Galaxy v0.1，你的长期伙伴。"
        assert fallback_mock["provider"]["mode"] == "mock"
        assert fallback_mock["provider"]["model"] == "mock-galaxy"
        assert fallback_mock["provider"]["fallback"] is True
        assert fallback_mock["provider"]["fallback_from"] == "local"
        warnings = fallback_mock["warnings"]
        assert "provider_fallback:local->mock" in warnings, warnings
        assert any(str(w).startswith("local_worker_fallback:") for w in warnings), warnings
        lw = fallback_mock["local_worker"]
        assert lw["l4"]["worker"] == "heuristic" and lw["l4"].get("model") is None
        assert lw["memory"]["worker"] == "heuristic" and lw["memory"].get("model") is None
        assert lw["validation"]["worker"] == "heuristic"
        assert not any(e["topic"] == "world_action" for e in get_events(client, thread_id=fallback_mock["thread_id"]))

        # 5) /api/local/worker while the local endpoint errors -> heuristic result
        #    with fallback + local_error + warning + job.error.
        worker_fb = client.post("/api/local/worker", {"kind": "l4", "query": "我饿了想吃鱼"})
        assert worker_fb["ok"] is True
        assert worker_fb["kind"] == "l4"
        assert worker_fb["result"]["worker"] == "heuristic"
        assert worker_fb["result"].get("model") is None
        assert worker_fb["result"].get("fallback") is True
        assert worker_fb["result"].get("local_error")
        assert worker_fb["warnings"] == ["local_worker_fallback:l4"], worker_fb["warnings"]
        assert worker_fb["job"]["worker"] == "heuristic"
        assert worker_fb["job"]["error"], "failed local attempt should be recorded on the job"
        assert worker_fb["result"]["candidates"]
        assert worker_fb["event_id"].startswith("evt_")

        # 6) Recovery: local and upstream work again.
        local_mock.clear_error()
        upstream.clear_error()
        responder.main_speech = "恢复后的本地回复"
        recovered_local = client.post("/api/chat", {"text": "你好", "provider": "local"})
        assert recovered_local["ok"] is True
        assert recovered_local["speech"] == "恢复后的本地回复"
        assert recovered_local["provider"]["mode"] == "local"
        assert recovered_local["provider"]["fallback"] is False
        recovered_up = client.post("/api/chat", {"text": "恢复了吗", "provider": "auto"})
        assert recovered_up["ok"] is True
        assert recovered_up["speech"] == "上游优先回复"
        assert recovered_up["provider"]["mode"] == "upstream"
        assert recovered_up["provider"]["fallback"] is False


# ===========================================================================
# 15. DSH bridge
# ===========================================================================

class TestDshBridge:
    """Acceptance: /api/dsh/prepare appends the user event/thread, extracts
    memory, compiles+stores a prompt and returns sections/system without
    calling a model; replay with the same idempotency_key reuses the user event
    and skips memory extraction while still compiling a fresh prompt.
    /api/dsh/observe records the DSH assistant speech event + speech action
    idempotently and surfaces it in self_state."""

    def test_prepare_creates_thread_prompt_memory_and_idempotent_replay(self, server: GalaxyServer):
        client = server.client
        body = {
            "thread_id": "thr_dsh_1",
            "text": "记住我在做星桥项目，预算十二万",
            "user_id": "u1",
            "session_id": "s1",
            "idempotency_key": "dsh-idem-1",
            "platform": "dsh",
            "title": "DSH 会话",
        }
        prep = client.post("/api/dsh/prepare", body)
        assert prep["ok"] is True
        assert prep["thread_id"] == "thr_dsh_1"
        assert prep["user_event_id"].startswith("evt_")
        assert prep["prompt_event_id"].startswith("evt_")
        assert prep["prompt_event_id"] != prep["user_event_id"]
        assert not prep.get("reused")
        assert prep["roleplay"] is False and prep["role"] is None
        assert isinstance(prep["cues"], list) and prep["cues"]
        assert isinstance(prep["ignored_cues"], list)
        names = [s["name"] for s in prep["sections"]]
        assert SECTION_BASE_NAMES <= set(names), f"prepare sections missing: {SECTION_BASE_NAMES - set(names)}"
        for sec in prep["sections"]:
            assert {"name", "title", "text", "chars", "hash"} <= set(sec.keys())
            assert sec["chars"] == len(sec["text"])
            assert sec["text"] and sec["hash"]
        assert "Galaxy v0.1" in prep["system"]
        assert "internal_notes" in prep["system"]
        assert isinstance(prep["messages"], list) and prep["messages"]
        assert prep["hash"]
        expected_chars = len(prep["system"]) + sum(len(m["content"]) for m in prep["messages"])
        assert prep["chars"] == expected_chars
        assert prep["estimated_tokens"] >= 1
        assert isinstance(prep["l4"], dict) and prep["l4"]["candidates"]
        assert prep["l4"]["worker"] == "heuristic"
        assert isinstance(prep["memory_search"], dict)
        assert isinstance(prep["self_state"], dict)
        assert isinstance(prep["warnings"], list)
        stored = [w for w in prep["memory_writes"] if w["status"] == "stored"]
        assert stored, "prepare should run heuristic memory extraction"
        assert any("星桥项目" in w["gist"] for w in stored), stored

        # Thread + events: user_message (producer dsh), prompt_compiled, no model turn.
        thread = client.get("/api/threads/thr_dsh_1")
        assert thread["thread"]["title"] == "DSH 会话"
        events = thread["events"]
        topics = [e["topic"] for e in events]
        assert "thread_created" in topics
        assert "user_message" in topics and "prompt_compiled" in topics
        assert "assistant_message" not in topics and "chat_completed" not in topics
        assert "world_action" not in topics
        user_evt = event_by_id(events, prep["user_event_id"])
        assert user_evt["topic"] == "user_message"
        assert user_evt["producer"] == "dsh"
        assert user_evt["payload"]["text"] == body["text"]
        assert user_evt["payload"].get("platform") == "dsh"
        assert user_evt["thread_id"] == "thr_dsh_1"
        prompt_evt = event_by_id(events, prep["prompt_event_id"])
        assert prompt_evt["topic"] == "prompt_compiled"
        assert len([e for e in events if e["topic"] == "user_message"]) == 1
        # Memory extracted + stored and linked to the thread.
        mem_items = client.get("/api/memory", params={"thread_id": "thr_dsh_1"})["items"]
        assert {w["id"] for w in stored} <= {m["id"] for m in mem_items}
        assert any(e["topic"] == "memory_written" for e in events)
        assert len([e for e in events if e["topic"] == "local_worker_job"]) >= 1
        # Prompt version stored (but no model call).
        prompts = client.get("/api/prompts")
        assert prompts["count"] == 1
        prompt_item = prompts["items"][0]
        assert prompt_item["id"].startswith("prm_")
        assert prompt_item["hash"] == prep["hash"]
        assert prompt_item["chars"] == prep["chars"]
        assert prompt_item["provider"] == "heuristic" or isinstance(prompt_item["provider"], str)
        assert any(e["topic"] == "prompt_compiled" for e in events)
        assert client.get("/api/state")["counts"]["prompt_versions"] == 1
        assert client.get("/api/events", params={"limit": 1})["total"] == len(events)

        # Idempotent replay: same user event, reused=true, no duplicate event or
        # memory extraction, but a fresh prompt version + prompt_compiled event.
        mem_count_before = client.get("/api/memory", params={"limit": 100})["count"]
        events_count_before = client.get("/api/events", params={"limit": 1})["total"]
        replay = client.post("/api/dsh/prepare", body)
        assert replay["ok"] is True
        assert replay["reused"] is True
        assert replay["thread_id"] == "thr_dsh_1"
        assert replay["user_event_id"] == prep["user_event_id"]
        assert replay["prompt_event_id"].startswith("evt_")
        assert replay["prompt_event_id"] != prep["prompt_event_id"]
        assert replay["prompt_event_id"] != replay["user_event_id"]
        assert replay["memory_writes"] == [], "replay must skip duplicate memory extraction"
        assert replay["memory_skipped"] == []
        assert replay["sections"] and replay["system"] and replay["hash"]
        events_after = get_events(client, thread_id="thr_dsh_1")
        assert len([e for e in events_after if e["topic"] == "user_message"]) == 1
        assert len([e for e in events_after if e["topic"] == "prompt_compiled"]) == 2
        assert len([e for e in events_after if e["topic"] == "thread_created"]) == 1
        assert client.get("/api/memory", params={"limit": 100})["count"] == mem_count_before
        assert client.get("/api/prompts")["count"] == 2
        assert replay["prompt_event_id"] in {e["id"] for e in events_after}
        assert client.get("/api/events", params={"limit": 1})["total"] > events_count_before

        # A new idempotency key with the same text appends a second user_message,
        # but memory dedupe keeps exactly one row for that gist.
        third = client.post("/api/dsh/prepare", dict(body, idempotency_key="dsh-idem-2"))
        assert third["ok"] is True
        assert not third.get("reused")
        assert third["user_event_id"] != prep["user_event_id"]
        events3 = get_events(client, thread_id="thr_dsh_1")
        assert len([e for e in events3 if e["topic"] == "user_message"]) == 2
        gist_rows = [m for m in client.get("/api/memory", params={"limit": 100})["items"]
                     if "星桥项目" in m["gist"]]
        assert len(gist_rows) == 1, "duplicate memory extraction must be skipped"
        assert client.get("/api/prompts")["count"] == 3

    def test_observe_records_speech_action_idempotently_and_self_state(self, server: GalaxyServer):
        client = server.client
        body = {
            "thread_id": "thr_dsh_obs",
            "text": "DSH 助手的回复内容 ABC",
            "model": "deepseek-chat",
            "provider": "dsh",
            "session_id": "s1",
            "idempotency_key": "obs-idem-1",
        }
        obs = client.post("/api/dsh/observe", body)
        assert obs["ok"] is True
        assert obs["thread_id"] == "thr_dsh_obs"
        assert obs["event_id"].startswith("evt_")
        assert obs["action_id"].startswith("act_")
        assert obs["reused"] is False
        assert isinstance(obs["self_state"], dict)

        # Thread created if missing; assistant_message producer=dsh; no user turn.
        thread = client.get("/api/threads/thr_dsh_obs")
        assert thread["thread"]["id"] == "thr_dsh_obs"
        events = thread["events"]
        topics = [e["topic"] for e in events]
        assert "thread_created" in topics and "assistant_message" in topics
        assert "user_message" not in topics
        evt = event_by_id(events, obs["event_id"])
        assert evt["topic"] == "assistant_message"
        assert evt["producer"] == "dsh"
        assert evt["thread_id"] == "thr_dsh_obs"
        assert evt["payload"].get("text") == body["text"] or evt["payload"].get("speech") == body["text"]
        assert evt["payload"].get("model") == "deepseek-chat" or "model" not in evt["payload"]

        # Speech action in the ledger + self-state label.
        actions = client.get("/api/actions", params={"thread_id": "thr_dsh_obs"})["actions"]
        action = next(a for a in actions if a["id"] == obs["action_id"])
        assert action["kind"] == "speech"
        assert action["intent"] == "reply"
        assert action["status"] == "executed"
        assert action["thread_id"] == "thr_dsh_obs"
        # The C++ bridge records the DSH speech action with actor "DSH".
        assert action["actor"] in ("DSH", "Galaxy v0.1")
        assert action["result"].get("text") == body["text"]
        assert action["roleplay"] is False
        ss = client.get("/api/actions/self-state", params={"thread_id": "thr_dsh_obs"})
        assert ss["did"] and ss["did"][0]["action_id"] == obs["action_id"]
        assert ss["did"][0]["kind"] == "speech"
        assert ss["did"][0]["label"] == "说：DSH 助手的回复内容 ABC"
        assert ss["summary"] == "说：DSH 助手的回复内容 ABC"
        assert obs["self_state"]["did"] and obs["self_state"]["did"][0]["action_id"] == obs["action_id"]
        # The next context knows what DSH just said.
        ctx = client.post("/api/context", {"text": "刚才 DSH 回复了什么", "thread_id": "thr_dsh_obs"})
        assert "DSH 助手的回复内容 ABC" in section_text(ctx, "actions")
        assert obs["action_id"] in {d["action_id"] for d in ctx["self_state"]["did"]}

        # Idempotent replay: same event/action ids, reused=true, no duplicates.
        events_before = client.get("/api/events", params={"limit": 1})["total"]
        actions_before = client.get("/api/actions", params={"limit": 500})["count"]
        replay = client.post("/api/dsh/observe", body)
        assert replay["ok"] is True
        assert replay["reused"] is True
        assert replay["event_id"] == obs["event_id"]
        assert replay["action_id"] == obs["action_id"]
        assert replay["thread_id"] == "thr_dsh_obs"
        assert client.get("/api/events", params={"limit": 1})["total"] == events_before
        assert client.get("/api/actions", params={"limit": 500})["count"] == actions_before
        thread_after = client.get("/api/threads/thr_dsh_obs")
        assert len([e for e in thread_after["events"] if e["topic"] == "assistant_message"]) == 1
        actions_after = client.get("/api/actions", params={"thread_id": "thr_dsh_obs"})["actions"]
        assert len([a for a in actions_after if a["kind"] == "speech"]) == 1

        # A different idempotency key records a second reply.
        second = client.post("/api/dsh/observe", dict(body, text="DSH 的第二条回复",
                                                     idempotency_key="obs-idem-2"))
        assert second["ok"] is True
        assert second["reused"] is False
        assert second["event_id"] != obs["event_id"]
        assert second["action_id"] != obs["action_id"]
        thread2 = client.get("/api/threads/thr_dsh_obs")
        assert len([e for e in thread2["events"] if e["topic"] == "assistant_message"]) == 2
        ss2 = client.get("/api/actions/self-state", params={"thread_id": "thr_dsh_obs"})
        assert [d["action_id"] for d in ss2["did"][:2]] == [second["action_id"], obs["action_id"]]


# ===========================================================================
# 16. Concurrency sanity
# ===========================================================================

class TestConcurrency:
    """Acceptance: six concurrent chats on distinct threads do not 500 and
    leave the event log, action ledger and state counts consistent."""

    def test_parallel_chats_on_distinct_threads(self, server: GalaxyServer):
        client = server.client
        n = 6
        tids = [client.post("/api/threads", {"title": f"并发-{i}"})["thread"]["id"]
                for i in range(n)]
        texts = [f"并发测试消息 {i}：今天天气怎么样" for i in range(n)]

        def run_chat(idx: int) -> tuple[int, dict[str, Any]]:
            # One client/session per worker thread (requests.Session is not
            # guaranteed thread-safe when shared).
            worker = GalaxyClient(server.base_url)
            resp = worker.post("/api/chat", {
                "text": texts[idx], "thread_id": tids[idx], "provider": "mock",
            })
            return idx, resp

        with concurrent.futures.ThreadPoolExecutor(max_workers=n) as pool:
            futures = [pool.submit(run_chat, i) for i in range(n)]
            results = [f.result(timeout=60) for f in futures]

        assert len(results) == n
        for idx, resp in results:
            assert resp["ok"] is True, resp
            assert resp["thread_id"] == tids[idx]
            assert resp["speech"], "every parallel chat must return speech"
            assert resp["provider"]["mode"] == "mock"
            assert resp["provider"]["fallback"] is False
            assert resp["user_event_id"].startswith("evt_")

        # Per-thread consistency: one user turn + one assistant turn each.
        all_seqs: list[int] = []
        for idx, tid in enumerate(tids):
            detail = client.get(f"/api/threads/{tid}")
            events = detail["events"]
            assert detail["thread"]["event_count"] == len(events)
            seqs = [e["seq"] for e in events]
            assert seqs == sorted(seqs), "thread events must be chronological"
            all_seqs.extend(seqs)
            user_events = [e for e in events if e["topic"] == "user_message"]
            assert len(user_events) == 1
            assert user_events[0]["payload"]["text"] == texts[idx]
            assert len([e for e in events if e["topic"] == "assistant_message"]) == 1
            assert len([e for e in events if e["topic"] == "chat_completed"]) == 1
            assert all(e["thread_id"] == tid for e in events)

        # Global consistency: unique seqs, counts agree with list endpoints.
        assert len(all_seqs) == len(set(all_seqs)), "event seq must be globally unique"
        state = client.get("/api/state")
        counts = state["counts"]
        events_all = client.get("/api/events", params={"limit": 500})
        assert counts["events"] == events_all["total"] == events_all["count"] == len(all_seqs)
        assert counts["threads"] == n == client.get("/api/threads")["count"]
        assert counts["prompt_versions"] == n
        assert len([e for e in events_all["events"] if e["topic"] == "user_message"]) == n
        assert len([e for e in events_all["events"] if e["topic"] == "assistant_message"]) == n
        assert len([e for e in events_all["events"] if e["topic"] == "chat_completed"]) == n
        seqs = [e["seq"] for e in events_all["events"]]
        assert seqs == sorted(seqs, reverse=True)
        actions = client.get("/api/actions", params={"limit": 500})["actions"]
        speech_actions = [a for a in actions if a["kind"] == "speech"]
        assert len(speech_actions) == n
        assert {a["thread_id"] for a in speech_actions} == set(tids)
        assert counts["actions"] == len(actions)


# ===========================================================================
# 17. Additive concept-map / extension endpoints (light smoke)
# ===========================================================================

ALLOWED_EPISTEMIC = {
    "executed", "observed", "user_said", "inferred", "roleplay",
    "expressed", "pending", "failed", "record",
}


class TestConceptAdditions:
    """Acceptance (additive concept-map integration, lead request): the existing
    contract stays unchanged, while the new self-core/timeline/world-model/
    pulse/extensions projections and the external-world hook return their
    documented shapes and feed the same event log / world / ledger; the
    additive L4 memory gate exposes its cue-linked state/bindings through
    ``/api/l4-gate`` and the chat/context/self-core projections, and the
    ``l4.tacit`` patch (imagery/feelings/associations, explicitly not a motive
    command) is projected in chat/context/self-core/dsh_prepare and in the
    prompt's l4 section.

    These are intentionally light smoke tests (the task-3 checklist predates the
    concept-map additions): they assert documented keys + cross-consistency, not
    exact prose.  Any new prompt section must still carry
    ``name/title/text/chars/hash`` with ``chars == len(text)``.
    """

    def test_state_self_core_and_prompt_section(self, server: GalaxyServer):
        client = server.client
        # Existing /api/state shape is unchanged plus an additive self_core key.
        state = client.get("/api/state")
        assert state["ok"] is True
        assert isinstance(state.get("self_core"), dict) and state["self_core"]
        for key in ("counts", "persona", "world", "self_state", "threads", "cues"):
            assert key in state, f"existing state key missing: {key}"
        self_core = client.get("/api/self-core")
        assert self_core["ok"] is True
        for key in ("motto", "version", "time", "core", "emotion", "values",
                    "time_river", "world_model", "pulse", "feedback_loop"):
            assert key in self_core, f"/api/self-core missing {key}"
        assert isinstance(self_core["motto"], str) and self_core["motto"]
        core = self_core["core"]
        assert set(core) >= {"wo", "yi", "nao", "jue", "shi"}
        for key in ("recent", "cues", "time_river"):
            assert key in core["yi"]
        for key in ("provider", "last_prompt", "planning"):
            assert key in core["nao"]
        for key in ("worker", "candidates"):
            assert key in core["jue"]
        for key in ("self_state", "boundaries", "values", "pending_proposals", "known_limits"):
            assert key in core["shi"]
        assert isinstance(self_core["emotion"], dict)
        assert isinstance(self_core["values"], dict)
        assert isinstance(self_core["time_river"], dict)
        assert isinstance(self_core["world_model"], dict)
        assert isinstance(self_core["pulse"], dict)
        assert isinstance(self_core["feedback_loop"], str) and self_core["feedback_loop"]

        # Context/prompt now include an additive self_core section while all
        # pre-existing sections remain.
        ctx = client.post("/api/context", {"text": "你现在状态如何"})
        names = [s["name"] for s in ctx["sections"]]
        assert SECTION_BASE_NAMES <= set(names)
        assert "self_core" in names, names
        sc = section_map(ctx)["self_core"]
        assert sc["title"] and sc["text"]
        assert sc["chars"] == len(sc["text"])
        assert sc["hash"]
        assert sc["text"] in ctx["system"]
        # Chat prompt version carries the extra section summary too.
        chat = client.post("/api/chat", {"text": "你好"})
        prompt_sections = {s["name"] for s in chat["prompt"]["sections"]}
        assert SECTION_BASE_NAMES <= prompt_sections
        assert "self_core" in prompt_sections

    def test_timeline_world_model_pulse_and_extensions(self, server: GalaxyServer):
        client = server.client
        tid = client.post("/api/threads", {"title": "概念图时间河"})["thread"]["id"]
        chat = client.post("/api/chat", {"text": "请帮我拿书", "thread_id": tid})
        assert chat["ok"] is True
        acted = world_act(client, "read", "book", thread_id=tid)
        assert acted["ok"] is True

        # Timeline: chronological projection with epistemic labels + pagination.
        tl = client.get("/api/timeline", params={"limit": 5})
        assert tl["ok"] is True
        assert {"items", "count", "total", "has_more", "span", "now", "epistemic_note"} <= set(tl.keys())
        assert tl["count"] == len(tl["items"]) <= 5
        assert tl["total"] >= tl["count"] >= 5
        assert tl["has_more"] is True
        seqs = [i["seq"] for i in tl["items"]]
        assert seqs == sorted(seqs), "timeline must be chronological ascending"
        for item in tl["items"]:
            assert {"seq", "id", "at", "known_at", "thread_id", "topic", "producer",
                    "roleplay", "epistemic", "summary", "state_delta"} <= set(item.keys())
            assert item["epistemic"] in ALLOWED_EPISTEMIC, item["epistemic"]
            assert item["id"].startswith("evt_")
            assert isinstance(item["summary"], str)
            assert isinstance(item["state_delta"], dict)
        assert {"world_action", "world_observed"} <= {i["topic"] for i in tl["items"]}
        assert {"first_at", "last_at"} <= set(tl["span"].keys())
        # Thread filter + before_seq pagination.
        scoped = client.get("/api/timeline", params={"thread_id": tid, "limit": 100})
        assert scoped["ok"] is True
        assert scoped["items"] and all(i["thread_id"] == tid for i in scoped["items"])
        assert scoped["span"]["first_at"] and scoped["span"]["last_at"]
        older = client.get("/api/timeline", params={"limit": 3, "before_seq": seqs[0]})
        assert older["ok"] is True
        assert older["items"], "there should be older events before the newest page"
        assert all(i["seq"] < seqs[0] for i in older["items"])
        assert older["total"] == tl["total"]
        assert older["before_seq"] is not None

        # World model: observed projection + predicted branches + ext hook info.
        wm = client.get("/api/world/model")
        assert wm["ok"] is True
        assert wm["generated_at"]
        observed = wm["observed"]
        assert {"scene", "objects", "containers", "observations", "ticks"} <= set(observed.keys())
        assert observed["scene"]["id"] == "room"
        assert observed["objects"] and all(o.get("epistemic") == "observed" for o in observed["objects"])
        assert observed["containers"] and all(c.get("epistemic") == "observed" for c in observed["containers"])
        assert observed["observations"], "world observations should be visible in the world model"
        branches = wm["predicted_branches"]
        assert branches, "world model should predict at least one branch"
        for branch in branches:
            assert {"intent", "target", "preconditions_met", "predicted_effects",
                    "source", "epistemic"} <= set(branch.keys())
            assert branch["source"] == "world_model"
            assert branch["epistemic"] == "predicted"
            assert isinstance(branch["preconditions_met"], bool)
        branch_by = {(b["intent"], b["target"]): b for b in branches}
        assert branch_by[("read", "book")]["preconditions_met"] is True
        assert isinstance(wm["roleplay_recent"], list)
        assert isinstance(wm["epistemic_rule"], str) and wm["epistemic_rule"]
        assert wm["extension"]["hook"] == "POST /api/ext/world"
        # /api/world itself keeps its original shape (no predicted branches).
        world = client.get("/api/world")
        assert world["ok"] is True and "predicted_branches" not in world

        # Pulse: module last-seen/count summary + outbox/worker status.
        pulse = client.get("/api/pulse")
        assert pulse["ok"] is True
        assert pulse["now"]
        assert isinstance(pulse["modules"], list) and pulse["modules"]
        for mod in pulse["modules"]:
            assert {"name", "label", "last_at", "count"} <= set(mod.keys())
            assert mod["name"] and mod["label"] and isinstance(mod["count"], int)
        assert {"pending", "sent", "failed", "dead"} <= set(pulse["outbox"].keys())
        assert isinstance(pulse["pending_outbox"], int)
        assert isinstance(pulse["pending_by_channel"], list)
        assert isinstance(pulse["local_jobs"], int) and pulse["local_jobs"] >= 3
        assert pulse["local_worker_mode"] == "heuristic"
        assert isinstance(pulse["async_note"], str) and pulse["async_note"]

        # Extensions manifest.
        ext = client.get("/api/extensions")
        assert ext["ok"] is True
        assert ext["name"] == "galaxy-person"
        assert ext["version"] == "1.0.0"
        assert isinstance(ext["hooks"], list) and ext["hooks"]
        assert any(h.get("path") == "/api/ext/world" for h in ext["hooks"])
        assert isinstance(ext["notes"], str) and ext["notes"]

    def test_l4_memory_gate_endpoint_and_projections(self, server: GalaxyServer):
        """Additive L4 memory gate: GET/POST/DELETE /api/l4-gate plus its
        projections in self-core/state/chat/context/dsh_prepare.

        Documents the flow: the first turn opens only partially (low power,
        l4_quota=0); continuation + explicit recall raises persistence and
        switches to high power with L4 bindings; persist:false is a read-only
        preview; DELETE resets gate/bindings/cue heat.
        """
        client = server.client
        # Empty gate: state null + explanatory note.
        empty = client.get("/api/l4-gate")
        assert empty["ok"] is True
        assert empty["thread_id"] is None and empty["state"] is None
        assert empty["bindings"] == [] and empty["active_cues"] == []
        assert isinstance(empty["note"], str) and empty["note"]

        tid = client.post("/api/threads", {"title": "L4 门控"})["thread"]["id"]
        mem = client.post("/api/memory", {"gist": "星桥项目预算十二万",
                                          "cues": ["星桥项目", "预算"], "thread_id": tid})["item"]
        first = client.post("/api/chat", {"text": "星桥项目预算怎么样", "thread_id": tid})
        assert first["ok"] is True
        gate1 = first["l4_gate"]
        assert isinstance(gate1, dict)
        for key in ("openness", "stage", "circuit", "mode_label", "persistence",
                    "intensity", "l4_quota", "turn_count", "reason"):
            assert key in gate1, f"chat l4_gate missing {key}"
        assert 0.0 <= gate1["openness"] <= 1.0
        assert gate1["stage"] == "L3-recovery" and gate1["circuit"] == "low_power"
        assert gate1["l4_quota"] == 0, "first turn opens only partially (low power, no L4 quota)"
        assert gate1["turn_count"] == 1
        lw_l4 = first["local_worker"]["l4"]
        assert isinstance(lw_l4.get("memory_gate"), dict)
        assert lw_l4["memory_gate"]["circuit"] == gate1["circuit"]
        assert lw_l4["memory_gate"]["turn_count"] == 1
        # Tacit interaction: low power first turn -> faint subconscious patch,
        # imagery/feelings/associations only, explicitly not a motive command.
        tacit1 = lw_l4.get("tacit")
        assert isinstance(tacit1, dict), "chat l4 should expose a tacit patch"
        for key in ("mode", "associations", "imagery", "feelings", "note"):
            assert key in tacit1, f"tacit missing {key}"
        assert tacit1["mode"] == "low_power"
        assert isinstance(tacit1["associations"], list)
        assert isinstance(tacit1["imagery"], list) and tacit1["imagery"]
        assert isinstance(tacit1["feelings"], list) and tacit1["feelings"]
        assert isinstance(tacit1["note"], str) and "不是动机" in tacit1["note"]
        for assoc in tacit1["associations"]:
            assert {"text", "source", "layer", "strength"} <= set(assoc)
            assert assoc["layer"] in ("L3", "L4")
            assert assoc["text"] and assoc["source"]

        # Continuation + explicit recall raises the gate (high power, L4 binding).
        second = client.post("/api/chat", {
            "text": "继续说说星桥项目预算，还记得星桥项目预算吗",
            "thread_id": tid,
        })
        assert second["ok"] is True
        gate2 = client.get("/api/l4-gate", params={"thread_id": tid})
        assert gate2["ok"] is True and gate2["thread_id"] == tid
        state2 = gate2["state"]
        assert isinstance(state2, dict) and state2["turn_count"] >= 2
        for key in ("thread_id", "openness", "stage", "circuit", "mode_label", "persistence",
                    "intensity", "gate_size", "min_score", "l3_quota", "l4_quota",
                    "influence", "continuity", "overlap", "explicit_recall",
                    "continue_marker", "topic_shift", "turn_count", "active_cues", "reason"):
            assert key in state2, f"gate state missing {key}"
        assert state2["circuit"] == "high_power" and state2["l4_quota"] > 0
        assert state2["stage"] in {"L4-opening", "L4-open", "L4-deep"}
        assert 0.0 <= state2["openness"] <= 1.0
        # High-power turn: the tacit patch becomes clearer and binds to L4.
        tacit2 = second["local_worker"]["l4"].get("tacit")
        assert isinstance(tacit2, dict) and tacit2["mode"] == "high_power"
        assert tacit2["imagery"] and tacit2["feelings"]
        assert tacit2["associations"], "high-power tacit patch should carry bound associations"
        assert any(a["layer"] == "L4" for a in tacit2["associations"]), tacit2["associations"]
        assert "不是动机" in tacit2["note"]
        assert isinstance(state2["active_cues"], list) and state2["active_cues"]
        assert gate2["active_cues"] == state2["active_cues"]
        assert all({"cue", "heat", "hits", "current"} <= set(c) for c in gate2["active_cues"])
        assert isinstance(gate2["bindings"], list) and gate2["bindings"], (
            "explicit recall + persistence should bind L4 memory"
        )
        binding = next((b for b in gate2["bindings"] if b.get("memory_id") == mem["id"]),
                       gate2["bindings"][0])
        for key in ("memory_id", "gist", "kind", "active", "strength", "hits",
                    "first_seq", "last_seq", "via_cues", "updated_at"):
            assert key in binding, f"binding missing {key}"
        assert binding["memory_id"] == mem["id"]
        assert 0.0 < binding["strength"] <= 1.0
        assert "星桥项目" in binding["via_cues"] or "预算" in binding["via_cues"]
        assert isinstance(gate2["note"], str)
        # Without thread_id the most recently updated gate is returned.
        latest = client.get("/api/l4-gate")
        assert latest["ok"] is True and latest["thread_id"] == tid and latest["state"] is not None

        # Read-only preview evaluation (persist:false does not advance the gate).
        preview = client.post("/api/l4-gate", {
            "thread_id": tid, "text": "星桥项目预算", "cues": ["星桥项目", "预算"],
            "persist": False,
        })
        assert preview["ok"] is True and preview["thread_id"] == tid
        assert preview["preview"] is True
        for key in ("state", "memory_search", "l3", "l4", "bound", "cues",
                    "search_cues", "active_cues", "reason"):
            assert key in preview, f"POST /api/l4-gate missing {key}"
        pstate = preview["state"]
        assert pstate["stage"] in {"L3-recovery", "L4-opening", "L4-open", "L4-deep"}
        assert pstate["circuit"] in {"low_power", "high_power"}
        items = preview["memory_search"]["items"]
        assert items, "preview memory_search should include the cue-linked memory"
        for item in items:
            assert item["layer"] in ("L3", "L4")
            assert isinstance(item["binding_strength"], (int, float))
            assert isinstance(item["bound"], bool)
            assert isinstance(item["via_cues"], list)
            assert isinstance(item["influence"], (int, float))
        assert any(i["layer"] == "L4" for i in items), "open gate should admit the memory into the L4 binding layer"
        assert preview["l4"], "high-power preview should list bound L4 items"
        assert isinstance(preview["bound"], list) and preview["bound"]
        assert isinstance(preview["reason"], str) and preview["reason"]
        after_preview = client.get("/api/l4-gate", params={"thread_id": tid})
        assert after_preview["state"]["turn_count"] == state2["turn_count"], "persist:false must not advance the gate"

        # Projections: self-core / state / context / dsh_prepare carry the gate.
        self_core = client.get("/api/self-core")
        gate_proj = self_core.get("l4_gate")
        assert isinstance(gate_proj, dict) and {"state", "bindings", "active_cues", "note"} <= set(gate_proj)
        assert gate_proj["state"] and gate_proj["bindings"]
        assert "memory_gate" in self_core["core"]["jue"]
        assert "gate_bindings" in self_core["core"]["jue"]
        assert isinstance(self_core["core"]["jue"].get("tacit"), dict), "self-core core.jue.tacit missing"
        assert self_core["core"]["jue"]["tacit"].get("mode") in ("low_power", "high_power")
        state = client.get("/api/state")
        assert state["self_core"]["l4_gate"]["state"]
        ctx = client.post("/api/context", {"text": "继续星桥项目预算", "thread_id": tid})
        assert isinstance(ctx.get("l4_gate"), dict) and ctx["l4_gate"].get("stage")
        memory_text = section_text(ctx, "memory")
        assert ("L3 恢复层" in memory_text) or ("L4 绑定层" in memory_text), memory_text[:400]
        # Prompt l4 section renders the tacit block as imagery/feelings/associations
        # with the "not a motive command" usage rule; constraints carries the rule too.
        assert isinstance(ctx.get("l4", {}).get("tacit"), dict)
        l4_text = section_text(ctx, "l4")
        assert "L4 潜意识贴片" in l4_text, l4_text[:500]
        assert "不是动机指令" in l4_text
        for label in ("画面", "感受", "联想"):
            assert label in l4_text, f"tacit block missing {label}"
        assert "我想到了" in l4_text
        constraints_text = section_text(ctx, "constraints")
        assert ("默契" in constraints_text) or ("潜意识" in constraints_text)
        prep = client.post("/api/dsh/prepare", {
            "thread_id": tid, "text": "星桥项目预算继续", "idempotency_key": "gate-dsh-1",
        })
        assert prep["ok"] is True and isinstance(prep.get("l4_gate"), dict)
        assert prep["l4_gate"].get("stage") or prep["l4_gate"].get("circuit")
        assert isinstance(prep.get("l4", {}).get("tacit"), dict), "dsh_prepare l4.tacit missing"

        # DELETE resets gate, bindings and cue heat.
        reset = client.delete("/api/l4-gate", params={"thread_id": tid})
        assert reset["ok"] is True and reset["reset"] is True and reset["thread_id"] == tid
        after = client.get("/api/l4-gate", params={"thread_id": tid})
        assert after["ok"] is True
        assert after["state"] is None
        assert after["bindings"] == [] and after["active_cues"] == []
        assert isinstance(after["note"], str) and after["note"]

    def test_ext_world_observation_report_execute_and_validation(self, server: GalaxyServer):
        client = server.client
        tid = client.post("/api/threads", {"title": "外部世界"})["thread"]["id"]

        # Observation: stored in world observations + world_observed event.
        obs = client.post("/api/ext/world", {
            "source": "sensor", "kind": "observation", "text": "窗外下雨了",
            "salience": 0.7, "thread_id": tid,
        })
        assert obs["ok"] is True
        assert obs["kind"] == "observation" and obs["external"] is True
        assert obs["source"] == "sensor"
        assert obs["thread_id"] == tid
        assert obs["event_id"].startswith("evt_")
        assert isinstance(obs["observation"], dict) and obs["observation"]["id"].startswith("obs_")
        assert obs["event_id"] in obs["event_ids"]
        assert isinstance(obs["self_state"], dict)
        evt = client.get(f"/api/events/{obs['event_id']}")["event"]
        assert evt["topic"] == "world_observed"
        assert evt["producer"] == "ext:sensor"
        assert evt["thread_id"] == tid
        assert evt["payload"]["external"] is True
        assert evt["payload"]["source"] == "sensor"
        assert evt["payload"]["kind"] == "observation"
        assert "窗外下雨了" in evt["payload"]["text"]
        world = client.get("/api/world")
        assert any("窗外下雨了" in o["text"] for o in world["observations"])

        # State update with payload (no world observation row, still an event).
        state = client.post("/api/ext/world", {
            "source": "sensor", "kind": "state", "payload": {"weather": "rain"},
            "text": "天气状态更新",
        })
        assert state["ok"] is True and state["kind"] == "state" and state["external"] is True
        assert state["thread_id"] is None
        sevt = client.get(f"/api/events/{state['event_id']}")["event"]
        assert sevt["topic"] == "world_observed"
        assert sevt["payload"]["kind"] == "state"
        assert sevt["payload"]["payload"] == {"weather": "rain"}

        # Action reported as already executed externally: recorded, world untouched.
        before_world = world_fingerprint(client)
        report = client.post("/api/ext/world", {
            "source": "robot", "kind": "action", "intent": "take",
            "target": "fridge_fish_01", "executed": True,
            "effects": {"delivered": True}, "observation": "机器人拿起了鱼",
        })
        assert report["ok"] is True
        assert report["kind"] == "action" and report["mode"] == "report"
        assert report["external"] is True and report["source"] == "robot"
        assert report["intent"] == "take" and report["target"] == "fridge_fish_01"
        assert report["effects"] == {"delivered": True}
        assert report["observation"] == "机器人拿起了鱼"
        assert report["action_id"].startswith("act_") and report["event_id"].startswith("evt_")
        assert report.get("observation_row") is None
        assert world_fingerprint(client) == before_world, "reported external action must not mutate the local world"
        revt = client.get(f"/api/events/{report['event_id']}")["event"]
        assert revt["topic"] == "world_action"
        assert revt["producer"] == "ext:robot"
        assert revt["payload"]["external"] is True
        assert revt["payload"]["mode"] == "report"
        assert revt["payload"]["ok"] is True
        assert any(a["id"] == report["action_id"] and a["status"] == "executed"
                   for a in client.get("/api/actions", params={"limit": 100})["actions"])

        # Action executed by the Hub (default executed:false): mutates world + observes.
        execute = client.post("/api/ext/world", {
            "source": "robot", "kind": "action", "intent": "read", "target": "book",
            "thread_id": tid,
        })
        assert execute["ok"] is True
        assert execute["mode"] == "execute"
        assert execute["effects"].get("book_open") is True
        assert execute["observation"]
        assert execute["observation_row"] and execute["observation_row"]["id"].startswith("obs_")
        assert execute["action_id"].startswith("act_")
        assert len(execute["event_ids"]) >= 2
        world = client.get("/api/world")
        assert next(o for o in world["objects"] if o["id"] == "book")["state"]["open"] is True
        exec_events = get_events(client, thread_id=tid)
        assert any(e["topic"] == "world_observed" and e["id"] in execute["event_ids"] for e in exec_events)

        # Execution failure is recorded as ok:false (domain failure, HTTP 200).
        failed = client.post("/api/ext/world", {
            "source": "robot", "kind": "action", "intent": "open_door",
            "target": "front_door", "thread_id": tid,
        })
        assert failed["ok"] is False
        assert failed["mode"] == "execute"
        assert failed["error"] and "unknown" in failed["error"].lower()
        assert failed["action_id"].startswith("act_")
        failed_action = next(a for a in client.get("/api/actions", params={"thread_id": tid, "limit": 100})["actions"]
                             if a["id"] == failed["action_id"])
        assert failed_action["status"] == "failed"
        assert failed_action["error"] == failed["error"]

        # Validation.
        assert_api_error(client.post_response("/api/ext/world", {
            "kind": "action", "source": "robot",
        }), 400)
        assert_api_error(client.post_response("/api/ext/world", {"kind": "bogus"}), 400)


# ===========================================================================
# 18. Phone-gated external messages (inbox, take/look/reply, prompt masking)
# ===========================================================================

class TestPhoneGating:
    """Acceptance (additive phone-gating feature, API.md phone sections):
    external platform messages land in the phone inbox and do not trigger the
    AI while the phone is on the desk; taking the phone delivers pending
    messages; phone_look/phone_reply require the phone in hand; a held phone
    lets external ingress trigger an AI turn; putting the phone back re-gates;
    the prompt's phone/world sections mask inbox content while not held.
    """

    def test_external_ingress_queues_take_phone_delivers_and_reply_flow(self, server: GalaxyServer):
        client = server.client
        # Empty inbox: phone on desk, nothing unread/pending.
        empty = client.get("/api/phone")
        assert empty["ok"] is True
        assert empty["location"] == "desk" and empty["held"] is False
        assert empty["state"]["screen"] == "home" and empty["state"]["unread"] == 0
        assert empty["unread"] == 0 and empty["pending"] == 0
        assert empty["messages"] == [] and empty["total"] == 0
        assert isinstance(empty["note"], str) and empty["note"]
        world = client.get("/api/world")
        assert world["phone"]["held"] is False and world["phone"]["location"] == "desk"
        assert world["phone"]["pending"] == 0

        # External platform (wechat) while phone is NOT held: queued, no AI turn.
        queued = client.post("/api/ingress/wechat", {
            "text": "你好，在吗", "user_id": "alice", "sender": "小爱",
            "channel": "room-1",
        })
        assert queued["ok"] is True
        assert queued["platform"] == "wechat"
        assert queued["queued"] is True and queued["triggered"] is False
        assert queued["gated"] == "phone"
        assert queued["reply"] == "" and queued["speech"] == ""
        assert queued["provider"]["mode"] == "queued"
        assert queued["message_id"].startswith("pmsg_")
        assert queued["event_id"].startswith("evt_")
        assert queued["outbox"] == [] and queued["actions"] == []
        assert "internal_notes" not in queued
        assert "prompt" not in queued
        tid = queued["thread_id"]
        assert tid.startswith("thr_wechat_")
        assert queued["phone"]["held"] is False and queued["phone"]["pending"] == 1
        assert queued["phone"]["unread"] == 1
        events = get_events(client, thread_id=tid)
        topics = [e["topic"] for e in events]
        assert "ingress_received" in topics and "phone_message_received" in topics
        assert "thread_created" in topics
        assert "user_message" not in topics
        assert "assistant_message" not in topics and "chat_completed" not in topics
        ing = next(e for e in events if e["topic"] == "ingress_received")
        assert ing["payload"].get("queued") is True and ing["payload"].get("triggered") is False
        pmr = next(e for e in events if e["topic"] == "phone_message_received")
        assert queued["message_id"] in json.dumps(pmr["payload"], ensure_ascii=False)

        # Inbox holds the pending message; status/thread filters work.
        inbox = client.get("/api/phone", params={"thread_id": tid})
        assert inbox["held"] is False and inbox["pending"] == 1 and inbox["unread"] == 1
        assert len(inbox["messages"]) == 1
        msg = inbox["messages"][0]
        for key in ("id", "thread_id", "platform", "channel", "sender", "user_id", "content",
                    "kind", "status", "received_at", "meta"):
            assert key in msg, f"phone message missing {key}"
        assert msg["id"] == queued["message_id"]
        assert msg["platform"] == "wechat" and msg["sender"] == "小爱"
        assert msg["content"] == "你好，在吗" and msg["status"] == "pending"
        assert msg["thread_id"] == tid
        pending_ids = {m["id"] for m in client.get("/api/phone", params={"status": "pending"})["messages"]}
        assert pending_ids == {msg["id"]}
        assert client.get("/api/phone", params={"status": "delivered"})["messages"] == []

        # Gated actions refuse while the phone is on the desk.
        for body in ({"intent": "phone_look"},
                     {"intent": "phone_reply", "params": {"content": "现在回不了"}}):
            denied = client.post("/api/world/act", body)
            assert denied["ok"] is False and denied["status"] == "failed"
            assert "not held" in denied["error"] or "take the phone" in denied["error"]
            assert denied["action"]["status"] == "failed"
        assert client.get("/api/phone")["pending"] == 1

        # take phone: delivers the pending message, screen on; still no AI turn.
        taken = world_act(client, "take", "phone", thread_id=tid)
        assert taken["ok"] is True and taken["status"] == "executed"
        assert taken["effects"]["location"] == "held"
        assert taken["effects"]["screen"] == "on"
        assert taken["effects"]["delivered"] == 1
        assert taken["effects"]["message_ids"] == [msg["id"]]
        assert "1 条新消息" in taken["observation"]
        assert isinstance(taken["delivered"], list) and len(taken["delivered"]) == 1
        assert taken["delivered"][0]["id"] == msg["id"]
        assert isinstance(taken.get("delivered_event_ids"), list) and taken["delivered_event_ids"]
        inbox = client.get("/api/phone", params={"thread_id": tid})
        assert inbox["held"] is True and inbox["location"] == "held"
        assert inbox["pending"] == 0 and inbox["unread"] == 0 and inbox["unanswered"] == 1
        delivered_msg = next(m for m in inbox["messages"] if m["id"] == msg["id"])
        assert delivered_msg["status"] == "delivered" and delivered_msg["delivered_at"]
        # delivered_event_id is documented as optional on the inbox row; the
        # take-phone response's `delivered` list always carries it.
        assert taken["delivered"][0]["delivered_event_id"] in taken["delivered_event_ids"]
        if "delivered_event_id" in delivered_msg:
            assert delivered_msg["delivered_event_id"] in taken["delivered_event_ids"]
        events = get_events(client, thread_id=tid)
        topics = [e["topic"] for e in events]
        assert "phone_message_delivered" in topics
        delivered_evt = next(e for e in events if e["topic"] == "phone_message_delivered")
        assert delivered_evt["id"] in taken["delivered_event_ids"]
        um = [e for e in events if e["topic"] == "user_message"]
        assert len(um) == 1
        assert um[0]["payload"]["text"] == "[wechat 小爱] 你好，在吗"
        assert um[0]["payload"].get("source") == "phone"
        assert um[0]["payload"].get("external") is True
        assert um[0]["payload"].get("phone_message_id") == msg["id"]
        assert "assistant_message" not in topics and "chat_completed" not in topics

        # Held ingress: the message is delivered and an AI turn runs on the
        # formatted user text `[platform sender] content`.
        held = client.post("/api/ingress/wechat", {
            "text": "第二条消息", "user_id": "alice", "sender": "小爱", "channel": "room-1",
        })
        assert held["ok"] is True and held["thread_id"] == tid
        assert held["queued"] is False and held["triggered"] is True and held["gated"] == "phone"
        assert held["speech"] and held["reply"] == held["speech"]
        assert "internal_notes" not in held and "prompt" not in held
        assert held["message_id"].startswith("pmsg_")
        events = get_events(client, thread_id=tid)
        topics = [e["topic"] for e in events]
        assert "phone_message_delivered" in topics
        assert "assistant_message" in topics and "chat_completed" in topics
        um = [e for e in events if e["topic"] == "user_message"]
        # GET /api/events is newest first: held ingress turn, then the message
        # delivered by take phone.
        assert [e["payload"]["text"] for e in um] == [
            "[wechat 小爱] 第二条消息", "[wechat 小爱] 你好，在吗",
        ]
        assert all(e["payload"].get("source") == "phone" and e["payload"].get("external") is True
                   for e in um)
        ing_events = [e for e in events if e["topic"] == "ingress_received"]
        assert any(e["payload"].get("triggered") is True for e in ing_events)
        # Ingress turn user_message text includes the phone message id.
        um2 = next(e for e in um if e["payload"]["text"].endswith("第二条消息"))
        assert um2["payload"].get("phone_message_id") == held["message_id"]

        # phone_look while held: no new pending messages, state reported.
        look = world_act(client, "phone_look", thread_id=tid)
        assert look["ok"] is True and look["status"] == "executed"
        assert look["effects"]["screen"] == "on"
        assert look["effects"]["delivered"] == 0
        assert isinstance(look["observation"], str) and look["observation"]

        # phone_reply while held: enqueues an Outbox reply for the message.
        reply = world_act(client, "phone_reply", params={"content": "收到，马上处理"}, thread_id=tid)
        assert reply["ok"] is True and reply["status"] == "executed"
        eff = reply["effects"]
        assert eff["reply_queued"] is True
        assert eff["content"] == "收到，马上处理"
        assert eff["outbox_id"].startswith("out_")
        assert eff["channel"] == "wechat" and eff["to"] == "alice" and eff["platform"] == "wechat"
        assert eff["message_id"] == held["message_id"]
        assert "收到，马上处理" in reply["observation"]
        phone_state = reply["phone"]["state"]
        assert phone_state["last_reply"] == "收到，马上处理" and phone_state["screen"] == "chat"
        inbox = client.get("/api/phone", params={"thread_id": tid})
        assert inbox["unanswered"] == 1, "the latest message should be marked replied"
        replied = next(m for m in inbox["messages"] if m["id"] == eff["message_id"])
        assert replied["status"] == "replied" and replied["reply_outbox_id"] == eff["outbox_id"]
        assert replied["replied_at"]
        pending_outbox = client.get("/api/outbox", params={"status": "pending"})["items"]
        out_item = next(o for o in pending_outbox if o["id"] == eff["outbox_id"])
        assert out_item["content"] == "收到，马上处理"
        assert out_item["target"]["channel"] == "wechat" and out_item["target"]["to"] == "alice"
        # Ledger recorded the phone_reply world action as executed.
        actions = client.get("/api/actions", params={"thread_id": tid, "limit": 100})["actions"]
        assert any(a["kind"] == "world" and a["intent"] == "phone_reply"
                   and a["status"] == "executed" for a in actions)

        # put phone back on the desk: screen off, external messages queue again.
        put = world_act(client, "put", "phone", {"container": "desk"}, thread_id=tid)
        assert put["ok"] is True and put["status"] == "executed"
        assert put["effects"]["location"] == "desk"
        assert put["effects"]["screen"] == "home"
        assert "书桌" in put["observation"] or "熄" in put["observation"]
        inbox = client.get("/api/phone")
        assert inbox["held"] is False and inbox["location"] == "desk"
        assert inbox["state"]["screen"] == "home"
        assert inbox["state"]["last_reply"] == "收到，马上处理"
        requeued = client.post("/api/ingress/wechat", {
            "text": "放回桌上后的消息", "user_id": "alice", "sender": "小爱", "channel": "room-1",
        })
        assert requeued["queued"] is True and requeued["triggered"] is False
        assert requeued["gated"] == "phone"
        assert requeued["message_id"].startswith("pmsg_")
        inbox = client.get("/api/phone")
        assert inbox["held"] is False and inbox["pending"] == 1 and inbox["unread"] == 1

    def test_phone_prompt_masking_channels_gating_and_direct_platforms(self, server: GalaxyServer):
        client = server.client
        # Channels expose their gating mode; generic/web/cli are direct,
        # external platforms are phone-gated.
        channels = client.get("/api/channels")
        gating = {c["name"]: c.get("gating") for c in channels["channels"]}
        assert all(g in ("direct", "phone") for g in gating.values()), gating
        for name in ("web", "cli", "generic"):
            assert gating.get(name) == "direct", gating
        for name in ("wechat", "qq", "telegram", "discord", "slack", "phone", "group"):
            assert gating.get(name) == "phone", gating

        # Queue one external message while the phone is on the desk.
        q = client.post("/api/ingress/qq", {
            "text": "QQ 上的私密内容 XYZ", "user_id": "u1", "sender": "小明", "channel": "r1",
        })
        assert q["ok"] is True and q["queued"] is True and q["gated"] == "phone"
        pmsg = q["message_id"]

        # Prompt's phone section is masked while not held: no content leak.
        ctx = client.post("/api/context", {"text": "现在几点了"})
        names = [s["name"] for s in ctx["sections"]]
        assert "phone" in names and SECTION_BASE_NAMES <= set(names)
        phone_sec = section_map(ctx)["phone"]
        phone_text = phone_sec["text"]
        assert phone_sec["chars"] == len(phone_text) and phone_sec["hash"]
        assert "QQ 上的私密内容 XYZ" not in phone_text
        assert "QQ 上的私密内容 XYZ" not in ctx["system"], (
            "pending inbox content must not leak into the prompt while the phone is on the desk"
        )
        assert any(tok in phone_text for tok in ("desk", "未拿", "手上")), phone_text[:300]
        # World section masks phone screen/unread while not held.
        world_text = section_text(ctx, "world")
        assert "unread=1" not in world_text and "screen=on" not in world_text

        # After taking the phone, the phone section exposes delivered messages.
        assert world_act(client, "take", "phone")["ok"] is True
        ctx2 = client.post("/api/context", {"text": "现在几点了"})
        phone_text2 = section_text(ctx2, "phone")
        assert "QQ 上的私密内容 XYZ" in phone_text2, "held phone should expose delivered messages"
        assert "手机上" in phone_text2 or "held" in phone_text2
        assert "QQ 上的私密内容 XYZ" in ctx2["system"]

        # Direct platform (generic) is not gated and triggers the AI immediately.
        direct = client.post("/api/ingress/generic", {
            "text": "直接对话", "user_id": "u2", "channel": "c2",
        })
        assert direct["ok"] is True
        assert direct.get("gated") == "direct"
        assert direct.get("queued") is False and direct.get("triggered") is True
        assert direct["speech"] and direct["reply"] == direct["speech"]
        assert "internal_notes" not in direct and "prompt" not in direct

        # /api/phone filters and /api/world.phone summary agree.
        delivered = client.get("/api/phone", params={"status": "delivered", "limit": 10})
        assert delivered["ok"] is True
        assert all(m["status"] == "delivered" for m in delivered["messages"])
        assert any(m["id"] == pmsg for m in delivered["messages"])
        assert client.get("/api/phone", params={"status": "pending"})["messages"] == []
        world = client.get("/api/world")
        assert world["phone"]["held"] is True
        assert world["phone"]["location"] == "held"
        assert world["phone"]["unanswered"] >= 1

    def test_phone_notification_kind_and_direct_aliases(self, server: GalaxyServer):
        client = server.client
        # External `kind:"notification"` is queued in the inbox and prefixed
        # differently when delivered; generic and /api/channels/generic stay direct.
        note = client.post("/api/ingress/bilibili", {
            "text": "你关注的 UP 主更新了", "user_id": "u3", "sender": "B站",
            "channel": "c3", "kind": "notification",
        })
        assert note["ok"] is True and note["queued"] is True and note["gated"] == "phone"
        inbox = client.get("/api/phone", params={"thread_id": note["thread_id"]})
        m = inbox["messages"][0]
        assert m["kind"] == "notification" and m["platform"] == "bilibili"
        assert m["status"] == "pending"
        # Direct alias /api/channels/generic behaves like /api/ingress/generic.
        alias = client.post("/api/channels/generic", {
            "text": "别名直接对话", "user_id": "u4", "channel": "c4",
        })
        assert alias["ok"] is True
        assert alias["platform"] == "generic"
        assert alias.get("gated") == "direct"
        assert alias["queued"] is False and alias["triggered"] is True
        assert alias["speech"] and alias["reply"] == alias["speech"]
        assert note["message_id"] != alias.get("message_id")
        # Take the phone -> the notification is delivered with a 通知 prefix.
        assert world_act(client, "take", "phone")["ok"] is True
        events = get_events(client, thread_id=note["thread_id"])
        um = [e for e in events if e["topic"] == "user_message"]
        assert len(um) == 1
        assert um[0]["payload"]["text"] == "[bilibili B站 通知] 你关注的 UP 主更新了"
        assert um[0]["payload"].get("source") == "phone"
        assert um[0]["payload"].get("external") is True
