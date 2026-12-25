"""Reusable helpers for the Galaxy Person Hub regression suite.

This module is intentionally independent of any test framework so it can be
used from pytest, ad-hoc scripts or a future live smoke test.  It provides:

* :func:`find_free_port` -- pick an unused loopback port (never hardcode ports);
* :func:`resolve_binary` -- locate the C++ ``galaxy_person`` binary
  (``GALAXY_PERSON_BIN`` or ``galaxy_plugin/build/galaxy_person[.exe]``) and
  fail loudly when it has not been built;
* :class:`GalaxyServer` -- start/stop the binary with an isolated temporary
  ``GALAXY_PLUGIN_HOME``, clean environment overrides and an optional
  ``GALAXY_MOCK_SCRIPT``; waits for ``/health`` and captures stdout/stderr;
* :class:`GalaxyClient` -- small HTTP/JSON + SSE client with auth-header
  support that returns helpful assertion messages;
* :class:`MockOpenAIServer` -- a threaded OpenAI-compatible HTTP server
  (``/v1/chat/completions`` + ``/v1/models``) usable as the *upstream* provider
  and/or the *local worker* endpoint (start two instances for both at once).
  It records every request and can return a contract object, a raw OpenAI
  response, a plain string, or a scripted error;
* :func:`write_mock_script` -- write a ``GALAXY_MOCK_SCRIPT`` JSON array;
* :class:`LocalWorkerResponder` -- a mock local-LLM responder that answers the
  Hub's local worker sub-tasks (L4 / memory extraction / validation /
  consolidation / sensitive / action summary) *and* optional local main
  generation, returning one JSON object that carries every documented key so
  it works regardless of which prompt template the Hub uses;
* :func:`parse_sse_lines` -- parse ``text/event-stream`` ``data:`` lines.

Everything binds to ``127.0.0.1`` and clears proxy environment variables for
the child process, so tests are deterministic on developer machines that have
HTTP proxies configured.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import socket
import subprocess
import tempfile
import threading
import time
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

import requests

REPO_ROOT = Path(__file__).resolve().parent.parent

#: All temp homes / mock-script files live inside the workspace: in the DSH
#: sandbox the native C++ executable is denied writes outside the workspace
#: (``C:\Users\...\Temp`` and ``~/.galaxy-person`` fail with "access denied"),
#: while workspace paths work.  A run leaves at most an empty ``tests/.tmp``.
TMP_ROOT = REPO_ROOT / "tests" / ".tmp"


def _make_temp_dir(prefix: str) -> Path:
    """Create a unique temp directory under ``tests/.tmp`` (workspace-local)."""
    TMP_ROOT.mkdir(parents=True, exist_ok=True)
    return Path(tempfile.mkdtemp(prefix=prefix, dir=TMP_ROOT))


#: Environment variables that must never leak from the developer shell into a
#: test server.  ``GALAXY_*`` controls the plugin; proxy variables can hijack
#: loopback traffic in the C++ HTTP client.
_SCRUB_ENV_PREFIXES = ("GALAXY_",)
_SCRUB_ENV_EXACT = {
    "HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "NO_PROXY",
    "http_proxy", "https_proxy", "all_proxy", "no_proxy",
}

_UNSET = object()


# ---------------------------------------------------------------------------
# Small utilities
# ---------------------------------------------------------------------------

class GalaxyBinaryMissing(RuntimeError):
    """Raised when the C++ binary has not been built / cannot be located."""


def find_free_port(host: str = "127.0.0.1") -> int:
    """Return a currently free TCP port on *host* (never a hardcoded port)."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind((host, 0))
        return int(sock.getsockname()[1])


def wait_until(predicate: Callable[[], Any], *, timeout: float = 10.0,
               interval: float = 0.05, description: str = "condition") -> Any:
    """Poll *predicate* until it is truthy; raise ``TimeoutError`` otherwise."""
    deadline = time.monotonic() + timeout
    last_exc: Exception | None = None
    while time.monotonic() < deadline:
        try:
            value = predicate()
            if value:
                return value
        except Exception as exc:  # pragma: no cover - diagnostic helper
            last_exc = exc
        time.sleep(interval)
    detail = f" (last error: {type(last_exc).__name__}: {last_exc})" if last_exc else ""
    raise TimeoutError(f"timed out after {timeout:.1f}s waiting for {description}{detail}")


def resolve_binary(explicit: str | os.PathLike[str] | None = None) -> Path:
    """Locate ``galaxy_person(.exe)`` or raise :class:`GalaxyBinaryMissing`.

    Resolution order: *explicit* argument, ``GALAXY_PERSON_BIN`` env var, then
    ``galaxy_plugin/build/`` (plus Release/Debug subdirectories).  The test
    suite deliberately fails loudly instead of silently skipping when the
    binary is missing: the lead builds it and expects a real run.
    """
    candidates: list[Path] = []
    if explicit:
        candidates.append(Path(explicit))
    env_bin = os.environ.get("GALAXY_PERSON_BIN")
    if env_bin:
        candidates.append(Path(env_bin))
    exe_names = ("galaxy_person.exe", "galaxy_person") if os.name == "nt" else ("galaxy_person", "galaxy_person.exe")
    build_dir = REPO_ROOT / "galaxy_plugin" / "build"
    for name in exe_names:
        candidates.append(build_dir / name)
        candidates.append(build_dir / "Release" / name)
        candidates.append(build_dir / "Debug" / name)
    for candidate in candidates:
        try:
            if candidate.is_file():
                return candidate.resolve()
        except OSError:
            continue
    tried = "\n  - ".join(str(c) for c in candidates)
    raise GalaxyBinaryMissing(
        "Galaxy Person C++ binary not found; the tests cannot run.\n"
        f"Build it first (expected: {build_dir / 'galaxy_person.exe'}) or set GALAXY_PERSON_BIN.\n"
        f"Tried:\n  - {tried}"
    )


def write_mock_script(path: str | os.PathLike[str], items: Sequence[Any]) -> Path:
    """Write a ``GALAXY_MOCK_SCRIPT`` JSON array (strings or contract objects)."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(list(items), ensure_ascii=False, indent=2), encoding="utf-8")
    return target


def _clean_base_env() -> dict[str, str]:
    env: dict[str, str] = {}
    for key, value in os.environ.items():
        if key in _SCRUB_ENV_EXACT:
            continue
        if any(key.startswith(prefix) for prefix in _SCRUB_ENV_PREFIXES):
            continue
        env[key] = value
    return env


def _content_text(content: Any) -> str:
    """Flatten OpenAI message content (string or ``[{type:text,text}]`` parts)."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for part in content:
            if isinstance(part, str):
                parts.append(part)
            elif isinstance(part, Mapping):
                if part.get("type") in (None, "text", "input_text", "output_text"):
                    text = part.get("text")
                    if isinstance(text, str):
                        parts.append(text)
        return "\n".join(parts)
    if isinstance(content, Mapping):
        text = content.get("text")
        return text if isinstance(text, str) else json.dumps(content, ensure_ascii=False)
    return str(content)


def messages_text(messages: Any) -> str:
    """Return all message text concatenated (for responder classification)."""
    if not isinstance(messages, list):
        return ""
    out: list[str] = []
    for message in messages:
        if isinstance(message, Mapping):
            role = str(message.get("role") or "")
            text = _content_text(message.get("content"))
            out.append(f"[{role}]\n{text}")
    return "\n\n".join(out)


def _response_usage(prompt_text: str, completion_text: str) -> dict[str, int]:
    prompt_tokens = max(1, len(prompt_text) // 4)
    completion_tokens = max(1, len(completion_text) // 4)
    return {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": prompt_tokens + completion_tokens,
    }


def openai_completion(content: str, *, model: str = "mock-model",
                      prompt_text: str = "", finish_reason: str = "stop",
                      completion_id: str | None = None,
                      created: int | None = None) -> dict[str, Any]:
    """Build a standard non-streaming OpenAI chat completion object."""
    now = int(time.time()) if created is None else created
    cid = completion_id or f"chatcmpl-mock-{int(time.time() * 1000) % 1_000_000_000}"
    return {
        "id": cid,
        "object": "chat.completion",
        "created": now,
        "model": model,
        "choices": [{
            "index": 0,
            "message": {"role": "assistant", "content": content},
            "finish_reason": finish_reason,
        }],
        "usage": _response_usage(prompt_text, content),
    }


# ---------------------------------------------------------------------------
# Mock OpenAI-compatible server
# ---------------------------------------------------------------------------

@dataclass
class MockResponse:
    """Explicit response for :class:`MockOpenAIServer`.

    Provide either ``json=`` (a JSON-serialisable body, sent verbatim) or
    ``text=`` (raw body).  ``delay`` lets a test simulate a slow provider.
    """

    status: int = 200
    json: Any = None
    text: str | None = None
    headers: dict[str, str] | None = None
    delay: float = 0.0


@dataclass
class RecordedRequest:
    """One request received by :class:`MockOpenAIServer`."""

    method: str
    path: str
    headers: dict[str, str]
    body: Any
    raw_body: str
    received_at: float
    response_status: int | None = None

    def header(self, name: str, default: str | None = None) -> str | None:
        """Case-insensitive header lookup."""
        wanted = name.lower()
        for key, value in self.headers.items():
            if key.lower() == wanted:
                return value
        return default

    @property
    def authorization(self) -> str | None:
        return self.header("Authorization")

    @property
    def model(self) -> str | None:
        if isinstance(self.body, Mapping):
            value = self.body.get("model")
            return str(value) if value is not None else None
        return None

    @property
    def messages(self) -> list[Any]:
        if isinstance(self.body, Mapping) and isinstance(self.body.get("messages"), list):
            return self.body["messages"]
        return []

    @property
    def prompt_text(self) -> str:
        return messages_text(self.messages)

    @property
    def user_text(self) -> str:
        """Concatenated content of ``user`` role messages."""
        parts = [
            _content_text(m.get("content"))
            for m in self.messages
            if isinstance(m, Mapping) and m.get("role") == "user"
        ]
        return "\n".join(parts)

    @property
    def system_text(self) -> str:
        """Concatenated content of ``system`` role messages."""
        parts = [
            _content_text(m.get("content"))
            for m in self.messages
            if isinstance(m, Mapping) and m.get("role") == "system"
        ]
        return "\n".join(parts)


ResponderResult = Any  # MockResponse | dict | str | None
Responder = Callable[[RecordedRequest], ResponderResult]


class _MockHTTPServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True


class MockOpenAIServer:
    """Threaded OpenAI-compatible mock server.

    Routing: ``POST .../chat/completions`` and ``GET .../models`` on any
    prefix (``/v1`` is included in :attr:`base_url`).  Every request is
    recorded in :attr:`requests`; responses are recorded in :attr:`responses`.

    A responder returns one of:

    * :class:`MockResponse` -- full control (status/raw body/delay);
    * ``dict`` -- if it has ``choices`` or ``error`` it is sent verbatim as a
      raw OpenAI JSON body; otherwise it is JSON-encoded and wrapped as the
      assistant ``content`` string (handy for ``GALAXY_MOCK_SCRIPT`` contracts
      and local-worker JSON payloads);
    * ``str`` -- wrapped as the assistant ``content`` string;
    * ``None`` -- falls back to :attr:`default_content`.

    A responder may also raise; the server then answers HTTP 500 with an
    OpenAI-shaped error (and still records the request).  Use :meth:`set_error`
    for an upstream-500 style failure, :meth:`enqueue` for one-shot responses
    consumed in order, or :meth:`respond_with` for a constant response.

    The same class doubles as the local-worker endpoint: pass
    ``responder=LocalWorkerResponder()`` and point ``GALAXY_LOCAL_BASE_URL`` at
    :attr:`base_url`.
    """

    def __init__(self, responder: Responder | None = None, *,
                 default_content: Any = None,
                 host: str = "127.0.0.1",
                 name: str = "mock-openai") -> None:
        self.name = name
        self.host = host
        self.responder: Responder | None = responder
        self.default_content = default_content
        self.queue: list[ResponderResult] = []
        self.requests: list[RecordedRequest] = []
        self.responses: list[MockResponse] = []
        self._lock = threading.RLock()
        self._saved_responder: Responder | None = None
        self._error_active = False
        self._httpd: _MockHTTPServer | None = None
        self._thread: threading.Thread | None = None
        self._started = False
        self.port: int | None = None
        self.root_url: str | None = None
        self.base_url: str | None = None

    # -- lifecycle ---------------------------------------------------------

    def start(self) -> "MockOpenAIServer":
        if self._started:
            return self
        mock = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"
            server_version = "GalaxyMockOpenAI/1.0"

            def log_message(self, fmt: str, *args: Any) -> None:  # noqa: A003
                return

            def _handle(self, method: str) -> None:
                raw_bytes = b""
                length_header = self.headers.get("Content-Length")
                try:
                    length = int(length_header) if length_header else 0
                except ValueError:
                    length = 0
                if length > 0:
                    raw_bytes = self.rfile.read(length)
                raw_text = raw_bytes.decode("utf-8", "replace")
                try:
                    body: Any = json.loads(raw_text) if raw_text.strip() else None
                except ValueError:
                    body = None
                record = RecordedRequest(
                    method=method,
                    path=self.path,
                    headers={k: v for k, v in self.headers.items()},
                    body=body,
                    raw_body=raw_text,
                    received_at=time.time(),
                )
                with mock._lock:
                    mock.requests.append(record)
                try:
                    response = mock._resolve(record)
                except Exception as exc:  # pragma: no cover - defensive
                    response = MockResponse(
                        status=500,
                        json={"error": {"message": f"mock responder raised {type(exc).__name__}: {exc}",
                                        "type": "server_error", "param": None, "code": None}},
                    )
                record.response_status = response.status
                with mock._lock:
                    mock.responses.append(response)
                mock._write_response(self, response)

            def do_POST(self) -> None:  # noqa: N802
                self._handle("POST")

            def do_GET(self) -> None:  # noqa: N802
                self._handle("GET")

            def do_OPTIONS(self) -> None:  # noqa: N802
                self.send_response(204)
                self.send_header("Content-Length", "0")
                self.send_header("Connection", "close")
                self.end_headers()
                self.close_connection = True

        self._httpd = _MockHTTPServer((self.host, 0), Handler)
        self.port = int(self._httpd.server_address[1])
        self.root_url = f"http://{self.host}:{self.port}"
        self.base_url = f"{self.root_url}/v1"
        self._thread = threading.Thread(target=self._httpd.serve_forever,
                                        kwargs={"poll_interval": 0.02},
                                        name=f"{self.name}-{self.port}", daemon=True)
        self._thread.start()
        self._started = True
        return self

    def stop(self) -> None:
        if not self._started:
            return
        httpd = self._httpd
        self._started = False
        if httpd is not None:
            try:
                httpd.shutdown()
            except Exception:
                pass
            try:
                httpd.server_close()
            except Exception:
                pass
        if self._thread is not None:
            self._thread.join(timeout=5)
        self._thread = None
        self._httpd = None

    def __enter__(self) -> "MockOpenAIServer":
        return self.start()

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.stop()

    # -- request handling --------------------------------------------------

    def _path_only(self, path: str) -> str:
        return path.split("?", 1)[0]

    def _resolve(self, record: RecordedRequest) -> MockResponse:
        path = self._path_only(record.path)
        if record.method == "GET" and path.rstrip("/").endswith("/models"):
            return MockResponse(json={
                "object": "list",
                "data": [{"id": "mock-model", "object": "model", "created": int(time.time()),
                          "owned_by": "mock"}],
            })
        if record.method != "POST" or not path.rstrip("/").endswith("/chat/completions"):
            return MockResponse(status=404, json={
                "error": {"message": f"mock server: no route for {record.method} {record.path}",
                          "type": "invalid_request_error", "param": None, "code": None},
            })

        item: ResponderResult = None
        responder = self.responder
        if responder is not None:
            item = responder(record)
        else:
            with self._lock:
                if self.queue:
                    item = self.queue.pop(0)
        if callable(item):
            item = item(record)
        if item is None:
            item = self._default_item(record)
        if isinstance(item, MockResponse):
            return item

        body = record.body if isinstance(record.body, Mapping) else {}
        model = str(body.get("model") or "mock-model")
        prompt_text = record.prompt_text

        if isinstance(item, Mapping):
            if "choices" in item or "error" in item:
                return MockResponse(json=dict(item))
            content = json.dumps(item, ensure_ascii=False)
        elif isinstance(item, str):
            content = item
        else:
            content = str(item)
        return MockResponse(json=openai_completion(content, model=model, prompt_text=prompt_text))

    def _default_item(self, record: RecordedRequest) -> Any:
        if self.default_content is not None:
            return self.default_content
        return {
            "speech": "Mock 上游回复：收到。",
            "actions": [],
            "memory_writes": [],
            "outbox": [],
            "state_updates": [],
            "citations": [],
            "internal_notes": "",
        }

    @staticmethod
    def _write_response(handler: BaseHTTPRequestHandler, response: MockResponse) -> None:
        if response.delay:
            time.sleep(response.delay)
        if response.json is not None and response.text is None:
            payload = json.dumps(response.json, ensure_ascii=False).encode("utf-8")
            content_type = "application/json; charset=utf-8"
        elif response.text is not None:
            payload = response.text.encode("utf-8")
            content_type = "text/plain; charset=utf-8"
        else:
            payload = b""
            content_type = "text/plain; charset=utf-8"
        extra_headers = dict(response.headers or {})
        if any(k.lower() == "content-type" for k in extra_headers):
            content_type = extra_headers.pop(next(k for k in extra_headers if k.lower() == "content-type"))
        try:
            handler.send_response(response.status)
            handler.send_header("Content-Type", content_type)
            handler.send_header("Content-Length", str(len(payload)))
            for key, value in extra_headers.items():
                handler.send_header(key, value)
            handler.send_header("Connection", "close")
            handler.end_headers()
            if payload:
                handler.wfile.write(payload)
        except (BrokenPipeError, ConnectionResetError):  # client went away
            pass
        handler.close_connection = True

    # -- test controls / inspection ---------------------------------------

    @property
    def last_request(self) -> RecordedRequest | None:
        with self._lock:
            return self.requests[-1] if self.requests else None

    def requests_for(self, path_part: str) -> list[RecordedRequest]:
        with self._lock:
            return [r for r in self.requests if path_part in r.path]

    def chat_requests(self) -> list[RecordedRequest]:
        return self.requests_for("/chat/completions")

    def request_count(self) -> int:
        with self._lock:
            return len(self.requests)

    def wait_for_requests(self, count: int, *, timeout: float = 10.0) -> list[RecordedRequest]:
        wait_until(lambda: self.request_count() >= count, timeout=timeout,
                   description=f"{self.name} to receive {count} request(s)")
        with self._lock:
            return list(self.requests)

    def enqueue(self, *items: ResponderResult) -> None:
        """Queue one-shot responses consumed in order before :attr:`responder`."""
        with self._lock:
            self.queue.extend(items)

    def set_responder(self, responder: Responder | None) -> None:
        self._error_active = False
        self._saved_responder = None
        self.responder = responder

    def respond_with(self, item: ResponderResult) -> None:
        """Always answer with *item* (dict/str/MockResponse/callable)."""
        self._error_active = False
        self._saved_responder = None
        self.responder = lambda _record: item  # noqa: E731

    def set_error(self, status: int = 500, message: str = "mock provider error") -> None:
        """Make every subsequent chat completion fail with HTTP *status*.

        The previous responder is remembered; :meth:`clear_error` restores it.
        """
        error_type = "invalid_request_error" if 400 <= status < 500 else "server_error"
        if not self._error_active:
            self._saved_responder = self.responder
            self._error_active = True

        def responder(_record: RecordedRequest) -> MockResponse:
            return MockResponse(status=status, json={
                "error": {"message": message, "type": error_type, "param": None, "code": None},
            })

        self.responder = responder

    def clear_error(self) -> None:
        """Undo :meth:`set_error`, restoring the responder that was active before."""
        if self._error_active:
            self.responder = self._saved_responder
            self._saved_responder = None
            self._error_active = False
        else:
            self.responder = None

    def reset(self) -> None:
        """Forget recorded requests/responses and the one-shot queue."""
        with self._lock:
            self.requests.clear()
            self.responses.clear()
            self.queue.clear()


# ---------------------------------------------------------------------------
# Local worker responder
# ---------------------------------------------------------------------------

def _classify_local_call(full_text: str) -> str:
    """Best-effort classification of a local-LLM prompt (for assertions only).

    The Hub's worker prompts contain literal ASCII markers (``L4``,
    ``extract_memory``, ``validate``, ``consolidate``, ``sensitive``,
    ``summarize_actions``); the main-generation prompt contains ``输出契约`` and
    ``internal_notes`` and none of those worker markers.  Worker markers are
    checked first because a validation prompt may embed the parsed output
    (which can itself contain ``internal_notes`` or an L4 section title).

    The returned payload always contains *every* documented key, so a
    misclassification never breaks the Hub's parsing; classification is used
    for test diagnostics and assertions on which sub-tasks ran.
    """
    low = full_text.lower()
    # Exact ASCII worker markers first (a validate prompt may embed a parsed
    # contract that itself mentions internal_notes or an L4 section title).
    if "summarize_actions" in low:
        return "summarize_actions"
    if "extract_memory" in low:
        return "extract_memory"
    if "consolidate" in low:
        return "consolidate"
    if "validate" in low:
        return "validate"
    if "sensitive" in low:
        return "sensitive"
    # Main generation: full output contract present.
    if "internal_notes" in low or "输出契约" in full_text or "output_contract" in low:
        return "main"
    if ("speech" in low and "citations" in low and "memory_writes" in low):
        return "main"
    # Chinese fallbacks (when prompt templates differ from the documented markers).
    if "摘要" in full_text or "summarize" in low:
        return "summarize_actions"
    if "抽取" in full_text or "extract" in low:
        return "extract_memory"
    if "巩固" in full_text:
        return "consolidate"
    if "校验" in full_text:
        return "validate"
    if "敏感" in full_text:
        return "sensitive"
    if "候选" in full_text or "candidates" in low or re.search(r"\bl4\b", low):
        return "l4"
    if "issues" in low or "检查" in full_text:
        return "validate"
    if "总结" in full_text or "summary" in low:
        return "consolidate"
    if "items" in low or "gist" in low or "记忆" in full_text:
        return "extract_memory"
    if "galaxy v0.1" in low and ("speech" in low or "输出" in full_text):
        return "main"
    return "unknown"


class LocalWorkerResponder:
    """Mock local LLM that can serve worker sub-tasks and main generation.

    The local endpoint is an OpenAI-compatible server.  The Hub calls it for
    worker sub-tasks (L4 brief, memory extraction, validation, consolidation,
    sensitive check, action summary) and optionally for main generation
    (``provider=local`` / auto when upstream is absent).  This responder
    inspects the prompt to tell those apart and replies with:

    * a full output-contract object for main generation (``internal_notes`` /
      ``输出契约`` / the contract keys are present);
    * one JSON object containing *all* documented worker keys
      (``candidates``, ``summary``, ``items``, ``ok``, ``issues``,
      ``checked``, ``sensitive``, ``reason``) for worker sub-tasks.  The Hub
      reads whichever keys its prompt asks for, so the mock stays robust to
      exact prompt wording.

    Attributes can be tweaked per test (e.g. ``main_speech``, ``memory_gist``,
    ``sensitive_terms``).  :attr:`calls` records the classification of each
    prompt received.
    """

    def __init__(self, *,
                 main_speech: str = "本地模型回复：收到，我在。",
                 main_internal_notes: str = "本地模型内部备注",
                 main_actions: Sequence[Mapping[str, Any]] | None = None,
                 main_memory_writes: Sequence[Mapping[str, Any]] | None = None,
                 candidate_text: str = "本地 L4 候选：先确认用户此刻最在意的事",
                 memory_gist: str = "本地抽取记忆：用户喜欢喝乌龙茶",
                 memory_cues: Sequence[str] | None = None,
                 summary: str = "本地总结：用户在测试本地 Worker",
                 sensitive_terms: Sequence[str] = ("密码", "token", "api_key", "api key",
                                                   "身份证", "secret", "hunter2")) -> None:
        self.main_speech = main_speech
        self.main_internal_notes = main_internal_notes
        self.main_actions = list(main_actions or [])
        self.main_memory_writes = list(main_memory_writes or [])
        self.candidate_text = candidate_text
        self.memory_gist = memory_gist
        self.memory_cues = list(memory_cues or ["乌龙茶"])
        self.summary = summary
        self.sensitive_terms = tuple(sensitive_terms)
        self.calls: list[str] = []
        self._lock = threading.Lock()

    def _sensitive_subject(self, full_text: str) -> str:
        """Extract the text being classified from the sensitive-check prompt.

        The prompt template itself lists sensitive keywords (密码/token/secret…),
        so matching the whole prompt would flag everything.  The subject follows
        the last ``文本：`` marker; fall back to the last non-empty line.
        """
        for marker in ("文本：", "文本:"):
            idx = full_text.rfind(marker)
            if idx != -1:
                return full_text[idx + len(marker):]
        lines = [line for line in full_text.splitlines() if line.strip()]
        return lines[-1] if lines else full_text

    def _is_sensitive(self, full_text: str) -> bool:
        low = self._sensitive_subject(full_text).lower()
        return any(term.lower() in low for term in self.sensitive_terms)

    def __call__(self, record: RecordedRequest) -> dict[str, Any]:
        full_text = record.prompt_text
        kind = _classify_local_call(full_text)
        with self._lock:
            self.calls.append(kind)
        if kind == "main":
            return {
                "speech": self.main_speech,
                "actions": list(self.main_actions),
                "memory_writes": list(self.main_memory_writes),
                "outbox": [],
                "state_updates": [],
                "citations": [],
                "internal_notes": self.main_internal_notes,
            }
        sensitive = self._is_sensitive(full_text)
        return {
            # L4 shape
            "candidates": [{
                "text": self.candidate_text,
                "kind": "local",
                "source": "local_worker",
                "confidence": 0.92,
            }],
            # extraction / consolidation shapes
            "items": [{
                "kind": "episode",
                "type": "episode",
                "gist": self.memory_gist,
                "detail": "",
                "cues": list(self.memory_cues),
                "source": "local_worker",
                "epistemic": "user_said",
            }],
            "summary": self.summary,
            # validation shape
            "ok": True,
            "issues": [],
            "checked": 1,
            # sensitive shape
            "sensitive": sensitive,
            "reason": "检测到敏感内容" if sensitive else "",
            # convenience for summarize_actions / free-form prompts
            "reply": self.summary,
        }


# ---------------------------------------------------------------------------
# HTTP client for the Galaxy Hub
# ---------------------------------------------------------------------------

class HttpResponse:
    """Thin wrapper around ``requests.Response`` with a lenient ``json``."""

    def __init__(self, response: requests.Response) -> None:
        self._response = response
        self.status: int = int(response.status_code)
        self.headers: dict[str, str] = dict(response.headers)
        self.text: str = response.text
        self.content: bytes = response.content
        self.url: str = response.url

    @property
    def ok(self) -> bool:
        return 200 <= self.status < 300

    @property
    def content_type(self) -> str:
        for key, value in self.headers.items():
            if key.lower() == "content-type":
                return value
        return ""

    @property
    def json(self) -> Any:
        try:
            return json.loads(self.text)
        except ValueError as exc:
            raise AssertionError(
                f"Expected JSON from {self.url} (HTTP {self.status}, "
                f"Content-Type={self.content_type!r}) but body was not JSON:\n"
                f"{self.text[:1500]}"
            ) from exc

    def json_or_none(self) -> Any:
        try:
            return json.loads(self.text)
        except ValueError:
            return None

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return f"<HttpResponse {self.status} {self.url} {self.text[:160]!r}>"


@dataclass
class SseResult:
    """Parsed result of an SSE request."""

    status: int
    headers: dict[str, str]
    lines: list[str]
    chunks: list[dict[str, Any]]
    done: bool
    body_text: str = ""
    error: str | None = None

    @property
    def content_type(self) -> str:
        for key, value in self.headers.items():
            if key.lower() == "content-type":
                return value
        return ""


def parse_sse_lines(lines: Iterable[str]) -> tuple[list[dict[str, Any]], bool]:
    """Parse ``data:`` lines from an SSE stream.

    Returns ``(chunks, done)`` where *done* is True when ``data: [DONE]`` was
    seen.  Non-JSON data lines are ignored (the raw lines remain available on
    :class:`SseResult`).
    """
    chunks: list[dict[str, Any]] = []
    done = False
    for raw in lines:
        line = raw.strip()
        if not line or line.startswith(":") or line.startswith("event:"):
            continue
        if not line.startswith("data:"):
            continue
        data = line[len("data:"):].strip()
        if data == "[DONE]":
            done = True
            continue
        try:
            parsed = json.loads(data)
        except ValueError:
            continue
        if isinstance(parsed, dict):
            chunks.append(parsed)
    return chunks, done


class GalaxyClient:
    """JSON/HTTP client for a running :class:`GalaxyServer`.

    ``api_key`` is sent as ``X-Galaxy-Key`` on every request.  Pass
    ``bearer=True`` (or explicit ``headers=``) to exercise the Bearer variant.
    The session ignores ambient proxy settings so loopback traffic is direct.
    """

    def __init__(self, base_url: str, api_key: str | None = None, *,
                 timeout: float = 30.0) -> None:
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key or None
        self.timeout = timeout
        self.session = requests.Session()
        self.session.trust_env = False

    # -- plumbing ----------------------------------------------------------

    def _url(self, path: str) -> str:
        if path.startswith("http://") or path.startswith("https://"):
            return path
        if not path.startswith("/"):
            path = "/" + path
        return self.base_url + path

    def _headers(self, headers: Mapping[str, str] | None = None,
                 api_key: Any = _UNSET, bearer: bool = False) -> dict[str, str]:
        merged: dict[str, str] = {"Accept": "*/*"}
        key = self.api_key if api_key is _UNSET else api_key
        if key:
            if bearer:
                merged["Authorization"] = f"Bearer {key}"
            else:
                merged["X-Galaxy-Key"] = key
        if headers:
            for k, v in headers.items():
                # allow callers to override/remove auth headers explicitly
                for existing in [h for h in merged if h.lower() == k.lower()]:
                    merged.pop(existing, None)
                merged[k] = v
        return merged

    def request(self, method: str, path: str, *, json: Any = None,
                params: Mapping[str, Any] | None = None,
                headers: Mapping[str, str] | None = None,
                api_key: Any = _UNSET, bearer: bool = False,
                timeout: float | None = None,
                data: Any = None) -> HttpResponse:
        method = method.upper()
        url = self._url(path)
        hdrs = self._headers(headers, api_key=api_key, bearer=bearer)
        if json is not None and "Content-Type" not in hdrs:
            hdrs["Content-Type"] = "application/json"
        response = self.session.request(
            method, url, json=json, params=params, headers=hdrs,
            data=data, timeout=timeout or self.timeout,
        )
        return HttpResponse(response)

    def _expect(self, response: HttpResponse, expect: int | tuple[int, ...] | None,
                label: str) -> Any:
        expected = (200,) if expect is None else ((expect,) if isinstance(expect, int) else tuple(expect))
        if response.status not in expected:
            body = response.text[:2500]
            raise AssertionError(
                f"{label}: expected HTTP {expected}, got {response.status}\n"
                f"URL: {response.url}\nBody: {body}"
            )
        parsed = response.json_or_none()
        if parsed is None:
            raise AssertionError(
                f"{label}: expected JSON body, got Content-Type={response.content_type!r}\n"
                f"Body: {response.text[:1500]}"
            )
        return parsed

    # -- convenience verbs -------------------------------------------------

    def get(self, path: str, params: Mapping[str, Any] | None = None, *,
            expect: int | tuple[int, ...] = 200, **kwargs: Any) -> Any:
        response = self.request("GET", path, params=params, **kwargs)
        return self._expect(response, expect, f"GET {path}")

    def get_response(self, path: str, params: Mapping[str, Any] | None = None,
                     **kwargs: Any) -> HttpResponse:
        return self.request("GET", path, params=params, **kwargs)

    def post(self, path: str, json: Any = None, *, expect: int | tuple[int, ...] = 200,
             **kwargs: Any) -> Any:
        response = self.request("POST", path, json=json, **kwargs)
        return self._expect(response, expect, f"POST {path}")

    def post_response(self, path: str, json: Any = None, **kwargs: Any) -> HttpResponse:
        return self.request("POST", path, json=json, **kwargs)

    # Human/admin gesture header required by core-persona mutations (confirm
    # approve / rollback / confirmed core update / confirmed promote-role).
    def admin_post(self, path: str, json: Any = None, *, expect: int | tuple[int, ...] = 200,
                   **kwargs: Any) -> Any:
        headers = dict(kwargs.pop("headers", None) or {})
        headers["X-Galaxy-Admin"] = "1"
        return self.post(path, json, expect=expect, headers=headers, **kwargs)

    def admin_post_response(self, path: str, json: Any = None, **kwargs: Any) -> HttpResponse:
        headers = dict(kwargs.pop("headers", None) or {})
        headers["X-Galaxy-Admin"] = "1"
        return self.post_response(path, json, headers=headers, **kwargs)

    def delete(self, path: str, *, expect: int | tuple[int, ...] = 200,
               **kwargs: Any) -> Any:
        response = self.request("DELETE", path, **kwargs)
        return self._expect(response, expect, f"DELETE {path}")

    def delete_response(self, path: str, **kwargs: Any) -> HttpResponse:
        return self.request("DELETE", path, **kwargs)

    def sse(self, path: str, json: Any = None, *, headers: Mapping[str, str] | None = None,
            timeout: float = 30.0) -> SseResult:
        """POST to *path* and consume an SSE response without hanging.

        Stops at ``data: [DONE]`` (or after *timeout* seconds) even if the
        server keeps the connection open.
        """
        hdrs = self._headers(headers)
        hdrs.setdefault("Accept", "text/event-stream")
        hdrs.setdefault("Content-Type", "application/json")
        response = self.session.post(self._url(path), json=json, headers=hdrs,
                                     stream=True, timeout=(5.0, timeout))
        status = int(response.status_code)
        resp_headers = dict(response.headers)
        if status != 200:
            text = response.text
            response.close()
            return SseResult(status=status, headers=resp_headers, lines=[], chunks=[],
                             done=False, body_text=text, error=text[:1500])
        lines: list[str] = []
        deadline = time.monotonic() + timeout
        try:
            for raw in response.iter_lines(decode_unicode=True):
                if raw is None:
                    continue
                line = raw.strip()
                if line:
                    lines.append(line)
                if line == "data: [DONE]":
                    break
                if time.monotonic() > deadline:
                    break
        finally:
            response.close()
        chunks, done = parse_sse_lines(lines)
        return SseResult(status=status, headers=resp_headers, lines=lines,
                         chunks=chunks, done=done)


# ---------------------------------------------------------------------------
# Galaxy server process manager
# ---------------------------------------------------------------------------

class GalaxyServer:
    """Start the C++ ``galaxy_person`` binary on a free loopback port.

    Always launches with an isolated ``GALAXY_PLUGIN_HOME`` (a fresh temp
    directory unless *home* is given), scrubbed ``GALAXY_*``/proxy
    environment, explicit ``--home/--host/--port`` arguments, and records
    stdout+stderr to ``<home>/server.log``.  :meth:`start` waits for
    ``GET /health`` -> ``{"ok": true}``.
    """

    def __init__(self, *, binary: str | os.PathLike[str] | None = None,
                 home: str | os.PathLike[str] | None = None,
                 port: int | None = None,
                 env: Mapping[str, Any] | None = None,
                 args: Sequence[str] | None = None,
                 cwd: str | os.PathLike[str] | None = None,
                 name: str = "galaxy",
                 startup_timeout: float = 25.0,
                 cleanup_home: bool = True) -> None:
        self.binary = resolve_binary(binary)
        self.name = name
        self._owns_home = home is None
        self.home = Path(home).resolve() if home is not None else _make_temp_dir(f"galaxy_{name}_")
        self.port = int(port) if port else find_free_port()
        self.extra_env = {str(k): str(v) for k, v in (env or {}).items()}
        self.args = [str(a) for a in (args or [])]
        self.cwd = Path(cwd).resolve() if cwd is not None else REPO_ROOT
        self.startup_timeout = startup_timeout
        self.cleanup_home = cleanup_home
        self.api_key: str = self.extra_env.get("GALAXY_PLUGIN_API_KEY", "")
        self.proc: subprocess.Popen[bytes] | None = None
        self.log_path: Path = self.home / "server.log"
        self._log_file: Any = None
        self._client: GalaxyClient | None = None
        self._health_session = requests.Session()
        self._health_session.trust_env = False
        self.command: list[str] | None = None

    # -- properties --------------------------------------------------------

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    @property
    def client(self) -> GalaxyClient:
        if self._client is None:
            self._client = GalaxyClient(self.base_url, api_key=self.api_key or None)
        return self._client

    def client_without_key(self) -> GalaxyClient:
        return GalaxyClient(self.base_url, api_key=None)

    def is_running(self) -> bool:
        return self.proc is not None and self.proc.poll() is None

    # -- lifecycle ---------------------------------------------------------

    def _build_env(self) -> dict[str, str]:
        env = _clean_base_env()
        env.update({
            "GALAXY_PLUGIN_HOME": str(self.home),
            "GALAXY_PLUGIN_HOST": "127.0.0.1",
            "GALAXY_PLUGIN_PORT": str(self.port),
            # Tests must stay hermetic: no outbound network weather fetch unless a
            # test explicitly enables it (e.g. against a local mock weather server).
            "GALAXY_WEATHER_ENABLED": "0",
        })
        env.update(self.extra_env)
        return env

    def start(self) -> "GalaxyServer":
        if self.proc is not None:
            raise RuntimeError("GalaxyServer already started")
        self.home.mkdir(parents=True, exist_ok=True)
        env = self._build_env()
        self.command = [
            str(self.binary),
            "--home", str(self.home),
            "--host", "127.0.0.1",
            "--port", str(self.port),
            *self.args,
        ]
        self._log_file = open(self.log_path, "wb")
        self.proc = subprocess.Popen(
            self.command,
            cwd=str(self.cwd),
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=self._log_file,
            stderr=subprocess.STDOUT,
        )
        deadline = time.monotonic() + self.startup_timeout
        last_status: Any = None
        while time.monotonic() < deadline:
            exit_code = self.proc.poll()
            if exit_code is not None:
                log = self.read_log()
                raise RuntimeError(
                    f"Galaxy server '{self.name}' exited early with code {exit_code}.\n"
                    f"Command: {self.command}\nHome: {self.home}\n--- server log ---\n{log[-5000:]}"
                )
            try:
                response = self._health_session.get(self.base_url + "/health", timeout=0.75)
                last_status = response.status_code
                if response.status_code == 200:
                    data = response.json()
                    if isinstance(data, dict) and data.get("ok") is True:
                        self._client = GalaxyClient(self.base_url, api_key=self.api_key or None)
                        return self
            except Exception as exc:  # server still booting
                last_status = f"{type(exc).__name__}: {exc}"
            time.sleep(0.05)
        log = self.read_log()
        self.stop()
        raise RuntimeError(
            f"Galaxy server '{self.name}' did not pass /health within {self.startup_timeout}s "
            f"(last={last_status!r}).\nCommand: {self.command}\n--- server log ---\n{log[-5000:]}"
        )

    def stop(self) -> None:
        proc = self.proc
        self.proc = None
        if proc is not None:
            if proc.poll() is None:
                try:
                    proc.terminate()
                except Exception:
                    pass
                try:
                    proc.wait(timeout=6)
                except subprocess.TimeoutExpired:
                    try:
                        proc.kill()
                    except Exception:
                        pass
                    try:
                        proc.wait(timeout=6)
                    except Exception:
                        pass
        if self._log_file is not None:
            try:
                self._log_file.close()
            except Exception:
                pass
            self._log_file = None
        if self.cleanup_home:
            shutil.rmtree(self.home, ignore_errors=True)

    def read_log(self) -> str:
        try:
            return self.log_path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            return ""

    def __enter__(self) -> "GalaxyServer":
        return self.start()

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.stop()


class ServerFactory:
    """Create isolated :class:`GalaxyServer` instances and clean them all up.

    Used as a session-scoped pytest fixture.  ``script=[...]`` writes a temp
    ``GALAXY_MOCK_SCRIPT`` JSON file and injects the env var automatically.
    """

    def __init__(self, binary: str | os.PathLike[str] | None = None) -> None:
        self.binary = resolve_binary(binary)
        self._servers: list[GalaxyServer] = []
        self._tempdirs: list[Path] = []
        self._lock = threading.RLock()

    def new_home(self, prefix: str = "galaxy_shared_") -> Path:
        """Create a temp home directory that survives until session cleanup.

        Use with ``make_server(home=...)`` to restart a server against the same
        SQLite database (e.g. to seed a memory id and then run a scripted chat
        that cites it).
        """
        directory = _make_temp_dir(prefix)
        with self._lock:
            self._tempdirs.append(directory)
        return directory

    def __call__(self, *, env: Mapping[str, Any] | None = None,
                 script: Sequence[Any] | None = None,
                 name: str | None = None,
                 home: str | os.PathLike[str] | None = None,
                 cleanup_home: bool | None = None,
                 startup_timeout: float = 25.0) -> GalaxyServer:
        merged_env = dict(env or {})
        if script is not None:
            script_dir = _make_temp_dir("galaxy_script_")
            with self._lock:
                self._tempdirs.append(script_dir)
            script_path = write_mock_script(script_dir / "mock_script.json", script)
            merged_env["GALAXY_MOCK_SCRIPT"] = str(script_path)
        if cleanup_home is None:
            cleanup_home = home is None
        index = len(self._servers) + 1
        server = GalaxyServer(
            binary=self.binary,
            home=home,
            env=merged_env,
            name=name or f"s{index}",
            cleanup_home=cleanup_home,
            startup_timeout=startup_timeout,
        )
        with self._lock:
            self._servers.append(server)
        try:
            server.start()
        except Exception:
            server.stop()
            raise
        return server

    def close(self) -> None:
        with self._lock:
            servers = list(self._servers)
            self._servers.clear()
            dirs = list(self._tempdirs)
            self._tempdirs.clear()
        for server in reversed(servers):
            try:
                server.stop()
            except Exception:
                pass
        for directory in dirs:
            shutil.rmtree(directory, ignore_errors=True)
        try:
            TMP_ROOT.rmdir()  # only succeeds when empty; keeps the workspace clean
        except OSError:
            pass


__all__ = [
    "REPO_ROOT",
    "GalaxyBinaryMissing",
    "find_free_port",
    "wait_until",
    "resolve_binary",
    "write_mock_script",
    "messages_text",
    "openai_completion",
    "MockResponse",
    "RecordedRequest",
    "MockOpenAIServer",
    "LocalWorkerResponder",
    "HttpResponse",
    "SseResult",
    "parse_sse_lines",
    "GalaxyClient",
    "GalaxyServer",
    "ServerFactory",
]
