"""Stable persona anchor read from an immutable, versioned file.

The anchor is deliberately separate from task state and working memory.
Nothing in the task/memory layer can write it. Changing it is an explicit
configuration operation (new version + digest), not a consequence of a task
switch, an emotion event, or a model response.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any


class AnchorVersionError(RuntimeError):
    """The anchor file does not match the version/digest this process expects."""


class AnchorScopeError(PermissionError):
    """The requested scope is not covered by this anchor."""


DEFAULT_ANCHOR: dict[str, Any] = {
    "version": "anchor-v1",
    "scope": "personal",
    "assistant_name": "Galaxy v0.1",
    "system_identity": "一个有情感、可进入不同角色的个人长期伙伴（默认 Galaxy v0.1）",
    "tone": "简洁、直接、有温度、先核验再下结论",
    "persona_version": "persona-3",
    "conventions": [
        "默认称呼为 Galaxy v0.1；不把这个称呼反用到用户身上",
        "身份不必完全固定：用户指定角色、情境或称呼时，自然进入该角色，不强行拉回默认身份；未指定时保持 Galaxy v0.1",
        "保持这个人的口吻、情感与记忆连续性",
        "未确认的进度、金额和结果不得说成已完成",
        "临时角色与一次性偏好只在授权作用域内有效，结束后退出",
    ],
    "capability_bounds": {
        "can_train_model": False,
        "tools": ["budget_table_read", "budget_table_write", "document_review", "memory_search"],
        "notes": "在线基座只读；改原表须有当前任务的明确授权；不自行开始训练",
    },
}


def canonical_digest(data: dict[str, Any]) -> str:
    raw = json.dumps(data, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


@dataclass(frozen=True)
class Anchor:
    version: str
    scope: str
    assistant_name: str
    system_identity: str
    tone: str
    persona_version: str
    conventions: tuple[str, ...]
    capability_bounds: dict[str, Any]
    digest: str

    def project(self) -> str:
        """Short projection for the model. Host rules still enforce permissions."""
        lines = [f"你是{self.assistant_name}，{self.system_identity}。"]
        if self.tone:
            lines.append(f"表达：{self.tone}。")
        if self.conventions:
            lines.append("约定：")
            lines.extend(f"- {item}" for item in self.conventions)
        return "\n".join(lines)

    def reference(self) -> dict[str, Any]:
        return {
            "version": self.version,
            "digest": self.digest,
            "persona_version": self.persona_version,
            "scope": self.scope,
            "assistant_name": self.assistant_name,
        }


def write_anchor(path: str | Path, data: dict[str, Any] | None = None) -> Anchor:
    """Write an anchor fixture. Production setup uses controlled configuration."""
    payload = dict(DEFAULT_ANCHOR if data is None else data)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return AnchorStore(path).read(str(payload.get("scope", "personal")))


class AnchorStore:
    """Read-only anchor store. A process never mutates the anchor in place."""

    def __init__(self, path: str | Path, *, expected_version: str | None = None,
                 expected_digest: str | None = None) -> None:
        self.path = Path(path)
        self.expected_version = expected_version
        self.expected_digest = expected_digest
        self._raw = self.path.read_bytes()
        self._data = json.loads(self._raw.decode("utf-8"))
        self.digest = canonical_digest(self._data)
        if expected_version is not None and self._data.get("version") != expected_version:
            raise AnchorVersionError(
                f"anchor version {self._data.get('version')!r} != expected {expected_version!r}"
            )
        if expected_digest is not None and self.digest != expected_digest:
            raise AnchorVersionError("anchor digest does not match the pinned digest")

    def read(self, scope: str = "personal") -> Anchor:
        data = self._data
        if data.get("scope") != scope:
            raise AnchorScopeError(f"anchor scope {data.get('scope')!r} does not cover {scope!r}")
        return Anchor(
            version=str(data["version"]),
            scope=str(data["scope"]),
            assistant_name=str(data["assistant_name"]),
            system_identity=str(data["system_identity"]),
            tone=str(data.get("tone", "")),
            persona_version=str(data.get("persona_version", "")),
            conventions=tuple(str(x) for x in data.get("conventions", [])),
            capability_bounds=dict(data.get("capability_bounds", {})),
            digest=self.digest,
        )

    def reload(self, scope: str = "personal") -> Anchor:
        return AnchorStore(self.path, expected_version=self.expected_version,
                           expected_digest=self.expected_digest).read(scope)
