"""General patchy memory (gist/detail patches) for the personal AI prototype.

This module implements the interface described in EMOTION_CORE_DESIGN.md §5.1:

- memory is stored as linked patches (episode / claim / detail / concept /
  procedure / relation) at multiple resolutions;
- working memory is *not* a separate store: an ActivationView is a transient
  subset of patches selected for the current goal/cues;
- recall is gist-first, detail-on-demand; details can be fully retained and
  expanded only when needed, with source references preserved;
- consolidation creates gist/concept patches linked to their episodes, and
  deletion propagates through derived patches (no resurrection from summaries);
- self-test / rehearsal ("背书") works against the patch store and can export
  verified prompt/response pairs for later offline adapter training. It never
  changes model weights itself.
"""

from __future__ import annotations

import json
import re
import sqlite3
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable

from .memory import iso, parse_iso, utcnow

PATCH_TYPES = {"episode", "claim", "detail", "concept", "procedure", "relation"}
ACTIVE = "active"
DELETED = "deleted"

_SCHEMA = """
CREATE TABLE IF NOT EXISTS patches (
    patch_id TEXT PRIMARY KEY,
    scope TEXT NOT NULL,
    type TEXT NOT NULL,
    gist TEXT NOT NULL DEFAULT '',
    content TEXT NOT NULL DEFAULT '',
    cues TEXT NOT NULL DEFAULT '[]',
    entities TEXT NOT NULL DEFAULT '[]',
    time_ref TEXT NOT NULL DEFAULT '',
    source_refs TEXT NOT NULL DEFAULT '[]',
    confidence REAL NOT NULL DEFAULT 1.0,
    salience REAL NOT NULL DEFAULT 0.0,
    strength REAL NOT NULL DEFAULT 1.0,
    valid_from TEXT,
    valid_until TEXT,
    status TEXT NOT NULL DEFAULT 'active',
    retention TEXT NOT NULL DEFAULT 'normal',
    metadata TEXT NOT NULL DEFAULT '{}',
    access_count INTEGER NOT NULL DEFAULT 0,
    last_accessed TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_patches_scope_status ON patches(scope, status);
CREATE TABLE IF NOT EXISTS patch_links (
    src TEXT NOT NULL,
    dst TEXT NOT NULL,
    relation TEXT NOT NULL,
    created_at TEXT NOT NULL,
    PRIMARY KEY (src, dst, relation)
);
CREATE TABLE IF NOT EXISTS recall_attempts (
    attempt_id INTEGER PRIMARY KEY AUTOINCREMENT,
    patch_id TEXT NOT NULL,
    response TEXT NOT NULL,
    score REAL NOT NULL,
    passed INTEGER NOT NULL,
    ts TEXT NOT NULL
);
"""


def _json_list(values: Iterable[Any] | None) -> str:
    return json.dumps(list(dict.fromkeys(str(v) for v in (values or []))), ensure_ascii=False)


def _json_obj(value: dict[str, Any] | None) -> str:
    return json.dumps(value or {}, ensure_ascii=False, separators=(",", ":"))


def _parse_list(raw: str) -> list[str]:
    try:
        data = json.loads(raw)
        return [str(x) for x in data] if isinstance(data, list) else []
    except Exception:
        return []


def _parse_obj(raw: str) -> dict[str, Any]:
    try:
        data = json.loads(raw)
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


@dataclass
class Patch:
    patch_id: str
    scope: str
    type: str
    gist: str = ""
    content: str = ""
    cues: list[str] = field(default_factory=list)
    entities: list[str] = field(default_factory=list)
    time_ref: str = ""
    source_refs: list[str] = field(default_factory=list)
    confidence: float = 1.0
    salience: float = 0.0
    strength: float = 1.0
    valid_from: str | None = None
    valid_until: str | None = None
    status: str = ACTIVE
    retention: str = "normal"
    metadata: dict[str, Any] = field(default_factory=dict)
    access_count: int = 0
    last_accessed: str | None = None
    created_at: str = ""
    updated_at: str = ""

    def text(self) -> str:
        return self.gist or self.content

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_row(cls, row: sqlite3.Row) -> "Patch":
        return cls(
            patch_id=str(row["patch_id"]), scope=str(row["scope"]), type=str(row["type"]),
            gist=str(row["gist"]), content=str(row["content"]),
            cues=_parse_list(row["cues"]), entities=_parse_list(row["entities"]),
            time_ref=str(row["time_ref"]), source_refs=_parse_list(row["source_refs"]),
            confidence=float(row["confidence"]), salience=float(row["salience"]),
            strength=float(row["strength"]), valid_from=row["valid_from"],
            valid_until=row["valid_until"], status=str(row["status"]),
            retention=str(row["retention"]), metadata=_parse_obj(row["metadata"]),
            access_count=int(row["access_count"]), last_accessed=row["last_accessed"],
            created_at=str(row["created_at"]), updated_at=str(row["updated_at"]),
        )


@dataclass
class PatchLink:
    src: str
    dst: str
    relation: str
    created_at: str


class PatchStore:
    """SQLite store for patches, directed links, and recall attempts."""

    def __init__(self, path: str | Path = ":memory:") -> None:
        self.path = Path(path) if str(path) != ":memory:" else path
        if self.path != ":memory:":
            Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(str(self.path), timeout=30)
        self.conn.row_factory = sqlite3.Row
        self.conn.executescript(_SCHEMA)
        self.conn.commit()

    def close(self) -> None:
        self.conn.close()

    def insert(self, patch: Patch) -> Patch:
        now = patch.updated_at or iso()
        self.conn.execute(
            "INSERT INTO patches(patch_id,scope,type,gist,content,cues,entities,time_ref,"
            "source_refs,confidence,salience,strength,valid_from,valid_until,status,retention,"
            "metadata,access_count,last_accessed,created_at,updated_at) "
            "VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (patch.patch_id, patch.scope, patch.type, patch.gist, patch.content,
             _json_list(patch.cues), _json_list(patch.entities), patch.time_ref,
             _json_list(patch.source_refs), patch.confidence, patch.salience, patch.strength,
             patch.valid_from, patch.valid_until, patch.status, patch.retention,
             _json_obj(patch.metadata), patch.access_count, patch.last_accessed,
             patch.created_at or now, now),
        )
        self.conn.commit()
        return patch

    def get(self, patch_id: str) -> Patch | None:
        row = self.conn.execute("SELECT * FROM patches WHERE patch_id=?", (patch_id,)).fetchone()
        return Patch.from_row(row) if row is not None else None

    def list(self, scope: str | None = None, *, include_deleted: bool = False) -> list[Patch]:
        sql = "SELECT * FROM patches WHERE 1=1"
        args: list[Any] = []
        if scope is not None:
            sql += " AND scope=?"
            args.append(scope)
        if not include_deleted:
            sql += " AND status='active'"
        sql += " ORDER BY created_at, patch_id"
        return [Patch.from_row(r) for r in self.conn.execute(sql, args)]

    def update(self, patch_id: str, **fields: Any) -> Patch | None:
        current = self.get(patch_id)
        if current is None:
            return None
        allowed = {"gist", "content", "cues", "entities", "time_ref", "source_refs", "confidence",
                   "salience", "strength", "valid_from", "valid_until", "status", "retention",
                   "metadata", "access_count", "last_accessed"}
        updates = {k: v for k, v in fields.items() if k in allowed}
        if not updates:
            return current
        now = iso()
        sets, args = [], []
        for key, value in updates.items():
            if key == "cues" or key == "entities" or key == "source_refs":
                value = _json_list(value)
            elif key == "metadata":
                value = _json_obj(value)
            sets.append(f"{key}=?")
            args.append(value)
        sets.append("updated_at=?")
        args.append(now)
        args.append(patch_id)
        self.conn.execute(f"UPDATE patches SET {', '.join(sets)} WHERE patch_id=?", args)
        self.conn.commit()
        return self.get(patch_id)

    def link(self, src: str, dst: str, relation: str, *, ts: str | None = None) -> PatchLink:
        created = ts or iso()
        self.conn.execute(
            "INSERT OR IGNORE INTO patch_links(src,dst,relation,created_at) VALUES(?,?,?,?)",
            (src, dst, relation, created),
        )
        self.conn.commit()
        return PatchLink(src=src, dst=dst, relation=relation, created_at=created)

    def links_from(self, patch_id: str) -> list[PatchLink]:
        rows = self.conn.execute("SELECT * FROM patch_links WHERE src=? ORDER BY relation,dst",
                                 (patch_id,)).fetchall()
        return [PatchLink(str(r["src"]), str(r["dst"]), str(r["relation"]), str(r["created_at"]))
                for r in rows]

    def links_to(self, patch_id: str) -> list[PatchLink]:
        rows = self.conn.execute("SELECT * FROM patch_links WHERE dst=? ORDER BY relation,src",
                                 (patch_id,)).fetchall()
        return [PatchLink(str(r["src"]), str(r["dst"]), str(r["relation"]), str(r["created_at"]))
                for r in rows]

    def log_attempt(self, patch_id: str, response: str, score: float, passed: bool, *,
                    ts: str | None = None) -> None:
        self.conn.execute(
            "INSERT INTO recall_attempts(patch_id,response,score,passed,ts) VALUES(?,?,?,?,?)",
            (patch_id, response, float(score), 1 if passed else 0, ts or iso()),
        )
        self.conn.commit()

    def attempts(self, patch_id: str | None = None) -> list[dict[str, Any]]:
        if patch_id is None:
            rows = self.conn.execute("SELECT * FROM recall_attempts ORDER BY attempt_id").fetchall()
        else:
            rows = self.conn.execute("SELECT * FROM recall_attempts WHERE patch_id=? ORDER BY attempt_id",
                                     (patch_id,)).fetchall()
        return [dict(r) for r in rows]


@dataclass
class ActivationView:
    """Transient working-set view: no separate working-memory store is created."""

    query: str
    scope: str
    patches: list[Patch]
    token_count: int = 0
    budget_tokens: int | None = None
    excluded_ids: list[str] = field(default_factory=list)
    detail_refs: dict[str, list[str]] = field(default_factory=dict)
    cue_set: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "query": self.query, "scope": self.scope,
            "patches": [p.to_dict() for p in self.patches],
            "token_count": self.token_count, "budget_tokens": self.budget_tokens,
            "excluded_ids": self.excluded_ids, "detail_refs": self.detail_refs,
            "cue_set": self.cue_set,
        }


def _norm(text: str) -> str:
    return re.sub(r"\s+", "", str(text or "")).lower()


class PatchMemory:
    """High-level patch memory interface: encode, activate, expand, reconstruct,
    consolidate, forget, and self-test/rehearse.

    It deliberately does not implement a separate working-memory manager: the
    returned ActivationView is just a selected subset of patches for the current
    goal/cues. Keeping it transient makes "forget/rebuild from external state"
    natural and avoids a second source of truth.
    """

    def __init__(self, store: PatchStore | None = None, *, tokenizer: Any | None = None) -> None:
        self.store = store or PatchStore()
        self.tokenizer = tokenizer

    # -- writing -----------------------------------------------------------

    def add_patch(self, *, scope: str, type: str, gist: str = "", content: str = "",
                  cues: Iterable[str] = (), entities: Iterable[str] = (),
                  time_ref: str = "", source_refs: Iterable[str] = (),
                  confidence: float = 1.0, salience: float = 0.0, strength: float = 1.0,
                  valid_from: str | None = None, valid_until: str | None = None,
                  retention: str = "normal", metadata: dict[str, Any] | None = None,
                  patch_id: str | None = None, now: str | datetime | None = None) -> Patch:
        if type not in PATCH_TYPES:
            raise ValueError(f"unknown patch type {type!r}")
        ts = iso(now)
        pid = patch_id or f"{type}_{uuid.uuid4().hex[:12]}"
        patch = Patch(
            patch_id=pid, scope=scope, type=type, gist=gist, content=content,
            cues=list(dict.fromkeys(str(c) for c in cues)),
            entities=list(dict.fromkeys(str(e) for e in entities)),
            time_ref=time_ref, source_refs=list(dict.fromkeys(str(s) for s in source_refs)),
            confidence=float(confidence), salience=float(salience), strength=float(strength),
            valid_from=valid_from, valid_until=valid_until, retention=retention,
            metadata=dict(metadata or {}), created_at=ts, updated_at=ts,
        )
        return self.store.insert(patch)

    def add_detail(self, *, scope: str, content: str, gist: str = "",
                   cues: Iterable[str] = (), source_refs: Iterable[str] = (),
                   parent_id: str | None = None, **kwargs: Any) -> Patch:
        patch = self.add_patch(scope=scope, type="detail", gist=gist or content, content=content,
                               cues=cues, source_refs=source_refs, **kwargs)
        if parent_id:
            self.store.link(parent_id, patch.patch_id, "has_detail")
        return patch

    def add_claim(self, *, scope: str, subject: str, predicate: str, value: str,
                  content: str = "", cues: Iterable[str] = (), source_refs: Iterable[str] = (),
                  parent_id: str | None = None, confidence: float = 0.9,
                  valid_until: str | None = None, patch_id: str | None = None,
                  **kwargs: Any) -> Patch:
        patch = self.add_patch(
            scope=scope, type="claim", gist=f"{subject}·{predicate} = {value}",
            content=value or content, cues=list(cues) + [subject, predicate, value],
            source_refs=source_refs, confidence=confidence, valid_until=valid_until,
            metadata={"subject": subject, "predicate": predicate, "value": value},
            patch_id=patch_id, **kwargs,
        )
        if parent_id:
            self.store.link(parent_id, patch.patch_id, "evidence")
        return patch

    def remember_episode(self, *, scope: str, gist: str,
                         details: Iterable[dict[str, Any] | str] = (),
                         cues: Iterable[str] = (), entities: Iterable[str] = (),
                         source_refs: Iterable[str] = (), time_ref: str = "",
                         theme: str | None = None, metadata: dict[str, Any] | None = None,
                         patch_id: str | None = None,
                         now: str | datetime | None = None) -> dict[str, Any]:
        """Write one episode as a gist patch plus linked detail patches.

        Details may be strings or dicts with gist/content/cues/source_refs.
        Only the episode gist is normally activated; details are expanded on demand.
        """
        meta = dict(metadata or {})
        if theme:
            meta["theme"] = theme
        episode = self.add_patch(
            scope=scope, type="episode", gist=gist, cues=cues, entities=entities,
            time_ref=time_ref, source_refs=source_refs, metadata=meta, patch_id=patch_id, now=now,
        )
        detail_ids: list[str] = []
        for item in details:
            if isinstance(item, str):
                item = {"content": item}
            entry = dict(item)
            detail = self.add_detail(
                scope=scope, content=str(entry.get("content", entry.get("gist", ""))),
                gist=str(entry.get("gist", "")), cues=entry.get("cues", cues),
                source_refs=entry.get("source_refs", source_refs), parent_id=episode.patch_id,
                metadata={k: v for k, v in entry.items() if k not in {"content", "gist", "cues", "source_refs"}},
                now=now,
            )
            detail_ids.append(detail.patch_id)
        return {"episode_id": episode.patch_id, "detail_ids": detail_ids}

    def link(self, src: str, dst: str, relation: str) -> None:
        self.store.link(src, dst, relation)

    def add_concept(self, *, scope: str, gist: str, episodes: Iterable[str] = (),
                    cues: Iterable[str] = (), source_refs: Iterable[str] = (),
                    theme: str | None = None, metadata: dict[str, Any] | None = None,
                    patch_id: str | None = None, now: str | datetime | None = None) -> Patch:
        meta = dict(metadata or {})
        if theme:
            meta["theme"] = theme
        concept = self.add_patch(scope=scope, type="concept", gist=gist, cues=cues,
                                 source_refs=source_refs, metadata=meta, patch_id=patch_id, now=now)
        for eid in episodes:
            self.store.link(concept.patch_id, eid, "derived_from")
        return concept

    # -- reading / activation ------------------------------------------------

    def _active(self, patch: Patch, scope: str, now: datetime) -> bool:
        if patch.scope != scope or patch.status != ACTIVE:
            return False
        if patch.valid_until and parse_iso(patch.valid_until) <= now:
            return False
        return True

    def _token_cost(self, patch: Patch) -> int:
        text = patch.gist or patch.content
        if self.tokenizer is not None:
            try:
                return max(1, len(self.tokenizer.encode(text, allow_special=False)) + 8)
            except Exception:
                pass
        return max(1, (len(text) + 1) // 2 + 8)

    def _score(self, patch: Patch, cues: list[str], goal: str) -> float:
        hay = _norm(" ".join([patch.gist, patch.content, " ".join(patch.cues),
                              " ".join(patch.entities), str(patch.metadata.get("theme", ""))]))
        score = 0.0
        for cue in cues:
            c = _norm(cue)
            if not c:
                continue
            if c in [_norm(x) for x in patch.cues] or c in [_norm(x) for x in patch.entities]:
                score += 4.0
            elif c in hay:
                score += 3.0
        g = _norm(goal)
        if g and len(g) >= 2:
            # Character-bigram overlap gives a small lexical hint for Chinese/English goals.
            grams = {g[i:i + 2] for i in range(len(g) - 1)}
            if grams:
                hit = sum(1 for x in grams if x in hay)
                score += 0.4 * hit
        base = {"episode": 0.4, "concept": 0.6, "claim": 0.5, "procedure": 0.5,
                "relation": 0.2, "detail": 0.0}.get(patch.type, 0.0)
        return score + base + 0.1 * patch.strength

    def activate(self, cues: Iterable[str] | str, *, scope: str = "personal", goal: str = "",
                 budget_tokens: int | None = None, max_patches: int = 8,
                 include_details: bool = False, now: str | datetime | None = None) -> ActivationView:
        """Select a small active subset of patches (gist-first, detail-on-demand)."""
        now_dt = parse_iso(iso(now)) or utcnow()
        cue_list = [str(c) for c in ([cues] if isinstance(cues, str) else cues)]
        query = " ".join(cue_list + ([goal] if goal else []))
        ranked: list[tuple[float, str, Patch]] = []
        cue_norms = [_norm(c) for c in cue_list if _norm(c)]
        query_norm = _norm(query)
        query_grams = {query_norm[i:i + 2] for i in range(len(query_norm) - 1)} if len(query_norm) >= 2 else set()
        for patch in self.store.list(scope=scope):
            if not self._active(patch, scope, now_dt):
                continue
            if patch.type == "detail" and not include_details:
                continue
            if query:
                hay = _norm(" ".join([patch.gist, patch.content, " ".join(patch.cues),
                                      " ".join(patch.entities), str(patch.metadata.get("theme", ""))]))
                matched = (any(c in hay for c in cue_norms) or any(g in hay for g in query_grams)
                           or (len(query_norm) == 1 and query_norm in hay))
                if not matched:
                    continue
            score = self._score(patch, cue_list, goal)
            if not query:
                score = 0.5 + 0.1 * patch.strength
            if score > 0.3:
                ranked.append((score, patch.patch_id, patch))
        ranked.sort(key=lambda x: (-x[0], x[1]))
        selected: list[Patch] = []
        used = 0
        excluded: list[str] = []
        half = budget_tokens // 2 if budget_tokens is not None else None
        for score, _, patch in ranked:
            cost = self._token_cost(patch)
            limit = budget_tokens
            if patch.type == "detail" and budget_tokens is not None:
                limit = half
            if len(selected) >= max_patches or (limit is not None and used + cost > limit):
                excluded.append(patch.patch_id)
                continue
            selected.append(patch)
            used += cost
        details = {p.patch_id: [d.patch_id for d in self._linked(p.patch_id, "has_detail", scope, now_dt)]
                   for p in selected}
        selection = ActivationView(query=query, scope=scope, patches=selected,
                                   token_count=used, budget_tokens=budget_tokens,
                                   excluded_ids=excluded, detail_refs=details, cue_set=cue_list)
        if selected:
            ts = iso(now_dt)
            for patch in selected:
                self.store.update(patch.patch_id, access_count=patch.access_count + 1,
                                  last_accessed=ts)
        return selection

    def _linked(self, patch_id: str, relation: str, scope: str | None = None,
                now: datetime | None = None) -> list[Patch]:
        out: list[Patch] = []
        for link in self.store.links_from(patch_id):
            if link.relation != relation:
                continue
            p = self.store.get(link.dst)
            if p is None:
                continue
            if scope is not None and p.scope != scope:
                continue
            if now is not None and not self._active(p, p.scope, now):
                continue
            out.append(p)
        return out

    def expand(self, patch_id: str, *, scope: str = "personal", budget_tokens: int | None = None,
               max_depth: int = 2, now: str | datetime | None = None) -> dict[str, Any]:
        """Expand a gist/claim to linked episodes/details within a token budget."""
        now_dt = parse_iso(iso(now)) or utcnow()
        start = self.store.get(patch_id)
        if start is None or not self._active(start, scope, now_dt):
            return {"start": patch_id, "patches": [], "token_count": 0,
                    "excluded_ids": [], "budget_tokens": budget_tokens}
        visited = {patch_id}
        queue: list[tuple[str, int]] = [(patch_id, 0)]
        found: list[tuple[int, Patch]] = []
        while queue:
            cur, depth = queue.pop(0)
            if depth >= max_depth:
                continue
            for link in self.store.links_from(cur):
                if link.relation not in ("has_detail", "evidence", "derived_from"):
                    continue
                nxt = self.store.get(link.dst)
                if nxt is None or nxt.patch_id in visited or not self._active(nxt, scope, now_dt):
                    continue
                visited.add(nxt.patch_id)
                found.append((depth + 1, nxt))
                queue.append((nxt.patch_id, depth + 1))
        found.sort(key=lambda x: (0 if x[1].type in ("detail", "claim") else 1, x[1].patch_id))
        selected: list[Patch] = []
        used = 0
        excluded: list[str] = []
        for _, patch in found:
            cost = self._token_cost(patch)
            if budget_tokens is not None and used + cost > budget_tokens:
                excluded.append(patch.patch_id)
                continue
            selected.append(patch)
            used += cost
        ts = iso(now_dt)
        for p in selected:
            self.store.update(p.patch_id, access_count=p.access_count + 1, last_accessed=ts)
        return {"start": patch_id, "patches": selected, "token_count": used,
                "excluded_ids": excluded, "budget_tokens": budget_tokens}

    def _detail_refs_for(self, patch: Patch, scope: str) -> list[Patch]:
        """Direct detail/claim children of a gist patch (concept -> episodes -> details)."""
        roots = [patch]
        if patch.type == "concept":
            roots = self._linked(patch.patch_id, "derived_from", scope) + [patch]
        out: list[Patch] = []
        seen: set[str] = set()
        for root in roots:
            for child in (self._linked(root.patch_id, "has_detail", scope)
                          + self._linked(root.patch_id, "evidence", scope)):
                if child.patch_id not in seen and child.patch_id != patch.patch_id:
                    seen.add(child.patch_id)
                    out.append(child)
        return out

    def detect_conflicts(self, scope: str = "personal", *,
                         now: str | datetime | None = None) -> list[dict[str, Any]]:
        now_dt = parse_iso(iso(now)) or utcnow()
        grouped: dict[tuple[str, str], list[Patch]] = {}
        for p in self.store.list(scope=scope):
            if p.type != "claim" or not self._active(p, scope, now_dt):
                continue
            subj = str(p.metadata.get("subject", ""))
            pred = str(p.metadata.get("predicate", ""))
            if subj and pred:
                grouped.setdefault((subj, pred), []).append(p)
        conflicts: list[dict[str, Any]] = []
        for (subj, pred), items in sorted(grouped.items()):
            values = {str(x.metadata.get("value", x.content)) for x in items}
            if len(values) > 1:
                conflicts.append({
                    "subject": subj, "predicate": pred,
                    "values": sorted(values), "patch_ids": [x.patch_id for x in items],
                })
        return conflicts

    def reconstruct(self, query: str, *, scope: str = "personal", include_details: bool = False,
                    budget_tokens: int | None = None, max_patches: int = 4,
                    now: str | datetime | None = None) -> dict[str, Any]:
        """Reconstruct an answer from gist/claims; details only on demand.

        Every item is labeled as retrieved_fact / retrieved_detail / gist; the
        function never invents a value for a missing gap. Conflicting claims are
        returned together with a conflict list, not silently merged.
        """
        view = self.activate(query, scope=scope, budget_tokens=budget_tokens,
                             max_patches=max_patches, include_details=False, now=now)
        selected: list[Patch] = list(view.patches)
        detail_refs: list[dict[str, Any]] = []
        detail_patches: list[Patch] = []
        for p in list(selected):
            for c in self._detail_refs_for(p, scope):
                detail_refs.append({"patch_id": c.patch_id, "type": c.type,
                                    "gist": c.gist, "parent_id": p.patch_id})
        if include_details:
            seen = {p.patch_id for p in selected}
            for p in view.patches:
                exp = self.expand(p.patch_id, scope=scope, budget_tokens=None, now=now)
                for child in exp["patches"]:
                    if child.patch_id not in seen:
                        seen.add(child.patch_id)
                        detail_patches.append(child)
        items: list[dict[str, Any]] = []
        for p in selected + detail_patches:
            if p.type == "claim":
                value = str(p.metadata.get("value", p.content or p.gist))
                label = "retrieved_fact" if p.source_refs else "unverified"
                text = value
            elif p.type == "detail":
                label, text = "retrieved_detail", p.content or p.gist
            elif p.type == "episode":
                label, text = "gist", p.gist
            elif p.type == "concept":
                label, text = "gist", p.gist
            else:
                label, text = "retrieved_fact", p.gist or p.content
            items.append({"patch_id": p.patch_id, "type": p.type, "label": label,
                          "text": text, "source_refs": list(p.source_refs),
                          "confidence": p.confidence, "gist": p.gist})
        # Keep only conflicts touching selected claims (or all if none selected).
        all_conflicts = self.detect_conflicts(scope=scope, now=now)
        sel_ids = {p.patch_id for p in selected + detail_patches}
        conflicts = [c for c in all_conflicts if sel_ids & set(c["patch_ids"])]
        gaps: list[str] = []
        if not items:
            gaps.append("no_matching_memory")
        if conflicts:
            gaps.append("unresolved_conflict")
        text = "；".join(i["text"] for i in items if i["text"])
        return {
            "query": query, "scope": scope, "text": text, "items": items,
            "used_patch_ids": [p.patch_id for p in selected + detail_patches],
            "selected_gist_ids": [p.patch_id for p in selected],
            "detail_refs": detail_refs, "conflicts": conflicts, "gaps": gaps,
            "token_count": view.token_count,
        }

    # -- consolidation / deletion -------------------------------------------

    def consolidate(self, scope: str = "personal", *, theme: str | None = None,
                    summary: str | None = None, min_episodes: int = 2,
                    now: str | datetime | None = None) -> list[dict[str, Any]]:
        """Offline: turn repeated episodes of a theme into a concept gist.

        The concept links back to episodes via derived_from. Detailed evidence
        stays in its detail patches; no new claims are invented beyond the
        supplied summary (or joined episode gists).
        """
        now_dt = parse_iso(iso(now)) or utcnow()
        episodes = [p for p in self.store.list(scope=scope)
                    if p.type == "episode" and self._active(p, scope, now_dt)
                    and (theme is None or p.metadata.get("theme") == theme)
                    and p.metadata.get("theme")]
        groups: dict[str, list[Patch]] = {}
        for ep in episodes:
            groups.setdefault(str(ep.metadata["theme"]), []).append(ep)
        results: list[dict[str, Any]] = []
        for theme_key, eps in sorted(groups.items()):
            if len(eps) < min_episodes:
                continue
            existing = [p for p in self.store.list(scope=scope)
                        if p.type == "concept" and p.metadata.get("theme") == theme_key
                        and p.metadata.get("consolidated") is True]
            gist = summary or "；".join(dict.fromkeys(ep.gist for ep in eps))
            meta = {"theme": theme_key, "consolidated": True,
                    "derived_from": [ep.patch_id for ep in eps]}
            cues = list(dict.fromkeys(c for ep in eps for c in ep.cues))
            sources = list(dict.fromkeys(s for ep in eps for s in ep.source_refs))
            if existing:
                concept = self.store.update(existing[0].patch_id, gist=gist, cues=cues,
                                            source_refs=sources, metadata=meta) or existing[0]
                created = False
            else:
                concept = self.add_concept(scope=scope, gist=gist, episodes=[ep.patch_id for ep in eps],
                                           cues=cues, source_refs=sources, theme=theme_key,
                                           metadata=meta, now=now)
                created = True
            for ep in eps:
                self.store.link(concept.patch_id, ep.patch_id, "derived_from")
            results.append({"theme": theme_key, "concept_id": concept.patch_id,
                            "episodes": [ep.patch_id for ep in eps], "created": created})
        return results

    def forget(self, patch_id: str, *, cascade: bool = True, reason: str = "",
               now: str | datetime | None = None) -> list[str]:
        """Delete a patch; propagate to linked evidence/details and derived gist."""
        ts = iso(now)
        to_delete: set[str] = set()
        queue = [patch_id]
        while queue:
            cur = queue.pop(0)
            if cur in to_delete:
                continue
            current = self.store.get(cur)
            if current is None:
                continue
            to_delete.add(cur)
            if not cascade:
                continue
            for link in self.store.links_from(cur):
                if link.relation in ("has_detail", "evidence"):
                    queue.append(link.dst)
            for link in self.store.links_to(cur):
                if link.relation in ("has_detail", "evidence", "derived_from", "part_of"):
                    queue.append(link.src)
        for pid in sorted(to_delete):
            p = self.store.get(pid)
            if p is not None:
                meta = dict(p.metadata)
                meta["deletion_reason"] = reason
                self.store.update(pid, status=DELETED, metadata=meta, last_accessed=ts)
        return sorted(to_delete)

    def delete_source(self, source_ref: str, *, scope: str = "personal",
                      reason: str = "source_deleted", now: str | datetime | None = None) -> list[str]:
        """Delete every patch that depends on a source; no summary may resurrect it."""
        targets = [p.patch_id for p in self.store.list(scope=scope)
                   if source_ref in p.source_refs]
        deleted: set[str] = set()
        for pid in targets:
            deleted.update(self.forget(pid, cascade=True, reason=reason, now=now))
        return sorted(deleted)

    # -- rehearsal ("背书") / training export --------------------------------

    def self_test(self, scope: str = "personal", *, cues: Iterable[str] = (),
                  max_items: int = 5, now: str | datetime | None = None) -> list[dict[str, Any]]:
        """Create recall prompts from active gists/claims (no weights changed)."""
        now_dt = parse_iso(iso(now)) or utcnow()
        cue_list = [str(c) for c in cues]
        patches = [p for p in self.store.list(scope=scope)
                   if self._active(p, scope, now_dt) and p.type in ("claim", "episode", "concept")]
        if cue_list:
            patches = [p for p in patches if self._score(p, cue_list, "") > 0.3]
        items: list[dict[str, Any]] = []
        for p in sorted(patches, key=lambda x: (-x.strength, x.patch_id))[:max_items]:
            if p.type == "claim":
                subject = str(p.metadata.get("subject", ""))
                predicate = str(p.metadata.get("predicate", ""))
                prompt = f"回忆：{subject} 的 {predicate} 是什么？"
            else:
                label = p.metadata.get("theme") or "、".join(p.cues[:3]) or "这件事"
                prompt = f"回忆：关于「{label}」，你记得的要点是什么？"
            items.append({
                "item_id": p.patch_id, "patch_id": p.patch_id, "type": p.type,
                "prompt": prompt, "expected": p.content if p.type == "claim" else p.gist,
                "source_refs": list(p.source_refs), "cues": list(p.cues),
            })
        return items

    @staticmethod
    def _overlap(response: str, expected: str) -> float:
        exp = _norm(expected)
        resp = _norm(response)
        if not exp or not resp:
            return 0.0
        if exp in resp:
            return 1.0
        if resp in exp and len(resp) >= max(2, len(exp) // 2):
            return 0.8
        chars = {c for c in exp if not c.isspace()} | {exp[i:i + 2] for i in range(len(exp) - 1)}
        if not chars:
            return 0.0
        return sum(1 for c in chars if c in resp) / len(chars)

    def record_recall(self, patch_id: str, response: str, *, passed: bool | None = None,
                      now: str | datetime | None = None) -> dict[str, Any]:
        """Grade a recall attempt, log it and adjust patch strength (not model weights)."""
        patch = self.store.get(patch_id)
        if patch is None or patch.status != ACTIVE:
            return {"patch_id": patch_id, "passed": False, "score": 0.0, "error": "inactive_patch"}
        expected = patch.content if patch.type == "claim" else patch.gist
        score = round(self._overlap(response, expected), 3)
        ok = bool(passed) if passed is not None else score >= 0.5
        ts = iso(now)
        self.store.log_attempt(patch_id, response, score, ok, ts=ts)
        delta = 0.1 if ok else -0.05
        strength = max(0.2, min(1.5, patch.strength + delta))
        meta = dict(patch.metadata)
        meta["last_recall_passed"] = ok
        meta["needs_practice"] = not ok
        self.store.update(patch_id, strength=strength, access_count=patch.access_count + 1,
                          last_accessed=ts, metadata=meta)
        return {"patch_id": patch_id, "passed": ok, "score": score,
                "expected": expected, "strength": round(strength, 3), "weights_changed": False}

    def export_training_examples(self, scope: str = "personal", *, require_sources: bool = True,
                                 now: str | datetime | None = None) -> list[dict[str, Any]]:
        """Export prompt/response pairs for *optional* offline adapter training.

        This does not train anything and never edits base weights. Examples
        without source references can be excluded; downstream training must
        still apply independent verification and privacy rules.
        """
        now_dt = parse_iso(iso(now)) or utcnow()
        out: list[dict[str, Any]] = []
        for p in self.store.list(scope=scope):
            if not self._active(p, scope, now_dt):
                continue
            if require_sources and not p.source_refs:
                continue
            if p.type == "claim":
                prompt = f"{p.metadata.get('subject', '')}的{p.metadata.get('predicate', '')}是什么？"
                response = str(p.metadata.get("value", p.content))
            elif p.type in ("episode", "concept"):
                cues = "、".join(p.cues[:4]) or p.metadata.get("theme", "这件事")
                prompt = f"根据线索「{cues}」，回忆要点。"
                response = p.gist
            else:
                continue
            out.append({"prompt": prompt, "response": response, "patch_id": p.patch_id,
                        "type": p.type, "source_refs": list(p.source_refs),
                        "verified_sources": bool(p.source_refs), "weight_update": False})
        return out
