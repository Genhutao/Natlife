"""Reversible local numerical profiles. No prompts, text notebook, live role or pending action is restored."""

import io
import json
import re
import secrets
import sqlite3
from dataclasses import dataclass, fields
from datetime import date

import torch

from .concept_model import Concepts
from .concept_train import ROOT
from .continual import digest
from .experience_state import dump_experience, finite, load_experience
from .growth_session import Acquired
from .impression_model import D, N, State
from .memory_mixture import Channels
from .online_correction import Adaptation
from .trace_memory import Calendar

HOME = ROOT / "adapters" / "N1_profiles"
HANDLE = re.compile("[a-zA-Z0-9_-]{43}")
LIMIT = 8 * 1024 * 1024


def signature(config):
    hashes = {
        k: digest(ROOT / "adapters" / (config[k] + ".pt"))
        for k in ("version", "policy", "language", "cursor", "experience", "stance", "retention", "outcomes", "utility", "outcome_voice")
        if config.get(k)
    }
    if config.get("day_memory"):
        for k in ("day_memory", "day_gate", "day_adapter"):
            hashes[k] = digest(ROOT / "adapters" / (config[k] + ".pt"))
    if config.get("interaction"):
        for k in ("interaction", "influence", "evaluation"):
            hashes[k] = digest(ROOT / "adapters" / (config[k] + ".pt"))
    if config.get("occasions"):
        for k in ("occasions", "pivot", "checked", "refocus", "occasion_retention", "occasion_imprint"):
            if config.get(k):
                hashes[k] = digest(ROOT / "adapters" / (config[k] + ".pt"))
    return json.dumps([1, hashes], sort_keys=True)


def pack(c, day):
    calendar = c.calendar.state
    mood = c.impressions
    channels = c.concepts.state
    projected = None
    if channels is not None:
        projected = tuple(
            tuple(getattr(layer, f.name).detach().clone() for f in fields(Concepts))
            for layer in (channels.context, channels.revision)
        )
    data = dict(
        turn=c.turn,
        day=day.toordinal(),
        observed=dump_experience(c.acquired.memory),
        tastes=c.acquired.tastes,
        preferences=c.acquired.preferences,
        adaptation=(c.adaptation.directions, c.adaptation.delta),
        calendar=(calendar.weights, calendar.day.toordinal(), calendar.count) if calendar else None,
        cue=(c.cue[0], c.cue[1].toordinal(), c.cue[2]) if c.cue else None,
        impressions=(mood.day.toordinal(), mood.rows) if mood else None,
        concepts=projected,
        concepts_seen=c.concepts.turn,
        provenance=c.concept_sources,
    )
    behavior = getattr(c, "interaction_memory", None)
    if behavior is not None and behavior.columns:
        data["interaction"] = behavior.packed()
    trials = getattr(c, "outcome_state", None)
    if trials is not None:
        data["outcomes"] = trials.packed()
    diary = getattr(c, "diary", None)
    if diary is not None and (diary.rows or diary.habits):
        from .occasion_state import dump

        data["diary"] = dump(c.system.occasions, diary)
    native = getattr(c, "day_memory", None)
    if native is not None:
        data["day_memory"] = native.packed()
    f = io.BytesIO()
    torch.save(data, f)
    if f.tell() > LIMIT:
        raise ValueError("profile exceeds capacity")
    return f.getvalue()


def install(c, blob, now):
    if len(blob) > LIMIT:
        raise ValueError("unexpected size")
    state = torch.load(io.BytesIO(blob), weights_only=True, map_location="cpu")
    stamp = date.fromordinal(state["day"])
    day = max(now, stamp)
    turn = state["turn"]
    if type(turn) != int or not 0 <= turn < 2**20:
        raise ValueError("turn capacity")
    tastes = state["tastes"]
    if len(tastes) > 48 or any(
        not (0 < d <= state["day"] and 0 <= v < 4 and 0 < i <= turn) for d, v, i in tastes
    ):
        raise ValueError("invalid activity")
    memory = load_experience(state["observed"])
    if memory.episodic and (
        int(memory.episodic.source[-1]) > turn or int(memory.episodic.when[-1]) > stamp.toordinal()
    ):
        raise ValueError("future observation")
    if memory.clock > turn or any(
        b.witnesses[-1].turn > turn or b.witnesses[-1].day > stamp.toordinal() for b in (*memory.bindings, *memory.drafts)
    ):
        raise ValueError("future consolidation")
    if state.get("interaction") is not None:
        from .interaction_memory import Interaction

        engine = getattr(getattr(c, "system", None), "interaction", None)
        if engine is None:
            raise ValueError("missing interaction weights")
        behavior = Interaction.unpack(state["interaction"], stamp.toordinal(), turn)
        c.interaction_memory = behavior.consolidate(engine.synapses, day.toordinal())
    elif hasattr(c, "interaction_memory"):
        c.interaction_memory = None
    if hasattr(c, "interaction_review"):
        c.interaction_review = None
    if state.get("outcomes") is not None:
        from .outcome_memory import Experience

        c.outcome_state = Experience.unpack(state["outcomes"], stamp.toordinal(), turn)
    elif hasattr(c, "outcome_state"):
        c.outcome_state = None
    if state.get("diary") is not None:
        from .occasion_state import load

        model = getattr(getattr(c, "system", None), "occasions", None)
        if model is None:
            raise ValueError("profile has no matching episode reader")
        c.diary = load(model, state["diary"], stamp.toordinal(), turn)
    elif hasattr(c,"diary"):
        c.diary = None
    if state.get("day_memory") is not None:
        from .day_memory import History

        reader = getattr(getattr(c, "system", None), "day_reader", None)
        if reader is None:
            raise ValueError("native weights have no matching reader")
        prior = History.unpack(state["day_memory"], stamp.toordinal(), turn)
        c.day_memory = reader.advance(prior, day.toordinal())
    elif hasattr(c, "day_memory"):
        c.day_memory = None
    preferences = state.get("preferences", ())
    if len(preferences) > 64 or any(
        not isinstance(item, tuple) or len(item) != 4
        or not isinstance(item[0], str) or not 0 < len(item[0]) <= 24
        or type(item[1]) is not bool
        or not (0 <= item[2] <= state["day"] and 0 < item[3] <= turn)
        for item in preferences
    ):
        raise ValueError("invalid preferences")
    c.acquired = Acquired(memory, tastes=tastes, preferences=preferences)
    c.turn = turn
    a, b = state["adaptation"]
    if (
        a.ndim != 2
        or b.ndim != 2
        or len(a) != len(b)
        or len(a) > 32
        or a.shape[1] != c.adaptation.directions.shape[1]
        or b.shape[1] != c.adaptation.delta.shape[1]
    ):
        raise ValueError("feedback shape changed")
    c.adaptation = Adaptation(finite(a), finite(b))
    if state["calendar"]:
        weights, d, count = state["calendar"]
        if (
            weights.shape != c.calendar.model.empty(stamp).weights.shape
            or not 0 <= count <= turn
            or d > state["day"]
        ):
            raise ValueError("calendar shape changed")
        c.calendar.state = Calendar(finite(weights), date.fromordinal(d), count)
    if state["cue"]:
        slot, d, i = state["cue"]
        if not 0 < i <= turn or d > state["day"]:
            raise ValueError("invalid date reference")
        c.cue = (finite(slot), date.fromordinal(d), i)
    if state["impressions"]:
        d, rows = state["impressions"]
        if rows.shape != (N, D) or d > state["day"]:
            raise ValueError("emotional slots changed")
        c.impressions = State(date.fromordinal(d), finite(rows))
    if state["concepts"] and (day - stamp).days < 32:
        n = state["concepts_seen"]
        src = tuple(state["provenance"])
        if (
            not 0 < n <= turn
            or len(src) != min(n, c.concepts.capacity)
            or not all(0 < i <= turn for i in src)
        ):
            raise ValueError("invalid concept sources")
        channels = []
        for layer in state["concepts"]:
            if any(x.ndim < 2 or tuple(x.shape[:2]) != (1, len(src)) for x in layer):
                raise ValueError("incompatible concept tensor")
            channels.append(Concepts(*(finite(x) for x in layer)))
        c.concepts.state = Channels(*channels)
        c.concepts.turn = n
        c.concept_sources = src
    return day


@dataclass(frozen=True)
class Profile:
    handle: str
    revision: int

    def status(self, c):
        return dict(
            enabled=True,
            revision=self.revision,
            turn=c.turn,
            growth=c.acquired.metrics(),
            adapted=c.adaptation.parameters,
        )


class Profiles:
    """Only opaque handles cross the socket. Concurrent tabs cannot silently overwrite each other."""

    def __init__(self, folder, stamp):
        self.stamp = stamp
        folder.mkdir(exist_ok=True, parents=True)
        self.db = sqlite3.connect(folder / "weights.sqlite3", timeout=2)
        self.db.execute("pragma secure_delete=on")
        self.db.execute(
            "create table if not exists profiles (handle text primary key, version text not null, revision integer not null, payload blob not null)"
        )

    def load(self, key, c, now):
        if not key:
            handle = secrets.token_urlsafe(32)
            with self.db:
                self.db.execute(
                    "insert into profiles values(?,?,?,?)", (handle, self.stamp, 0, pack(c, now))
                )
            return Profile(handle, 0), now
        if not HANDLE.fullmatch(key):
            raise ValueError("invalid profile")
        row = self.db.execute(
            "select version,revision,payload from profiles where handle=?", (key,)
        ).fetchone()
        if not row or row[0] != self.stamp:
            raise ValueError("missing profile or different model family")
        return Profile(key, row[1]), install(c, row[2], now)

    def save(self, p, c, day):
        with self.db:
            result = self.db.execute(
                "update profiles set payload=?,revision=revision+1 where handle=? and version=? and revision=?",
                (pack(c, day), p.handle, self.stamp, p.revision),
            )
            if result.rowcount != 1:
                raise ValueError("edited by another session")
        return Profile(p.handle, p.revision + 1)

    def remove(self, p):
        with self.db:
            if (
                self.db.execute(
                    "delete from profiles where handle=? and revision=? and version=?",
                    (p.handle, p.revision, self.stamp),
                ).rowcount
                != 1
            ):
                raise ValueError("edited by another session")

    def close(self):
        self.db.close()
