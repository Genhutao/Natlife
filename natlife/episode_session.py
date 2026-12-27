"""Join the per-utterance episode reader to the current scene and voice.

Only immutable state is returned. No prior utterance enters the event reader.
The session publishes proposals on the accepted branch, never during a preview.
"""

from copy import copy
from dataclasses import dataclass, replace

from .episode_graph import HOLD, MAX_HISTORY, EpisodeGraph, Focus, GraphState
from .occasion_dialogue import Recall
from .referent_share_session import _actor, _rows


@dataclass(frozen=True)
class Origins:
    """Sources of the graph's three discourse referents, never question ids."""

    thing: tuple = ()
    person: tuple = ()
    site: tuple = ()


@dataclass(frozen=True)
class Snapshot:
    day: int
    role: str
    actor: int
    graph: GraphState
    # Only live edges own dependency lists. Prior facts referenced by an
    # ellipsis keep their turn ids, never a second copy of the old graph.
    antecedents: tuple = ()
    origins: Origins = Origins()
    answer_refs: tuple = ()
    # At most one dormant, same-day, non-role scene. Never stack roles.
    reality: "Snapshot | None" = None


def _unfocus(scene):
    ep = scene.graph.episode()
    graph = scene.graph
    if ep.last_answer or ep.focus != Focus():
        graph = graph.updated(replace(ep, focus=Focus(), last_answer=None))
    return replace(scene, graph=graph, origins=Origins(), answer_refs=())


def in_scene(c, day):
    old = getattr(c, "episodes", None)
    role, actor = c.active_role, _actor(c)
    reality = None
    if old and old.day == day:
        if (old.role, old.actor) == (role, actor):
            return old
        reality = _unfocus(old) if old.role == "none" else old.reality
        if role == "none" and reality is not None:
            return reality
    return Snapshot(day, role, actor, GraphState(), reality=reality)


def recent(c, day, at):
    rows = _rows(c, day, c.turn, at)
    actual = [r for r in rows if r.active and not r.fact.reporter and r.fact.act != "reported"]
    if len(actual) != 1 or len(rows) != 1:
        return None
    row = actual[0]
    if not 0 < len(row.fact.item) <= 48 or not 0 <= c.turn - max(row.last, *row.sources) < 4:
        return None
    return row


def perspective(entity):
    # The graph is stored in the speaker's person. Rendering changes only
    # isolated pronouns, not substrings of names or full messages.
    return {"我": "你", "你": "我"}.get(entity, entity)


def explain(path):
    names = {"give": "交给", "inside": "装在", "place": "位于"}
    parts = []
    for e in path:
        subject, target = perspective(e.subject), perspective(e.target)
        if e.relation == "held":
            parts.append(f"{target}拿着{subject}")
        elif e.relation == "give" and e.actor:
            parts.append(f"{perspective(e.actor)}把{subject}交给{target}")
        else:
            parts.append(f"{subject}{names[e.relation]}{target}")
    return "，".join(parts) + "。"


class _ReadOnce:
    """Observe typed pointers on a per-call graph copy; the shared model stays untouched."""

    def __init__(self, reader):
        self.reader = reader
        self.reading = None

    def read(self, text):
        self.reading = self.reader.read(text)
        return self.reading


def _bounded(refs):
    # A long relay retains its first mention and most recent steps.
    ids = tuple(sorted(set(refs)))
    return ids if len(ids) <= MAX_HISTORY else (ids[0], *ids[1 - MAX_HISTORY :])


def _support(edges, anchors):
    return {i for e in edges for i in (e.turn_id, *anchors.get(e.turn_id, ()))}


def _dependencies(scene, reading, current, hint):
    """Trace the slots actually resolved, independent of the old edge's replacement id."""
    refs = set()
    relay = reading.operation == "relay" and current is not None
    for slot, kind in enumerate(reading.refs):
        if kind == "name" or (relay and slot == 2):
            continue
        if slot == 0 and kind == "thing" and hint:
            refs.update(hint.sources)
        else:
            refs.update(getattr(scene.origins, kind))
    if relay and (current.actor or not hint):
        # The graph can resolve the sender from the first holder on a path
        # even after a question focused the previous sender instead.
        path = scene.graph.episode().path(current.subject)
        for index, edge in enumerate(path):
            if edge.relation in HOLD:
                refs.update(_support(path[: index + 1], dict(scene.antecedents)))
                break
    return refs


def _origins(scene, episode, current, answer, anchors, reading):
    if answer and answer.relation == "why_evidence":
        return scene.origins
    focus = episode.focus
    subject = answer.subject if answer else current.subject
    path = answer.evidence if answer else (current,)
    first = _bounded(_support(path[:1], anchors))

    def slot_origin(slot):
        # A named item at an implicit site needs only its own mention for
        # the next "it". The site still depends on the previous location.
        if current and reading and reading.refs[slot] == "name":
            return (current.turn_id,)
        return first

    origins = scene.origins
    # A follow-up question about the same thing may traverse additional
    # edges. Its proof does not redefine which mention introduced the item.
    if focus.thing == subject and (
        current or not origins.thing or scene.graph.episode().focus.thing != subject
    ):
        origins = replace(origins, thing=slot_origin(0))
    if focus.person_turn == episode.turn_id:
        if answer:
            person = _bounded(_support(path, anchors)) if answer.relation == "holder" else first
        elif current.relation in HOLD:
            person = slot_origin(1)
        else:
            person = slot_origin(2 if current.actor else 0)
        origins = replace(origins, person=person)
    if focus.site_turn == episode.turn_id:
        origins = replace(origins, site=slot_origin(1))
    return origins


def propose(c, text, day, variant, at):
    scene = in_scene(c, day)
    before = scene.graph.episode()
    turn = c.turn + 1
    if turn <= before.turn_id:
        return scene, None
    hint = recent(c, day, at)
    if hint and before.focus.thing and before.turn_id > max(hint.last, *hint.sources):
        hint = None
    engine = c.system.episode_graph
    trace = None
    if isinstance(engine, EpisodeGraph):
        engine = copy(engine)
        engine.reader = trace = _ReadOnce(engine.reader)
    graph, answer = engine.step(
        scene.graph, text, turn_id=turn, recent_item=hint.fact.item if hint else None
    )
    reading = trace.reading if trace else None
    episode = graph.episode()
    live = {e.turn_id: e for e in episode.live}
    current = live.get(turn)
    anchors = {i: r for i, r in scene.antecedents if i in live}
    if not answer and not current:
        return _unfocus(replace(scene, graph=graph, antecedents=tuple(anchors.items()))), None
    dependencies = set()
    if answer and answer.relation == "why_evidence":
        dependencies.update(scene.answer_refs)
    elif reading:
        dependencies = _dependencies(scene, reading, current, hint)
    elif current and hint and current.subject == hint.fact.item and current.subject not in text:
        # Legacy step-only adapters do not expose pointer types.
        dependencies.update(hint.sources)
    moved = False
    if current and current.supersedes is not None:
        previous = next((e for e in before.live if e.turn_id == current.supersedes), None)
        moved = previous is not None and previous.target != current.target
        if (
            previous
            and not moved
            and (previous.relation, previous.actor) == (current.relation, current.actor)
        ):
            dependencies.update(_support((previous,), dict(scene.antecedents)))
    dependencies = _bounded(dependencies)
    if current and dependencies:
        anchors[turn] = dependencies
    state = replace(
        scene,
        graph=graph,
        antecedents=tuple(anchors.items()),
        origins=_origins(scene, episode, current, answer, anchors, reading),
        answer_refs=dependencies if episode.last_answer else (),
    )
    voice = getattr(getattr(c.system, "places", None), "voice", None)
    if answer:
        relation, path, score = answer.relation, answer.evidence, answer.confidence
        value = perspective(answer.value)
        if relation == "why_evidence":
            value = explain(path)
        elif relation == "where" and path[-1].relation in ("inside", "place") and voice:
            value = voice.utter("present", variant, T=perspective(answer.subject), V=value)
    else:
        if current.relation not in ("place", "inside") or not voice or c.active_role != "none":
            return state, None
        relation, path, score = "observation", (current,), current.confidence
        # Repetition adds support without implying independent verification.
        kind = "moved" if moved else "present"
        value = voice.utter(
            kind, variant, T=perspective(current.subject), V=perspective(current.target)
        )
    references = _support(path, anchors)
    if answer:
        references.update(dependencies)
    if scene.actor:
        references.add(scene.actor)
    refs = tuple(sorted(references))
    report = {
        "event": "episode",
        "relation": relation,
        "confidence": round(score, 6),
        "edges": [{"kind": e.relation, "turn": e.turn_id, "replaces": e.supersedes} for e in path],
        "sources": list(refs),
    }
    linked = [
        {"turn": e.turn_id, "sources": list(anchors[e.turn_id])}
        for e in path
        if e.turn_id in anchors
    ]
    if linked:
        report["antecedents"] = linked
    return state, Recall(value, refs, report)


def accept(c, proposed, result, *, day=None):
    if not proposed or result.get("corrected") or (day is not None and proposed.day != day):
        return None
    if (proposed.role, proposed.actor) != (c.active_role, _actor(c)):
        # A transition cannot assert a fact in either scene. Park only the
        # previously accepted reality, never a speculative graph or a role.
        switched = in_scene(c, proposed.day)
        return switched if switched.reality or switched.graph.episodes else None
    if result.get("style") in ("verbatim", "role_prompt", "request"):
        return _unfocus(in_scene(c, proposed.day))
    ep = proposed.graph.episode()
    heard = (
        result.get("style") == "episode"
        and result.get("outgoing", True)
        and result.get("ended", True)
        and ("text" not in result or result["text"])
    )
    if not heard and (ep.last_answer or proposed is getattr(c, "episodes", None)):
        # A different expert won or skipped the graph. Do not make a latent
        # answer the next pronoun or justification. Silent observations stand.
        return _unfocus(proposed)
    return proposed
