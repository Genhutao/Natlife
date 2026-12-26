"""Join the per-utterance episode reader to the current scene and voice.

Only immutable state is returned. No prior utterance enters the event reader.
The session publishes proposals on the accepted branch, never during a preview.
"""

from dataclasses import dataclass, replace

from .episode_graph import GraphState
from .occasion_dialogue import Recall
from .referent_share_session import _actor, _rows


@dataclass(frozen=True)
class Snapshot:
    day: int
    role: str
    actor: int
    graph: GraphState
    # A graph link with an omitted object may depend on a separate recent
    # item record. Keep just the sources of the live link, not that record.
    antecedents: tuple = ()


def in_scene(c, day):
    old = getattr(c, "episodes", None)
    role, actor = c.active_role, _actor(c)
    if old and (old.day, old.role, old.actor) == (day, role, actor):
        return old
    return Snapshot(day, role, actor, GraphState())


def recent(c, day, at):
    rows = _rows(c, day, c.turn, at)
    actual = [r for r in rows if r.active and not r.fact.reporter and r.fact.act != "reported"]
    if len(actual) != 1 or len(rows) != 1:
        return None
    row = actual[0]
    if len(row.fact.item) > 48 or c.turn - max(row.last, *row.sources) >= 4:
        return None
    return row


def perspective(entity):
    # The graph is stored in the speaker's person. Rendering changes only
    # isolated pronouns, not substrings of names or full messages.
    return {"我": "你", "你": "我"}.get(entity, entity)


def explain(path):
    names = {"give": "交给", "inside": "装在", "place": "位于"}
    return (
        "，".join(
            f"{perspective(e.subject)}{names[e.relation]}{perspective(e.target)}"
            if e.relation != "held"
            else f"{perspective(e.target)}拿着{perspective(e.subject)}"
            for e in path
        )
        + "。"
    )


def propose(c, text, day, variant, at):
    scene = in_scene(c, day)
    hint = recent(c, day, at)
    turn = c.turn + 1
    graph, answer = c.system.episode_graph.step(
        scene.graph, text, turn_id=turn, recent_item=hint.fact.item if hint else None
    )
    episode = graph.episode()
    live = {e.turn_id: e for e in episode.live}
    current = live.get(turn)
    anchors = {i: r for i, r in scene.antecedents if i in live}
    if current and hint and current.subject == hint.fact.item and current.subject not in text:
        anchors[turn] = hint.sources
    state = replace(scene, graph=graph, antecedents=tuple(anchors.items()))
    if not answer and not current:
        return state, None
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
        kind = "moved" if current.supersedes is not None else "present"
        value = voice.utter(kind, variant, T=perspective(current.subject), V=perspective(current.target))
    references = set()
    if scene.actor:
        references.add(scene.actor)
    for e in path:
        references.add(e.turn_id)
        references.update(anchors.get(e.turn_id, ()))
    refs = tuple(sorted(references))
    report = dict(
        event="episode",
        relation=relation,
        confidence=round(score, 6),
        edges=[dict(kind=e.relation, turn=e.turn_id, replaces=e.supersedes) for e in path],
        sources=list(refs),
    )
    return state, Recall(value, refs, report)


def accept(c, proposed, result):
    if not proposed:
        return None
    if (proposed.role, proposed.actor) != (c.active_role, _actor(c)):
        return None
    if result.get("corrected"):
        return None
    if result.get("style") in ("verbatim", "role_prompt", "request"):
        proposed = in_scene(c, proposed.day)
    ep = proposed.graph.episode()
    if result.get("style") != "episode" and ep.last_answer is not None:
        # A different expert won. A subsequent "why" cannot cite this latent answer.
        proposed = replace(proposed, graph=proposed.graph.updated(replace(ep, last_answer=None)))
    return proposed
