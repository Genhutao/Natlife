"""Optional short-term binding of user mentions to the existing sharing voice.

No mutation happens during proposal. The caller publishes the returned Scene only
on the accepted branch, after all other experts and the turn controller have run.
Idle steps, previews, profiles and the joint dialogue ledger remain independent.
"""

from dataclasses import dataclass, replace

import torch

from .referent_share import EDITS, READS, SECOND, SLOT, VOICE, write
from .role_goal_plan import vector
from .word_sharing import HEADS, STATE
from .word_sharing import SLOT as SHARE_SLOT
from .word_sharing_binding import Portion
from .word_sharing_session import describe as describe_old
from .word_sharing_session import propose as previous
from .word_use_session import Proposal


@dataclass(frozen=True)
class Scene:
    day: int
    turn: int
    role: str
    actor: int
    rows: tuple


def _actor(c):
    return (c._origin("actor") or 0) if c.active_role != "none" else 0


def _rows(c, day, turn, now):
    scene = getattr(c, "share_trace", None)
    if not scene or (day, turn, c.active_role, _actor(c)) != (
        scene.day,
        scene.turn,
        scene.role,
        scene.actor,
    ):
        return ()
    return tuple(r for r in scene.rows if r.live(turn, now))


def _voice(c, variant):
    style = "plain" if c.active_role == "none" else "cat" if c.active_role == "cat" else "story"
    return style, VOICE[2][variant % len(VOICE[2])]


def _proposal(
    c,
    line,
    move,
    effect,
    conf,
    sources=(),
    *,
    phase="mentioned",
    prior="empty",
    party="none",
    witness=None,
    origin=0,
    reference="span",
    pointer=(),
):
    refs = tuple(dict.fromkeys(k for k in (_actor(c), *sources, c.turn + 1) if k))
    op = dict(
        event="word_use",
        intent="sharing",
        move=move,
        angle=effect,
        owner=party,
        reference=reference,
        origin=origin,
        prior=prior,
        phase=phase,
        tone="ordinary",
        performed=False,
        scene_only=True,
        confidence=round(conf, 6),
        referent=True,
    )
    if pointer:
        op["address_probabilities"] = [round(p, 6) for p in pointer]
    return Proposal(line, refs, op, witness=witness)


def _notice(c, effect, variant, conf, items=(), sources=(), pointer=()):
    line = c.system.referent_share.voice.spell((effect, *_voice(c, variant)))
    if not line or line.count(SLOT) != int(bool(items)) or line.count(SECOND) != int(len(items) > 1):
        return
    if items:
        line = line.replace(SLOT, items[0])
        if len(items) > 1:
            line = line.replace(SECOND, items[1])
    return _proposal(
        c,
        line,
        effect,
        effect,
        conf,
        sources,
        reference="prior" if sources else "span" if items else "unknown",
        origin=sources[0] if sources else c.turn + 1 if items else 0,
        pointer=pointer,
    )


def _sharing_transition(system, event, state):
    # An explicit mention or an owner-qualified request can be outside the old
    # syntactic reader's training. Feed its learned semantic transition the
    # predicted speech act and the selected phase. No reply string is chosen here.
    party = "guest" if event.act == "ask" else "host" if event.act == "give" else "none"
    factors = vector([(event.act, party, "prior", "ordinary")], HEADS[:4])
    x = torch.cat((factors, vector([state], STATE)), 1)
    logits = system.sharing.reader.primary.outcome(x * 7).split(tuple(map(len, HEADS[4:])), 1)
    pred = [v[0].softmax(0).max(0) for v in logits]
    effect, phase = [labels[int(p.indices)] for labels, p in zip(HEADS[4:], pred, strict=True)]
    return effect, phase, party, min(float(p.values) for p in pred)


def _read(c, q, decision, variant, now):
    row = decision.row
    witness = Portion.write(c.system, row.fact.item, row.sources[0], row.at, row.phase, _actor(c))
    if witness is None:
        return
    item = witness.recall(c.system, c.turn, now)
    if not item or item != row.fact.item:
        return
    score = min(q.confidence, row.fact.confidence, decision.probability)
    if row.fact.reporter:
        return _notice(c, "reported", variant, score, (item,), row.sources, decision.distribution)
    state = ("incoming", row.phase, "focus")
    effect, phase, party, transition = _sharing_transition(c.system, q, state)
    if transition < 0.80 or effect not in HEADS[4][2:]:
        return
    line = c.system.sharing.voice.spell((effect, *_voice(c, variant)))
    if not line or line.count(SHARE_SLOT) != 1:
        return
    support = (*row.sources, row.last) if row.last else row.sources
    moved = witness.move(c.system, phase) if q.act != "name" else None
    return _proposal(
        c,
        line.replace(SHARE_SLOT, item),
        q.act,
        effect,
        min(score, transition),
        support,
        party=party,
        witness=moved,
        phase=phase,
        prior=row.phase,
        origin=row.sources[0],
        reference="prior",
        pointer=decision.distribution,
    )


def _prior(c, text, day, variant, now, rows):
    result = previous(c, text, day, variant, now)
    if not result or not rows or result.details.get("reference") != "prior":
        return result
    # The old ledger can still contain a pre-edit offer. Do not read it
    # through a withdrawal, changed owner, or ambiguous competing mention.
    origin = result.details.get("origin", 0)
    relevant = [r for r in rows if r.sources[0] == origin]
    if relevant and (
        len(relevant) > 1 or not relevant[0].active or relevant[0].sources[-1] > relevant[0].last
    ):
        return _notice(c, "clarify", variant, result.details["confidence"])
    return result


@torch.inference_mode()
def propose(c, text, day, variant, now):
    net = getattr(c.system, "referent_share", None)
    if net is None:
        return previous(c, text, day, variant, now)
    if (
        getattr(c, "delayed", None)
        or getattr(c, "suspended", None)
        or getattr(c, "simulation", None) is not None
        or getattr(c, "floor_action", "pass") not in ("pass", "single")
    ):
        return
    rows = _rows(c, day, c.turn, now)
    events = net.read(text)
    if not events:
        actor = getattr(c.system, "role_entry", None)
        if rows and hasattr(actor, "continued_request"):
            picked = actor.continued_request(c, text, day, variant, now, rows)
            if picked is not None:
                return picked
        return _prior(c, text, day, variant, now, rows)
    e = events[0]
    if len(events) == 2:
        return _notice(
            c, "split", variant, min(x.confidence for x in events), tuple(x.item for x in events)
        )
    if e.act in ("stock", "reported"):
        return _notice(c, e.act, variant, e.confidence, (e.item,))
    if not rows or (
        e.act in READS
        and e.item
        and not e.owner
        and not e.reporter
        and not any(r.fact.item == e.item for r in rows)
    ):
        return _prior(c, text, day, variant, now, rows)
    choice = net.point(e, rows)
    if choice.row is None:
        # Distinguish lack of quantity from lack of identity by re-addressing
        # the same memory with only the amount removed.
        amount = e.act in ("ask", "give") and e.count and net.point(replace(e, count=0), rows).row
        return _notice(
            c,
            "unavailable" if amount else "clarify",
            variant,
            min(e.confidence, choice.probability),
            pointer=choice.distribution,
        )
    if e.act in EDITS:
        return _notice(
            c,
            e.act,
            variant,
            min(e.confidence, choice.probability),
            (choice.row.fact.item,),
            choice.row.sources,
            choice.distribution,
        )
    if e.act in READS:
        return _read(c, e, choice, variant, now)


@torch.inference_mode()
def observe(c, text, day, out, now):
    """Publish only accepted operations. The document and the scheduler never call this on ticks."""
    if not text or out.get("tick"):
        return getattr(c, "share_trace", None)
    if out.get("corrected") or not getattr(c.system, "referent_share", None):
        return None
    rows = _rows(c, day, c.turn - 1, now)
    op = out.get("operation") or {}
    if (
        out.get("style") == "word_use"
        and op.get("intent") == "sharing"
        and out.get("ended")
        and out.get("text")
        and out.get("outgoing")
    ):
        action = op.get("move")
        if op.get("referent") and action in (*EDITS, "stock", "reported", "split"):
            # A report recalled by a question is not a second observation.
            net = c.system.referent_share
            events = net.read(text)
            for e in events:
                if e.act == action or action == "split" and e.act in ("stock", "reported"):
                    rows = write(net, rows, e, c.turn, now)
        elif op.get("reference") == "prior" and action not in ("name", "history"):
            item = getattr(c, "witness", None)
            value = item.recall(c.system, c.turn - 1, now) if isinstance(item, Portion) else None
            if value:
                rows = tuple(
                    replace(r, phase=item.phase, last=c.turn)
                    if r.active and r.fact.item == value and r.sources[0] == item.origin
                    else r
                    for r in rows
                )
    return Scene(day, c.turn, c.active_role, _actor(c), rows) if rows else None


def describe(op, checks):
    if not op.get("referent"):
        return describe_old(op, checks)
    if op.get("address_probabilities"):
        checks.append("在当前角色的短期记录中核对人物、物品、数量和转述来源，保留不选择的可能。")
    if op["move"] in READS:
        return describe_old(op, checks)
    if op["move"] in ("clarify", "unavailable"):
        return "现有线索不足以确定可以分哪份或分多少。"
    if op["move"] == "reported":
        return "这是转述，尚未当成可以分用的实物。"
    if op["move"] in EDITS:
        return "按这次更正更新临时记录，并保留前一次提及的来源。"
    return "记下本轮提到的物品，供接下来几轮指代。"
