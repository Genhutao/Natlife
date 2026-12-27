"""A short-lived view of accepted play, with no physical or preference write path.

A completed performance may be recalled as an event. It cannot be continued,
used as a real-world possession or shared again after exit. A requested
recipient is not evidence that the recipient independently wanted the item.
"""
from collections import Counter
from dataclasses import dataclass, replace

import torch

from .role_focus_frame import delivered
from .role_focus_scene import Parties
from .stage_view_model import MOODS, PERSONAS, VARIANTS, Reader
from .word_use_session import Proposal

ARGUMENTS = {
    "reserve": "PQX", "wish": "PX", "decline": "PX", "for_peer": "PX", "no_portion": "PX",
    "want": "PX", "reported_want": "PX", "unknown_want": "PPX", "unknown_request": "PX",
    "by_you": "PX", "no_desire": "PX", "unconfirmed": "X", "in_scene": "RX",
    "prop_only": "X", "back": "NR", "self": "NR", "mask": "R", "prop": "X", "body": "R",
}
WRITES = {"reserve": "addressed", "wish": "reported", "decline": "refused"}
READS = frozenset(("for_peer", "no_portion", "want", "reported_want", "unknown_want",
                   "unknown_request", "by_you", "no_desire"))
CONFIDENCE = 0.94


@dataclass(frozen=True)
class Party:
    root: int
    turn: int
    kind: str
    peer: str
    amount: str = ""
    negative: str = ""


@dataclass(frozen=True)
class Memory:
    day: int
    root: int
    at: float
    kind: str
    role: str
    prop: str
    edible: bool
    mood: str
    evidence: Party | None = None
    exit: int = 0
    closed: float = 0

    def fresh(self, day, turn, now):
        if self.day != day or not 0 <= turn-self.root < 9 or not 0 <= now-self.at < 210:
            return False
        return not self.exit or (0 <= turn-self.exit < 4 and 0 <= now-self.closed < 84)

    def live(self, c, day, now):
        if not self.fresh(day, c.turn, now):
            return False
        if self.exit:
            return c.active_role == "none" and getattr(c, "scene_focus", None) is None
        focus = getattr(c, "scene_focus", None)
        return bool(
            focus and focus.live(c, day, now) and focus.root == self.root
            and focus.frame.kind == self.kind and focus.frame.object == self.prop
            and focus.frame.role == self.role and focus.frame.edible == self.edible
        )

    def context(self):
        return ("past" if self.exit else "playing", self.evidence.kind if self.evidence else "empty",
                self.edible)


def accept(c, out, day, now):
    """Called once on the completed branch. Never learn from a candidate or a tick."""
    if out.get("corrected"):
        return
    prior = getattr(c, "stage_view_state", None)
    if prior and not prior.fresh(day, c.turn, now):
        prior = None
    if out.get("tick"):
        if prior and prior.live(c, day, now) and not out.get("text") and not out.get("outgoing"):
            return prior
        return
    if not (out.get("outgoing") and out.get("text") and out.get("ended")):
        return
    if out.get("role") != c.active_role:
        return
    if delivered(c, out):
        stage = getattr(c, "scene_focus", None)
        if not stage or stage.root != c.turn or not stage.live(c, day, now):
            return
        frame = stage.frame
        if (
            frame.kind not in PERSONAS or frame.kind != c.active_role or not frame.action
            or frame.direction != "actor" or frame.direction_score < 0.90 or frame.confidence < 0.90
            or not 0 < len(frame.role) <= 20 or not frame.role.isalnum()
            or not 0 < len(frame.object) <= 14 or not frame.object.isalnum()
        ):
            return
        mood = out.get("mood", "neutral")
        return Memory(day, c.turn, now, frame.kind, frame.role, frame.object, frame.edible,
                      mood if mood in MOODS else "neutral")
    if not prior:
        return
    op = out.get("operation") or {}
    if not prior.exit and c.active_role == "none":
        # The current recurrent actor is authoritative. A question about an
        # exit, a quoted direction, or an unaccepted proposal cannot end play.
        if not prior.root < c.turn or getattr(c, "scene_focus", None) is not None:
            return
        if out.get("style") == "role_exit" or (
            out.get("style") == "role_prompt" and op.get("release") and op.get("intent") == "exit"
            and op.get("actor_source", prior.root) == prior.root
            and c.turn in (out.get("sources") or ())
        ):
            return replace(prior, exit=c.turn, closed=now)
        return
    if not prior.live(c, day, now):
        return
    if out.get("style") == "word_use" and op.get("intent") == "stage_view":
        if (op.get("actor_source") != prior.root or not op.get("scene_only") or op.get("performed")
                or prior.root not in (out.get("sources") or ())):
            return
        move = op.get("move")
        if move in WRITES:
            evidence = getattr(c, "witness", None)
            if (prior.exit or not prior.edible or not isinstance(evidence, Party)
                    or evidence.turn != c.turn or evidence.root != prior.root or not evidence.peer
                    or evidence.kind != WRITES[move] or c.turn not in out["sources"]):
                return
            return replace(prior, evidence=evidence)
        return prior if move in ARGUMENTS else None
    if prior.exit:
        # A new topic, literal echo or unrelated foreground message expires
        # retrospective access, without resurrecting old role-playing state.
        return
    if out.get("style") == "word_use" and op.get("intent") == "scene_reference":
        if op.get("move") == "contrast":
            pair = getattr(c, "witness", None)
            focus = c.scene_focus
            if (prior.edible and isinstance(pair, Parties) and pair.positive and pair.negative
                    and pair.positive != pair.negative and op.get("origin") == c.turn == focus.party_turn
                    and op.get("actor_source") == prior.root and op.get("scene_only") and not op.get("performed")
                    and {prior.root, c.turn}.issubset(out.get("sources") or ())
                    and (pair.positive, pair.negative) == (focus.recipient, focus.decliner)):
                both = Party(prior.root, c.turn, "reported", pair.positive, negative=pair.negative)
                return replace(prior, evidence=both)
            return replace(prior, evidence=None)
        if op.get("move") == "decline":
            return replace(prior, evidence=None)
        return prior
    if out.get("style") == "word_use" and op.get("intent") == "sharing":
        if op.get("move") in ("ask", "give", "decline", "withdraw", "transfer", "revise",
                              "stock", "split", "reported"):
            return replace(prior, evidence=None)
        return prior
    if out.get("style") in ("verbatim", "request", "role_prompt", "language"):
        return
    # Unrelated speech within the same role can retain the stage but cannot
    # license a new attributed response to an old third party's supposed wish.
    return replace(prior, evidence=None)


def explanation(move):
    if move in WRITES:
        return "这次记录的是剧情内的请求、意愿或拒绝，实际没有交付物品。"
    if move in READS:
        return "回查发出请求的人和请求所指的人，分开核对有没有本人意愿的依据。"
    if move in ("mask", "prop", "in_scene"):
        return "只把刚才的剧情当作扮演经历，核对角色或道具。"
    return "核对扮演状态和实际能做的事，角色动作没有变成现实记录。"


@torch.inference_mode()
def propose(c, text, day, variant, now):
    model = getattr(c.system, "stage_view", None)
    memory = getattr(c, "stage_view_state", None)
    if (
        not model or not memory or not memory.live(c, day, now) or not text
        or getattr(c, "description_state", None) or getattr(c, "suspended", None)
        or getattr(c, "delayed", None) or getattr(c, "simulation", None) is not None
        or getattr(c, "floor_action", "pass") not in ("pass", "single")
        or getattr(getattr(c, "tape", None), "mode", 0) or getattr(getattr(c, "live_flow", None), "sends", 0)
    ):
        return
    cue = model.encoder.scan(text, memory.context())
    evidence = memory.evidence
    if evidence and evidence.negative and cue.intent == "refused":
        # The same event can support both a positive and a negative answer.
        # Read the negative slot under its own modality, never the last noun.
        phase, _, edible = memory.context()
        cue = model.encoder.scan(text, (phase, "refused", edible))
        if cue.intent != "refused" or cue.move != "no_desire":
            return
        evidence = replace(evidence, kind="refused", peer=evidence.negative, negative="")
    move, score = cue.move, cue.score
    if move not in ARGUMENTS or score < CONFIDENCE:
        return
    if move == "unconfirmed" and not memory.exit and not evidence:
        active = c.scene_focus
        if active.requested or active.decliner:
            # The sharing expert has a more specific accepted request state.
            return
    action = move in WRITES
    if action:
        if memory.exit or not memory.edible or not cue.peer:
            return
        evidence = Party(memory.root, c.turn+1, WRITES[move], cue.peer, cue.amount)
    if move in READS and (not evidence or evidence.root != memory.root or evidence.turn > c.turn):
        return
    if move == "back":
        if memory.exit or cue.intent != "exit_self":
            return
        entry, _ = c.system.role_entry.parse(text)
        if entry.kind != "exit" or entry.confidence < 0.86:
            return
        score = min(score, entry.confidence)
    if move in ("mask", "prop", "self") and not memory.exit:
        return
    choice = VARIANTS[variant % len(VARIANTS)]
    line = model.voice.spell((move, choice))
    values = dict(N=getattr(c.system, "public_name", None) or "N1", R=memory.role, X=memory.prop,
                  P=evidence.peer if evidence else "", Q=evidence.amount if evidence else "")
    needed = ARGUMENTS[move]
    if (not line or Counter(k for k in line if k in values) != Counter(needed)
            or any(not isinstance(values[k], str) or not values[k] for k in needed)):
        return
    line = "".join(values.get(ch, ch) for ch in line)
    mood = memory.mood
    channel = getattr(getattr(c, "live_flow", None), "context", None)
    if (channel and getattr(channel, "day", None) == day
            and getattr(channel, "turn", None) == c.turn and getattr(channel, "role", None) == memory.kind
            and getattr(channel, "mood", None) in MOODS and c.turn in (getattr(channel, "refs", None) or ())):
        mood = channel.mood
    if action:
        gesture = model.manner.spell((memory.kind, mood, choice))
        if not gesture:
            return
        line = gesture + line
    sources = {memory.root, c.turn+1}
    if memory.exit:
        sources.add(memory.exit)
    if move in READS:
        sources.add(evidence.turn)
    release = move == "back"
    report = dict(event="role_prompt" if release else "word_use",
                  intent="exit" if release else "stage_view", move=move, release=release,
                  actor_source=memory.root, origin=evidence.turn if action or move in READS else memory.root,
                  confidence=round(score, 6), scene_only=True, performed=False, explanation=explanation(move))
    if action:
        report["mood"] = mood
    return Proposal(line, tuple(sorted(sources)), report, witness=evidence if action else None)


@torch.inference_mode()
def reported(c, raw, scope, day, variant, now):
    """Read-only proposal for one complete, attributed in-scene assertion.

    A caller must still project the floor and deliver the proposal. Only an
    accepted branch may install its witness. Excerpts, mixed speakers, quoted
    prompts, actions and requests do not obtain a report admission here.
    """
    if scope.kind != "report" or len(scope.spans) != 1 or scope.text != raw:
        return
    span = scope.spans[0]
    if span.kind != "report" or (span.start, span.end) != (0, len(raw)):
        return
    item = propose(c, raw, day, c.turn if variant is None else variant, now)
    if not item or not isinstance(item.witness, Party):
        return
    evidence = item.witness
    if (item.details.get("move") not in ("wish", "decline")
            or evidence.kind not in ("reported", "refused") or evidence.turn != c.turn + 1
            or evidence.peer not in raw or evidence.root not in item.sources or evidence.turn not in item.sources):
        return
    return replace(item, details=dict(item.details, attribution="report", committed=False))
