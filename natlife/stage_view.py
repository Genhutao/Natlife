"""A short-lived view of accepted play, with no physical or preference write path.

A completed performance may be recalled as an event. It cannot be continued,
used as a real-world possession or shared again after exit. A requested
recipient is not evidence that the recipient independently wanted the item.
"""
from collections import Counter
from dataclasses import dataclass, replace

import re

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
    "linked": "PQX", "not_reported": "PQX", "not_addressed": "PQX",
}
WRITES = {"reserve": "addressed", "wish": "reported", "decline": "refused"}
READS = frozenset(("for_peer", "no_portion", "want", "reported_want", "unknown_want",
                   "unknown_request", "by_you", "no_desire", "not_reported", "not_addressed"))
# Calibrated on the frozen review-only role utterances, using both states
# per item; the reader keeps uncertain outputs as deferrals.
CONFIDENCE = 0.65
EXIT_RECALL = re.compile(r"(?:刚才|上一句|刚才那只|那只猫|小猫|你刚才|角色刚才|刚才角色).{0,12}(?:说|讲|回答|回)(?:了)?(?:什么|啥)|(?:复述|重复).{0,12}(?:刚才|上一句)")


@dataclass(frozen=True)
class Party:
    root: int
    turn: int
    kind: str
    peer: str
    amount: str = ""
    negative: str = ""
    object: str = ""


@dataclass(frozen=True)
class Linked:
    """Two independent in-scene facts: a reported want and a user request."""

    desire: Party
    request: Party


@dataclass(frozen=True)
class StageFacts:
    """Three or four independently typed facts from one complete stage utterance."""

    items: tuple[Party, ...]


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
    facts: tuple[Party, ...] = ()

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
        if focus is None:
            return bool(
                self.edible and c.active_role == self.kind
                and getattr(c, "_origin", lambda _: None)("actor") == self.root
            )
        return bool(
            focus.live(c, day, now) and focus.root == self.root
            and focus.frame.kind == self.kind and focus.frame.object == self.prop
            and focus.frame.role == self.role and focus.frame.edible == self.edible
        )

    def context(self, evidence=None):
        item = evidence if evidence is not None else self.evidence
        return ("past" if self.exit else "playing", item.kind if item else "empty", self.edible)


def _record(memory, item):
    facts = memory.facts or ((memory.evidence,) if memory.evidence else ())
    kept = tuple(x for x in facts if not (x.kind == item.kind and x.peer == item.peer))
    prop = memory.prop
    if not prop and getattr(item, "object", ""):
        prop = item.object
    return replace(memory, prop=prop, evidence=item, facts=(*kept, item)[-8:])


def _pool(memory):
    return memory.facts or ((memory.evidence,) if memory.evidence else ())


def _choose(memory, intent, peer=""):
    facts = _pool(memory)
    if intent == "whose_desire":
        if peer:
            # A concrete inquiry follows that party through both an attributed
            # desire and a request made on their behalf. A request is not a
            # substitute for hearing that person's own preference.
            for item in reversed(facts):
                if item.peer == peer and item.kind in ("reported", "addressed", "refused"):
                    return item
        for item in reversed(facts):
            if item.kind == "reported":
                return item
        if peer:
            for item in reversed(facts):
                if item.kind in ("addressed", "refused"):
                    return item
    elif intent in ("for_whom", "sponsor"):
        for item in reversed(facts):
            if item.kind == "addressed":
                return item
    elif intent == "refused":
        for item in reversed(facts):
            if item.kind == "refused":
                return item
    return None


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
        mood = out.get("mood", "neutral")
        stage = getattr(c, "scene_focus", None)
        if stage is None:
            kind = out.get("stage", {}).get("kind")
            if kind in PERSONAS and kind == c.active_role:
                label = {"cat": "小猫", "knight": "骑士", "villain": "反派"}[kind]
                return Memory(day, c.turn, now, kind, label, "", True,
                              mood if mood in MOODS else "neutral")
            return
        if stage.root != c.turn or not stage.live(c, day, now):
            return
        frame = stage.frame
        if (
            frame.kind not in PERSONAS or frame.kind != c.active_role or not frame.action
            or frame.direction != "actor" or frame.direction_score < 0.90 or frame.confidence < 0.90
            or not 0 < len(frame.role) <= 20 or not frame.role.isalnum()
            or not 0 < len(frame.object) <= 14 or not frame.object.isalnum()
        ):
            return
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
        if move == "linked":
            witness = getattr(c, "witness", None)
            if isinstance(witness, Linked):
                items = (witness.desire, witness.request)
                exact_pair = witness.desire.kind == "reported" and witness.request.kind == "addressed"
                fallback = witness.request
            elif isinstance(witness, StageFacts):
                items = witness.items
                exact_pair = 2 <= len(items) <= 4
                fallback = items[-1] if items else None
            else:
                items, exact_pair, fallback = (), False, None
            obj = items[0].object if items else ""
            if (prior.exit or not prior.edible or not exact_pair or fallback is None
                    or any(not isinstance(x, Party) or x.root != prior.root or x.turn != c.turn
                           or x.kind not in ("reported", "addressed", "refused")
                           or x.object != obj or x.peer not in out.get("text", "")
                           or c.turn not in out["sources"] for x in items)
                    or not prior.root in out["sources"]
                    or not obj or not obj.isalnum() or len(obj) > 14
                    or obj not in out.get("text", "")
                    or (prior.prop and prior.prop != obj)):
                return
            facts = prior.facts or ((prior.evidence,) if prior.evidence else ())
            kept = tuple(x for x in facts if not any(
                x.kind == item.kind and x.peer == item.peer for item in items
            ))
            return replace(prior, prop=obj, evidence=fallback,
                           facts=(*kept, *items)[-8:])
        if move in WRITES:
            evidence = getattr(c, "witness", None)
            if (prior.exit or not prior.edible or not isinstance(evidence, Party)
                    or evidence.turn != c.turn or evidence.root != prior.root or not evidence.peer
                    or evidence.kind != WRITES[move] or c.turn not in out["sources"]):
                return
            return _record(prior, evidence)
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
                return replace(prior, evidence=both, facts=(both,))
            return replace(prior, evidence=None, facts=())
        if op.get("move") == "decline":
            return replace(prior, evidence=None, facts=())
        return prior
    if out.get("style") == "word_use" and op.get("intent") == "sharing":
        if op.get("move") in ("ask", "give", "decline", "withdraw", "transfer", "revise",
                              "stock", "split", "reported"):
            return replace(prior, evidence=None, facts=())
        return prior
    if out.get("style") in ("verbatim", "request", "role_prompt", "language"):
        return
    # Unrelated speech within the same role can retain the stage but cannot
    # license a new attributed response to an old third party's supposed wish.
    return replace(prior, evidence=None, facts=())


def explanation(move):
    if move in WRITES:
        return "这次记录的是剧情内的请求、意愿或拒绝，实际没有交付物品。"
    if move in READS:
        return "回查发出请求的人和请求所指的人，分开核对有没有本人意愿的依据。"
    if move in ("mask", "prop", "in_scene"):
        return "只把刚才的剧情当作扮演经历，核对角色或道具。"
    if move in ("not_reported", "not_addressed"):
        return "逐个核对被问的人和已有事实；替人请求或另一人的转述不等于本人意愿。"
    return "核对扮演状态和实际能做的事，角色动作没有变成现实记录。"


def _clauses(text):
    # Clause boundaries are syntactic; the learned reader still chooses every
    # semantic role. Include both punctuation and explicit contrast connects.
    return [part.strip() for part in re.split(r"[，,；;。]+|(?=但是|但|不过|可是)", text) if part.strip()]


def _food(c, text, memory):
    """Use a stored prop or the learned locator when the role began without one."""
    if memory.prop:
        return memory.prop
    reader = getattr(c.system, "food_span", None)
    if reader is None:
        return ""
    found = reader.scan(text)
    return found.text if found else ""


def _linked(model, memory, c, text, variant):
    parts = _clauses(text)
    if not 2 <= len(parts) <= 4 or any(ch in text for ch in "?？"):
        return None
    phase = "past" if memory.exit else "playing"
    state = (phase, "empty", memory.edible)
    cues = []
    for part in parts:
        # A leading contrast connector stays in the user's wording, while the
        # typed reader sees the clause it actually introduces.
        probe = re.sub(r"^(?:但是|但|不过|可是|而且|另外|同时)[，,\s]*", "", part)
        cue = model.encoder.scan(probe, state)
        if (cue.intent, cue.move) not in (
            ("peer_desire", "wish"), ("to_peer", "reserve"), ("peer_refusal", "decline")
        ) or cue.score < CONFIDENCE or not cue.peer:
            return None
        if cue.move == "reserve" and not cue.amount:
            return None
        cues.append(cue)
    foods = {value for part in parts if (value := _food(c, part, memory))}
    if len(foods) != 1:
        return None
    prop = next(iter(foods))
    kinds = {"wish": "reported", "reserve": "addressed", "decline": "refused"}
    pairs = {(kinds[cue.move], cue.peer) for cue in cues}
    if len(pairs) != len(cues):
        return None
    if len(cues) == 2 and not (
        (cues[0].intent, cues[0].move, cues[1].intent, cues[1].move)
        == ("peer_desire", "wish", "to_peer", "reserve")
    ):
        return None
    if len(cues) > 2 and "reported" not in {k for k, _ in pairs} and "addressed" not in {k for k, _ in pairs}:
        return None
    choice = VARIANTS[variant % len(VARIANTS)]
    lines = []
    for offset, cue in enumerate(cues):
        form_choice = VARIANTS[(variant + offset) % len(VARIANTS)]
        line = model.voice.spell((cue.move, form_choice))
        values = dict(X=prop, P=cue.peer, Q=cue.amount)
        needed = ARGUMENTS[cue.move]
        if (not line or Counter(k for k in line if k in values) != Counter(needed)
                or any(not values.get(k) for k in needed)):
            return None
        lines.append("".join(values.get(ch, ch) for ch in line))
    gesture = model.manner.spell((memory.kind, memory.mood, choice))
    if not gesture:
        return None
    spoken = gesture + "".join(lines)
    root = memory.root
    turn = c.turn + 1
    items = tuple(
        Party(root, turn, kinds[cue.move], cue.peer, cue.amount, object=prop)
        for cue in cues
    )
    report = dict(
        event="word_use", intent="stage_view", move="linked", release=False,
        actor_source=root, origin=turn, confidence=round(min(cue.score for cue in cues), 6),
        scene_only=True, performed=False, object=prop,
        explanation="分别记下转述、替人请求或拒绝的主体；没有交付实物。",
    )
    report["mood"] = memory.mood
    witness = Linked(items[0], items[1]) if len(items) == 2 else StageFacts(items)
    return Proposal(spoken, (root, turn), report, witness=witness)



def _exit_recall(c, memory, text, variant):
    """Exit a scene and quote the prior role utterance from L1 in one committed turn."""
    if not text or getattr(c, "active_role", "none") == "none" or not EXIT_RECALL.search(text):
        return
    tape = getattr(c, "tape", None)
    codes = getattr(tape, "answer", ())
    if not codes:
        return
    prior = "".join(map(chr, codes))
    if not prior.strip():
        return
    options = (
        f"好，现在退出角色。刚才那只猫说的是「{prior}」。",
        f"角色到这里结束。上一句原话是「{prior}」。",
        f"好，不继续演了。刚才我说的是「{prior}」。",
        f"已退出角色。上一轮的回复是「{prior}」。",
    )
    report = dict(
        event="role_prompt", intent="exit", move="back", release=True,
        actor_source=memory.root, origin=c.turn, confidence=0.99,
        scene_only=True, performed=False, role_recall=True,
        explanation="退出角色并从上一轮逐字缓冲回查该角色的原话。",
    )
    return Proposal(options[variant % len(options)], (c.turn, c.turn + 1), report)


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
    if re.search(r"退出角色|结束扮演|别演了|不演了", text):
        recalled = _exit_recall(c, memory, text, variant)
        if recalled is not None:
            return recalled
    linked = _linked(model, memory, c, text, variant)
    if linked is not None:
        return linked
    cue = model.encoder.scan(text, memory.context())
    evidence = memory.evidence
    if memory.facts:
        chosen = _choose(memory, cue.intent, cue.peer if cue.intent == "whose_desire" else "")
        if chosen is not None and chosen is not evidence:
            evidence = chosen
            cue = model.encoder.scan(text, memory.context(evidence))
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
    prop = memory.prop
    if action:
        if memory.exit or not memory.edible or not cue.peer:
            return
        prop = _food(c, text, memory)
        if not prop:
            return
        evidence = Party(memory.root, c.turn+1, WRITES[move], cue.peer, cue.amount, object=prop)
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
    if cue.intent == "whose_desire" and cue.peer and evidence:
        # The typed state contains a concrete person. Answer about that person,
        # rather than silently substituting whichever fact happened to be last.
        if evidence.peer != cue.peer:
            move = "not_addressed" if evidence.kind == "addressed" else "not_reported"
        elif evidence.kind == "addressed":
            move = "unknown_want"
        elif evidence.kind == "reported":
            move = "want"
        elif evidence.kind == "refused":
            move = "no_desire"
    choice = VARIANTS[variant % len(VARIANTS)]
    line = model.voice.spell((move, choice))
    values = dict(N=getattr(c.system, "public_name", None) or "N1", R=memory.role,
                  X=prop or memory.prop,
                  P=evidence.peer if evidence else "",
                  Q=(cue.peer if move in ("not_reported", "not_addressed") else
                     evidence.amount if evidence else ""))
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
        report["object"] = prop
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
