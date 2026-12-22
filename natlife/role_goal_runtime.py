"""Bounded factual state for the N1 scene expert; no turn transcript or prompt."""

from dataclasses import dataclass, replace

import torch

from .role_goal_model import ROLES, Scene
from .role_goal_plan import NEEDS, Planner
from .timeline import decode, symbols

WINDOW = 8
LIMIT = 112
SIZES = (36, 16, 14)


@dataclass(frozen=True)
class Cue:
    ids: tuple = ()
    turn: int = 0

    @classmethod
    def copy(cls, text, turn):
        return cls(tuple(symbols(text)), turn) if text else cls()

    def value(self):
        return decode(self.ids)


@dataclass(frozen=True)
class State:
    role: str
    day: int
    updated: int
    goal: Cue = Cue()
    obstacle: str = "none"
    obj: Cue = Cue()
    peer: Cue = Cue()
    phase: str = "idle"
    mood: str = "none"
    mood_turn: int = 0
    decision_turn: int = 0
    visits: int = 0

    def valid(self, role, day, turn):
        return self.role == role and self.day == day and 0 < turn - self.updated <= WINDOW


@dataclass(frozen=True)
class Reply:
    text: str
    sources: tuple
    intent: str
    state: State
    action: str
    speech: str
    pace: str
    confidence: float

    def report(self):
        return {
            "operation": "role_goal",
            "event": self.intent,
            "phase": self.state.phase,
            "role": self.state.role,
            "mood": self.state.mood,
            "action": self.action,
            "speech": self.speech,
            "pace": self.pace,
            "obstacle": self.state.obstacle,
            "sources": list(self.sources),
            "goal_source": self.state.goal.turn,
            "partner_source": self.state.peer.turn,
            "object_source": self.state.obj.turn,
            "mood_source": self.state.mood_turn,
            "confidence": round(self.confidence, 4),
        }


@dataclass
class Motives:
    scene: Scene
    plan: Planner

    @classmethod
    def load(cls, name="n1_role_goal_general", policy="n1_role_goal_policy"):
        return cls(Scene.load(name), Planner.load(policy))

    @torch.inference_mode()
    def step(self, previous, text, turn, day, role):
        if role not in ROLES:
            return None, None
        if previous is not None and not previous.valid(role, day, turn):
            previous = None
        if not text.strip() or len(text) > LIMIT:
            return previous, None
        event = self.scene.parse([text])[0]
        # The second course randomly masks symbols. Reuse that learned task to
        # test a low-confidence continuation before it can alter the storyline.
        if (
            previous is not None
            and previous.goal.ids
            and 0.55 <= event[-1] < 0.975
            and event[0] in ("help", "purpose", "grant", "deny", "next", "line", "emotion")
            and not self.scene.stable(text, event[0])
        ):
            return previous, None
        return self.apply(previous, event, turn, day, role)

    @torch.inference_mode()
    def apply(self, previous, event, turn, day, role):
        intent, block, feeling, slots, certainty = event
        if intent == "pass" or len(slots) != 3 or certainty < 0.55:
            return previous, None
        if any(len(x) > n for x, n in zip(slots, SIZES, strict=True)):
            return previous, None
        goal, obj, peer = (Cue.copy(x, turn) for x in slots)
        if bool(obj.ids) != (block != "none"):
            return previous, None
        if intent in ("stop", "reset"):
            return None, None
        state = previous or State(role, day, turn)
        if intent == "cast":
            return (replace(state, peer=peer, updated=turn) if peer.ids else previous), None
        if intent == "scene":
            if not goal.ids or not obj.ids:
                return previous, None
            state = State(role, day, turn, peer=state.peer)
        if intent == "alter" and not (goal.ids or obj.ids):
            return previous, None
        if intent not in ("scene", "alter") and any(slots):
            return previous, None
        if goal.ids:
            state = replace(state, goal=goal, decision_turn=0)
        if obj.ids:
            state = replace(state, obj=obj, obstacle=block, decision_turn=0)
        if peer.ids:
            state = replace(state, peer=peer)
        if not state.goal.ids or not state.obj.ids:
            # First half of a split instruction. No assumption about missing facts.
            return (replace(state, updated=turn) if intent == "alter" else previous), None
        obs = (intent, state.phase, state.mood, feeling, state.obstacle, NEEDS[bool(state.goal.ids)])
        decision, confidence = self.plan.transition.infer(obs)
        phase, mood, act, action, pace = decision
        if confidence < 0.65 or act == "silent":
            return previous, None
        text = self.plan.utter(
            role, decision, state.goal.value(), state.obj.value(), state.peer.value(), state.visits
        )
        if not text:
            return previous, None
        perceived = turn if feeling != "none" or mood != state.mood else state.mood_turn
        decision_turn = turn if intent in ("grant", "deny") else state.decision_turn
        state = replace(
            state,
            phase=phase,
            mood=mood,
            updated=turn,
            mood_turn=perceived,
            decision_turn=decision_turn,
            visits=state.visits + 1,
        )
        refs = (
            turn,
            state.goal.turn,
            state.obj.turn if action != "none" else 0,
            state.peer.turn,
            state.mood_turn,
            state.decision_turn,
        )
        return state, Reply(
            text,
            tuple(sorted(set(refs) - {0})),
            intent,
            state,
            action,
            act,
            pace,
            min(certainty, confidence),
        )
