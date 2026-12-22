"""Short-lived projected role actions, separate from actual partner decisions."""

from dataclasses import dataclass, replace

import torch

from .neural_dialogue import restore
from .role_continuity_model import PRESENTATION, SCHEMA, GoalVoice, Reader
from .role_goal_model import ROLES
from .role_goal_plan import MOTION, Planner, Speller
from .role_goal_runtime import LIMIT, SIZES, Cue, Motives, Reply, State


@dataclass(frozen=True)
class RoleState(State):
    possibility: str = ""
    possibility_turn: int = 0
    detached: bool = False


@dataclass(frozen=True)
class RoleReply(Reply):
    def report(self):
        row = super().report()
        row.update(
            hypothetical=self.state.possibility or None,
            hypothetical_source=self.state.possibility_turn,
            decision_source=self.state.decision_turn,
            detached=self.state.detached,
        )
        return row


def as_role(state):
    if state is None or isinstance(state, RoleState):
        return state
    return RoleState(**vars(state))


class Continuity(Motives):
    """Same public step as Motives. Leave the original checkpoint path alone."""

    @classmethod
    def load(cls, name="role_continuity_avg50", policy="n1_role_goal_policy"):
        data = restore(name)
        if data["schema"] != SCHEMA:
            raise ValueError("incompatible role continuation checkpoint")
        scene = Reader()
        scene.load_state_dict(data["reader"])
        voice = Speller(PRESENTATION, *data["dictionary"])
        voice.load_state_dict(data["voice"])
        plan = Planner.load(policy)
        plan.voices[1] = GoalVoice(plan.voices[1], voice)
        if "motion" in data:
            if data["motion_schema"] != MOTION:
                raise ValueError("incompatible role action projection")
            movement = Speller(MOTION, *data["motion_dictionary"])
            movement.load_state_dict(data["motion"])
            plan.voices[2] = movement
        return cls(scene.eval(), plan.eval())

    @torch.inference_mode()
    def signal(self, previous, text, turn, day, role):
        """Offer a cast signal only for a confident, scoped line or a real exit."""
        if (
            role not in ROLES
            or previous is None
            or not previous.valid(role, day, turn)
            or not text
            or not text.strip()
            or len(text) > LIMIT
        ):
            return None
        intent, obstacle, mood, slots, confidence = self.scene.parse([text])[0]
        if confidence < 0.95 or slots != ("", "", "") or obstacle != "none" or mood != "none":
            return None
        if intent == "stop":
            return "role_exit"
        if intent == "line":
            return "role_keep"
        return None

    @torch.inference_mode()
    def apply(self, previous, event, turn, day, role):
        intent, block, mood, slots, certainty = event
        if (
            intent == "pass"
            or certainty < 0.55
            or len(slots) != 3
            or any(len(x) > size for x, size in zip(slots, SIZES, strict=True))
        ):
            return previous, None
        before = as_role(previous)
        if intent == "redirect":
            if not before or not before.goal.ids or block != "none" or not slots[0] or any(slots[1:]):
                return previous, None
            # An explicitly discarded obstacle loses its decision, object and mood
            # evidence. Keep only the two participants and the new goal.
            pending = RoleState(
                role,
                day,
                turn,
                goal=Cue.copy(slots[0], turn),
                peer=before.peer,
                phase="moving",
                visits=before.visits,
                detached=True,
            )
            return self._project(previous, pending, intent, "redirect", turn, certainty)

        if intent in ("if_deny", "if_grant", "resume", "line", "next", "purpose"):
            if any(slots) or block != "none" or before is None or not before.goal.ids:
                return previous, None
            if intent in ("if_deny", "if_grant"):
                if not before.obj.ids:
                    return previous, None
                pending = replace(before, possibility=intent, possibility_turn=turn)
                return self._project(previous, pending, intent, intent, turn, certainty)
            if before.detached:
                mode = "explain" if intent == "purpose" else "progress"
                return self._project(previous, before, intent, mode, turn, certainty)
            if before.possibility and intent in ("line", "next"):
                return self._project(previous, before, intent, before.possibility, turn, certainty)
            if intent == "resume":
                event = ("next", block, mood, slots, certainty)

        if before is not None:
            if intent in ("scene", "alter", "cast", "resume", "deny", "grant", "help"):
                before = replace(before, possibility="", possibility_turn=0)
            if intent == "cast" and slots[2] and slots[2] != before.peer.value():
                phase = "blocked" if before.obj.ids else before.phase
                before = replace(before, decision_turn=0, mood="none", mood_turn=0, phase=phase)
            if intent == "alter" and slots[1]:
                before = replace(before, detached=False)
            if intent == "alter" and slots[0] and not slots[1] and before.detached:
                pending = replace(before, goal=Cue.copy(slots[0], turn))
                return self._project(previous, pending, intent, "redirect", turn, certainty)
        state, reply = super().apply(before, event, turn, day, role)
        if state is before and reply is None and intent not in ("stop", "reset"):
            return previous, None
        state = as_role(state)
        if reply is None:
            return state, None
        return state, RoleReply(**{**vars(reply), "state": state, "intent": intent})

    def _project(self, previous, pending, intent, mode, turn, certainty):
        action = "none"
        speech = mode
        pace = "normal"
        if mode in ("if_deny", "if_grant"):
            # Retrieve the action from the trained transition on a branch. Never
            # copy that branch's phase, mood or permission into factual history.
            obs = (mode[3:], pending.phase, pending.mood, "none", pending.obstacle, "present")
            decision, confidence = self.plan.transition.infer(obs)
            if confidence < 0.65 or decision[2] == "silent":
                return previous, None
            _, _, speech, action, pace = decision
            certainty = min(certainty, confidence)
        line = self.plan.utter(
            pending.role,
            (pending.phase, pending.mood, mode, action, pace),
            pending.goal.value(),
            pending.obj.value(),
            pending.peer.value(),
            pending.visits,
        )
        if not line:
            return previous, None
        state = replace(pending, updated=turn, visits=pending.visits + 1)
        refs = {
            turn,
            state.goal.turn,
            state.peer.turn,
            state.obj.turn,
            state.mood_turn,
            state.possibility_turn,
            state.decision_turn,
        }
        return state, RoleReply(
            line, tuple(sorted(refs - {0})), intent, state, action, speech, pace, certainty
        )
