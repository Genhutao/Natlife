"""Runtime glue: habit arbitration -> NatlifeModel route hint -> outcome feedback."""

from __future__ import annotations

from typing import Any, Iterable

import torch

from .habits import HabitArbiter, HabitDecision, HabitLibrary
from .model import NatlifeModel


class HabitRuntime:
    def __init__(self, library: HabitLibrary, arbiter: HabitArbiter | None = None,
                 model: NatlifeModel | None = None) -> None:
        self.library = library
        self.arbiter = arbiter or HabitArbiter(library)
        self.model = model

    def begin(self, cues: Iterable[str] | str, *, scope: str = "personal",
              signals: dict[str, Any] | None = None, now: str | None = None) -> HabitDecision:
        return self.arbiter.decide(cues, scope=scope, signals=signals, now=now)

    def act(self, input_ids: torch.Tensor, cues: Iterable[str] | str, *,
            scope: str = "personal", signals: dict[str, Any] | None = None,
            state_vec: torch.Tensor | None = None, labels: torch.Tensor | None = None,
            now: str | None = None) -> tuple[HabitDecision, dict[str, Any] | None]:
        """Decide fast/deliberate and, if a model is attached, run it.

        Habit path passes the habit's expert subset as route_hint; every other
        mode (deliberate/verify/clarify/blocked) does NOT force a habit route.
        """
        decision = self.begin(cues, scope=scope, signals=signals, now=now)
        if decision.mode == "blocked":
            return decision, None  # external gate: do not execute model/action
        if self.model is None:
            return decision, None
        route_hint = decision.expert_ids if decision.mode == "habit" else None
        out = self.model(input_ids, labels=labels, state_vec=state_vec, route_hint=route_hint)
        return decision, out

    def finish(self, decision: HabitDecision, success: bool, *, verified: bool = True,
               a_value: float | None = None, now: str | None = None):
        return self.arbiter.record_outcome(decision, success, verified=verified,
                                           a_value=a_value, now=now)
