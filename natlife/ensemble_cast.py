"""Combine the neural speaker/scene heads without concatenating prior user messages."""

from dataclasses import dataclass, replace

import torch

from .cast_memory import Moment, Proposal
from .theatre_model import Interpretation


@dataclass(frozen=True)
class Casting:
    reading: Interpretation
    proposal: Proposal
    other: Moment | None
    name: torch.Tensor | None
    confidence: float
    terse: bool


def interpret(theatre, text, role, prior, third, day, turn, *, ablate=""):
    # Different in-sentence facts share one time step. The user and the role
    # have distinct learned addresses. A third party uses an independent lane.
    person = theatre.perspective.perceive(text)
    scene = theatre.perceive(text)
    binding = theatre.memory.binding
    user, actor, other = person.names
    empty = torch.zeros_like(user)
    transition = person.direction
    steps = []

    def add(cue, word=None):
        steps.append(Interpretation(cue, word if word is not None else empty, 1.0))

    if transition in ("cat", "knight", "villain"):
        if actor.any():
            add("alias_" + transition, actor)
        else:
            add("enter_" + transition)
    elif transition == "named" and actor.any():
        add("enter_named", actor)
    elif transition in ("stay", "exit"):
        add(transition)
    elif actor.any():
        add("your_name", actor)
    if person.wipe != "none":
        add("erase_my_name" if person.wipe == "peer" else "erase_your_name")
    if user.any():
        add("my_name", user)
    if person.question in ("self", "peer"):
        add("ask_my_name" if person.question == "peer" else "ask_your_name")
    if not steps:
        # The first head was trained on scenes, the second on names and role changes.
        # Resolve disagreement using their independent certainty rather than raw text.
        agreement = person.certainty[0]
        if (
            scene.cue
            in (
                "my_name",
                "your_name",
                "ask_my_name",
                "ask_your_name",
                "erase_my_name",
                "erase_your_name",
            )
            or scene.cue.startswith(("enter_", "alias_"))
            or scene.cue in ("stay", "exit")
        ):
            if agreement > 0.85 or scene.confidence < 0.86 or other.any():
                scene = Interpretation("plain", empty, 1.0)
        steps.append(scene)
    proposal = None
    change = None
    changed_name = None
    current = role
    for i, reading in enumerate(steps):
        decision = binding.propose(reading, current, prior, day, turn, ablate=ablate, same_message=i > 0)
        prior = decision.updated
        if decision.signal in ("named", "cat", "knight", "villain", "role_exit"):
            change = decision.signal
            current = "none" if change == "role_exit" else change
            if change == "named":
                changed_name = reading.entity
        if proposal is None or (change is None or i == len(steps) - 1 and person.question != "none"):
            proposal = decision
            scene = reading
    if other.any():
        third = binding.propose(
            Interpretation("my_name", other, 1.0), "none", third, day, turn, ablate=ablate
        ).updated
        if proposal.signal is None:
            proposal = replace(proposal, signal="role_talk" if role != "none" else "other")
    if person.question == "other":
        scene = Interpretation("ask_my_name", empty, 1.0)
        recall = binding.propose(
            scene, "none", third, day, turn, ablate=ablate, same_message=bool(other.any())
        )
        third = recall.updated
        proposal = replace(
            recall,
            signal="role_talk" if current != "none" else "other",
            route="copy" if recall.source else "unknown",
        )
    if person.concise and person.question != "none" and proposal.source:
        proposal = replace(proposal, route="copy")
    # State transition and response realization may come from different clauses.
    proposal = replace(proposal, updated=prior, signal=change or proposal.signal)
    return Casting(
        scene,
        proposal,
        third,
        changed_name,
        person.certainty[0],
        person.concise and person.question != "none",
    )
