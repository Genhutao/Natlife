"""Bounded, evidence-only follow-up on who else reported one proposition."""

from dataclasses import dataclass, replace

import torch
from torch import nn

from .claims_dynamics import judge
from .neural_dialogue import restore
from .place_order import ORDERS, OrderedLens, OrderedView
from .place_runtime import MINIMUM, PlaceLedger, PlaceReading, Places, project, unique
from .place_view import BOUND_SCHEMA, Lens
from .quantity_net import code
from .statement_source import CHECKPOINT, StatementReader

NAME = "n1_place_survey"
KINDS = (*ORDERS, "remaining")
SCHEMA = (*BOUND_SCHEMA, KINDS)


class SurveyLens(OrderedLens):
    def __init__(self):
        super().__init__()
        self.outputs = (*self.outputs[:-1], len(KINDS))
        self.decide = nn.Linear(self.decide.in_features, sum(self.outputs))

    @classmethod
    def start(cls, prior):
        model = cls()
        dst = model.state_dict()
        for k, v in prior.state_dict().items():
            block = dst[k]
            if k.startswith("decide."):
                block = block[:-1]
            block.copy_(v)
        return model

    @classmethod
    def load(cls, name):
        checkpoint = restore(name)
        if checkpoint["schema"] != SCHEMA:
            raise ValueError("unexpected survey checkpoint")
        model = cls()
        model.load_state_dict(checkpoint["model"])
        return model.eval()

    @torch.inference_mode()
    def read(self, texts):
        views = Lens.read(self, texts)
        ids = [i for i, v in enumerate(views) if v and v.act in ("outer", "nearest")]
        if ids:
            prob = self(*code([texts[i] for i in ids]))[-2].softmax(-1)
            for i, p in zip(ids, prob, strict=True):
                k = int(p.argmax())
                v = views[i]
                if k and float(p[k]) >= 0.77:
                    views[i] = OrderedView(
                        v.act, v.entity, v.person, min(v.confidence, float(p[k])), v.location, KINDS[k]
                    )
        return views


@dataclass(frozen=True)
class Selection:
    key: tuple
    value: str
    act: str
    speakers: tuple
    sources: tuple


@dataclass(frozen=True)
class SurveyLedger(PlaceLedger):
    selection: Selection | None = None


def remember(ledger, reading):
    """Ground an elliptical reference in the proof of the last delivered answer."""
    if not reading or reading.committed or reading.status not in ("closest", "source"):
        return ledger
    act = reading.action
    proof = tuple(
        r for r in ledger.rows
        if r.turn in reading.sources and r.key == ledger.focus and r.chain
    )
    if (
        not proof or act not in ("outer", "nearest")
        or len({r.value for r in proof}) != 1
        or {r.turn for r in proof} != set(reading.sources)
    ):
        return ledger
    names = tuple(dict.fromkeys(r.chain[0 if act == "outer" else -1] for r in proof))
    chosen = Selection(ledger.focus, proof[0].value, act, names, tuple(reading.sources))
    return SurveyLedger(**vars(ledger), selection=chosen)


class Survey(Places):
    @classmethod
    def load(cls, source, lens):
        # Delegate loading of the unchanged evidence selectors to the parent.
        if source not in ("statement_source_motion", "statement_source_spatiala"):
            raise ValueError("unknown source")
        from .claims_dynamics import Dynamics
        from .place_evidence import Attach
        from .place_voice import PlaceVoice

        return cls(
            SurveyLens.load(lens), StatementReader.load(CHECKPOINT.with_name(source + ".pt")),
            Dynamics.load(), Attach.load(), PlaceVoice.load("n1_claims_voice_place"),
        )

    def step(self, state, text, turn, day, *, variant=0, without="", link=None, view=None):
        if not view and 0 < len(text) <= 94:
            view = self.view.read([text])[0]
            if view is None:
                return state, None
        if getattr(view, "order", None) != "remaining":
            ledger, out = super().step(
                state, text, turn, day, variant=variant, without=without, link=link, view=view
            )
            return remember(ledger, out), out
        chosen = getattr(state, "selection", None)
        if (
            not chosen or without in ("memory", "focus") or day != state.day
            or turn != state.pointed + 1 or state.focus != chosen.key
            or (view.location and view.location != chosen.value)
            or (view.entity and view.entity != chosen.key[1]) or view.person
        ):
            return state, None
        live = state.live(turn, day)
        rows = tuple(r for r in live.rows if r.key == chosen.key)
        judged = judge(self.temporal, rows)
        if not judged or min(x.strength for x in judged) < MINIMUM:
            return state, None
        target = replace(
            view, act=chosen.act, entity=chosen.key[1], location=chosen.value, order="all"
        )
        slots = self.attach.select(judged, target, chosen.key, without=without)
        pool = [r for r in slots["via"] if r.chain and r.value == chosen.value]
        idx = 0 if chosen.act == "outer" else -1
        # A stale name without its actual support cannot anchor a second read.
        if {r.turn for r in pool if r.turn in chosen.sources} != set(chosen.sources):
            return state, None
        remainder = [r for r in pool if r.chain[idx] not in chosen.speakers]
        slots["via"] = remainder
        kind, proof, values, known, conflict = project(target, slots)
        if not proof:
            # Only make an uncertainty statement, not an assertion that no
            # person exists or that the initial report never happened.
            kind = "no_other"
        reply = self.voice.utter(kind, variant, T=chosen.key[1], **values)
        confid = min(view.confidence, *(x.strength for x in judged))
        out = PlaceReading(
            reply, unique(proof), confid, chosen.act, kind, tuple(x.status for x in judged),
            known, False, conflict,
        )
        # There is no unbounded dialogue stack and no fresh fact on a read.
        ledger = PlaceLedger(live.rows, chosen.key, turn, live.anchor, day, rows)
        return ledger, out
