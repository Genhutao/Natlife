"""Load a matched pair of source and query readers for a live conversation."""

import json

from .claims_dynamics import Dynamics
from .continual import digest
from .place_evidence import Attach
from .place_survey import NAME, Survey, SurveyLens
from .place_voice import PlaceVoice
from .statement_source import ROOT, StatementReader


def verified(name, *, source):
    prefix = "statement_source_" if source else NAME
    if not name.startswith(prefix) or not name[len(prefix):].isalnum():
        raise ValueError("bad reader name")
    fn = name + "_train" if source else "train_" + name
    meta = json.loads((ROOT / "results" / (fn + ".json")).read_text("utf8"))
    path = ROOT / "adapters" / (name + ".pt")
    if meta.get("checkpoint") != path.name or meta["sha256"] != digest(path):
        raise ValueError("mismatched weights")
    return path


class DialogueSurvey(Survey):
    @classmethod
    def load(cls, source, lens):
        if source in ("statement_source_spatiala", "statement_source_motion"):
            verified(lens, source=False)
            return super().load(source, lens)
        if source != "statement_source_observedb":
            raise ValueError("unknown source schema")
        verified(lens, source=False)
        return cls(
            SurveyLens.load(lens),
            StatementReader.load(verified(source, source=True)),
            Dynamics.load(), Attach.load(), PlaceVoice.load("n1_claims_voice_place"),
        )


class CompoundPlaces:
    """Preserve multiple source modalities within one foreground message.

    The existing reader still makes every semantic decision. This wrapper only
    feeds complete clauses in order with monotonic temporary turns and then
    folds them back to the user-visible turn. If any clause fails, the original
    whole-message path is retained unchanged.
    """

    def __init__(self, inner):
        self.inner = inner

    def __getattr__(self, name):
        return getattr(self.inner, name)

    @staticmethod
    def clauses(text):
        import re

        return [part.strip() for part in re.split(
            r"[，,；;。]+|(?=但是|但|不过|可是)", text
        ) if part.strip()]

    def anchored(self, *args, **kwargs):
        return self.inner.anchored(*args, **kwargs)

    def step(self, state, text, turn, day, *, variant=0, without="", link=None, view=None):
        parts = self.clauses(text) if 0 < len(text) <= 384 and without != "memory" else []
        if len(parts) > 1 and len(parts) <= 6 and view is None:
            trace, readings = state, []
            for i, part in enumerate(parts):
                trace, reading = self.inner.step(
                    trace, part, turn + i, day, variant=variant, without=without, link=link
                )
                if reading is None:
                    readings = []
                    break
                readings.append(reading)
            if readings:
                from dataclasses import replace

                low, high = turn, turn + len(parts)
                rows = tuple(
                    replace(row, turn=turn) if low <= row.turn < high else row
                    for row in trace.rows
                )
                trace = replace(trace, rows=rows, pointed=turn)
                last = replace(
                    readings[-1],
                    sources=tuple(turn if low <= x < high else x for x in readings[-1].sources),
                )
                return trace, last
        return self.inner.step(
            state, text, turn, day, variant=variant, without=without, link=link, view=view
        )
