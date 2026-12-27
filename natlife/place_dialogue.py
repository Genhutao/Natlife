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
