"""Use a floor-aware observation path with the independent correction path."""

import json

from .concept_train import ROOT
from .continual import digest
from .listening import Listener
from .listening_branched import Branched, REVISIT, load as load_previous
from .listening_edits import NAME, load as load_single

ATTENDING = "n1_listen_attending"
OBSERVATION = NAME + "floor1"


def checked(name):
    info = json.loads((ROOT / "results" / ("train_" + name + ".json")).read_text("utf8"))
    path = ROOT / "adapters" / (name + ".pt")
    if info.get("checkpoint") != path.name or info["sha256"] != digest(path):
        raise ValueError("unexpected listening checkpoint")
    return load_single(name)


def load(tag, observation=None):
    if tag != ATTENDING:
        return load_previous(tag)
    first, second = checked(observation or OBSERVATION), checked(REVISIT)
    return Listener(Branched(first.reader, second.reader).eval(), first.link, first.voice)
