"""Opt-in transition adapter for the existing short-term graph."""

import json

from .continual import digest
from .episode_graph import EpisodeGraph
from .episode_graph_reader import ROOT


def load(name):
    if not name.startswith("episode_transition_") or not name.removeprefix("episode_transition_").isalnum():
        raise ValueError("unknown transition reader")
    metadata = json.loads((ROOT / "results" / ("train_" + name + ".json")).read_text("utf8"))
    path = ROOT / "adapters" / (name + ".pt")
    if metadata["checkpoint"] != path.name or digest(path) != metadata["sha256"]:
        raise ValueError("different transition checkpoint")
    return EpisodeGraph.load(path)
