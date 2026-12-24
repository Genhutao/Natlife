"""Load matched and cross-swapped readers over exactly one disposable Adhara2."""

from copy import deepcopy

import torch

from .native_metric import load as load_metric
from .native_metric_pointer import with_pointer
from .native_telling_fit import NAME, manifest
from .native_trace_fit import ROOT, STORE, digest


def load(tag=NAME):
    if not tag.replace("_", "").isalnum():
        raise ValueError(tag)
    metadata = manifest(tag)
    path = STORE / (tag + ".pt")
    if digest(path) != metadata["sha256"]:
        raise ValueError("checkpoint mismatch")
    for name, h in metadata["sources"].items():
        if digest(ROOT / name) != h:
            raise ValueError("training source changed " + name)
    _, models, info, ledger = load_metric()
    before = with_pointer(models["scalar"])
    blob = torch.load(path, map_location="cpu", weights_only=True)
    if blob["parents"] != {
        "native_trace_v10": info["trace"],
        "confirmation9": info["evidence"],
    }:
        raise ValueError("incompatible parents")
    for k in ("parents", "sources", "steps", "seed"):
        if blob[k] != metadata[k]:
            raise ValueError(k)
    net = deepcopy(before.net)
    status = deepcopy(before.status)
    net.load_state_dict(blob["net"], strict=True)
    status.load_state_dict(blob["status"], strict=True)
    for name in (
        "relations",
        "empty",
        "frame_gain",
        "cue_gain",
        "shift",
        "sensitivity",
    ):
        if not torch.equal(getattr(net, name), getattr(before.net, name)):
            raise ValueError("address projection drift")
    ledger["telling"] = set(blob["inputs"])
    shared = {}
    for key in ("baseline", "reader", "status", "both"):
        model = with_pointer(models["scalar"])
        if key in ("reader", "both"):
            model.net = net
        if key in ("status", "both"):
            model.status = status
        shared[key] = model
    return shared, dict(**info, telling=metadata["sha256"]), ledger
