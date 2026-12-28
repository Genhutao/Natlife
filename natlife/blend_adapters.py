"""Parameter-space interpolation between a selected LoRA and its grown child.

Inspired by I-LoRA's dual-memory replay through mode connectivity. The child
must record the selected parent hash and contain the parent delta in its
initial rank prefix. t=0 reproduces the parent delta, t=1 reproduces the child.
"""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path

import torch

from .continual import digest

ROOT = Path(__file__).resolve().parent.parent
STORE = ROOT / "natlife" / "adapters"
RESULTS = ROOT / "natlife" / "results"


def effective_scale(blob):
    return float(blob["alpha"]) / float(blob["r"])


def blend_state(parent_blob, child_blob, t):
    if not 0.0 <= t <= 1.0:
        raise ValueError("t must be in [0,1]")
    pr, cr = int(parent_blob["r"]), int(child_blob["r"])
    if pr > cr:
        raise ValueError("parent rank exceeds child rank")
    ps, cs = effective_scale(parent_blob), effective_scale(child_blob)
    pstate, cstate = parent_blob["state_dict"], child_blob["state_dict"]
    if set(pstate) != set(cstate):
        raise ValueError("adapter layouts differ")
    out = {}
    for key in sorted(cstate):
        c = cstate[key]
        p = pstate[key]
        if key.endswith(".A"):
            aligned = c.new_zeros(c.shape)
            aligned[:pr].copy_(p)
        elif key.endswith(".B"):
            aligned = c.new_zeros(c.shape)
            aligned[:, :pr].copy_(p.to(c.dtype) * (ps / cs))
        else:
            raise ValueError("unexpected LoRA tensor " + key)
        if tuple(aligned.shape) != tuple(c.shape):
            raise ValueError("shape mismatch " + key)
        out[key] = (aligned * (1.0 - t) + c * t).detach().cpu()
    return int(child_blob["r"]), float(child_blob["alpha"]), out


def run(parent, child, out, t, tag):
    if not tag.replace("_", "").isalnum():
        raise ValueError("invalid tag")
    parent, child, out = Path(parent).resolve(), Path(child).resolve(), Path(out).resolve()
    if out.exists():
        raise FileExistsError(out)
    pblob = torch.load(parent, map_location="cpu", weights_only=True)
    cblob = torch.load(child, map_location="cpu", weights_only=True)
    psha = digest(parent)
    if cblob.get("meta", {}).get("parent_sha256") != psha:
        raise ValueError("child did not grow from this exact parent")
    if pblob.get("meta", {}).get("base") != cblob.get("meta", {}).get("base"):
        raise ValueError("frozen base differs")
    r, alpha, state = blend_state(pblob, cblob, t)
    meta = dict(cblob.get("meta", {}))
    meta["blend"] = dict(
        method="linear_lora_parameter_interpolation", t=t,
        parent=str(parent), parent_sha256=psha,
        child=str(child), child_sha256=digest(child),
    )
    tmp = out.with_suffix(out.suffix + ".tmp")
    torch.save(dict(r=r, alpha=alpha, state_dict=state, meta=meta), tmp)
    tmp.replace(out)
    report = dict(
        tag=tag, path=str(out.relative_to(ROOT)), sha256=digest(out),
        rank=r, alpha=alpha, t=t, parent=meta["blend"]["parent"],
        parent_sha256=psha, child=meta["blend"]["child"],
        child_sha256=meta["blend"]["child_sha256"],
        formula="A_t=(1-t)A_parent+tA_child; B_t=(1-t)B_parent_scaled+tB_child",
        scope="Two dead-weight checkpoints, no optimizer state. Factor interpolation, not interpolation of generated text.",
    )
    path = RESULTS / f"blend_{tag}.json"
    if path.exists():
        raise FileExistsError(path)
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf8")
    print(report["path"], report["sha256"], flush=True)
    return report


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--parent", required=True, type=Path)
    ap.add_argument("--child", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--t", required=True, type=float)
    ap.add_argument("--tag", required=True)
    args = ap.parse_args()
    run(args.parent, args.child, args.out, args.t, args.tag)
