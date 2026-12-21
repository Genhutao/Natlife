"""Check utterance parsing, continuation policy and generated messages on DirectML."""

import argparse
import json
import warnings
from random import Random
from unittest.mock import patch

import torch
from torch.nn import functional as F

from .afterthought import STYLES, Continuation
from .afterthought_train import batch
from .afterthought_voice import variants_for
from .concept_train import ROOT
from .continual import digest
from .dialogue_state import MOODS, ROLES
from .dialogue_voice import VARIANTS
from .gpu_check import rotation
from .neural_dialogue import entity_tensor
from .nuance_data import nuanced
from .theatre_model import Theatre
from .timeline import batch_text


@torch.inference_mode()
def gpu(name):
    import neural.model as neural
    import torch_directml as dml

    torch.set_num_threads(2)
    theatre = Theatre.load(name)
    pov = theatre.perspective
    cont = Continuation.load(theatre.memory.binding)
    rng = Random(722010)
    utterances = batch_text([nuanced(rng).text for _ in range(64)])
    *vectors, y = batch(rng, cont.policy.cues, 1536)
    rows = [(s, r, j) for s in STYLES for r in ROLES for j in range(VARIANTS)]
    refs = [variants_for(r, s)[j].replace("#", "松石") for s, r, j in rows]

    def one(x, n):
        return F.one_hot(torch.tensor(x), n).float()

    speech = (
        one([STYLES.index(s) for s, r, j in rows], len(STYLES)),
        one([ROLES.index(r) for s, r, j in rows], len(ROLES)),
        torch.zeros(len(rows), len(MOODS)),
        one([j for s, r, j in rows], VARIANTS),
        entity_tensor("松石").repeat(len(rows), 1),
    )

    def run(device):
        for m in (pov, cont.policy, cont.voice):
            m.to(device)
            assert all(p.device == device for p in m.parameters())
        out = pov(*(x.to(device) for x in utterances))[:-1]
        result = cont.policy(*(x.to(device) for x in vectors))
        assert all(x.device == device for x in (*out, *result))
        voice = cont.voice.generate(*(x.to(device) for x in speech), limit=64)
        return [t.cpu() for t in (*out, *result)], voice

    device = dml.device()
    cpu, c = run(torch.device("cpu"))
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message=".*will fall back to run on the CPU.*")
        with patch.object(neural, "_apply_rope", rotation(pov.attn_config.head_dim, device)):
            hw, d = run(device)
    counts = []
    errors = []
    for j, (x, z) in enumerate(zip(cpu, hw, strict=True)):
        errors.append(float((x - z).abs().max()))
        same = (x > 0) == (z > 0) if j in (4, 5) else x.argmax(-1) == z.argmax(-1)
        counts.append(int(same.reshape(len(x), -1).all(1).sum()))
    identical = sum(x == z for x, z in zip(c, d, strict=True))
    parameters = {
        k: digest(ROOT / "adapters" / f"{k}.pt") for k in (name, "n1_afterthought", "n1_after_voice")
    }
    return dict(
        models=parameters,
        device=dml.device_name(0).strip("\0"),
        torch=str(torch.__version__),
        expected=[len(t) for t in cpu],
        same=counts,
        errors=errors,
        same_voice=identical,
        total_voice=len(c),
        voice_exact=sum(x == (v, True) for x, v in zip(c, refs, strict=True)),
        policy_right=int((cpu[-2].argmax(-1) == y).sum()),
        policy_items=len(y),
        passed=all(a == len(b) for a, b in zip(counts, cpu, strict=True))
        and identical == len(c)
        and max(errors) < 0.01,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("name", choices=("n1_viewpoint", "n1_nuance", "n1_discourse", "n1_shared"))
    name = p.parse_args().name
    report = gpu(name)
    print(report, flush=True)
    (ROOT / "results" / f"gpu_{name}.json").write_text(json.dumps(report, indent=2), encoding="utf8")
    if not report["passed"]:
        raise SystemExit(1)
