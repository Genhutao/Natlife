"""Verify the actual training route, including backward and a relation intervention."""

import io

import torch

from natlife.compositional_code import load_contextual
from natlife.program_connectivity import measure
from natlife.program_model import CONFIG, vocabulary
from natlife.variety_program import LinkedProgram, VarietyProgram


def test_relation_head_gradient_and_checkpoint_compatibility():
    torch.manual_seed(189)
    examples = [
        ("求两个整数和", "def solve(x,y):\n    return x+y"),
        ("求一个整数的平方", "def solve(x):\n    return x*x"),
    ]
    words = vocabulary([p for q, p in examples])
    for cls in (VarietyProgram, LinkedProgram):
        net = cls(words, CONFIG, 48)
        buffer = io.BytesIO()
        torch.save(net.checkpoint(), buffer)
        buffer.seek(0)
        loaded = load_contextual(buffer)
        assert type(loaded) == cls
        stats = measure(loaded, examples)
        counts = stats["modules"]
        assert counts["writer"]["nonzero"] > 0
        for name in ("relational", "aggregate", "question", "influence", "context", "presence"):
            assert (counts[name]["nonzero"] > 0) == (cls == LinkedProgram), name
        assert (stats["intervention"]["logit_delta"] > 0) == (cls == LinkedProgram)
        if cls == LinkedProgram:
            old = stats["totals"]
            assert old["trainable"] == old["connected"] >= old["nonzero"] > 0
