"""Run existing stress and cold-restart protocols with an opt-in admission model.

The original scenarios, labels, score functions and report formats remain
unchanged. Only the trained branch receives the new reader. The manifest
pins the exact runtime dispatch as well as the original benchmark sources.
"""

import argparse
from contextlib import ExitStack
from unittest.mock import patch

import torch

from . import trace_context_eval as pressure
from . import trace_context_lifecycle as cold
from .trace_context import TraceBank
from .trace_context_admission_eval import snapshot
from .trace_context_admission_session import attach, resolve


def run(action, split, tag, reader, trained):
    class Factory:
        @staticmethod
        def from_bank(bank, *, reader=None):
            net = TraceBank.from_bank(bank, reader=reader)
            return attach(net, trained) if reader else net

    def proof(name, *files):
        return snapshot(name, trained, "trace_context_admission_stress", *files)

    with ExitStack() as ctx:
        for module in (pressure, cold):
            ctx.enter_context(patch.object(module, "TraceBank", Factory))
            ctx.enter_context(patch.object(module, "resolve", resolve))
        ctx.enter_context(patch.object(pressure, "proof", proof))
        ctx.enter_context(patch.object(cold, "report", proof))
        if action == "pressure":
            pressure.run(split, tag, reader)
        else:
            cold.run(action, split, tag, reader)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("pressure", "write", "read"))
    parser.add_argument("split", choices=("dev", "test"))
    parser.add_argument("tag")
    parser.add_argument("--reader", required=True)
    parser.add_argument("--trained", required=True)
    torch.set_num_threads(1)
    run(**vars(parser.parse_args()))
