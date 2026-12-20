"""Transport the model's requested actions to the small isolated device world."""

import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass

import torch

from .action_model import OUTPUTS
from .action_world import Sensor


@dataclass(frozen=True)
class Intent:
    owner: str
    status: str
    mood: str
    mode: str
    action: str
    focus: str
    sources: dict
    probability: dict


@torch.inference_mode()
def infer(model, history, ablate=""):
    if not history:
        raise ValueError("an observation is required")
    offset = max(len(history) - 64, 0)
    x = torch.tensor([[e.encode() for e in history[offset:]]], device=next(model.parameters()).device)
    pred = model(x, ablate=ablate)
    choice = pred.choices()[0, -1].tolist()
    sources = pred.evidence[0, -1].argmax(-1).tolist()
    signal = {k: labels[i] for (k, labels), i in zip(OUTPUTS.items(), choice, strict=True)}
    confidence = {
        k: round(float(v[0, -1].softmax(0).max()), 5) for k, v in zip(OUTPUTS, pred.answers, strict=True)
    }
    return Intent(
        **signal,
        sources={k: (n + offset if n else None) for k, n in zip(OUTPUTS, sources, strict=True)},
        probability=confidence,
    )


def run_cycle(model, history, world, decision, *, receipt=True, ablate="", pool=None):
    """Run a review and/or a device command, preserving the causal cut for both."""
    if decision.mode == "wait":
        return (), None

    def conduct():
        return world.perform(decision.action, decision.focus, receipt=receipt)

    if decision.mode == "act":
        return conduct(), None
    review = Sensor("review")

    def reflect():
        return infer(model, (*history, review), ablate)

    if decision.mode == "think":
        return (review,), dict(prediction=asdict(reflect()), parallel=False)
    if decision.mode != "both":
        raise ValueError("unknown action mode")
    if pool is None:
        with ThreadPoolExecutor(max_workers=2) as workers:
            return run_cycle(
                model, history, world, decision, receipt=receipt, ablate=ablate, pool=workers
            )
    start = threading.Barrier(2, timeout=10)
    reviewing = threading.Event()

    def measure(fn):
        entered = time.perf_counter_ns()
        start.wait()
        if fn is reflect:
            a = time.perf_counter_ns()
            reviewing.set()
        else:
            # The command is usually shorter than a context switch. Start review
            # first, otherwise the device can finish before review has begun.
            if not reviewing.wait(timeout=10):
                raise TimeoutError("review not scheduled")
            a = time.perf_counter_ns()
        value = fn()
        return value, (entered, a, time.perf_counter_ns(), threading.get_ident())

    future = pool.submit(measure, reflect)
    result = pool.submit(measure, conduct)
    r, tr = future.result()
    signals, ta = result.result()
    # The review has not seen the concurrent receipt. The next step reads both
    # observations afresh. Never treat a predicted outcome as an actual receipt.
    timing = dict(
        parallel=tr[3] != ta[3],
        overlap_us=max(0, min(tr[2], ta[2]) - max(tr[1], ta[1])) / 1000,
        policy_us=(tr[2] - tr[1]) / 1000,
        device_us=(ta[2] - ta[1]) / 1000,
    )
    return (*signals, review), dict(prediction=asdict(r), **timing)


def rollout(model, initial, world, *, limit=14, receipts=True, ablate="", pool=None):
    """No expected target, policy labels, or access to device internals here."""
    events = tuple(initial)
    steps = []
    for _ in range(limit):
        decision = infer(model, events, ablate)
        record = dict(intent=asdict(decision), at=len(events))
        steps.append(record)
        if decision.mode == "wait":
            break
        try:
            received, review = run_cycle(
                model, events, world, decision, receipt=receipts, ablate=ablate, pool=pool
            )
        except ValueError as e:
            record["invalid"] = str(e)
            break
        record.update(feedback=[asdict(s) for s in received], review=review)
        events = (*events, *received)
    return steps
