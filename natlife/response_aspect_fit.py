"""Separate a retrospective question from a request to retry."""

from .reference_aspect import examples
from .reference_probes import TASK_DEV
from .response_position_fit import NAME as PARENT
from .response_position_fit import course
from .response_tone_fit import run

NAME = "n1_response_aspect"


def stream(r):
    avoid = set(TASK_DEV)
    for s, k in course(r):
        if s not in avoid:
            yield s, k
    for _ in range(4700):
        for t, _, marker in examples(r):
            if t not in avoid:
                yield t, marker


if __name__ == "__main__":
    run(
        seed=735129,
        steps=3800,
        name=NAME,
        parent=PARENT,
        extra=stream,
        rate=0.00027,
        sources=("response_position_fit.py", "reference_aspect.py", "response_aspect_fit.py"),
    )
