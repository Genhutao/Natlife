"""Rehearse unchanged and counterfactual contexts with the same operand slots."""

from .expression import NAME
from .expression_fit import run
from .expression_lessons import draw
from .response_attitude_fit import sample

VERSION = NAME + "_frame"


def mixed(r):
    if r.random() < 0.54:
        return draw(r)
    while True:
        row = sample(r, True)
        if row and len(row[0]) == len(row[3]):
            return row


if __name__ == "__main__":
    run(
        VERSION,
        seed=819236,
        steps=2150,
        draw_sample=mixed,
        parent=NAME,
        count=74250,
        rate=0.00092,
        source=("response_attitude_fit", "expression_frame_fit"),
    )
