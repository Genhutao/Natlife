"""Emphasize terse aspect and changed orders without weakening original gates."""

from pathlib import Path
from random import Random

import torch

from .joint_chronology_fit import NAME as PARENT
from .joint_chronology_fit import dataset as old
from .joint_turn import CHRONOLOGY, PHASES, JointTurn
from .joint_turn_fit import learn, prepare
from .reference_aspect import examples
from .reference_probes import TASK_DEV

NAME = "n1_joint_aspect"


def dataset(seed):
    prev = old(507146)
    blocked = {s for g, h in prev for s in h}
    known = {t for g, h in prev for t, p in g}
    r = Random(seed)
    slots = {}
    blocked.update(TASK_DEV)
    for _ in range(5000):
        for text, act, _ in examples(r):
            if text in blocked or not text:
                continue
            if text in slots and slots[text] != act:
                blocked.add(text)
                del slots[text]
            else:
                slots[text] = act
    held = set(r.sample(sorted(set(slots) - known), 2500))
    rows = {(t, r.choice(PHASES)): (k, "none", "none") for t, k in slots.items()}
    return (*prev, (rows, held))


def run(seed=347012):
    torch.set_num_threads(2)
    torch.manual_seed(seed)
    sets, c = prepare(dataset(seed), CHRONOLOGY)
    learn(
        JointTurn.load(PARENT),
        sets,
        [0.05, 0.04, 0.04, 0.05, 0.04, 0.04, 0.03, 0.03, 0.10, 0.085, 0.11, 0.13, 0.255],
        seed,
        3550,
        0.00022,
        NAME,
        c,
        [
            Path(__file__).name,
            "reference_aspect.py",
            "joint_chronology_fit.py",
            "joint_turn.py",
            "joint_turn_fit.py",
        ],
        PARENT,
        logfreq=710,
        teacher=JointTurn.load(PARENT).requires_grad_(False),
    )


if __name__ == "__main__":
    run()
