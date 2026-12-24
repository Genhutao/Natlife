"""Expand the shared reader for questions of agency, with replay and exclusion by utterance."""

from pathlib import Path
from random import Random

import torch

from .joint_choice_data import scenarios
from .joint_turn import EXTENDED, LIMIT, JointTurn
from .joint_turn_fit import learn, prepare
from .joint_turn_identity import NAME as PARENT
from .joint_turn_identity import dataset as previous

NAME = "n1_joint_choice"


def dataset(seed):
    old = previous(882613)
    reserved = {s for stream, test in old for s in test}
    trained = {s for stream, test in old for s, ph in stream}
    rows = {}
    r = Random(seed)
    for _ in range(7000):
        for (s, ph), v in scenarios(r):
            if len(s) <= LIMIT and s not in reserved and s not in trained:
                rows[s, ph] = v
    return (*old, (rows, set(r.sample(sorted({s for s, ph in rows}), 3200))))


def run(seed=209735):
    torch.manual_seed(seed)
    torch.set_num_threads(2)
    sets, counts = prepare(dataset(seed), EXTENDED)
    learn(
        JointTurn.extend(PARENT),
        sets,
        [0.06, 0.06, 0.04, 0.11, 0.08, 0.1, 0.10, 0.10, 0.35],
        seed,
        2950,
        0.00062,
        NAME,
        counts,
        [
            Path(__file__).name,
            "joint_choice_data.py",
            "joint_turn_identity.py",
            "joint_turn_fit.py",
            "joint_turn.py",
        ],
        PARENT,
        logfreq=590,
    )


if __name__ == "__main__":
    run()
