"""Carry over the old reader's soft decisions on replay, including competing intents."""

from pathlib import Path

import torch

from .joint_choice_fit import PARENT, dataset
from .joint_turn import EXTENDED, JointTurn
from .joint_turn_fit import learn, prepare

NAME = "n1_joint_retained"


def run(seed=483662):
    torch.manual_seed(seed)
    torch.set_num_threads(2)
    sets, counts = prepare(dataset(209735), EXTENDED)
    net = JointTurn.extend(PARENT)
    teacher = JointTurn.load(PARENT).requires_grad_(False)
    learn(
        net,
        sets,
        [0.125, 0.085, 0.065, 0.115, 0.095, 0.07, 0.075, 0.07, 0.30],
        seed,
        4000,
        0.00042,
        NAME,
        counts,
        [
            Path(__file__).name,
            "joint_choice_fit.py",
            "joint_choice_data.py",
            "joint_turn_fit.py",
            "joint_turn.py",
        ],
        PARENT,
        logfreq=800,
        teacher=teacher,
    )


if __name__ == "__main__":
    run()
