"""Train the shared student with an additional relative memory objective."""

import argparse

import torch
from torch.nn import functional as F

from .cue_course import TRAIN_SEED, schedule
from .joint_fit import recall_loss, train
from .native_train import first


@torch.no_grad()
def prior(model, query, target, rival, offset):
    """Unwritten model, conditioned only on the identical prefix."""
    h = model.lm_head.register_forward_pre_hook(lambda _, xs: (xs[0][:, -1:, :],))
    try:
        ids = torch.tensor([query + target[:offset]])
        z = model(ids, use_live_memory=False)["logits"][0, -1]
        return z[target[offset]] - z[rival[offset]]
    finally:
        h.remove()


def relative_loss(model, data, rival):
    """Reward a change in the right direction even on the initially favoured arm.

    Both arms share the same neutral prefix. The prior is detached: worsening
    the no-write answer is not a shortcut. Retain CE and the absolute margin
    because a positive movement alone need not reverse a wrong decision.
    """
    _, query, target = data
    offset = first(target, rival)
    blank = prior(model, query, target, rival, offset)
    gaps = []

    def record(_, xs, z):
        gaps.append(z[offset, target[offset]] - z[offset, rival[offset]])

    handle = model.lm_head.register_forward_hook(record)
    try:
        base, margin = recall_loss(model, data, rival)
    finally:
        handle.remove()
    if len(gaps) != 1:
        raise ValueError("unexpected memory projection count")
    return base + 0.62 * F.softplus(1.1 - (gaps[0] - blank)), margin


def run(tag, archive, parent, rank, threads, interval, stop, seed):
    if not parent.startswith("studio") or not parent[6:].isdigit() or int(parent[6:]) < 192:
        raise ValueError("specify a trained studio parent")
    if rank < int(parent[6:]):
        raise ValueError("cannot reduce rank on this path")
    train(
        tag,
        archive,
        threads,
        rank,
        interval,
        stop,
        seed,
        parent_tag=parent,
        course=schedule,
        extra_sources=(
            "cue_dialogues.py",
            "cue_course.py",
            "cue_fit.py",
            "breadth_course.py",
            "fork_archive.py",
            "studio_forks.py",
            "visit_course.py",
            "visit_eval.py",
        ),
        rates=dict(write=0.00011, read=0.000032, general=0.000006),
        episode_objective=relative_loss,
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--tag", required=True)
    cli.add_argument("--archive", required=True)
    cli.add_argument("--parent", default="studio256")
    cli.add_argument("--rank", type=int, default=288)
    cli.add_argument("--threads", type=int, default=4)
    cli.add_argument("--interval", type=int, default=125)
    cli.add_argument("--stop", type=int, default=0)
    cli.add_argument("--seed", type=int, default=TRAIN_SEED)
    run(**vars(cli.parse_args()))
