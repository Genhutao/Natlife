"""Train the next shared student from a frozen, reviewed archive."""

import argparse

from .breadth_course import TRAIN_SEED, schedule
from .joint_fit import train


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
            "breadth_fit.py",
            "breadth_course.py",
            "fork_archive.py",
            "studio_forks.py",
            "visit_course.py",
            "visit_eval.py",
        ),
        rates=dict(write=0.00009, read=0.000012, general=0.000005),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--tag", required=True)
    cli.add_argument("--archive", required=True)
    cli.add_argument("--parent", default="studio208")
    cli.add_argument("--rank", type=int, default=224)
    cli.add_argument("--threads", type=int, default=4)
    cli.add_argument("--interval", type=int, default=125)
    cli.add_argument("--stop", type=int, default=0)
    cli.add_argument("--seed", type=int, default=TRAIN_SEED)
    run(**vars(cli.parse_args()))
