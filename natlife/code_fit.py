"""Train a studio parent on consensus-verified code plus broad replay."""

import argparse

from .code_course import TRAIN_SEED, schedule
from .joint_fit import train


def run(tag, archive, parent, rank, threads, interval, stop, seed):
    if not tag.replace("_", "").isalnum() or not archive.replace("_", "").isalnum():
        raise ValueError("invalid tag")
    if not parent.startswith("studio") or not parent[6:].isdigit() or int(parent[6:]) < 192:
        raise ValueError("specify a trained studio parent")
    if rank < int(parent[6:]):
        raise ValueError("cannot reduce rank on code specialization")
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
            "code_archive.py",
            "code_course.py",
            "code_fit.py",
            "program_teacher.py",
            "breadth_course.py",
            "breadth_fit.py",
            "fork_archive.py",
            "studio_forks.py",
            "visit_course.py",
            "visit_eval.py",
        ),
        rates=dict(write=0.00009, read=0.000012, general=0.000004),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--tag", required=True)
    cli.add_argument("--archive", required=True, help="verified code training tag")
    cli.add_argument("--parent", default="studio304")
    cli.add_argument("--rank", type=int, default=400)
    cli.add_argument("--threads", type=int, default=4)
    cli.add_argument("--interval", type=int, default=100)
    cli.add_argument("--stop", type=int, default=0)
    cli.add_argument("--seed", type=int, default=TRAIN_SEED)
    run(**vars(cli.parse_args()))
