"""Run the public code course with paper-backed wake/sleep replay phasing."""
from __future__ import annotations

import argparse

from .joint_fit import train
from .sleep_course import schedule

MATERIALS = (
    "sleep_course.py", "sleep_public_fit.py",
    "public_code.py", "mbpp_code.py", "public_code_course.py",
    "code_archive.py", "code_course.py", "code_fit.py", "program_teacher.py",
    "breadth_course.py", "breadth_fit.py", "fork_archive.py", "studio_forks.py",
    "visit_course.py", "visit_eval.py",
)


def run(tag, parent, rank, threads, interval, seed, wake, code_archive="code4"):
    if wake < 1 or wake > 128:
        raise ValueError("wake burst must be 1..128")
    train(
        tag, code_archive, threads, rank, interval, 0, seed,
        parent_tag=parent, course=lambda tok, archive, value: schedule(tok, archive, value),
        extra_sources=tuple(path + ".py" for path in MATERIALS),
        rates=dict(write=0.00009, read=0.000012, general=0.000004),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tag", required=True)
    parser.add_argument("--parent", default="studio304")
    parser.add_argument("--rank", type=int, default=400)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--interval", type=int, default=100)
    parser.add_argument("--seed", type=int, default=417293)
    parser.add_argument("--wake", type=int, default=24)
    parser.add_argument("--code-archive", default="code4", help="verified consensus archive tag, e.g. code5a")
    run(**vars(parser.parse_args()))
