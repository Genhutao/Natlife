"""Grow a shared Adhara student with short-lived memory and grounded speech."""

import argparse
from functools import partial

from .cue_fit import relative_loss
from .joint_fit import train
from .story_write_course import SEED, schedule

MATERIALS = (
    "story_write_course",
    "story_write_fit",
    "cue_dialogues",
    "cue_course",
    "cue_fit",
    "breadth_course",
    "fork_archive",
    "studio_forks",
    "visit_course",
    "visit_eval",
    "listening_teacher",
    "listening_course",
    "listening",
    "studio",
)


def run(
    tag,
    archive,
    parent,
    rank,
    threads,
    interval,
    stop,
    seed,
    last,
    through,
    language_steps,
    count,
    links,
    inspect,
):
    if not parent.startswith("studio") or not parent[6:].isdigit() or not 256 <= int(parent[6:]) <= rank:
        raise ValueError("invalid studio transition")
    if not 24 < last or through <= 0:
        raise ValueError("invalid archive cut")
    course = partial(
        schedule, stop=last, through=through, language_steps=language_steps, count=count, links=links
    )
    if inspect:
        from .concept_train import ROOT
        from .model import load_bytebpe_tokenizer

        if any(not (ROOT / (p + ".py")).is_file() for p in MATERIALS):
            raise FileNotFoundError("provenance input")
        _, report = course(load_bytebpe_tokenizer(), archive, seed)
        print("preview", report, flush=True)
        return
    train(
        tag,
        archive,
        threads,
        rank,
        interval,
        stop,
        seed,
        parent_tag=parent,
        course=course,
        extra_sources=tuple(p + ".py" for p in MATERIALS),
        rates=dict(write=0.00011, read=0.000032, general=0.000006),
        episode_objective=relative_loss,
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--tag", required=True)
    cli.add_argument("--archive", required=True)
    cli.add_argument("--parent", default="studio288")
    cli.add_argument("--rank", type=int, default=304)
    cli.add_argument("--threads", type=int, default=4)
    cli.add_argument("--interval", type=int, default=80)
    cli.add_argument("--stop", type=int, default=0)
    cli.add_argument("--seed", type=int, default=SEED)
    cli.add_argument("--last", type=int, required=True)
    cli.add_argument("--through", type=int, required=True)
    cli.add_argument("--language-steps", type=int, default=2350)
    cli.add_argument("--count", type=int, default=480)
    cli.add_argument("--links", type=int, default=240)
    cli.add_argument("--inspect", action="store_true")
    run(**vars(cli.parse_args()))
