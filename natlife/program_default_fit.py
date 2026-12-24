"""Train only the optional-operation reader, with unchanged source and AST writers."""

import json
from pathlib import Path
from time import monotonic

import torch

from .continual import digest
from .program_default import OptionalOperation
from .program_default_course import SEED, course
from .program_fold import Composer
from .program_fold_fit import FIT as PARENT_FIT
from .program_fold_fit import MODEL as PARENT
from .program_fold_fit import attention, base
from .program_fold_fit import sources as previous
from .program_general_fit import save_new, setup
from .program_semantic_fit import RESULTS, ROOT, STORE, check, peak, stamped
from .program_shift_course import records

MODEL = STORE / "program_default.pt"
FIT = RESULTS / "program_default_training.json"


def sources():
    return {
        **previous(),
        **{
            f: digest(ROOT / f)
            for f in ("program_default.py", "program_default_course.py", Path(__file__).name)
        },
    }


def parent():
    info = json.loads(PARENT_FIT.read_text("utf8"))
    check(info["sources"] == previous() and info["weights"] == digest(PARENT), "parent changed")
    return Composer(torch.load(PARENT, map_location="cpu", weights_only=True), base())


def train():
    start = monotonic()
    setup()
    torch.manual_seed(SEED)
    check(not MODEL.exists() and not FIT.exists(), "existing fit")
    pre = sources()
    prior = parent()
    rows = list(course())
    data, stats = attention(rows)
    new = OptionalOperation(data, prior)
    for fields, code in records():
        check(new.parent.base.decode(fields) == code, "changed original generation")
    check(pre == sources(), "training drift")
    with MODEL.open("xb") as out:
        torch.save(data, out)
    report = dict(
        weights=digest(MODEL),
        seed=SEED,
        sources=pre,
        parent=digest(PARENT),
        parent_fit=digest(PARENT_FIT),
        reader=stats,
        text=stamped(rows),
        seconds=round(monotonic() - start, 2),
        rss_mib=peak(),
        scope="Only local labels are fitted. No new target code. Original writer and reduction editor frozen.",
    )
    print(save_new(FIT, report), stats, flush=True)


if __name__ == "__main__":
    train()
