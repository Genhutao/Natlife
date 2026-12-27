"""Reconstruct both training streams and score independent speech-act contrasts.

python -m natlife.utterance_scope_eval --dev-only
python -m natlife.utterance_scope_eval

No API, personal history, retrieval, or runtime text filters. The gold reader
uses manually marked Unicode offsets. No inference component imports it.
"""

import json
import platform
import unicodedata
from argparse import ArgumentParser
from collections import Counter, defaultdict
from hashlib import sha256
from io import BytesIO

import torch

from .utterance_scope import ROOT, UtteranceScope
from .utterance_scope_cases import development, holdout
from .utterance_scope_train import (
    BATCH,
    BLOCK,
    PATHS,
    SEED,
    SOURCES,
    STEPS,
    VOCAB_ROWS,
    digest,
    rows,
    update,
)

BASELINE = "3c435d791a5567e9da1c6029229e685825896517e3dc7cd5e96d9302e156c92b"
FILES = (*SOURCES, "utterance_scope_contrasts", "utterance_scope_eval", "utterance_scope_cases")
REPORT = ROOT / "results" / "utterance_scope_eval.json"


def normalized(s):
    """Surface-overlap diagnostic only. No normalization at inference."""
    return "".join(c for c in unicodedata.normalize("NFKC", s).casefold() if c.isalnum())


def fingerprint(cases):
    digest_rows = sha256()
    for row in cases:
        digest_rows.update(
            json.dumps(
                [row.text, row.group, row.spans, row.pair], ensure_ascii=False, separators=(",", ":")
            ).encode()
            + b"\n"
        )
    return digest_rows.hexdigest()


def verify_rows(trained, version, splits):
    """Audit *all* optimized rows, including the last partially used bucket."""
    raw = {name: {row.text for row in cases} for name, cases in splits.items()}
    normal = {name: {normalized(s) for s in texts} for name, texts in raw.items()}
    matches = {name: {"exact": set(), "normalized": set()} for name in raw}
    stream = rows(trained["seed"], trained["batch"], version)
    checksum = sha256()
    for _ in range(trained["steps"]):
        block = next(stream)
        update(checksum, block)
        for ex in block:
            surface = normalized(ex.text)
            for name in splits:
                if ex.text in raw[name]:
                    matches[name]["exact"].add(ex.text)
                if surface in normal[name]:
                    matches[name]["normalized"].add(surface)
    if checksum.hexdigest() != trained["row_sha256"]:
        raise ValueError("training stream diverged")
    return {
        "verified_rows": trained["steps"] * trained["batch"],
        "row_sha256": checksum.hexdigest(),
        "overlap": {
            name: {k: sorted(v) for k, v in matched.items()} for name, matched in matches.items()
        },
    }


def key(prediction):
    return tuple((s.start, s.end, s.kind) for s in prediction.spans)


def metrics(cases, predictions):
    result, errors = Counter(), []
    by_kind, by_group = defaultdict(Counter), defaultdict(Counter)
    pairs = defaultdict(list)
    for gold, pred in zip(cases, predictions, strict=True):
        spans = key(pred)
        correct = gold.kind == pred.kind and gold.spans == spans
        same_bounds = [s[:2] for s in spans] == [s[:2] for s in gold.spans]
        for count in (result, by_kind[gold.kind], by_group[gold.group]):
            count.update(
                total=1, exact=int(correct), kind=int(gold.kind == pred.kind), bounds=int(same_bounds)
            )
        if gold.pair is not None:
            pairs[gold.pair].append(correct)
        if gold.kind == "mixed":
            kept = {i for a, b, _ in spans for i in range(a, b)}
            want = {i for a, b, _ in gold.spans for i in range(a, b)}
            result.update(
                mixed_extra=int(bool(kept - want)),
                mixed_missing=int(bool(want - kept)),
                mixed_extra_chars=len(kept - want),
                mixed_missing_chars=len(want - kept),
            )
        if not correct:
            errors.append(
                dict(
                    text=gold.text,
                    group=gold.group,
                    expected=gold.kind,
                    expected_spans=gold.spans,
                    actual=pred.report(),
                    admitted=pred.text,
                )
            )
    assert all(len(pair) == 2 for pair in pairs.values())
    result.update(
        pairs=len(pairs),
        pairs_exact=sum(all(x) for x in pairs.values()),
        material_admitted=by_kind["material"]["total"] - by_kind["material"]["bounds"],
        whole_lost=sum(
            not p.spans
            for c, p in zip(cases, predictions, strict=True)
            if c.kind not in ("mixed", "material")
        ),
    )
    return dict(counts=result, by_kind=dict(by_kind), by_group=dict(by_group), errors=errors)


def verify_model(version, full):
    path = PATHS[version]
    report = ROOT / "results" / (path.stem + "_train.json")
    trained = json.loads(report.read_text(encoding="utf-8"))
    if trained["checkpoint"] != path.name or trained["steps"] != trained["requested_steps"]:
        raise ValueError("incomplete training run")
    if version == "v1" and trained["sha256"] != BASELINE:
        raise ValueError("baseline changed")
    net = UtteranceScope.load(path, expected_sha256=trained["sha256"])
    fields = torch.load(BytesIO(path.read_bytes()), weights_only=True, map_location="cpu")
    for key in ("seed", "batch", "step", "row_sha256"):
        if fields[key] != trained["steps" if key == "step" else key]:
            raise ValueError(f"checkpoint metadata mismatch in {key}")
    if full and (
        trained["seed"],
        trained["batch"],
        trained["steps"],
        trained["block"],
        trained["vocab_rows"],
    ) != (SEED, BATCH, STEPS, BLOCK, VOCAB_ROWS):
        raise ValueError("different training budget")
    if version != "v1":
        for name, checksum in trained["sources_sha256"].items():
            if digest(ROOT / name) != checksum:
                raise ValueError(f"source file changed since training: {name}")
    return net, trained, digest(report)


def evaluate(dev_only=False):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    splits = {"development": development()}
    if not dev_only:
        splits["holdout"] = holdout()
        overlap = set.intersection(*({normalized(c.text) for c in rows} for rows in splits.values()))
        if overlap:
            raise ValueError("development and holdout overlap")
    result = dict(
        scope="Offline current-turn decisions only. No downstream memory or conversation claims.",
        criterion="Exact means matching kind, every span act, and both Unicode offsets.",
        normalization="Only for overlap checks, NFKC, casefold, retain alphanumerics.",
        split_sha256={k: fingerprint(v) for k, v in splits.items()},
        sources_sha256={name + ".py": digest(ROOT / (name + ".py")) for name in FILES},
        python=platform.python_version(),
        torch=str(torch.__version__),
        models={},
    )
    for version in PATHS:
        model, trained, report_sha = verify_model(version, not dev_only)
        item = result["models"][version] = dict(
            checkpoint=trained["checkpoint"],
            sha256=model.sha256,
            train_report_sha256=report_sha,
        )
        for name, cases in splits.items():
            predictions = model.read_many(c.text for c in cases)
            data = item[name] = metrics(cases, predictions)
            print(version, name, data["counts"], flush=True)
            if dev_only:
                for error in data["errors"]:
                    print(
                        error["expected"],
                        error["text"],
                        "=>",
                        error["actual"]["kind"],
                        error["admitted"],
                        flush=True,
                    )
        if not dev_only:
            check = item["training"] = verify_rows(trained, version, splits)
            print("verified", version, check, flush=True)
            if any(check["overlap"]["holdout"].values()):
                raise ValueError("holdout overlaps training")
    if not dev_only:
        data = json.dumps(result, indent=2, ensure_ascii=False) + "\n"
        if REPORT.exists():
            if REPORT.read_text(encoding="utf8") != data:
                raise ValueError("evaluation drift")
        else:
            with REPORT.open("x", encoding="utf8", newline="\n") as out:
                out.write(data)
    return result


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--dev-only", action="store_true")
    evaluate(**vars(parser.parse_args()))
