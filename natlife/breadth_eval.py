"""Teacher-forced dialogue diagnostics on the frozen wide83 development split.

A fork has two histories, two continuations and ONE final request. Compare
both continuations under both histories, then under the same history with the
changed user content blanked. The first divergent token is scored separately
from a forward pass ending strictly before that token. No generation metric.
"""

import argparse
import json
import math
from collections import defaultdict
from statistics import fmean
from time import monotonic

import torch
from torch.nn import functional as F

from .adhara_lora import fold_for_inference
from .context_eval import AdharaClient
from .continual import digest
from .fork_archive import assert_fork, load
from .joint_scenes import ROOT, canonical, pairs, sha, write_once
from .scene_batch import merge

STORE = ROOT / "adapters"
EPS = 1e-5
CHUNK = 112


def development(rows, report):
    """The archive loader validates disjointness. Check the scored cohort too."""
    natural, forks = [], []
    for r in rows:
        if r["part"] == "dev":
            (forks if "change" in r else natural).append(r)
    totals = report["stats"]["folds"]["dev"]
    if (
        not natural
        or not forks
        or len(forks) != totals["pairs"]
        or len(natural) + 2 * len(forks) != totals["dialogues"]
    ):
        raise ValueError("incomplete development set")
    return natural, forks


def hidden(model, tokens, columns):
    """Keep only scored positions and avoid a full long-sequence vocabulary projection."""
    if model.training or not 0 < len(tokens) <= model.config.max_seq_len:
        raise ValueError("need eval mode and an untruncated context")
    device = next(model.parameters()).device
    ids = torch.tensor([tokens], device=device)
    handle = model.lm_head.register_forward_pre_hook(lambda _, xs: (xs[0][:, :1],))
    try:
        h = model(ids, use_live_memory=False, return_hidden=True)["hidden"]
    finally:
        handle.remove()
    return h[0, torch.tensor(columns, device=device)]


def costs(model, row):
    """Causal negative log probabilities, including the final EOS of each answer."""
    h = hidden(model, row.tokens, row.columns)
    labels = torch.tensor(row.targets, device=h.device)
    blocks = zip(h.split(CHUNK), labels.split(CHUNK), strict=True)
    ce = torch.cat([F.cross_entropy(model.lm_head(x).float(), y, reduction="none") for x, y in blocks])
    if not bool(torch.isfinite(ce).all()):
        raise ValueError("nonfinite cross entropy")
    return ce.double()


def language_row(fw, r):
    if r["part"] != "dev" or len(r["dialogues"]) != 1:
        raise ValueError("expected one held-out dialogue")
    row = merge(list(pairs(fw.tokenizer, r["dialogues"][0])))
    if r["lengths"] != [len(row.tokens)]:
        raise ValueError("tokenization drift")
    loss = costs(fw.model, row)
    return {
        "uid": r["uid"],
        "family": r["family"],
        "positions": len(row.tokens),
        "lengths": row.lengths,
        "nll": [float(v.sum()) for v in loss.split(row.lengths)],
    }


def language_stats(rows):
    # Preserve the joint_eval per-answer convention alongside true token NLL.
    groups = defaultdict(list)
    for r in rows:
        groups[r["family"]].append(r)

    def summary(subset):
        turns = [[v / n for v, n in zip(r["nll"], r["lengths"], strict=True)] for r in subset]
        nll = math.fsum(math.fsum(r["nll"]) for r in subset)
        targets = sum(sum(r["lengths"]) for r in subset)
        return {
            "dialogues": len(subset),
            "answers": sum(map(len, turns)),
            "targets": targets,
            "positions": sum(r["positions"] for r in subset),
            "max_positions": max(r["positions"] for r in subset),
            "nll_sum": nll,
            "per_token": nll / targets,
            "per_answer": fmean(v for story in turns for v in story),
            "per_dialogue": fmean(map(fmean, turns)),
        }

    return {
        "all": summary(rows),
        "by_family": {k: summary(v) for k, v in groups.items()},
        "by_length": {
            k: summary(v)
            for k, v in (
                ("over640", [r for r in rows if r["positions"] > 640]),
                ("short", [r for r in rows if r["positions"] <= 640]),
            )
            if v
        },
    }


def fork_inputs(tok, r):
    if r["part"] != "dev":
        raise ValueError("not held out")
    a, b = r["dialogues"]
    k = assert_fork((a, b), f"{len(a)}.{r['change']}")
    # Retain the identical assistant response and the turn boundary. The erased
    # histories coincide exactly, so only one evaluation is needed for them.
    blank = [dict(t, u="") if i == k else t for i, t in enumerate(a)]
    (pa, ya), (pb, yb), (p0, _) = (list(pairs(tok, d))[-1] for d in (a, b, blank))
    if len({tuple(pa), tuple(pb), tuple(p0)}) != 3:
        raise ValueError("intervention not represented by tokenizer")
    if [len(pa) + len(ya) - 1, len(pb) + len(yb) - 1] != r["lengths"]:
        raise ValueError("changed pair lengths")
    off = next((i for i, (x, y) in enumerate(zip(ya, yb)) if x != y), None)
    if off is None:
        raise ValueError("continuations indistinguishable")
    return (pa, pb, p0), (ya, yb), off


def score_view(model, prompt, answers, off):
    # The prefix pass contains no divergent answer tokens, including when one
    # answer ends at the point of divergence. The alternatives are never
    # given as an instruction, appended together, or fed across histories.
    a, b = answers
    prefix = prompt + a[:off]
    state = hidden(model, prefix, [len(prefix) - 1])
    logits = model.lm_head(state)[0].float()
    candidates = [a[off], b[off]]
    first = -logits.log_softmax(0)[candidates].double()
    if not bool(torch.isfinite(first).all()):
        raise ValueError("nonfinite first divergence")
    teacher = [costs(model, merge([(prompt, y)])) for y in answers]
    avg = [float(loss.mean()) for loss in teacher]
    return {
        "first_nll": first.tolist(),
        "full_nll": avg,
        # The shared log normalizer cancels in the margin.
        "first": float(logits[a[off]].double() - logits[b[off]].double()),
        "full": avg[1] - avg[0],
        "prefix_error": max(abs(float(loss[off] - first[j])) for j, loss in enumerate(teacher)),
    }


def fork_row(fw, r):
    prompts, answers, off = fork_inputs(fw.tokenizer, r)
    return {
        "uid": r["uid"],
        "family": r["family"],
        "intervening": len(r["dialogues"][0]) - 2 - r["change"],
        "common_tokens": off,
        "prompt_tokens": list(map(len, prompts)),
        "target_tokens": list(map(len, answers)),
        "views": [score_view(fw.model, p, answers, off) for p in prompts],
    }


def compare(margins):
    """Each input is (A-history, B-history, blank). Positive always favors A."""

    def sign(x):
        return int(x > EPS) - int(x < -EPS)

    a, b, blank = zip(*margins, strict=True)
    choices = [(sign(x), sign(y)) for x, y in zip(a, b, strict=True)]
    shift = [x - y for x, y, _ in margins]
    return {
        "pairs": len(margins),
        "sides": 2 * len(margins),
        "a_correct": sum(x == 1 for x, _ in choices),
        "b_correct": sum(y == -1 for _, y in choices),
        "both_correct": choices.count((1, -1)),
        "both_wrong": choices.count((-1, 1)),
        "unchanged_choice": sum(x == y and x != 0 for x, y in choices),
        "any_tie": sum(x == 0 or y == 0 for x, y in choices),
        "erased_prefers_a": sum(sign(x) == 1 for x in blank),
        "erased_prefers_b": sum(sign(x) == -1 for x in blank),
        "erased_tie": sum(sign(x) == 0 for x in blank),
        "mean_a_minus_b_on_a": fmean(a),
        "mean_a_minus_b_on_b": fmean(b),
        "mean_a_minus_b_erased": fmean(blank),
        "mean_history_shift": fmean(shift),
        "positive_shift": sum(sign(x) == 1 for x in shift),
        "no_shift": sum(sign(x) == 0 for x in shift),
        "both_improve_vs_erased": sum(x - z > EPS and z - y > EPS for x, y, z in margins),
        "mean_a_gain_vs_erased": fmean(x - z for x, _, z in margins),
        "mean_b_gain_vs_erased": fmean(z - y for _, y, z in margins),
    }


def fork_stats(rows):
    def summary(group):
        out = {}
        for kind in ("first", "full"):
            metrics = compare([tuple(v[kind] for v in r["views"]) for r in group])
            metrics["mean_nll"] = {
                history: {
                    name: fmean(r["views"][i][kind + "_nll"][j] for r in group)
                    for j, name in enumerate(("candidate_a", "candidate_b"))
                }
                for i, history in enumerate(("history_a", "history_b", "erased"))
            }
            out[kind] = metrics
        return out

    return {
        "all": summary(rows),
        "shared_reply_prefix": sum(r["common_tokens"] > 0 for r in rows),
        "by_distance": {
            k: summary(v)
            for k, v in (
                ("adjacent", [r for r in rows if not r["intervening"]]),
                ("intervening", [r for r in rows if r["intervening"]]),
            )
            if v
        },
        "max_prefix_error": max(v["prefix_error"] for r in rows for v in r["views"]),
    }


@torch.inference_mode()
def run(name, tag, threads=4, archive="wide83"):
    if not name.isalnum() or not tag.isalnum() or threads < 1:
        raise ValueError("invalid evaluation")
    target = ROOT / "results" / ("breadth_eval_" + tag + ".json")
    local = STORE / ("breadth_eval_" + tag + ".details.json")
    if target.exists() or local.exists():
        raise FileExistsError(tag)
    path = STORE / (name + ".pt")
    train = json.loads((ROOT / "results" / ("train_" + name + ".json")).read_text("utf8"))
    if digest(path) != train["sha256"]:
        raise ValueError("adapter changed")
    rows, report = load(archive)
    natural, forks = development(rows, report)
    if train["curriculum"]["sha256"] not in (report["prior"], report["sha256"]):
        raise ValueError("incompatible training snapshot")
    fw = AdharaClient(lora_path=str(path), threads=threads).fw
    if fw.digest_before != train["base"] or fold_for_inference(fw.model) != train["modules"]:
        raise ValueError("unexpected base or LoRA modules")
    fw.model.eval()
    before = fw.state_digest()
    start = monotonic()
    raw = {"forks": [fork_row(fw, r) for r in forks], "language": []}
    scores = fork_stats(raw["forks"])
    print("forks", scores["all"], "max_prefix_error", scores["max_prefix_error"], flush=True)
    for i, r in enumerate(natural, 1):
        raw["language"].append(language_row(fw, r))
        if i % 50 == 0:
            print("language", i, "of", len(natural), flush=True)
    loss = language_stats(raw["language"])
    if fw.state_digest() != before or digest(path) != train["sha256"]:
        raise ValueError("unexpected change of weights")
    info = {
        "model": name,
        "sha256": train["sha256"],
        "base": train["base"],
        "folded": before,
        "archive": archive,
        "archive_sha256": report["sha256"],
        "development": sha(canonical([r["uid"] for r in natural + forks])),
        "tokenizer": digest(fw.soul_dir / "tokenizer.json"),
        "sources": {
            p: digest(ROOT / p)
            for p in (
                "breadth_eval.py",
                "fork_archive.py",
                "joint_scenes.py",
                "scene_batch.py",
                "distill.py",
                "adhara_lora.py",
            )
        },
        "torch": str(torch.__version__),
        "threads": threads,
        "tie_epsilon": EPS,
        "language": loss,
        "forks": scores,
        "elapsed": round(monotonic() - start, 2),
        "scope": "Teacher-forced text only, including EOS. Natural NLL averages tokens, turns and dialogues separately. First scores the first differing token from a fresh common reply prefix. Full compares length-normalized candidate NLL. Positive margin favors A. History shift subtracts B-history margin from A-history margin. Erasure blanks only the differing user content and has no gold label. Neither open generation nor weight-only recall.",
    }
    write_once(local, canonical(raw).encode())
    info["details"] = digest(local)
    write_once(target, (json.dumps(info, indent=2, allow_nan=False) + "\n").encode())
    print("done", tag, loss["all"], info["elapsed"], flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--name", required=True)
    cli.add_argument("--tag", required=True)
    cli.add_argument("--threads", type=int, default=4)
    cli.add_argument("--archive", default="wide83")
    run(**vars(cli.parse_args()))
