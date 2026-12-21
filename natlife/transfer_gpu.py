"""Independent CPU/DirectML validation of revised copying, citations and affect.

The old examples, thresholds and mixed-padding failure control are preserved.
Inputs and decision checks run on the host. Recurrent neural state, prediction,
source salience and voice logits are computed independently on each device.
This suite never opens a chat log or teacher ledger.
"""

import argparse
import json
import warnings
from contextlib import ExitStack
from importlib.metadata import version
from itertools import groupby
from pathlib import Path
from unittest.mock import patch

import torch
from torch.nn import functional as F

from . import depth_gpu as depth
from . import growth_gpu as common
from .affective_contrast import examples
from .affective_intervene import CASES
from .affective_memory import ACTS, MODES, SLOTS, AffectiveMemory, N
from .affective_voice import VARIANTS
from .citation import Citation
from .concept_train import ROOT
from .continual import digest
from .timeline import batch_text
from .verbatim_scope import ExactReader

MODELS = ("n1_exact", "n1_citation", "n1_affective_v2")
HEADS = {
    "n1_exact": depth.HEADS["n1_verbatim"],
    "n1_citation": depth.HEADS["n1_attribution"],
    "n1_affective_v2": ("learn.0", "learn.1", "learn.2", "revise.2", "act.4", "words.words.4"),
}


def stack_on_device(net):
    """The native MaskedStack recomputes this mask from the position channel."""

    def forward(x):
        valid = (x[:, -2:-1, :] > 0).float()
        for layer in net.local:
            x = layer(x) * valid
        return x

    return forward


def citation_on_device(net, *, legacy=False):
    def cue(ids):
        valid = ids > 0
        x = net.tok(ids).transpose(1, 2)
        # Some trained parent weights have a nonzero padding vector. Even a
        # correctly masked Conv output cannot undo first-layer contamination.
        if not legacy:
            x = x * valid[:, None, :].float()
        for layer in net.local:
            x = layer(x) * valid[:, None, :].float()
        f = torch.cat(
            (
                x.masked_fill(~valid[:, None, :], -1e4).amax(2),
                x.sum(2) / valid.float().sum(1, keepdim=True),
            ),
            1,
        )
        return net.read(f)[:, 0]

    return cue


def affect_on_device(net):
    def encode(ids):
        live = (ids > 0).unsqueeze(-1)
        mask = live.float()
        x = net.norm(net.tok(ids)) * mask
        for block in net.stages:
            z = block.conv((block.norm(x) * mask).transpose(1, 2)).transpose(1, 2)
            a, b = z.chunk(2, -1)
            x = (x + a * b.sigmoid()) * mask
        weights = net.att(x).masked_fill(~live, -1e4).transpose(1, 2).softmax(-1)
        pooled = net.reduce((weights @ x).flatten(1))
        return tuple(h(pooled) for h in net.learn)

    return encode


def voice_on_device(voice):
    def forward(frame):
        parts = [
            (v[:, None] == torch.arange(n, device=frame.device)).float()
            for v, n in zip(frame.unbind(1), (len(ACTS), N, N, VARIANTS), strict=True)
        ]
        parts.append((frame[:, 1] == frame[:, 2])[:, None].float())
        feature = voice.project(torch.cat(parts, 1))
        return voice.words(F.silu(feature[:, None, :] + voice.embed.weight[None]))

    return forward


def configure(model, stack):
    if isinstance(model, ExactReader):
        stack.enter_context(patch.object(model, "forward", depth.masked_forward(model)))
        stack.enter_context(patch.object(model.local, "forward", stack_on_device(model)))
        return ["GRU with masked bidirectional recurrence", "float32 masks for every convolution stage"]
    if isinstance(model, Citation):
        stack.enter_context(patch.object(model, "cue", citation_on_device(model)))
        stack.enter_context(patch.object(model, "clause", depth.clause_forward(model)))
        return ["one-hot via equality", "float32 masks for every citation stage"]
    if isinstance(model, AffectiveMemory):
        stack.enter_context(patch.object(model, "encode", affect_on_device(model)))
        stack.enter_context(patch.object(model.words, "forward", voice_on_device(model.words)))
        return ["float32 masks", "explicit gated linear units", "one-hot via equality"]
    raise ValueError("unexpected model type")


def conversations():
    """Existing public tests, with the same user, quotation, correction and date controls."""
    dialogs = [(*history, last) for _, _, history, last, *_ in examples()]
    dialogs.extend((*history, last) for history, last, *_ in CASES)
    records = []
    for lines in dialogs:
        day = 1
        turns = []
        for s in lines:
            if s is None:
                day += 1
            else:
                turns.append((s, day))
        records.append(tuple(turns))
    return [tuple(group) for _, group in groupby(sorted(records, key=len), key=len)]


def transition_features(rows, gate, stamp, turn):
    """Track the step() time of the last supported edit in each of three slots."""
    edits = gate.argmax(-1)
    retained = edits == 1
    updated = (edits >= 2).float() * float(turn)
    values = torch.stack([v.argmax(-1) for v in rows.split((N, N, len(MODES)), 1)], 1)
    return torch.where(retained, stamp, updated) * (values > 0).float()


def frame_for(rows, action, support):
    people = [v.argmax(-1) for v in rows.split((N, N, len(MODES)), dim=1)[:2]]
    flags = support[:, :2].sigmoid() >= 0.5
    visible = torch.where(
        flags, torch.stack(people, 1), torch.zeros_like(support[:, :2], dtype=torch.long)
    )
    return torch.cat((action.argmax(-1, keepdim=True), visible), dim=1)


def affect_run(net, schedules, device):
    """Run in turn-major order. Each new step consumes this device's previous rows."""
    keys = ("user", "other", "request", "elapsed", "rows", "gate", "action", "support", "frame")
    results = {k: [] for k in keys}
    for group in schedules:
        n = len(group)
        ticks = list(zip(*group, strict=True))
        inputs = batch_text([s for batch in ticks for s, _ in batch])[0]
        signals = net.encode(inputs.to(device))
        prior = torch.zeros(n, SLOTS)
        prior[:, [0, N, 2 * N]] = 1
        prior = prior.to(device)
        stamp = torch.zeros(n, 3, device=device)
        for i, batch in enumerate(ticks):
            turn = i + 1
            elapsed = torch.where(
                stamp > 0, (turn - stamp).clamp_max(10.0) / 6, torch.full_like(stamp, net.empty_age)
            )
            changed = torch.tensor(
                [[float(i > 0 and day != ticks[i - 1][j][1])] for j, (_, day) in enumerate(batch)],
                device=device,
            )
            elapsed = torch.cat((elapsed, changed), 1)
            logits = [x[i * n : (i + 1) * n] for x in signals]
            event = [v.softmax(-1) for v in logits]
            prior, gates, actions, support = net.transition(event, prior, elapsed)
            stamp = transition_features(prior, gates, stamp, turn)
            frame = frame_for(prior, actions, support)
            for key, value in zip(
                keys, (*logits, elapsed, prior, gates, actions, support, frame), strict=True
            ):
                results[key].append(value)
    output = {k: torch.cat(v) for k, v in results.items()}
    # All rendered outputs are generated from this device's inferred moods and salience.
    frame = output["frame"]
    style = torch.zeros_like(frame[:, :1])
    code = torch.cat((frame, style), 1)
    output["voice"] = torch.cat([net.words(part) for part in code.split(32)])
    return output


def decision_signature(state, decision):
    return (
        decision.action,
        decision.active,
        decision.user,
        decision.peer,
        decision.preference,
        decision.request,
        decision.change,
        decision.sources,
        state.stamped,
        state.citations,
        decision.realize(0),
    )


def playback(net, groups, raw=None):
    """Use native decoding on captured tensors. No actions are replayed into another device."""
    signatures = []
    start = 0
    for group in groups:
        states = [None] * len(group)
        for i, batch in enumerate(zip(*group, strict=True)):
            for j, (text, day) in enumerate(batch):
                with ExitStack() as stack:
                    if raw is not None:

                        def cached(names, k=start):
                            return tuple(raw[name][k : k + 1] for name in names)

                        stack.enter_context(
                            patch.object(
                                net, "encode", return_value=cached(("user", "other", "request"))
                            )
                        )
                        stack.enter_context(
                            patch.object(
                                net,
                                "transition",
                                return_value=cached(("rows", "gate", "action", "support")),
                            )
                        )
                        stack.enter_context(
                            patch.object(
                                net.words, "forward", return_value=raw["voice"][start : start + 1]
                            )
                        )
                    states[j], decision = net.step(states[j], text, i + 1, day)
                    signatures.append(decision_signature(states[j], decision))
                start += 1
    if raw is not None and len(raw["rows"]) != start:
        raise ValueError("mismatched affect input lengths")
    return signatures


def affect_probe(net):
    groups = conversations()
    reference = playback(net, groups)

    def run(device):
        return affect_run(net, groups, device)

    def choices(raw):
        trace = playback(net, groups, raw)
        if len({x[2] for x in trace}) < 3 or not any(x[7] for x in trace):
            raise ValueError("insufficient participant or source variation")
        return {
            "source_transitions": [item[:10] for item in trace],
            "reply": [item[-1] for item in trace],
            "native_agreement": [x == y for x, y in zip(reference, trace, strict=True)],
            "salience": (raw["support"].sigmoid() >= 0.5).flatten().tolist(),
            "mood_and_action": raw["frame"].tolist(),
        }

    return run, choices


def citation_probe(model, bucket, legacy):
    """Use the original 208 requests and 192 relation frames in both modes."""
    base_run, base_choices = depth.attribution(model)
    sentences = common.phrases() + list(depth.ADDED)
    with torch.no_grad():
        expected = torch.cat([model.cue(batch_text([s])[0]) for s in sentences])
    widths = batch_text(sentences)[1].tolist()
    groups = [(width, [i for i, w in enumerate(widths) if w == width]) for width in sorted(set(widths))]

    def run(device):
        kernel = citation_on_device(model, legacy=True) if legacy else model.cue

        def grouped_cues(ids):
            if not bucket:
                return kernel(ids)
            parts = [None] * len(widths)
            for width, indices in groups:
                rows = torch.cat([ids[i : i + 1, :width] for i in indices])
                for index, logit in zip(indices, kernel(rows).split(1), strict=True):
                    parts[index] = logit
            return torch.cat(parts)

        with patch.object(model, "cue", grouped_cues):
            return base_run(device)

    def choices(outputs):
        decisions = base_choices(outputs)
        decisions["native_agreement"] = [
            x == y
            for x, y in zip((expected.sigmoid() >= 0.85).tolist(), decisions["request"], strict=True)
        ]
        return decisions

    return run, choices, expected


def setup(name, bucket, legacy=False):
    native_cue = None
    if name == "n1_exact":
        model = ExactReader.load(name)
        run, choices = depth.literal_probe(model, bucket)
    elif name == "n1_citation":
        model = Citation.load(name)
        run, choices, native_cue = citation_probe(model, bucket, legacy)
    elif name == "n1_affective_v2":
        model = AffectiveMemory.load(name)
        run, choices = affect_probe(model)
    else:
        raise ValueError("unsupported checkpoint")
    return model, run, choices, native_cue


def compare(name, device, bucket=True, *, legacy=False):
    if device.type != "privateuseone":
        raise ValueError("DirectML required")
    weights = [name] + (["n1_affective_voice"] if name == "n1_affective_v2" else [])

    def snapshot():
        return {label: digest(ROOT / "adapters" / (label + ".pt")) for label in weights}

    before = snapshot()
    net, run, choices, native_cue = setup(name, bucket, legacy)
    cpu, g_cpu = depth.execute(net, run, HEADS[name], torch.device("cpu"))
    with warnings.catch_warnings(), ExitStack() as stack:
        warnings.filterwarnings("error", message=".*will fall back to run on the CPU.*")
        stack.callback(torch.set_warn_always, torch.is_warn_always_enabled())
        torch.set_warn_always(True)
        notes = configure(net, stack)
        gpu, g_gpu = depth.execute(net, run, HEADS[name], device)
    if before != snapshot():
        raise RuntimeError("weights changed during evaluation")
    stats = common.equivalent(cpu, gpu, choices)
    stats.update(
        weights=before,
        compatibility=notes,
        parameters=sum(p.numel() for p in net.parameters()),
        gradients=depth.gradient_stats(g_cpu, g_gpu),
    )
    stats["passed"] &= stats["gradients"]["passed"]
    if name == "n1_citation":
        stats["mask_embeddings"] = not legacy
        stats["pad_vector_max_abs"] = float(net.tok.weight[0].detach().cpu().abs().max())
    if name in ("n1_exact", "n1_citation"):
        stats["batch"] = "equal input lengths" if bucket else "mixed lengths padded to longest"
    for key, raw in (("cpu", cpu), ("gpu", gpu)):
        output = choices(raw)
        native = output["native_agreement"]
        stats["passed"] &= all(native)
        item = {"matches_native": sum(native), "records": len(native)}
        if name == "n1_exact":
            item.update(
                predicted_classes=len(set(output["intent"])),
                accepted=sum(bool(v) for v in output["response"]),
            )
        elif name == "n1_citation":
            delta = float((raw["cue"] - native_cue).abs().max())
            item.update(
                asked=sum(output["request"]),
                max_abs_vs_native_cue=delta,
                mismatch_indices=[i for i, ok in enumerate(native) if not ok],
            )
            stats["passed"] &= delta < common.LIMIT
        else:
            item.update(
                dialogues=sum(map(len, conversations())),
                spoken=sum(bool(v) for v in output["reply"]),
                multi_source=sum(len(x[7]) > 1 for x in output["source_transitions"]),
            )
        stats[key] = item
    return stats


def audit(names=MODELS):
    import torch_directml as dml

    torch.set_num_threads(1)
    torch.manual_seed(common.SEED)
    dev = dml.device()
    results = {
        "source": digest(Path(__file__)),
        "depth_source": digest(ROOT / "depth_gpu.py"),
        "base": digest(ROOT / "growth_gpu.py"),
        "backend": str(dev),
        "device": dml.device_name(0).strip(chr(0)),
        "torch": str(torch.__version__),
        "directml": version("torch-directml"),
        "seed": common.SEED,
        "scope": "CPU and DirectML parity, native single-example decisions, state and selected first-call readout gradients. Host input, source bookkeeping and decoding. No weight updates, semantic accuracy or end-to-end GPU chat claims. Negative controls are reported separately.",
        "model_sources": {
            s: digest(ROOT / (s + ".py"))
            for s in (
                "citation",
                "verbatim",
                "verbatim_scope",
                "affective_memory",
                "affective_voice",
                "affective_contrast",
                "affective_intervene",
            )
        },
        "max_abs_limit": common.LIMIT,
        "models": {},
    }
    for name in names:
        print("testing", name, flush=True)
        try:
            row = compare(name, dev)
            if name in ("n1_exact", "n1_citation"):
                row["mixed_length_control"] = compare(name, dev, False)
                row["passed"] &= row["mixed_length_control"]["passed"]
            if name == "n1_citation":
                results["unmasked_citation_control"] = compare(name, dev, False, legacy=True)
            if name == "n1_exact":
                old = depth.compare("n1_verbatim", dev)
                old["mixed_length_control"] = depth.compare("n1_verbatim", dev, bucket_lengths=False)
                results["previous_control"] = old
            print(
                name,
                row["passed"],
                row["cpu"],
                row["gpu"],
                max(row["max_abs"].values()),
                max(row["gradients"]["max_abs"].values()),
                flush=True,
            )
        except (
            ValueError,
            TypeError,
            RuntimeError,
            AttributeError,
            IndexError,
            KeyError,
            OSError,
        ) as exc:
            import traceback

            traceback.print_exc()
            row = {
                "error": type(exc).__name__,
                "message": str(exc).splitlines()[0][:220],
                "passed": False,
            }
        results["models"][name] = row
    results["passed"] = bool(names) and all(v["passed"] for v in results["models"].values())
    return results


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--models", choices=MODELS, nargs="+", default=MODELS)
    args = p.parse_args()
    report = audit(args.models)
    if tuple(args.models) == MODELS:
        (ROOT / "results" / "gpu_n1_transfer_heads.json").write_text(
            json.dumps(report, indent=2) + "\n", encoding="utf8"
        )
    raise SystemExit(int(not report["passed"]))
