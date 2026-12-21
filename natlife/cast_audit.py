"""Separate neural binding, time course, stale evidence and device parity from language recognition."""

import argparse
import json
import warnings
from collections import Counter
from datetime import date, timedelta
from random import Random

import torch
from torch.nn import functional as F

from .cast_memory import SLOTS, WIDTH, encode_payload
from .concept_train import ROOT
from .continual import digest
from .dialogue_state import MOODS, ROLES
from .dialogue_voice import VARIANTS
from .neural_dialogue import entity_tensor
from .theatre_model import Interpretation, Theatre

SEED = 49817


@torch.inference_mode()
def symbolic(memory):
    results = {}
    origin = date(2026, 4, 26)

    def scene(cue, word=None):
        return Interpretation(cue, entity_tensor(word), 1.0)

    for ablate in ("", "memory", "purge", "decay"):
        state = Counter()
        rng = Random(SEED)
        clock = {}
        for i in range(96):
            role = rng.choice(ROLES[1:])
            turn = rng.randrange(1, 2**22)

            def names():
                return "".join(chr(rng.randrange(0x4E00, 0x9FFF)) for _ in range(rng.randint(1, 8)))

            peer, first, latest, prop = names(), names(), names(), names()

            def event(s, previous, index, day=0):
                return memory.binding.propose(
                    s, role, previous, origin + timedelta(days=day), turn + index, ablate=ablate
                )

            base = None
            for j, step in enumerate(
                (
                    scene("my_name", peer),
                    scene("your_name", first),
                    scene("hold", prop),
                    scene("your_name", latest),
                    scene("plain"),
                    scene("wait", names()),
                )
            ):
                base = event(step, base, j).updated
            for field, source, word in (
                ("ask_my_name", 0, peer),
                ("ask_your_name", 3, latest),
                ("ask_hold", 2, prop),
            ):
                p = event(scene(field), base, 6)
                state[field] += int(
                    p.source == turn + source and torch.equal(p.entity, entity_tensor(word))
                )
                state["reads"] += 1
            erased = event(scene("exit"), base, 7).updated
            state["cleared_alias"] += int(event(scene("ask_your_name"), erased, 8).source is None)
            state["cleared_prop"] += int(event(scene("ask_hold"), erased, 8).source is None)
            check = event(scene("ask_my_name"), erased, 8)
            state["kept_partner"] += int(
                check.source == turn and torch.equal(check.entity, entity_tensor(peer))
            )
            for gap, age in ((6, 1), (6, 10), (6, 24), (6, 40), (96, 0), (512, 0), (980, 0)):
                key = f"{gap}-{age}"
                measures = clock.setdefault(key, Counter())
                for field, source, word in (
                    ("ask_my_name", 0, peer),
                    ("ask_your_name", 3, latest),
                    ("ask_hold", 2, prop),
                ):
                    p = event(scene(field), base, gap, age)
                    hit = p.source == turn + source and torch.equal(p.entity, entity_tensor(word))
                    measures[field] += int(hit)
                    measures["false_source"] += int(p.source is not None and not hit)
        results[ablate or "full"] = dict(streams=96, hits=state, retained=clock)
        print(ablate or "full", state, clock["6-24"], flush=True)
    return dict(results=results, bytes_per_session=WIDTH * len(SLOTS) * 4, seed=SEED)


@torch.inference_mode()
def parity(memory):
    import torch_directml as dml

    torch.manual_seed(SEED)
    m = memory.binding
    n = 64
    steps = 24
    labels = torch.randint(len(m.cues), (steps, n))
    role = torch.randint(len(ROLES), (n,))
    roles = F.one_hot(role, len(ROLES)).float()
    cues = F.one_hot(labels, len(m.cues)).float()
    gaps = torch.randint(0, 4, (steps, n, 2)).float()
    data = torch.cat([encode_payload(entity_tensor(f"任{i}"), i + 1) for i in range(steps * n)]).view(
        steps, n, WIDTH
    )
    styles = torch.arange(n) % len(memory.styles)
    style = F.one_hot(styles, len(memory.styles)).float()
    variants = F.one_hot(torch.arange(n) % VARIANTS, VARIANTS).float()
    entities = torch.cat(
        [
            entity_tensor(
                "钟遥"
                if memory.styles[int(j)].startswith("ask_") or memory.styles[int(j)] == "hello_peer"
                else None
            )
            for j in styles
        ]
    )

    def run(device):
        m.to(device)
        h = memory.narrator.to(device)
        assert all(p.device == device for model in (m, h) for p in model.parameters())
        state = torch.zeros(n, len(SLOTS), WIDTH).to(device)
        rows = []
        actor = roles.to(device)
        for a, g, v in zip(cues, gaps, data, strict=True):
            state, value, signal, voice, r, w, erase = m.step(
                a.to(device), actor, g.to(device), state, v.to(device)
            )
            tensors = (value, signal, voice, r, w, erase)
            assert all(t.device == device for t in (*tensors, state))
            rows.append([t.cpu() for t in tensors])
        words = h.generate(
            style.to(device),
            actor,
            torch.zeros(n, len(MOODS)).to(device),
            variants.to(device),
            entities.to(device),
            limit=64,
        )
        return [torch.stack(col) for col in zip(*rows, strict=True)] + [state.cpu()], words

    base, text = run(torch.device("cpu"))
    device = dml.device()
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message=".*will fall back to run on the CPU.*")
        gpu, spoken = run(device)
    errors = [float((a - b).abs().max()) for a, b in zip(base, gpu, strict=True)]
    same = [int((base[i].argmax(-1) == gpu[i].argmax(-1)).sum()) for i in (1, 2)]
    output = sum(x == y for x, y in zip(text, spoken, strict=True))
    result = dict(
        seed=SEED,
        torch=str(torch.__version__),
        device=dml.device_name(0).strip("\0"),
        streams=n,
        steps=steps,
        signal=same[0],
        voice=same[1],
        utterances=output,
        errors=errors,
        passed=min(same) == n * steps and output == n and max(errors) < 0.001,
    )
    print(result, flush=True)
    return result


if __name__ == "__main__":
    torch.set_num_threads(1)
    p = argparse.ArgumentParser()
    p.add_argument("--name", default="n1_props", choices=("n1_cast", "n1_props", "n1_shared"))
    p.add_argument("--gpu", action="store_true")
    args = p.parse_args()
    model = Theatre.load(args.name).memory
    report = parity(model) if args.gpu else symbolic(model)
    report.update(
        sha256={
            key: digest(ROOT / "adapters" / (key + ".pt"))
            for key in (args.name + "_memory", "n1_recall_voice")
        }
    )
    target = ROOT / "results" / (("gpu_" if args.gpu else "eval_") + args.name + "_memory.json")
    target.write_text(json.dumps(report, indent=2), encoding="utf8")
    raise SystemExit(int(not report.get("passed", True)))
