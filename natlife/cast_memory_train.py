"""Teach neural addressing and attribution on the entire abstract cue/actor space."""

import json

import torch
from torch.nn import functional as F

from .cast_memory import ACTIONS, SLOTS, VOICES, Recollection
from .cast_practice import EXTRA_CUES
from .concept_train import ROOT
from .continual import digest
from .dialogue_state import ROLES
from .theatre_data import SCENES
from .theatre_model import DIRECTIONS

CUES = (*DIRECTIONS, *SCENES, *EXTRA_CUES)


def supervision(cue, role, known, shared=False):
    write = read = 0
    purge = [0.0] * len(SLOTS)
    signal = voice = "inherit"
    playing = role != "none"
    talk = "role_talk" if playing else "other"
    if cue.startswith("alias_"):
        signal = cue[6:]
        purge[1:] = [1.0] * (len(SLOTS) - 1)
        write = 2
        voice = "scene"
    elif cue.startswith("enter_") or cue == "exit":
        signal = "role_exit" if cue == "exit" else cue[6:]
        purge[1:] = [1.0] * (len(SLOTS) - 1)
        if cue == "enter_named":
            write = 2
    elif cue == "stay" and playing:
        signal = "role_keep"
    elif cue == "erase_my_name" or cue == "erase_your_name":
        peer = cue == "erase_my_name"
        purge[0 if peer else 1] = 1
        signal = talk if peer or role != "named" else "role_exit"
        voice = "forget_peer" if peer else "forget_alias"
    elif cue.startswith("ask_"):
        read = 1 + SLOTS.index(cue[4:])
        signal = talk
        if known:
            voice = cue
        elif cue == "ask_my_name":
            voice = "unknown_peer"
        elif cue == "ask_your_name":
            signal = "identity"
        else:
            voice = "unknown"
    elif cue == "my_name":
        signal = talk
        voice = "scene" if playing else "hello_peer"
        write = 1
    elif cue == "your_name":
        signal = "named" if role in ("none", "named") else talk
        voice = "inherit" if signal == "named" else "scene"
        write = 2
    elif playing and cue == "identity":
        read = 2
        signal = talk
        voice = "ask_your_name" if known else "scene"
    elif shared and not playing and cue in SLOTS[2:]:
        signal = "other"
        voice = "scene"
        write = 1 + SLOTS.index(cue)
    elif playing and cue in SCENES and cue not in ("comfort", "interrupt"):
        signal = talk
        voice = "scene"
        if cue in SLOTS:
            write = 1 + SLOTS.index(cue)
    return write, read, purge, ACTIONS.index(signal), VOICES.index(voice)


def train(props=False, shared=False):
    props = props or shared
    name = "n1_shared_memory" if shared else "n1_props_memory" if props else "n1_cast_memory"
    cues = CUES
    if props:
        from .prop_curriculum import ALIAS

        cues = (*CUES, *ALIAS)
    torch.set_num_threads(1)
    seed = 931725
    torch.manual_seed(seed)
    model = Recollection(cues)
    rows = [
        (i, j, k, *supervision(c, r, k, shared))
        for i, c in enumerate(cues)
        for j, r in enumerate(ROLES)
        for k in (0, 1)
    ]
    labels = [torch.tensor(f) for f in zip(*rows, strict=True)]
    opt = torch.optim.AdamW(model.parameters(), lr=0.005, weight_decay=0.01)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, 1550, 0.00035)
    report = dict(
        seed=seed, items=len(rows), parameters=sum(p.numel() for p in model.parameters()), log=[]
    )
    hits = []
    for step in range(1, 1551):
        idx = torch.randint(len(rows), (144,))
        ids, roles, positive, w, r, erase, act, voice = (f[idx] for f in labels)
        signals = F.one_hot(ids, len(cues)).float()
        actors = F.one_hot(roles, len(ROLES)).float()
        strength = torch.rand((len(idx), 1)) * 0.44 + positive.float()[:, None] * 0.56
        pred = model(signals, actors, strength)
        loss = sum(
            F.cross_entropy(p, y)
            for p, y in zip((*pred[:2], *pred[3:]), (w, r, act, voice), strict=True)
        )
        loss = loss + 2 * F.binary_cross_entropy_with_logits(
            pred[2], erase, pos_weight=erase.new_tensor(4.0)
        )
        # Supervise retention against independent lifetimes: partners outlast props.
        # This is a research schedule in simulated days and intervening turns.
        days = torch.randint(0, 35, (128, 1)).float()
        gap = torch.randint(0, 601, (128, 1)).float()
        lifetime = torch.tensor([[26.0, 18.0, 4.0, 18.0, 13.0, 10.0, 9.0, 8.0, 3.0, 6.0, 3.0, 7.0, 5.0]])
        steps = torch.tensor(
            [[650.0, 480.0, 80.0, 385.0, 325.0, 285.0, 240.0, 230.0, 95.0, 130.0, 70.0, 175.0, 140.0]]
        )
        evidence = (days / lifetime + gap / steps <= 1.0).float()
        curve = model.decay(torch.cat((days, gap), 1))
        delay = F.binary_cross_entropy_with_logits((curve - 0.50) * 22, evidence)
        loss = loss + delay
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        schedule.step()
        if step == 1 or step % 250 == 0 or step == 1550:
            row = dict(
                step=step, loss=round(float(loss.detach()), 5), delay=round(float(delay.detach()), 5)
            )
            report["log"].append(row)
            print(row, flush=True)

    with torch.inference_mode():
        ids, roles, known, w, r, purge, act, voice = labels
        pred = model(
            F.one_hot(ids, len(cues)).float(),
            F.one_hot(roles, len(ROLES)).float(),
            known[:, None].float(),
        )
        hits = [
            int((p.argmax(1) == y).sum())
            for p, y in zip((*pred[:2], *pred[3:]), (w, r, act, voice), strict=True)
        ]
        hits.append(int(((pred[2] > 0) == purge.bool()).all(1).sum()))
    print("training cue accuracy", hits, len(rows), flush=True)
    path = ROOT / "adapters" / (name + ".pt")
    torch.save(
        dict(model=model.state_dict(), cues=cues, slots=SLOTS, actions=ACTIONS, voices=VOICES), path
    )
    report.update(training_hits=hits, sha256=digest(path))
    (ROOT / "results" / ("train_" + name + ".json")).write_text(
        json.dumps(report, indent=2), encoding="utf8"
    )


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("--props", action="store_true")
    p.add_argument("--shared", action="store_true")
    train(**vars(p.parse_args()))
