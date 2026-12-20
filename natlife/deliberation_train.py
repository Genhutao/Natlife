"""Train recurrent N1 dynamics from trajectories. No dialogue text or teacher at inference."""

import json
import random
import time
from dataclasses import dataclass

import torch
from torch.nn import functional as F

from .concept_train import ROOT
from .continual import digest
from .dialogue_state import (
    CHANNELS,
    MOODS,
    MOVES,
    ROLES,
    SIGNALS,
    STYLES,
    TRACKS,
    Deliberation,
    N,
)

OUTPUTS = (MOODS, ROLES, STYLES, MOVES, CHANNELS, TRACKS)
AFFECT = MOODS[1:]
ACTOR = ROLES[1:] + ("role_exit",)
REQUEST = ("listen", "advice", "silence", "topic")
QUESTIONS = ("affection", "understand", "see", "companion", "identity", "self_feel")
WORK = ("task_start", "task_fail", "task_done", "imagine", "silence", "topic")
EPISODES = ("time_write", "place_write")
FOCUS = tuple(
    s
    for s in SIGNALS
    if s not in ("idle", "binary", "repeat", "reason", "role_keep", "surprise", "hint")
)
WRITES = (AFFECT, REQUEST, ACTOR, QUESTIONS, WORK, EPISODES, FOCUS)


@dataclass
class Teacher:
    mood: str = "neutral"
    role: str = "none"
    request: str = ""
    question: str = ""
    focus: str = ""
    last: str = "wait"
    episode: str = ""
    previous: str = ""

    def label(self, s):
        gates = tuple(int(s in t) for t in WRITES)
        if gates[0]:
            self.mood = s
        if gates[1]:
            self.request = s
        if gates[2]:
            self.role = "none" if s == "role_exit" else s
        if gates[3]:
            self.question = s
        if gates[5]:
            self.episode = s
        if gates[6]:
            self.focus = s
        style = s
        move = "answer"
        channel = "speak"
        evidence = "focus"
        if s == "idle":
            style, move, channel = "quiet", "wait", "quiet"
            if self.focus == "silence" or self.last in ("wait", "listen"):
                evidence = "request" if self.focus == "silence" else "focus"
            elif self.focus in ("task_start", "task_fail", "imagine"):
                evidence = "work"
                if self.last == "plan":
                    style, move, channel = "compose", "compose", "speak"
                elif self.last == "inspect":
                    style, move, channel = "plan", "plan", "speak"
                elif self.last == "compose":
                    style, move, channel = "quiet", "wait", "quiet"
                elif self.focus == "task_fail":
                    style, move, channel = "check", "inspect", "speak"
                elif self.focus == "imagine":
                    style, move, channel = "imagine", "compose", "speak"
                else:
                    style, move, channel = "plan", "plan", "speak"
            elif self.focus in EPISODES and self.last == "answer":
                style, move, channel, evidence = "recall", "remember", "recap", "episode"
            elif (
                self.focus in AFFECT
                and self.last == "answer"
                and self.request not in ("listen", "silence")
            ):
                style, move, channel, evidence = "reflect", "reflect", "speak", "affect"
        elif s in EPISODES:
            style = "noted"
            evidence = "episode"
        elif s in ("place_ask", "time_ask"):
            style, channel, evidence = (
                "recall",
                ("concept" if s == "place_ask" else "calendar"),
                "episode",
            )
        elif s in ("binary", "repeat"):
            evidence = "question"
            if not self.question:
                style = "uncertain"
            elif s == "repeat":
                style = self.question
            elif (
                self.question in ("see", "self_feel")
                or self.question == "affection"
                and self.role == "none"
            ):
                style = "no"
            elif self.question == "identity":
                style = "identity"
            else:
                style = "yes"
        elif s == "listen" or s == "silence":
            evidence, move = "request", "listen"
        elif s in ("role_keep", "role_talk") and self.role == "none":
            style = "uncertain"
        elif s in ACTOR + ("role_keep", "role_talk", "identity"):
            evidence = "actor"
        elif s in AFFECT:
            evidence = "affect"
        elif s == "hint":
            if self.focus in EPISODES:
                style, channel, evidence = "recall", "recap", "episode"
            elif self.mood != "neutral":
                style, evidence = "reflect", "affect"
            else:
                style = "uncertain"
        elif s in WORK and s != "topic":
            evidence = "work"
        elif s == "advice":
            evidence = "affect" if self.mood != "neutral" else "request"
        elif s == "self_remember":
            if self.episode:
                style, channel, evidence = "recall", "recap", "episode"
            elif self.mood != "neutral":
                style, evidence = "reflect", "affect"
            else:
                style = "uncertain"
        if s == "idle" and move == "wait":
            evidence = "focus"
        self.last = move
        review = float(
            s
            in (
                "repeat",
                "binary",
                "hint",
                "idle",
                "reason",
                "time_ask",
                "place_ask",
                "self_remember",
                "deny",
            )
        )
        y = (self.mood, self.role, style, move, channel, evidence)
        return (
            SIGNALS.index(s),
            *(keys.index(value) for keys, value in zip(OUTPUTS, y, strict=True)),
            review,
            *gates,
        )


def series(rng, size):
    seq = []
    while len(seq) < size:
        k = rng.random()
        if k < 0.14:
            seq += [
                rng.choice(QUESTIONS),
                rng.choice(("repeat", "binary", "binary", "other")),
                rng.choice(("repeat", "binary")),
            ]
        elif k < 0.27:
            seq += [
                rng.choice(AFFECT),
                rng.choice(REQUEST + ("idle", "other", "hint", "task_start", "deny")),
                rng.choice(("advice", "idle", "hint", "self_remember", "reason")),
            ]
        elif k < 0.38:
            seq += [
                rng.choice(ACTOR),
                rng.choice(("identity", "affection", "other", "role_talk")),
                rng.choice(("role_keep", "surprise", "role_exit", "affection")),
            ]
        elif k < 0.56:
            seq += [
                rng.choice(("task_start", "task_fail", "imagine", "silence", "task_done", "task_start"))
            ] + ["idle"] * rng.randint(1, 5)
        elif k < 0.69:
            seq += [
                rng.choice(EPISODES),
                rng.choice(("idle", "hint", "place_ask", "time_ask", "self_remember", "other")),
            ]
        elif k < 0.8:
            seq += [
                rng.choice(SIGNALS),
                "idle",
                rng.choice(("idle", "silence", "other", "deny", "role_exit")),
            ]
        else:
            seq.append(rng.choice(SIGNALS))
    return seq[:size]


def batch(rng, n, size):
    records = []
    for _ in range(n):
        teacher = Teacher()
        records.append([teacher.label(s) for s in series(rng, size)])
    y = torch.tensor(records).transpose(0, 1)
    signal = F.one_hot(y[:, :, 0].long(), N).float()
    return signal, y[:, :, 1:7].long(), y[:, :, 7:8], y[:, :, 8:]


def train(steps=2600):
    torch.set_num_threads(3)
    torch.manual_seed(783)
    rng = random.Random(783)
    m = Deliberation()
    p = ROOT / "adapters" / "n1_mind.pt"
    report = dict(
        steps=steps, seed=783, parameters=sum(x.numel() for x in m.parameters()), turns=0, log=[]
    )
    opt = torch.optim.AdamW(m.parameters(), lr=0.0035)
    lr = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, 0.00032)
    start = time.perf_counter()
    for step in range(1, steps + 1):
        size = 8 if step < 800 else rng.choice([8, 10, 14])
        signal, labels, review, gates = batch(rng, 48, size)
        report["turns"] += signal.shape[0] * signal.shape[1]
        noise = torch.rand(*signal.shape[:2], 1) * 0.30
        altered = torch.randint(N, (size, 48))
        signal = signal * (1 - noise) + noise * F.one_hot(altered, N)
        st = m.start(48)
        outputs = []
        for item in signal:
            result = m(item, st)
            st = result.mind
            outputs.append(result)
        losses = []
        correct = []
        for i, key in enumerate(("mood", "role", "style", "move", "channel", "evidence")):
            z = torch.cat([getattr(item, key) for item in outputs])
            y = labels[:, :, i].reshape(-1)
            losses.append(F.cross_entropy(z, y))
            correct.append((z.detach().argmax(1) == y).float().mean().item())
        gate_loss = F.binary_cross_entropy_with_logits(torch.stack([o.gate for o in outputs]), gates)
        review_loss = F.binary_cross_entropy_with_logits(torch.stack([o.route for o in outputs]), review)
        loss = sum(losses) + 4 * gate_loss + 0.2 * review_loss
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 2, error_if_nonfinite=True)
        opt.step()
        lr.step()
        if step % 200 == 0 or step in (1, steps):
            row = dict(
                step=step,
                loss=round(loss.item(), 5),
                accuracy=[round(v, 3) for v in correct],
                elapsed=round(time.perf_counter() - start, 1),
            )
            print(row, flush=True)
            report["log"].append(row)
    tmp = p.with_suffix(".pending")
    torch.save(dict(model=m.state_dict(), signals=SIGNALS, outputs=OUTPUTS), tmp)
    tmp.replace(p)
    report["sha256"] = digest(p)
    report["retention"] = (-F.softplus(m.decay)).exp().detach().tolist()
    (ROOT / "results" / "train_n1_mind.json").write_text(json.dumps(report, indent=2), encoding="utf8")


if __name__ == "__main__":
    train()
