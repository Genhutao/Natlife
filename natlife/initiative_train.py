"""Training trajectories include silent reflection, independent sends, interruptions and receipts."""

import json
import random
import time
from dataclasses import dataclass

import torch
from torch.nn import functional as F

from .concept_train import ROOT
from .continual import digest
from .initiative_model import (
    ACTS,
    INPUTS,
    MODES,
    MOODS,
    OUTPUTS,
    ROLES,
    WORK,
    Initiative,
    features,
)


@dataclass
class Tutor:
    plan: tuple = ()
    quiet: bool = False
    engaged: bool = False
    mood: str = "neutral"
    role: str = "none"
    present: bool = False
    last_update: str = "none"

    def choose(self, act, work, mode):
        if act != "idle":
            self.quiet = act in ("silence", "listen", "pause", "bye")
            self.engaged = act in ("offer", "stories") or (
                self.engaged
                and act not in ("silence", "listen", "pause", "bye", "topic", "task_done", "role_exit")
            )
            self.plan = ()
            answer = {
                "thanks": "thanks",
                "bye": "bye",
                "fix": "repair",
                "offer": "company",
                "stories": "spark",
            }.get(act, "reply")
            if act in MOODS[1:]:
                self.mood = act
                self.plan = ("warm_" + act,)
                if self.engaged and act != "relieved":
                    self.plan += ("quiet", "step_" + act)
            elif act in ROLES[1:]:
                self.role = act
                self.plan = ("quiet", act)
            elif act == "role_exit":
                self.role = "none"
            elif act in ("time_write", "place_write"):
                if self.present:
                    self.plan = ("recall", "quiet", "memory_question") if self.engaged else ("recall",)
            elif act == "stories":
                self.plan = ("story", "quiet", "twist")
            elif act == "imagine":
                self.plan = ("spark", "story", "quiet", "twist")
            elif act == "offer":
                self.plan = (
                    "quiet",
                    self.role
                    if self.role != "none"
                    else "step_" + self.mood
                    if self.mood != "neutral"
                    else "share",
                )
            elif act == "companion":
                self.plan = ("quiet", "share")
            elif act == "task_fail":
                self.plan = ("quiet", "check", "next_test")
            elif act == "task_start":
                self.plan = ("clarify_task", "quiet", "trial")
            elif act == "fix":
                self.plan = ("clarify",)
            elif act == "affection" and self.role != "none":
                self.plan = ("quiet", self.role)
            elif act == "role_talk" and self.role != "none":
                self.plan = (self.role,)
            elif act == "advice" and self.mood != "neutral":
                self.plan = ("quiet", "step_" + self.mood)
            elif act in ("repeat", "reason", "correct") and self.engaged:
                self.plan = ("clarify",)
            elif act == "thanks" and self.engaged and self.mood == "happy":
                self.plan = ("share",)
            return ("both" if self.plan else "act", self.pace(), answer)
        if work != "none":
            self.plan = ()
            fresh = work != self.last_update
            self.last_update = work
            tell = fresh and not self.quiet and work not in ("verify", "try_start")
            return mode, ("rest" if mode == "wait" else "soon"), (work if tell else "quiet")
        if self.quiet or not self.plan:
            return "wait", "rest", "quiet"
        action = self.plan[0]
        self.plan = self.plan[1:]
        if action == "quiet":
            return "think", self.pace(), "quiet"
        return ("both" if self.plan else "act"), self.pace(), action

    def pace(self):
        if not self.plan:
            return "rest"
        if self.plan[0] == "quiet":
            return "soon"
        if self.plan[0] in ("memory_question", "share", "trial") or self.plan[0].startswith("step_"):
            return "later"
        return "normal"


HOT = (
    tuple(
        "offer stories imagine thanks bye pause fix silence task_start task_fail advice companion affection named cat time_write place_write listen".split()
    )
    + MOODS[1:]
)


def sample(rng, length=20, interrupt=0.31):
    t = Tutor()
    x, y = [], []
    prior = "none"
    for i in range(length):
        act = "idle"
        mode = "wait"
        work = "none"
        if not i or rng.random() < (interrupt if t.plan else 0.48):
            act = rng.choice(rng.choice((ACTS, HOT, HOT)))
            if act == "idle":
                act = "topic"
            if act in MOODS[1:]:
                t.mood = act
            if act in ROLES[1:]:
                t.role = act
            if act == "role_exit":
                t.role = "none"
            if act in ("time_write", "place_write"):
                t.present = rng.random() < 0.8
            elif rng.random() < 0.1:
                t.present = rng.random() < 0.5
        elif rng.random() < 0.21:
            work = prior if rng.random() < 0.32 and prior != "none" else rng.choice(WORK[1:])
            prior = work
            mode = (
                "wait" if work in ("success_self", "success_other", "stuck") else rng.choice(MODES[1:])
            )
        x.append(features(act, t.mood, t.role, t.present, work, mode, not t.quiet))
        label = t.choose(act, work, mode)
        y.append([v.index(c) for v, c in zip(OUTPUTS, label, strict=True)])
    return x, y


def train(steps=4100):
    rng = random.Random(77839)
    torch.manual_seed(77839)
    torch.set_num_threads(2)
    model = Initiative()
    opt = torch.optim.AdamW(model.parameters(), lr=0.0031)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, 0.0002)
    report = dict(
        steps=steps,
        seed=77839,
        parameters=sum(p.numel() for p in model.parameters()),
        trajectories=steps * 48,
        events=steps * 48 * 20,
        log=[],
    )
    start = time.monotonic()
    for i in range(1, steps + 1):
        x, y = map(torch.tensor, zip(*(sample(rng) for _ in range(48))))
        r = model(x)
        predictions = (r.mode, r.pace, r.say)
        loss = sum(
            F.cross_entropy(pred.flatten(0, 1), label.flatten())
            for pred, label in zip(predictions, y.unbind(-1), strict=True)
        )
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        sched.step()
        if i == 1 or i % 250 == 0 or i == steps:
            ok = torch.stack([z.argmax(-1) for z in predictions], -1).eq(y).all(-1)
            row = dict(
                step=i,
                loss=round(float(loss.detach()), 6),
                ok=int(ok.sum()),
                exact=int(ok.all(-1).sum()),
                elapsed=round(time.monotonic() - start, 1),
            )
            report["log"].append(row)
            print(row, flush=True)
    path = ROOT / "adapters" / "n1_initiative.pt"
    tmp = path.with_suffix(".ready")
    torch.save(dict(inputs=INPUTS, outputs=OUTPUTS, model=model.state_dict()), tmp)
    tmp.replace(path)
    report["sha256"] = digest(path)
    (ROOT / "results" / "train_n1_initiative.json").write_text(
        json.dumps(report, indent=2), encoding="utf8"
    )


if __name__ == "__main__":
    train()
