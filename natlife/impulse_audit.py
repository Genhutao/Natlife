"""Pairs varying one cause of a request for the floor. No browser or human labels implied."""

import json
from dataclasses import replace
from pathlib import Path

import torch

from .concept_train import ROOT
from .continual import digest
from .impulse import MOTIVES, Impulse
from .impulse_novelty import ACTS, Novelty
from .impulse_session import ZERO, Context, Flow, step


def trace(
    m, k, strength, *, enabled=True, busy=False, reset=False, frozen=False, interval=2, prior_send=False
):
    x = tuple(strength if j == k else 0.07 for j in range(len(MOTIVES)))
    f = replace(Flow.start(0.0), context=Context(1, 1, x, (1,)))
    f = step(m, f, 0.0, writing=True, enabled=enabled, busy=busy)
    if prior_send:
        f = step(m, replace(f, sends=1), 0.0, feedback=True, enabled=enabled, busy=busy)
    target = None
    for t in range(interval, 241, interval):
        old = replace(f, state=ZERO) if reset else f
        if frozen:
            old = replace(old, last=t)
        f = step(m, old, t, busy=busy, enabled=enabled)
        if target is None and f.choice != "stay":
            target = (f.choice, t)
    return target, round(f.state[-1], 5)


UNSEEN = {
    "small": (
        "有没有哪件小事，让你觉得今天很特别？",
        "最近碰上过什么好玩的事情吗？",
        "生活里有没有发现一点有趣的小事情呀？",
    ),
    "listen": (
        "你慢慢说吧，我想继续听。",
        "不急，接下来的话我也愿意听。",
        "要是真想找人说说，那我就听着。",
    ),
    "feeling": ("现在的心情好多了没有？", "你这会儿好受一点儿了么？", "那股难受劲儿缓过来了吗？"),
    "story": ("我给你讲个短故事好不好？", "这会儿要听一段童话故事不？", "有兴趣听个长故事吗？"),
    "celebrate": ("太好啦，我真为你高兴！", "这消息真让人开心呢！", "忍不住想和你一块儿高兴呀。"),
    "permission": (
        "你不必勉强自己马上好起来。",
        "慢慢来就好，不用急着回复。",
        "不要逼着自己立刻打起精神。",
    ),
    "company": ("你还想找个人陪着吗？", "咱俩找点有趣的聊聊呗。", "你安静坐着，我就在旁边。"),
    "revisit": (
        "提到「冬菇汤」，那天还有什么值得记住的？",
        "上次去「白鹭洲」，你印象最深的是什么？",
        "说起「梨花节」那天，你还记得什么呀？",
    ),
}


@torch.inference_mode()
def run():
    torch.set_num_threads(1)
    m = Impulse.load()
    trials = []
    modes = {
        "continuous": {},
        "denied": dict(enabled=False),
        "busy": dict(busy=True),
        "no_history": dict(reset=True),
        "zero_dt": dict(frozen=True),
        "sent": dict(prior_send=True),
        "other_cadence": dict(interval=6),
    }
    for k, motive in enumerate(MOTIVES):
        for strength in (0.20, 0.37, 0.52, 0.66, 0.82, 0.93):
            trials.append(
                dict(
                    motive=motive,
                    level=strength,
                    **{name: trace(m, k, strength, **opts) for name, opts in modes.items()},
                )
            )
    totals = {name: sum(bool(r[name][0]) for r in trials) for name in modes}
    diverged = [r for r in trials if bool(r["continuous"][0]) != bool(r["other_cadence"][0])]
    drift = max(abs(r["continuous"][1] - r["other_cadence"][1]) for r in trials)
    detail = []
    net = Novelty.load()
    from .impulse_novelty_fit import course

    training = {s for s, _ in course()}
    for act, lines in UNSEEN.items():
        for s in lines:
            assert s not in training
            pred = ACTS[int(net(net.encode([s])).argmax(-1).item())]
            detail.append(dict(line=s, act=act, pred=pred))
    passed = sum(e["act"] == e["pred"] for e in detail)
    print(
        "choice_counts",
        totals,
        "cadence_changes",
        len(diverged),
        "drift",
        drift,
        "act recognition",
        passed,
        len(detail),
    )
    print("errors", [(e["line"], e["act"], e["pred"]) for e in detail if e["act"] != e["pred"]])
    for r in trials:
        if r["level"] == 0.93:
            print(r["motive"], r["continuous"], r["sent"])
    report = dict(
        source=digest(Path(__file__)),
        scope="30 simulated single-cue states at 240 seconds. First autonomous request only. No writer, no user material. Additional 24 independently phrased speech acts.",
        totals=totals,
        changed_decisions=len(diverged),
        max_pressure_drift=drift,
        rows=trials,
        acts=detail,
        same=passed,
        total=len(detail),
    )
    (ROOT / "results" / "impulse_controls.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf8"
    )
    if any(totals[m] for m in ("denied", "busy", "no_history", "zero_dt")):
        raise RuntimeError("unexpected request")


if __name__ == "__main__":
    run()
