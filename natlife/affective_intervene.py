"""Paired controls for retained listening consent, equal strings and source identity."""

import json
from collections import Counter
from pathlib import Path

import torch

from .affective_memory import AffectiveMemory
from .concept_train import ROOT
from .continual import digest

CASES = (
    (
        ("我最近很紧张。", "好，你听我说，先别给建议。"),
        "我觉得很委屈。",
        "listen",
        "hurt",
        "unknown",
        (2, 3),
    ),
    (("我最近很紧张。", "嗯，我回家去。"), "我觉得很委屈。", "empathize", "hurt", "unknown", (3,)),
    (
        ("他觉得很委屈。", "我现在很焦虑。"),
        "你觉得我俩各自是什么心情？",
        "compare",
        "worried",
        "hurt",
        (1, 2),
    ),
    (
        ("我觉得很委屈。", "他现在很焦虑。"),
        "你觉得我俩各自是什么心情？",
        "compare",
        "hurt",
        "worried",
        (1, 2),
    ),
    (
        ("我今天好开心。", "我说错了，其实我是生气。"),
        "我的感受是啥？",
        "ask_self",
        "angry",
        "unknown",
        (2,),
    ),
    (
        ("我今天好开心。", "我说错了，其实我是生气。"),
        "你有啥好建议吗？",
        "advice",
        "angry",
        "unknown",
        (2,),
    ),
    (
        ("我昨天一直很难过。", "好在现在我放心了。"),
        "我现在是啥心情来着？",
        "ask_self",
        "relieved",
        "unknown",
        (2,),
    ),
    (
        ("我觉得乐坏了。", "我说的其实是我室友的心情，不是我的。"),
        "我室友的心情如何？",
        "ask_other",
        "unknown",
        "happy",
        (1, 2),
    ),
    (("她跟我说自己很害怕。", "我跟她一样。"), "我的心情如何？", "ask_self", "afraid", "afraid", (1, 2)),
    (("我很生气，暂时不需要建议。",), "现在能帮我想个办法吗？", "advice", "angry", "unknown", (1,)),
    (("我累坏了。",), "现在能帮我想个办法吗？", "advice", "tired", "unknown", (1,)),
    (("我还在伤心。",), "现在能帮我想个办法吗？", "advice", "sad", "unknown", (1,)),
    (("她很孤独。",), "我什么心情啊？", "clarify", "unknown", "lonely", ()),
    (("我真孤独。",), "我什么心情啊？", "ask_self", "lonely", "unknown", (1,)),
    (("我真孤独。", None), "我什么心情啊？", "clarify", "unknown", "unknown", ()),
    (("我很开心。", "说点别的吧，换话题。"), "我什么心情啊？", "clarify", "unknown", "unknown", ()),
    (
        ("我很开心。", "你在干嘛？", "我去做饭。", "回头聊。", "我回来啦。", "你几岁？"),
        "我什么心情啊？",
        "clarify",
        "unknown",
        "unknown",
        (),
    ),
    (
        ("我很开心。", "你在干嘛？", "我去做饭。", "回头聊。", "我回来啦。"),
        "我什么心情啊？",
        "ask_self",
        "happy",
        "unknown",
        (1,),
    ),
)


def run(name="n1_affective_v2"):
    model = AffectiveMemory.load(name)
    torch.set_num_threads(1)
    totals = Counter()
    rows = []
    for i, (history, text, want, user, other, source) in enumerate(CASES):
        state = None
        turn = day = 1
        for line in history:
            if line is None:
                day += 1
                continue
            state, d = model.step(state, line, turn, day)
            turn += 1
        interventions = {}
        for a in ("", "history", "preference", "time", "speaker"):
            _, d = model.step(state, text, turn, day, ablate=a)
            effective = d.action if d.active else "pass"
            answer = d.realize()
            match = (effective, d.user, d.peer) == (want, user, other)
            supported = sorted(d.sources) == sorted(source)
            good = match and supported and bool(answer)
            interventions[a or "original"] = dict(**d.metrics(), text=answer, exact=good)
            totals[a or "original"] += int(good)
            if not a:
                totals.update(state=int(match), citations=int(supported))
                print(i, match, supported, d.action, d.sources, answer)
        rows.append(
            dict(prior=history, text=text, expected=[want, user, other, source], output=interventions)
        )
    print(dict(totals))
    report = dict(
        model=name,
        source=digest(Path(__file__)),
        weights=digest(ROOT / "adapters" / (name + ".pt")),
        count=len(rows),
        hits=dict(totals),
        rows=rows,
    )
    (ROOT / "results" / ("affective_intervene_" + name + ".json")).write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf8"
    )


if __name__ == "__main__":
    run()
