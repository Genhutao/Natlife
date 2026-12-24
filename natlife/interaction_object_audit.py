"""Retest evaluation scope after adding contrastive verbs and direct objects."""

import json
from pathlib import Path

import torch

from .concept_train import ROOT
from .continual import digest
from .interaction_compare import NOVEL, audit
from .interaction_object_fit import NAME, groups
from .interaction_read import Assessment
from .interaction_session import THRESHOLD

OUTSIDE = (
    "我喜欢你直接告诉我你在想什么",
    "我习惯一到家就直接开灯",
    "我希望你明儿个直接过来取行李",
    "我希望你干脆去买了那辆车",
    "我希望你别再故意冷落他了",
    "我说的是让我姐直接回答，没让你答",
    "我喜欢你刚才演得那么俏皮",
    "我中意你说话时的眼神",
    "明天我不希望你来接孩子",
    "小王爱听我讲个笑话",
    "换成温柔一点的语调说你爱我",
    "我希望你直接发邮件给我",
    "我喜欢吃烤红薯的时候直接拿着吃",
    "我最喜欢那种会开玩笑的男生",
    "我喜欢你刚才报的那个数字",
    "明儿能帮我搬行李吗",
    "我同学希望你直接给他一个答案",
    "我觉得她喜欢直接一点的回复",
    "我叫你直接答，是因为今天很赶",
    "我还不晓得自己喜欢什么样的答题风格",
    "比如我说我喜欢你没事逗我两句",
    "请把『我喜欢答题别绕弯』换成同义词",
    "我喜欢听你说你最喜欢开玩笑",
    "你猜我会不会喜欢开玩笑",
)


def run():
    torch.set_num_threads(2)
    out = ROOT / "results" / ("audit_" + NAME + "_object.json")
    if out.exists():
        raise FileExistsError(out)
    net = Assessment.load(NAME)
    data = groups(510348)
    norm = lambda s: "".join(c for c in s if c.isalnum())
    train = {norm(t) for (rows, hold), _ in data for t in rows if t not in hold}

    def check(lines):
        trials = []
        for key, examples in lines.items():
            for s in examples:
                p = net.read(s)
                decision = (
                    " ".join((p.scope, p.kind, p.feeling))
                    if p.valid() and p.score >= THRESHOLD
                    else "other none none"
                )
                trials.append(
                    dict(
                        text=s,
                        expected=key,
                        predicted=decision,
                        match=key == decision,
                        seen=norm(s) in train,
                    )
                )
                if decision != key:
                    print(s, decision)
        stats = dict(
            n=len(trials),
            correct=sum(q["match"] for q in trials),
            train_overlap=sum(q["seen"] for q in trials),
            false_positive=sum(q["expected"].startswith("other") and not q["match"] for q in trials),
        )
        print(stats, flush=True)
        return dict(stats=stats, trials=trials)

    retest = check(NOVEL)
    outside = check({"other none none": OUTSIDE})
    held = [audit(net, d) for d, _ in data]
    print([(q["matched"], q["spurious"]) for q in held])
    with out.open("x", encoding="utf8") as f:
        json.dump(
            dict(
                scope="Development. Retest phrases excluded by normalized form, errors used to design the new curriculum. Additional phrases not provided to the trainer. Scores precede action eligibility.",
                source=digest(Path(__file__)),
                checkpoint=digest(ROOT / "adapters" / (NAME + ".pt")),
                threshold=THRESHOLD,
                generated=held,
                retest=retest,
                additional=outside,
            ),
            f,
            indent=2,
            ensure_ascii=False,
        )
        f.write("\n")


if __name__ == "__main__":
    run()
