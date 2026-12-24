"""Compare adjacent fits on actual acceptance, including malformed combinations."""

import json
from pathlib import Path

import torch

from .concept_train import ROOT
from .continual import digest
from .interaction_read import SCHEMA, Assessment, Evaluation
from .interaction_read_fit import pack
from .interaction_recall_fit import streams
from .interaction_session import READER, THRESHOLD

NOVEL = {
    "preference play like": (
        "我蛮想听你算题前先逗我两句的",
        "我喜欢你有时候拿我打趣",
        "我会更喜欢你皮一下再揭晓",
        "我还是爱听你偶尔调侃我",
    ),
    "preference direct like": (
        "我喜欢答题干净利落一点",
        "我中意你把答案先报出来",
        "一个数就够了，我更喜欢你直说",
        "我偏好你马上说结果",
    ),
    "review this like": ("你上个回答的风格还真对我胃口", "刚才这种答法我就挺吃的"),
    "review play dislike": ("刚才那个玩笑我一点也不欣赏", "我烦你刚才拿答案卖关子"),
    "temporary direct like": ("就这道我想听你直接报数", "单这一次我想让你说得直白点"),
    "query none none": ("按咱们以前的相处，我更爱你哪种答法", "我平时爱你逗我玩还是马上说答案"),
    "other none none": (
        "小冉也说最喜欢你先卖关子了",
        "我真喜欢你告诉我喜欢吃什么",
        "你会不会觉得我爱这种风格？",
        "他问你会不会直接回答",
        "我说过我不喜欢开玩笑么",
        "我可没说我就喜欢你调皮地答题",
        "偏好这一栏写你自己，别写我的",
        "我喜欢答完题直接去打球",
        "我喜欢你认真听我讲我的想法",
        "我希望你明天直接来接我",
        "你是以为我喜欢你调侃我吗",
        "我猜她不太喜欢你这么干脆回答",
        "你说喜欢我干嘛",
        "我只是觉得答案很巧",
        "你刚才求出的数我不喜欢",
        "小猫你自己喜欢直接算出来不",
        "我很喜欢这么俏皮的小猫",
        "我不喜欢你直接把我的信念出来",
        "她说的原句是“我最喜欢你直接算”",
        "我嘀咕了一句假如我很喜欢开玩笑呢",
        "我爱你直接拒绝人的勇气",
        "我想你当场把他的话复述给我听",
        "翻译成英语：别跟我开玩笑",
        "认真算，之前那道",
        "我想叫你再重复一下",
        "我是让你别记什么来着",
        "我要演一个喜欢听玩笑的人",
        "换种语气再来一句喜欢我",
        "你刚刚以为我喜欢听玩笑吗",
        "我平时爱吃什么口味的糕点",
        "这句话只是一句台词啊",
        "我喜欢她那样跟我开玩笑",
    ),
}


@torch.no_grad()
def audit(net, group):
    rows, hold = group
    x, gold = pack(rows, hold, True)
    out = []
    for part in x.split(96):
        probs = [v.softmax(-1).max(-1) for v in net(part)]
        pred = torch.stack([p.indices for p in probs], 1)
        score = torch.stack([p.values for p in probs], 1).amin(1)
        for i, labels in enumerate(pred.tolist()):
            sense = Evaluation(*(k[v] for k, v in zip(SCHEMA, labels, strict=True)), float(score[i]))
            out.append(labels if sense.valid() and sense.score >= THRESHOLD else [0, 0, 0])
    y = torch.tensor(out)
    none = gold[:, 0] == 0
    return dict(
        total=len(gold),
        negatives=int(none.sum()),
        matched=int((y == gold).all(1).sum()),
        misread=int(((y != gold).any(1) & y[:, 0].ne(0)).sum()),
        spurious=int((none & y[:, 0].ne(0)).sum()),
    )


def run():
    torch.set_num_threads(2)
    path = ROOT / "results" / "audit_interaction_choices.json"
    if path.exists():
        raise FileExistsError(path)
    data = streams(241763)
    reports = {}
    for version, count in (("n1_interaction_mean", 5), ("n1_interaction_tone", 5), (READER, 6)):
        net = Assessment.load(version)
        reports[version] = dict(
            sha256=digest(ROOT / "adapters" / (version + ".pt")),
            checks=[audit(net, d) for d, _ in data[:count]],
        )
    norm = lambda s: "".join(c for c in s if c.isalnum())
    seen = {norm(t) for (rows, hold), _ in data for t in rows if t not in hold}
    trials = []
    for expected, lines in NOVEL.items():
        for t in lines:
            q = net.read(t)
            predicted = (
                " ".join((q.scope, q.kind, q.feeling))
                if q.valid() and q.score >= THRESHOLD
                else "other none none"
            )
            trials.append(
                dict(
                    text=t,
                    expected=expected,
                    predicted=predicted,
                    overlap=norm(t) in seen,
                    ok=predicted == expected,
                )
            )
    stats = dict(
        total=len(trials),
        hit=sum(t["ok"] for t in trials),
        overlap=sum(t["overlap"] for t in trials),
        false_positive=sum(t["expected"].startswith("other") and not t["ok"] for t in trials),
    )
    print(stats)
    for t in trials:
        if not t["ok"]:
            print(t["text"], t["predicted"])
    with path.open("x", encoding="utf8") as f:
        json.dump(
            dict(
                scope="Development. First five generated groups shared. Sixth tests additional instruction, point-of-view and timing contrasts. Final natural examples authored after selecting the reader. Classifier only, before task eligibility.",
                source=digest(Path(__file__)),
                threshold=THRESHOLD,
                models=reports,
                author=stats,
                trials=trials,
            ),
            f,
            ensure_ascii=False,
            indent=2,
        )
        f.write("\n")


if __name__ == "__main__":
    run()
