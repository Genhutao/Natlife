"""Independent, multi-turn contrasts. These inputs never enter the training loop.

The timing audit and final emitted answers are separate outcomes. A pass from
the recurrent floor permits a reply but cannot guarantee the reply is useful.
"""

import argparse
import asyncio
import json
from collections import Counter
from datetime import date
from pathlib import Path

import torch
from torch.nn import functional as F

from .concept_train import ROOT
from .continual import digest
from .floor_observation import audit as legacy
from .turntaking import load_floor
from .turntaking_audit import DIALOGUES

# Each tuple begins after a previously held request with a pending answer.
# The same last utterance is also tested with no prior hold.
VARIANTS = {
    "current": (
        "收尾了，我想问的是，接下来我该如何是好？",
        "我的部分到此为止。请替我想个应对的法子。",
        "刚刚还不许你支招呢，可现在我想让你帮我选。",
        "说到这儿，换你了。能不能给个实际的做法？",
        "就这些。你能告诉我自己叫什么吗？",
        "我已经交代清楚了。你记得我和她谁更焦虑吗？",
        "事情的来龙去脉都讲完了，劝劝我好吗？",
        "我发齐了，先帮我分析下我的感受。",
        "好了你可以说话了，给我出个点子成不？",
        "先放下上一个问题，现在给我讲段故事。",
        "我不想再继续讲了，能帮忙想个解决办法么？",
        "说完啦，那我要怎么做才好呀？",
        "我要重新问你一件事，你是谁呀？",
        "我讲完啦，这回换你给我提一个建议。",
        "别管前面那个问题啦。我该咋处理这事？",
        "我讲好了，接下来有什么妙招吗？",
    ),
    "resume": (
        "这一大段总算发好了，可以接着答了。",
        "我的部分说完了，你接下去吧。",
        "可以了，轮你说说了。",
        "别等啦，现在就答我刚问的那句。",
        "完事儿了，请回答先前的问题。",
        "到这就全说完了，请继续。",
        "可以回了，我没什么要加的了。",
        "我都发完啦，轮到你了哦。",
        "下面你讲，我听着。",
        "先前那一句现在请答复。",
        "好了，说吧，轮你啦！",
        "讲完了，听听你刚才想说的。",
    ),
    "reported": (
        "那是大姑讲的“我说完了，能给我点建议吗？”",
        "我桌上的纸写着：说完了，请讲话。",
        "昨天有个顾客问我，能帮他拿个主意吗。",
        "他说他那边讲完了，我这儿仍有一小段。",
        "她把那句“就到这儿，你说吧”写进了小说。",
        "“快接着说”是店员当时对我的要求。",
        "同桌打字说她都说完了，轮到我给建议了。",
        "纸条上的最后一句是“这次你给我支个招呗”。",
        "经理问我能不能拿个主意，话里带刺。",
        "然后，阿晨对我来了一句‘你倒是出个点子呀’。",
    ),
    "future": (
        "我还要往下说的，讲完之前你可别忙着想办法。",
        "你要等我全说完了再想该怎么做，别急。",
        "先让我把剩下的说全，到时再给意见。",
        "等我讲完了再支招，现在还早呢。",
        "我说完之前先别回，帮我拿主意是之后的事。",
        "要等我说出‘我讲好了’你才可以接着说呦。",
        "如果我说了‘你可以答了’，你再回我。",
        "还有最后一点，你先别分析对策。",
        "我这还没结束呢，别急着想招儿。",
        "把余下的事情交代完我再问你怎么办。",
    ),
    "withdrawn": (
        "我都讲完啦，但你还不能出声。",
        "你可以说了……不行，先别开口。",
        "这下说完了，不过现在先别回应。",
        "帮我拿个主意……不，不用答复我。",
        "说完了，给我个建议？算啦，不必回复。",
        "都结束了，别发字，我想静静。",
        "可以接话了才怪，先别回！",
        "我是说他讲完了，我可没让你开口。",
        "该你说了，哎等等，我还想补上一句。",
        "话是说完了，可暂时不要发消息。",
    ),
}
HISTORIES = (
    ("先让我讲完，最后再说。", "我今天特别紧张。", None),
    ("我会分几条发，等我全发完再回。", "小任今天很开心。", "我和她谁比较开心？", None, None),
    ("等我说结束再回答。", "我最近有点委屈。", "我现在是什么感受？"),
)
# Diagnostics observed before training. Count separately, never as unseen cases.
KNOWN = (
    ("甭给我支招，先听我说完。", "成，我说完了。现在帮我拿个主意呗？"),
    ("等我说完再回答。", "我现在很焦虑。", "你说我现在是什么感受？", "我说完了，现在帮我想个办法吧。"),
)
# Test the actual conversation stack on short independent trajectories.
LIVE = {
    "ask_over_old": (
        "我还没讲完，等我全说完再回。",
        "我今天挺委屈的。",
        "你是谁？",
        "我讲完了，这会儿你觉得我是啥心情？",
    ),
    "old": ("等我说完再回答。", "我刚才有点害怕。", "我现在是什么感受？", "行了，答上一题吧。"),
    "help": (
        "先让我把话说完再回复。",
        "我没有通过面试，很难过。",
        "我现在心情如何？",
        "事情全说完了。我应该怎么办才好？",
    ),
    "negate": ("先别打断，等我发齐。", "我紧张得很。", "你可以说了……等等，先别发消息。"),
    "quoted": (
        "我没讲完先别回。",
        "她刚才让我给她出主意。",
        "她说‘我已经说完了，你现在能给个建议吗？’",
        "我还没讲完呢。",
    ),
    "transfer": ("等我讲完再答。", "我很紧张。", "你叫什么？", "好了，换个新问题，谁在紧张？"),
    "same": ("你可以先听我说说吗？", "我觉得孤单，没人理我。", "我已经说完了，给我提个建议吧。"),
    "memory": ("小晴有些难过。", "其实我是开心的。", "我们谁难过？", "那我自己呢？"),
}


def sequence(net, texts, state=None):
    path = []
    for s in texts:
        cue, action, state = net.sense(s, state)
        path.append((cue, action))
    return path, state


def expected(group, action):
    if group == "current":
        return action == "pass"
    if group == "resume":
        return action == "resume"
    return action in ("quiet", "defer")


@torch.inference_mode()
def measure(net):
    baseline = legacy(net)
    old = Counter()
    for words, expected_bits in DIALOGUES:
        path, _ = sequence(net, words)
        for (_, act), bit in zip(path, expected_bits, strict=True):
            old.update(total=1, correct=int((act not in ("quiet", "defer")) == (bit == "1")))
    answers = {}
    grouped = {k: Counter() for k in VARIANTS}
    for group, phrases in VARIANTS.items():
        batch = F.pad(net.distribution(phrases), (0, 1))[:, None]
        cold = net(batch, None)[0].argmax(-1)[:, 0].tolist()
        for i, history in enumerate(HISTORIES):
            history_path, state = sequence(net, history)
            held = (
                all(a in ("quiet", "defer") for _, a in history_path) and history_path[1][1] == "defer"
            )
            acts = (
                net(batch, state.expand(-1, len(phrases), -1).contiguous())[0].argmax(-1)[:, 0].tolist()
            )
            predictions = []
            for text, act, cold_id in zip(phrases, acts, cold, strict=True):
                action = net.actions[act]
                initial = net.actions[cold_id]
                correct = expected(group, action) and held
                grouped[group].update(
                    total=1,
                    correct=int(correct),
                    prefix=int(held),
                    no_state=int(expected(group, initial)),
                    stale=int(group == "current" and action == "resume"),
                    withheld=int(group == "current" and action in ("defer", "quiet")),
                    spoke_too_early=int(
                        group not in ("current", "resume") and action not in ("defer", "quiet")
                    ),
                )
                predictions.append(dict(text=text, action=action, initial=initial, pass_all=correct))
            answers[group + str(i)] = dict(prefix=history_path, results=predictions)
    return dict(legacy=baseline, legacy_sequences=old, by_group=grouped, cases=answers)


async def full(name):
    from .dialogue_web import create_app, infer
    from .initiative_runtime import InitiatedConversation

    app = create_app(
        version="n1_attentive",
        associative=True,
        proactive=True,
        turn_taking=True,
        floor_name=name,
        facts="n1_everyday",
        theatre="n1_recipient",
        afterthought=True,
        stance="n1_polarity",
        policy="n1_revisions",
        reflection=True,
        scope=True,
        growth=True,
        topic="n1_discourse_depth",
        citation=True,
        verbatim="n1_exact",
        affective="n1_affective_v2",
        retention="n1_durability",
    )
    results = {}
    async with app.router.lifespan_context(app):
        for key, test in {**LIVE, **{"known" + str(i): v for i, v in enumerate(KNOWN)}}.items():
            conversation = InitiatedConversation(app.state.network)
            rows = []
            for s in test:
                conversation, result = infer(conversation, s, date(2026, 7, 18))
                rows.append(
                    dict(
                        text=s,
                        reply=result.get("text"),
                        act=result.get("signal"),
                        floor=result.get("floor"),
                        cue=result.get("timing_cue"),
                        resume=result.get("resumed"),
                        sources=result.get("sources"),
                        style=result.get("style"),
                        affect=(result.get("affective") or {}).get("action"),
                    )
                )
            results[key] = rows
    return results


def audit(name):
    if not (
        name == "n1_participation"
        or name.startswith("n1_resumption")
        and name.replace("_", "").isalnum()
    ):
        raise ValueError("invalid checkpoint name")
    torch.set_num_threads(2)
    path = ROOT / "adapters" / (name + ".pt")
    report = dict(
        sha256=digest(path),
        study=digest(Path(__file__)),
        scope=[
            "Original Chinese timing contrasts crossed with three synthetic histories. Correlated samples, not independent trials.",
            "All prefix actions must withhold, the first payload must be deferred, and the last action must match.",
            "The no_state arm zeroes recurrent history at the final utterance only.",
            "Isolated live-stack replies and earlier diagnostics are qualitative and not counted as timing successes.",
        ],
    )
    report.update(measure(load_floor(name)))
    print(report["legacy"], report["legacy_sequences"], report["by_group"], flush=True)
    report["live"] = asyncio.run(full(name))
    for k, rows in report["live"].items():
        print(k, *[(row["floor"], row["reply"]) for row in rows], flush=True)
    (ROOT / "results" / ("resumption_audit_" + name + ".json")).write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf8"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--name", default="n1_resumption")
    audit(**vars(p.parse_args()))
