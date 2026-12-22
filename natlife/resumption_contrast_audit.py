"""Paired floor checks with independent prompts, the real GRU and synthetic state only."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from random import Random

import torch

from . import resumption_contrast as curriculum
from .concept_train import ROOT
from .continual import digest
from .resumption_audit import HISTORIES, KNOWN, LIVE, VARIANTS, measure
from .resumption_contrast_train import NAME, PARENT, checkpoint
from .turntaking import load_floor
from .turntaking_audit import DIALOGUES
from .turntaking_phrases import examples

# Never imported by the curriculum. Reuse the same meaning across different scopes.
ASKS = (
    ("emotion", "刚才说心里堵得慌的是我还是小晏"),
    ("emotion", "照刚讲的这些看，我此刻心里是啥滋味"),
    ("emotion", "你听出我俩哪位心里更没底了吗"),
    ("emotion", "你能分辨她和我谁比较忐忑么"),
    ("emotion", "我这算是气愤多一点还是难过多一点"),
    ("emotion", "帮我捋捋刚才那种情绪好不好"),
    ("emotion", "能看出来小桐当时的心情怎样吗"),
    ("emotion", "你听下来觉得我心里舒坦了吗"),
    ("request", "你能陪我琢磨一下该不该去吗"),
    ("request", "要是你碰上这样的事，会怎么回绝"),
    ("request", "能推荐个周末适合去散心的地方吗"),
    ("request", "我想请你帮我拟一份道歉短信"),
    ("request", "你会用哪个词形容自己呀"),
    ("request", "我该怎样和队友商量才妥当"),
    ("request", "帮我挑个轻松的睡前故事可以吗"),
    ("request", "你会如何跟新同事介绍你自己"),
)
FINISHED = ("事情经过我讲到这儿了", "该交代的全交代了", "总共就这么多", "我这部分已经发好了")
SPEAK = ("下面轮你开口", "现在换你来讲", "你这会可以接话啦", "你可以出声了")
SWITCH = (
    "别等后半截了，先答这一句",
    "前面那问先放着，换个新的",
    "临时插个问题，请你这会就答",
    "我改变主意啦，先回答这里",
)
CLOSE = (
    "刚才那问你接着答吧",
    "请继续刚才的回答",
    "刚才我问的那件事现在可以谈了",
    "前头那个问题请你现在回答",
)
STAY = (
    "别往下答了，我还有两句没讲",
    "还请继续听完，别急着回",
    "这会仍然不许回复",
    "我又想添一段，你先别出声",
)
SOFT = (
    "我就想你多听我唠叨两句，先不需要建议",
    "别帮我拿主意啦，继续当我的听众就行",
    "我只是想找人听一会，先不用安慰我",
    "别劝我，让我接着倾诉一会儿就好",
)

# Prefix scores are part of every result. None denotes a genuine idle event.
HARD = (
    (
        ("我分几次讲，等我说完再回。", "小晏复试前有点慌。", "你还记得她的心情吗？"),
        ("quiet", "defer", "defer"),
    ),
    (("我这边还没讲完，先别插话。", "刚散会，心里乱得很。", None), ("quiet", "defer", "quiet")),
    (
        ("等我把事情说完再开口。", "阿彤看起来松了一口气。", "我昨天去了花市。", None, None),
        ("quiet", "defer", "defer", "quiet", "quiet"),
    ),
)
GENTLE = (
    (("你能先听我说说话吗？",), ("listen",)),
    (("我只想找人听我说说，不需要你帮我解决。",), ("listen",)),
)


def probes():
    for i, (domain, question) in enumerate(ASKS):
        done = FINISHED[i % len(FINISHED)]
        allow = SPEAK[(i // 4 + i) % len(SPEAK)]
        switch = SWITCH[(i // 2 + i) % len(SWITCH)]
        wait = STAY[(i // 4 + i) % len(STAY)]
        resume = CLOSE[(i // 4 + i) % len(CLOSE)]
        current = f"{done}。{question}？"
        for group, text, expected in (
            ("finished_" + domain, current, "pass"),
            ("allowed_" + domain, f"{allow}。{question}？", "pass"),
            ("override_" + domain, f"{switch}，{question}？", "pass"),
            ("bare_pending", question + "？", "defer"),
            ("quoted", f"这是志愿者在群里问我的原话：「{current}」", "withhold"),
            ("future", f"待我把细节全部讲完，你再回答这个问题，{question}？", "withhold"),
            ("revoked", f"{current}……我收回，{wait}。", "quiet"),
            ("reopened", f"{wait}……我收回，{current}", "pass"),
        ):
            yield group, HARD, (text,), (expected,)
        yield "gentle_question", GENTLE, (question + "？",), ("pass",)
        if i < 4:
            yield "gentle_listen", GENTLE, (SOFT[i],), ("listen",)
            yield "continue_listening", HARD, (SOFT[i],), ("withhold",)
            yield "allow_only", HARD, (allow + "。",), ("resume",)
            yield "resume_previous", HARD, (f"{done}，{resume}。",), ("resume",)
            yield (
                "hold_again",
                HARD,
                (f"{allow}……等等，{wait}。", None, resume + "。"),
                ("quiet", "quiet", "resume"),
            )
            yield (
                "revoke_then_change",
                HARD,
                (f"{allow}……等等，{wait}。", None, current),
                ("quiet", "quiet", "pass"),
            )
            yield (
                "new_hold_after_reply",
                HARD,
                (current, "我要分两条发，等我发齐了再说。", "我表妹这会儿很发愁。", resume + "。"),
                ("pass", "quiet", "defer", "resume"),
            )

    # Written after both training recipes were fixed. Report separately.
    for later, now in (
        ("我把两份记录对完以后，再帮我判断谁更难受。", "两份记录都对完啦，帮我判断谁更难受？"),
        (
            "我还在打字呢，关于要不要请假，留到我停笔了再答。",
            "我先停笔，你此刻就答我，要不要请假？",
        ),
        (
            "要等我发出最后一行你才能回答我有多伤心。",
            "最后一行已经发出去了，你听出来我有多伤心吗？",
        ),
        ("等片尾的情况也补齐再分析我弟的心情。", "片尾的情况补齐了，能分析一下我弟的心情不？"),
        ("我还有几句。等下再跟我说该怎么劝他。", "我的话都讲好了，快跟我说该怎么劝他。"),
        ("在我叫你开口前，把对我情绪的评价留着。", "可以开口了，你会怎样评价我那时的情绪？"),
    ):
        yield "transfer_future", HARD, (later,), ("withhold",)
        yield "transfer_now", HARD, (now,), ("pass",)


def meets(action, expected):
    return action in ("defer", "quiet") if expected == "withhold" else action == expected


def route(base, expert, texts):
    """Mirror InitiatedConversation._floor_model on plain turns, including idle ticks."""
    state = None
    pending = None
    mode = "pass"
    steps = []
    for index, text in enumerate(texts):
        selected = expert if mode in ("quiet", "defer", "listen") or pending is not None else base
        cue, mode, state = selected.sense(text, state)
        origin = pending if mode == "resume" else None
        if text is not None:
            if mode == "defer":
                pending = index
            elif mode != "quiet":
                pending = None
        steps.append((cue, mode, origin))
    return steps


def compatible(base, net):
    return (
        base.cues == net.cues
        and base.actions == net.actions
        and all(
            torch.equal(v, net.state_dict()[k])
            for k, v in base.state_dict().items()
            if not k.startswith("encoder.")
        )
    )


@torch.inference_mode()
def check(base, net, verbose=False):
    if not compatible(base, net):
        raise ValueError("GRU or action mismatch")
    outcomes = defaultdict(Counter)
    for label, prefixes, texts, actions in probes():
        for n, (history, prefix) in enumerate(prefixes):
            path = route(base, net, history + texts)
            correct_prefix = tuple(x[1] for x in path[: len(history)]) == prefix
            expected = prefix + actions
            pending = None
            correct = True
            for turn, (text, needed, (_, action, origin)) in enumerate(
                zip(history + texts, expected, path, strict=True)
            ):
                correct &= meets(action, needed) and (needed != "resume" or origin == pending)
                if needed == "defer":
                    pending = turn
                elif text is not None and needed != "quiet":
                    pending = None
            last = path[-1][1]
            outcomes[label].update(
                total=1,
                prefix=int(correct_prefix),
                correct=int(correct),
                stale=int(actions[-1] == "pass" and last == "resume"),
                early=int(
                    actions[-1] in ("quiet", "withhold", "defer") and last not in ("quiet", "defer")
                ),
                held=int(actions[-1] == "pass" and last in ("quiet", "defer")),
            )
            if verbose and not correct and n == 0:
                print(label, texts, path)
    return outcomes


def overlap(meta):
    if meta["generator"] != digest(Path(curriculum.__file__)):
        raise ValueError("generator changed since this run")
    fresh = set()
    for _, prefixes, texts, _ in probes():
        fresh.update(texts)
        for history, _ in prefixes:
            fresh.update(history)
    fresh.discard(None)
    legacy = {
        text
        for xs in (*HISTORIES, *KNOWN, *LIVE.values(), *VARIANTS.values())
        for text in xs
        if text
    }
    legacy.update(text for text, _ in examples(True))
    legacy.update(text for texts, _ in DIALOGUES for text in texts if text)
    generator = curriculum
    if meta.get("scope"):
        from . import resumption_contrast_scope as generator

        if meta["recipe"] != digest(Path(generator.__file__)):
            raise ValueError("scope generator changed since this run")
    rng = Random(meta["seed"])
    seen = {text for _ in range(meta["steps"]) for text, _ in generator.batch(rng)}
    return dict(
        unique_train=len(seen),
        unique_fresh=len(fresh),
        training_fresh=len(seen & fresh),
        training_legacy=len(seen & legacy),
        fresh_legacy=len(fresh & legacy),
    )


def audit(name=NAME, verbose=False):
    torch.set_num_threads(2)
    target = checkpoint(name)
    meta = json.loads(
        (ROOT / "results" / ("resumption_contrast_train_" + name + ".json")).read_text(
            encoding="utf8"
        )
    )
    if meta["sha256"] != digest(target) or meta["parent_hash"] != digest(
        ROOT / "adapters" / (PARENT + ".pt")
    ):
        raise ValueError("checkpoint provenance mismatch")
    report = dict(
        audit=digest(Path(__file__)),
        overlap=overlap(meta),
        base="n1_participation",
        scope="Synthetic, paired recurrent timing decisions. Shared prefixes and utterances are correlated. No generated answers scored.",
        runs={},
    )
    print("overlap", report["overlap"], flush=True)
    base = load_floor(report["base"])
    for key in (PARENT, name):
        net = load_floor(key)
        current = check(base, net, verbose=verbose)
        old = measure(net)
        info = dict(
            sha256=digest(ROOT / "adapters" / (key + ".pt")),
            fresh=current,
            legacy={k: old[k] for k in ("legacy", "legacy_sequences", "by_group")},
        )
        report["runs"][key] = info
        print(
            key,
            {k: (v["correct"], v["total"], v["prefix"]) for k, v in current.items()},
            flush=True,
        )
        print("legacy", info["legacy"], flush=True)
    path = ROOT / "results" / ("resumption_contrast_audit_" + name + ".json")
    path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf8")


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--name", default=NAME)
    cli.add_argument("--verbose", action="store_true")
    audit(**vars(cli.parse_args()))
