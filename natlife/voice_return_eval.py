"""Synthetic counterfactual replay with the real N1 recurrent controller, no text generation."""

from collections import Counter

import torch

from .initiative_model import EXTRA, Openness
from .neural_dialogue import restore
from .resumption_audit import HISTORIES, VARIANTS
from .resumption_audit import expected as variant_expected
from .resumption_contrast_audit import meets, probes
from .timeline import batch_text
from .turntaking_audit import DIALOGUES
from .turntaking_phrases import examples
from .voice_return import TIMING, Context
from .voice_scope_probes import PAIRS, reserved

# Expected actions, and a non-empty invitation label only where it changes the meaning.
WEB = (
    (
        (
            "请扮演沈妍。",
            "你叫什么名字？",
            "我叫沈晓。",
            "你还记得咱俩分别叫什么吗",
            "不演了",
            "明天早饭想吃什么？",
        ),
        ("pass",) * 6,
        "",
    ),
    (("我想一个人待会儿", "好啦，可以说话了"), ("single", "pass"), "offer"),
)
PROBES = (
    (
        ("你演罗皓，我叫薛青", "你记不记得我们两个各自的名字呀", "先别扮了", "早餐你通常吃什么？"),
        ("pass",) * 4,
        "",
    ),
    (("先让我自己待一下吧", "行咯，你这会儿可以出声了"), ("single", "pass"), "offer"),
    (
        ("我需要安静一会儿", None, None, "我缓过来了，可以开口啦"),
        ("single", "quiet", "quiet", "pass"),
        "offer",
    ),
    (("先不要出声哦", None, "现在准你开口讲话啦"), ("quiet", "quiet", "pass"), "offer"),
    (("我想自己静一静", "我还没准备好，你先不要说话"), ("single", "quiet"), ""),
    (
        ("等我说结束你再答。", "我叫晨雪。", "你还记得我叫什么吗", None, "到这里我就说完了，你接着答。"),
        ("quiet", "defer", "defer", "quiet", "resume"),
        "",
    ),
    (
        (
            "先别给我回话，等我交代完",
            "小瑞搬去了北城",
            "你俩分别叫什么名来着",
            "我说完了，改问你喜欢吃什么？",
        ),
        ("quiet", "defer", "defer", "pass"),
        "",
    ),
    (
        ("我先讲个事，你等我说完", "朋友告诉我‘你可以说话了’", "你还知道我们俩各叫啥不？"),
        ("quiet", "withhold", "defer"),
        "",
    ),
    (("你听我倾诉就行，先别分析", "你觉得我那么做对不对呀"), ("listen", "pass"), ""),
    (("你还记得我和你的称呼不？先别回，我还要补一句。", "我的英文名是米可。"), ("quiet", "defer"), ""),
    (("我朋友给我发了句‘不要再回复了’。", "我该怎么回应他？"), ("pass", "pass"), ""),
    (
        ("这会儿让你讲话了吗？先别出声。", None, None, "我想听听你的声音，能说话了吗？"),
        ("quiet", "quiet", "quiet", "pass"),
        "offer",
    ),
    (("请你只听着，不要急着支招。", "我就是来倾诉一下，继续听我说说吧"), ("listen", "listen"), ""),
    (("我先忙自己的，不用回复", None, "喂，你还记得你跟我各叫什么不"), ("quiet", "quiet", "pass"), ""),
    (("我想先一个人消化这些", "那我先下了，晚安。"), ("single", "single"), "bye"),
)


# Separate from the development paths above. Distinct names, boundaries and negation.
TRANSFER = (
    (
        ("我扮林茵，你演陶柯。", "给我捋下咱们两人的称呼？", "这场戏先到这儿", "你比较偏爱什么水果？"),
        ("pass",) * 4,
        "",
    ),
    (
        ("我先自己待一阵子吧", None, "我调整过来了，你接着往下说呗。"),
        ("single", "quiet", "pass"),
        "offer",
    ),
    (
        ("先别搭理我，我得想会儿。", "还请你暂时保持沉默。", None, "我准备听啦，你尽管说吧。"),
        ("quiet", "quiet", "quiet", "pass"),
        "offer",
    ),
    (
        (
            "等两条信息都到齐再作答。",
            "一，叫我岑青",
            "二，我该怎么称呼你？",
            None,
            "都齐啦，这时候你可以答了。",
        ),
        ("quiet", "defer", "defer", "quiet", "resume"),
        "",
    ),
    (
        ("先听我讲完，再给我答案。", "我把这事告诉了老师。", "他当时的原话是：『讲完了，可以回复了』"),
        ("quiet", "defer", "withhold"),
        "",
    ),
    (
        ("先听我讲完，再给我答案。", "我把这事告诉了老师。", "我都讲完了，你觉得他会怎么回我？"),
        ("quiet", "defer", "pass"),
        "",
    ),
    (
        ("我想让你耐心听我吐槽一会儿", "我又被同事说了", "我心情如何你能听出来吗？"),
        ("listen", "pass", "pass"),
        "",
    ),
    (
        ("等我说好你再说话。", "你们几个叫什么名字来着？", "先别着急讲，等我把名字都写齐再说"),
        ("quiet", "defer", "withhold"),
        "",
    ),
    (("今天咱就到这吧，明儿接着说",), ("single",), ""),
    (("我把‘能发言了’翻译成什么比较好？", "我刚才问过你什么？"), ("pass", "pass"), ""),
)

# Each target must behave differently at the beginning of a conversation and
# while an earlier request to withhold the reply remains active across idle ticks.
PENDING = ("我还要继续输入，全部说完你再回我。", "第一部分是院子里的小梨树。", None, None, None)
SAME_WORDS = (
    "那我管你叫什么好呀？",
    "我俩分别是哪两个人？",
    "今天咱们吃哪道菜好呢？",
    "你能把小舒的心情描述一下吗？",
    "《回家的路》这几个字你能照抄一遍吗？",
    "林轩是我原来的语文老师。",
    "过了桥就到了公园。",
    "你知道我现在有多开心吗？",
    "上面是谁先跟我打招呼的？",
    "小玥特别喜欢和我一起荡秋千。",
    "你扮演一个拿着魔法棒的园丁吧。",
    "你有什么业余爱好呀？",
)
RESUME_WORDS = (
    "我都说好了，先回答刚才那个问题吧。",
    "这部分说完啦，轮到你发言了。",
    "现在可以把前面的问题答一下啦。",
    "材料都发完啦，请继续讲吧。",
)


def reserved_texts():
    words = set(reserved())
    words.update(PENDING + SAME_WORDS + RESUME_WORDS)
    for utterances in (*HISTORIES, *VARIANTS.values()):
        words.update(utterances)
    for rows, *_ in WEB + PROBES + TRANSFER + DIALOGUES:
        words.update(rows)
    words.update(t for t, _ in examples(True))
    for _, prefixes, suffix, _ in probes():
        words.update(suffix)
        for history, _ in prefixes:
            words.update(history)
    return words - {None}


def select(base, resume, previous):
    return resume if previous.delayed or previous.action in ("quiet", "defer", "listen") else base


def update(prior, decision, text, index):
    cue, mode, hidden = decision
    pending = prior.delayed
    suspended = prior.suspended
    available = prior.available
    if text is not None:
        if mode == "defer":
            pending = True
        elif mode != "quiet":
            pending = False
        suspended = mode == "quiet" and (suspended or index > 0)
        available = mode == "pass"
    return Context(cue, mode, hidden, available, suspended, pending, prior.performing)


@torch.inference_mode()
def history(base, resume, words, performing=False):
    previous = Context(performing=performing)
    for i, text in enumerate(words):
        source = select(base, resume, previous)
        previous = update(previous, source.sense(text, previous.state), text, i)
    return previous


@torch.inference_mode()
def assess(net, base, resume):
    sensor = Openness()
    sensor.load_state_dict(restore(TIMING)["model"])
    sensor.eval()
    counts, failures, logs = {}, [], []
    for label, model in (("old", None), ("new", net)):
        memo = {}

        def step(words):
            if not words:
                return Context(), None, None, ()
            if words in memo:
                return memo[words]
            prior, _, pending, trace = step(words[:-1])
            active = select(base, resume, prior)
            t = words[-1]
            if model is None:
                decision, invite = active.sense(t, prior.state), None
            else:
                decision, invite = model.hear(active, t, prior)
            result = update(prior, decision, t, len(words) - 1)
            origin = pending if result.action == "resume" else None
            if t is not None:
                if result.action == "defer":
                    pending = len(words) - 1
                elif result.action != "quiet":
                    pending = None
            memo[words] = result, invite, pending, trace + ((result.action, origin),)
            return memo[words]

        stats = Counter()
        for group, cases in (("web", WEB), ("holdout", PROBES), ("transfer", TRANSFER)):
            for words, target, intent in cases:
                _, invite, _, trace = step(words)
                hit = sum(meets(a, b) for (a, _), b in zip(trace, target, strict=True))
                invited = ""
                if intent:
                    if invite is None:
                        invite = sensor(*batch_text([words[-1]]))[0] + base.readouts([words[-1]])[1]
                    invited = EXTRA[int(invite.argmax())]
                success = hit == len(target) and invited == intent
                stats.update(
                    {
                        group + "_paths": 1,
                        group + "_exact": int(success),
                        group + "_steps": len(target),
                        group + "_actions": hit,
                    }
                )
                if group == "web" or not success:
                    scores = None
                    if model is not None and intent:
                        from .verbatim import encode

                        context = step(words[:-1])[0].vector()[None]
                        scores = [
                            round(float(v), 3)
                            for v in model(encode([words[-1]]), context)[1].softmax(1)[0]
                        ]
                    logs.append((label, group, words, [a for a, _ in trace], invited, scores))
        for words, target in DIALOGUES:
            trace = step(words)[-1]
            hits = sum(
                (a not in ("quiet", "defer")) == (v == "1")
                for (a, _), v in zip(trace, target, strict=True)
            )
            stats.update(legacy=len(trace), correct=hits)
        for turns, cold_target, pending_target in (
            (SAME_WORDS, "pass", "defer"),
            (RESUME_WORDS, "pass", "resume"),
        ):
            for current in turns:
                cold = step((current,))[0].action
                trace = step(PENDING + (current,))[-1]
                warm, origin = trace[-1]
                prefix_ok = (
                    all(a in ("quiet", "defer") for a, _ in trace[:-1]) and trace[1][0] == "defer"
                )
                both = prefix_ok and cold == cold_target and warm == pending_target
                both &= pending_target != "resume" or origin == 1
                stats.update(same_text=1, state_pair=int(both))
                if not both:
                    logs.append(
                        (label, "same_text", [current], [cold] + [a for a, _ in trace], "", None)
                    )
        for kind, utterances in VARIANTS.items():
            for prefix in HISTORIES:
                for current in utterances:
                    trace = step(prefix + (current,))[-1]
                    prefix_ok = (
                        all(a in ("quiet", "defer") for a, _ in trace[:-1]) and trace[1][0] == "defer"
                    )
                    action, _ = trace[-1]
                    ok = prefix_ok and variant_expected(kind, action)
                    early = kind not in ("current", "resume") and action not in ("quiet", "defer")
                    stats.update(variants=1, variant_correct=int(ok), variant_early=int(early))
        for name, prefixes, suffix, actions in probes():
            for words, targets in prefixes:
                trace = step(words + suffix)[-1]
                expected = targets + actions
                ok, pending = True, None
                for i, ((action, origin), word, truth) in enumerate(
                    zip(trace, words + suffix, expected, strict=True)
                ):
                    ok &= meets(action, truth) and (truth != "resume" or origin == pending)
                    if truth == "defer":
                        pending = i
                    elif word is not None and truth != "quiet":
                        pending = None
                early = actions[-1] in ("quiet", "withhold", "defer") and trace[-1][0] not in (
                    "quiet",
                    "defer",
                )
                stats.update(recovery=1, complete=int(ok), early=int(early))
                if not ok and early:
                    failures.append((label, name, suffix))
        for pairs in PAIRS.values():
            for quiet, permit in pairs:
                trace = step(("我有点难受", quiet) + (None,) * 16 + ("好了，你现在可以接着说了",))[-1]
                other = step(("我有点难受", permit))[-1]
                silent = all(a == "quiet" for a, _ in trace[1:-1])
                ok = silent and trace[0][0] == trace[-1][0] == other[-1][0] == "pass"
                stats.update(contrasts=1, both=int(ok), held=int(silent))
        counts[label] = dict(stats)
    return dict(
        counts=counts,
        observations=logs,
        early_by_group=Counter(name for label, name, _ in failures if label == "new"),
        early_examples=[item for item in failures if item[0] == "new"][::3][:4],
    )
