"""Counterfactual training for named-subject follow-up questions in a linked scene."""
from .stage_view_cases import cases, key
from .stage_view_course import AMOUNTS, NAMES, PERSON, Example, observations, target
from .stage_view_link import CHECKS
from .stage_view_linkfoodx import examples as replay, FOOD
from .stage_view_model import MAX_LEN, PARTIES

REGRESSION = (
    "她本人想吃吗？", "他自己想吃吗？", "阿澈本人想吃吗？", "小娴真的想吃吗？",
    "她亲口说过想吃锅贴吗？", "那个人自己想吃吗？", "给她留一口锅贴。",
)


def excluded():
    return ({key(t) for t in REGRESSION} | {key(t) for t in CHECKS}
            | {key(t) for t, *_ in cases()})


def person(r):
    # Short pronouns need dedicated attention supervision: they occur in many
    # question shapes and cannot be recovered from a random name prior.
    if r.random() < .72:
        return r.choice(("他", "她", "他", "她", "那个人", "那位", "她自己", "他自己", "对方", "旁边那位"))
    if r.random() < .46:
        return r.choice(PERSON.split("|"))
    chars = r.choice((NAMES, NAMES, NAMES, None))
    name = "".join(r.choice(chars) if chars else chr(r.randint(0x5F00, 0x92A0))
                   for _ in range(r.choice((1, 2, 2, 2, 3))))
    return r.choice(("小", "阿", "老", "大", "", "", "")) + name


def query(r, deny):
    while True:
        who = person(r)
        food = r.choice(FOOD.split("|"))
        lead = r.choice(("", "", "", "那么", "刚才", "现在", "我想问，", "再确认一下，", "对了，", "所以说，"))
        core = r.choice((
            "P想吃", "P想吃", "P想吃", "P本人想吃", "P自己想吃", "P真的想吃", "P是想吃",
            "P自己说过想吃", "P亲口说想吃", "P本人是想尝", "P自己也说想吃",
            "P本人有没有说想吃", "P自己愿意吃", "P到底想不想吃", "P自己想吃来着",
        ))
        # People ask both with an object ("想吃锅贴吗") and without one
        # ("想吃吗"). The short anaphoric form must bind on its own.
        form = core + (food if r.random() < .46 else "")
        end = r.choice(("？", "吗？", "呢？", "呀？", "？", "啊？", "？"))
        raw = lead + form + end
        start = raw.index("P")
        text = raw[:start] + who + raw[start+1:]
        if len(text)>MAX_LEN or key(text) in deny:
            continue
        a=text.index(who, start) + 1
        b=a + len(who) - 1
        if not who.isalnum() or b-a+1>7:
            continue
        return Example(text, "whose_desire", who, "", (a, b, 0, 0))


def expanded(raw, peer, amount, food):
    """Expand typed placeholders and retain exact one-based source spans."""
    out, spans = "", {"P": (0, 0), "A": (0, 0)}
    for ch in raw:
        if ch == "P":
            spans["P"] = (len(out)+1, len(out)+len(peer))
            out += peer
        elif ch == "A":
            spans["A"] = (len(out)+1, len(out)+len(amount))
            out += amount
        elif ch == "F":
            out += food
        else:
            out += ch
    return out, (*spans["P"], *spans["A"])


def lexical(r, deny):
    while True:
        who = person(r)
        amount = r.choice(AMOUNTS.split("|"))
        food = r.choice(FOOD.split("|"))
        lead = r.choice(("", "", "", "那", "刚才", "现在", "好，", "对了，", "麻烦你，"))
        form = r.choice((
            "给P留AF", "给P留AF吃", "先给P留AF", "给P分AF", "分AF给P",
            "给P来AF", "替P留AF", "帮P留AF", "给P拨AF", "留给PAF",
            "把AF给P留着", "给P尝尝AF", "给P留上AF", "我想给P留AF",
        ))
        end = r.choice(("。", "吧。", "好不好？", "可以吗？", "呀。", "！", "？"))
        text, spans = expanded(lead + form + end, who, amount, food)
        if len(text) > MAX_LEN or key(text) in deny or spans[1]-spans[0]+1 > 7:
            continue
        return Example(text, "to_peer", who, amount, spans)


def examples(r, n, deny):
    """Replay the preceding phenotype, then add explicit-party inquiry spans."""
    rows = replay(r, n // 8, deny)
    while len(rows) < n:
        ex = query(r, deny) if r.random() < .67 else lexical(r, deny)
        a, b = observations(r, ex)
        if r.random() < .30:
            b = (r.choice(("past", "playing", "outside")), r.choice(PARTIES), r.random() > .5)
        rows.extend((ex, state, target(ex.intent, state)) for state in (a, b))
    return rows[:n]
