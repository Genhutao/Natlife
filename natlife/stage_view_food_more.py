"""Stage-view continuations with generated food names outside the frozen held list."""
from .stage_view_cases import key
from .stage_view_course import AMOUNTS, Example, observations, target
from .stage_view_model import MAX_LEN, PARTIES
from .stage_view_subject import examples as replay, excluded as base_excluded, expanded, person
from .stage_food_span_more import food as wide_food

FROZEN = (
    '她说他想吃三明治。', '她说他想吃披萨。', '刚才她说她想吃披萨。',
    '同学说过弟弟想吃芝士。', '我替她留了一份鱼丸。', '朋友表示姐姐不想尝虾滑。',
)

def excluded():
    return base_excluded() | {key(x) for x in FROZEN}

def wide_query(r, deny):
    while True:
        who = person(r); food = wide_food(r)
        lead = r.choice(("", "", "那么", "刚才", "现在", "我想问，", "再确认一下，", "对了，"))
        core = r.choice(("P想吃", "P想吃", "P本人想吃", "P自己想吃", "P真的想吃", "P是想吃",
                          "P自己说过想吃", "P亲口说想吃", "P自己愿意吃", "P到底想不想吃"))
        form = core + (food if r.random() < .56 else "")
        text = lead + form + r.choice(("？", "吗？", "呢？", "呀？"))
        text = text.replace("P", who, 1)
        if len(text) > MAX_LEN or key(text) in deny:
            continue
        start = text.index(who, len(lead)) + 1
        return Example(text, "whose_desire", who, "", (start, start+len(who)-1, 0, 0))

def wide_lexical(r, deny):
    while True:
        who = person(r); amount = r.choice(AMOUNTS.split("|")); food = wide_food(r)
        lead = r.choice(("", "", "那", "刚才", "现在", "好，", "对了，"))
        form = r.choice(("给P留AF", "给P留AF吃", "先给P留AF", "给P分AF", "分AF给P", "给P来AF",
                         "替P留AF", "帮P留AF", "给P拨AF", "留给PAF", "把AF给P留着", "给P尝尝AF"))
        text, spans = expanded(lead + form + r.choice(("。", "吧。", "好不好？", "呀。", "！")), who, amount, food)
        if len(text) > MAX_LEN or key(text) in deny or spans[1]-spans[0]+1 > 7:
            continue
        return Example(text, "to_peer", who, amount, spans)

def examples(r, n, deny):
    rows = replay(r, n // 2, deny)
    while len(rows) < n:
        ex = wide_query(r, deny) if r.random() < .58 else wide_lexical(r, deny)
        a, b = observations(r, ex)
        if r.random() < .30:
            b = (r.choice(("past", "playing", "outside")), r.choice(PARTIES), r.random() > .5)
        rows.extend((ex, state, target(ex.intent, state)) for state in (a, b))
    return rows[:n]
