"""Generate paired evidence spans for episodic arguments, including topic fronting.
The two losses concern the *question*, never the identity of the recalled person.
"""

from .occasion_hint import FOOD_END
from .occasion_hint_fit import CLASSES, GARNISH
from .occasion_lessons import TAG, clock, pick, tagged
from .occasion_variants import cast, location, mark


def clause(r):
    def p(opts):
        return pick(r, opts)

    k = r.randint(1, len(CLASSES))
    broad = r.random() < 0.51
    what = r.choice(CLASSES[k - 1][1 if broad else 2].split())
    food = k < FOOD_END
    if not broad and k in (1, 3, 4, 5, 7, 8) and r.random() < 0.31:
        what = r.choice(GARNISH) + what
    day = r.choice((-1, -1, -1, -1, 0, 1, 1, 2, 3, r.randrange(4, 30)))
    period = 0 if r.random() < 0.85 else r.randint(1, 5)
    intro = p(
        "|||||||你知道|记得|你还记得|那次|上回|我那次|记不记得|我忘了，|提醒我一下，|说说看|再想想，|帮忙回忆下，"
    ) + clock(r, day, period)
    end = p("|||？|？|?|呢|吗|呀|啊|呢？|来着|来着？|来着呀|呀？")
    companion = r.random() < 0.6
    target = "person" if companion else "place"
    if companion:
        known = p("在|在|去|在|到") + location(r) if r.random() < 0.51 else ""
        ask = p("和谁|跟谁|跟哪位|同谁|跟谁一起|和谁一块|跟哪个人|跟谁|和谁|与谁|和哪个朋友|和谁一起")
        inverse = p("谁跟我|谁陪我|哪位和我|哪个人同我|谁和我|谁跟我|哪个朋友跟我|谁同我|哪位跟我") + p(
            "|||一起|一块儿|一起"
        )
    else:
        known = p("同|陪|跟|和") + cast(r) if r.random() < 0.44 else ""
        ask = p("在哪儿|在哪里|在哪|在什么地方|在何处|去哪儿|去哪|去哪里|在哪家店|在哪个地方")
        inverse = "我" + ask
    me = p("我|我|我|我是|我那天|我当时|我是|")
    if food:
        expr = mark("food", what)
        verb = p("吃|吃|吃|吃|尝|点|吃|吃|吃|吃|吃|点")
        action = verb + p("了|的|的|过|的那份|了点|的||过的|") + " " + expr
        action = action.replace(" ", "")
        head = p("|||那份|那碗|那个|那天的|上次的|之前的") + expr
        body = r.choice(
            [
                head + p("是|是|，是|，|到底是") + inverse + known + verb + "的",
                head + p("是我|，我是|我|是我|，我") + known + ask + verb + "的",
                me + known + ask + action,
                me + ask + known + action,
                inverse + known + action,
                me + ask + known + action,
            ]
        )
        at = 0
    else:
        cut = 1
        aspect = p("|||的|的|了|过|的|的") if what != "阅读" else ""
        expr = mark("activity", what[:cut] + aspect + what[cut:])
        body = r.choice(
            [
                me + known + ask + expr,
                me + ask + known + expr,
                me + ask + known + expr,
                inverse + known + expr,
                known + expr + p("时|那次|的时候|的那回|那天") + p("，|") + "我" + ask,
            ]
        )
        at = cut if aspect else 0
    question = intro + body + end
    row = tagged(question, "query", target, day, period, 0)
    start = row[2][4 if food else 6]
    off = start + at if at else 0

    def tag(m):
        return "<" + m[2] + ">" if m[1] in ("food", "activity") else m[2]

    mask = TAG.sub(tag, question)
    if at:
        mask = mask[: start + at] + ">" + mask[start + at] + "<" + mask[start + at + 1 :]
    assert mask.replace("<", "").replace(">", "") == row[0]
    return (row, off), (mask, "general" if broad else "specific", k, target)
