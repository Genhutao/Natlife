"""Indirect attitude with arbitrary food objects and distinct discourse roles."""
from .stage_view_cases import key
from .stage_view_course import AMOUNTS, NAMES, PERSON, observations, target
from .stage_view_link import CHECKS, excluded
from .stage_view_more import examples as replay
from .stage_view_model import MAX_LEN, PARTIES
from .stage_view_more import examples as replay, row

FOOD = (
    "锅贴|饺子|饭团|苹果|蛋糕|奶酪|面条|米饭|包子|馒头|烧饼|鱼|烤肉|巧克力|饼干|零食|糖果|"
    "水果|酸奶|牛奶|西瓜|草莓|面包|鸡腿|薯片|糖葫芦|米糕|鸡蛋|点心|果子|糖|粥|汤|菜"
)
ACTOR = "他|她|它|他|她|她|他们|她们|小光|阿俞|小葵|晨阳|子宸|小林|小雨|姐姐|妹妹|哥哥|弟弟|朋友|同学|那个孩子"


def relation(r):
    def p(xs):
        return r.choice(xs.split("|"))

    reporter = p(ACTOR)
    subject = p(ACTOR)
    say = p("说|还说|刚刚说|告诉我|跟我讲|说|亲口说|表示|提到")
    lead = p("|||||嗯，|刚才|其实|听你说|你提到|后来|不过|对了|我还记得")
    food = p(FOOD)
    amount = p(AMOUNTS)
    attitude = p("想吃|想尝|想要|想吃点|想尝尝|想试试|特别想吃|真想吃") + p("||||"+food+"|"+food)
    if r.random() < 0.74:
        kind = "peer_desire"
        form = reporter + say + "P" + p("也|还|确实|自己|本人||") + attitude
        if food not in attitude:
            form += p("||" + food + "|" + food)
    else:
        kind = "peer_refusal"
        form = reporter + say + "P" + p("也|其实|根本|自己|真的||") + p("不想吃|不愿意吃|不要了|不想尝|不吃了")
        if r.random() < 0.65:
            form += food
    prefix = p("||||||怎么|她|他|人家|那边|刚才|听说")
    tail = p("||。|呀|啊|呢|啦|嘛|。|！")
    return row(lead + form + tail, kind, subject, amount)


def examples(r, n, deny):
    # Half of the recorded rows retain the accepted state machine; the other
    # half varies reporter, subject and food in matched words.
    keep = n // 2
    rows = replay(r, keep, deny)
    while len(rows) < n:
        ex = relation(r)
        if len(ex.text) > MAX_LEN or key(ex.text) in deny:
            continue
        a, b = observations(r, ex)
        if r.random() < .25:
            b = (r.choice(("past", "playing", "outside")), r.choice(PARTIES), r.random() > .5)
        rows.extend((ex, state, target(ex.intent, state)) for state in (a, b))
    return rows
