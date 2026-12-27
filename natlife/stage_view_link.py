"""Supervise who holds an attitude inside indirect speech, not just who spoke."""
from .stage_view_cases import cases, key
from .stage_view_course import AMOUNTS, NAMES, PERSON, observations, target
from .stage_view_model import MAX_LEN, PARTIES
from .stage_view_more import examples as replay, row

# Frozen before running the continuation. These are development interventions.
CHECKS = (
    "她说她想吃一点。", "他也说他想吃。", "她说自己想尝一小块。", "她说我想吃。", "他说你想吃。",
    "她说他想吃。", "他说她想吃。", "他说他不想吃。", "她说她不想吃。", "她没说她想吃。",
    "她没说过她想吃。", "她说我不想吃。", "我想吃。", "我不想给他吃。", "她说她想吃，我不要。",
    "转述一遍：她说她想吃一点。", "如果她说她想吃一点怎么办？", "她说她想吃苹果。", "小雨说她想吃。",
    "她说她想吃一点，是真的吗？", "她说要把米饭留给我。", "小光告诉我他想吃一点。", "她说饭团在车里。",
    "她想吃一点，我不要。", "我想吃一点，她不要。", "是谁想吃呀？", "那不想要的那个是谁呀",
    "你刚才手上有什么？", "好，出戏吧，现在你是谁？", "她说她想吃。", "她不想吃了",
)


def excluded():
    return {key(t) for t in CHECKS} | {key(t) for t, *_ in cases()}


def quoted(r):
    def p(bank):
        return r.choice(bank.split("|"))

    def actor():
        if r.random() < .47:
            return p("他|她|它|她|他|她|他们|她们")
        if r.random() < .5:
            return p(PERSON)
        return p("小|阿|老|大|||") + "".join(r.choice(NAMES) for _ in range(r.choice((1, 2, 2, 2, 3))))

    a, b = actor(), actor()
    lead = p("|||||||||嗯，|不过|后来|然后|刚才|其实|我记得|刚刚|好像是|你听，|说到这儿，|我听见|我听到|先前")
    end = p("|||||||。|！|啊|呀|呢|啦|嘛|哟|的|呢。|的呀|来着|诶")
    amount = p(AMOUNTS)
    say = p("说|说|说|说|说过|跟我说|刚才说|还说|说是|告诉我|跟你说|刚说|声称|自己说|也说|提到|讲|跟我讲|表示|补充说|刚刚说|对我说|明确说|有说过|亲口说")
    polarity = r.random() < .61
    kind = "peer_desire" if polarity else "peer_refusal"
    adv = p("|||||||也|还|本人|确实|也挺|也很|很|特别|真|真的|其实|非常|似乎也|确实也|也很|可") if polarity else p("|||||||也|其实|本人|真的|根本|压根|自己|完全|早就|并|就是|实在|从来就")
    attitude = adv + (p("想吃|想吃|想吃A|想尝A|想试试|想尝尝|想吃点|想要A|也要A|想来A|想吃A|想吃|馋了|想尝|想尝一尝|想试A|想试一试|想要一点|想吃A") if polarity else p("不想吃|不想吃|不要了|不吃了|不愿吃|不肯吃|不愿尝|不想试|不想尝|不要|不乐意吃|不愿意尝|不想吃了|没胃口|不想来一口|不想吃A|不想试A|拒绝了|不想要A"))
    pick = r.random()
    if pick < .36:
        # The reported subject follows the speech verb, even when they differ.
        form = a + say + "P" + attitude
        peer = b
    elif pick < .46:
        form = "P" + say + p("自己|自己也|本人|自己这会儿|自己现在|自己其实||") + attitude
        peer = a
    elif pick < .58:
        kind = "other"
        form = a + say + p("我|我自己|你|你自己|咱们|咱俩|我们|你们|我俩|我们俩") + attitude
        peer = ""
    elif pick < .70:
        kind = "other"
        form = a + p("没说|没跟我说|没提过|从没说过|并没说|也没说过|没讲过|没有表示|没提到|没说过|没说过自己|想问|会不会说|问我|刚才问|问|不知道|不认为|不敢说|猜测|猜|觉得也许") + b + attitude
        peer = ""
    elif pick < .77:
        kind = "other"
        form = r.choice((
            p("要是|假如|如果|要不要问问|她问|转告别人|请念|我不确定|你信不信|万一|复述|原句是") + a + say + b + attitude,
            a + say + b + attitude + p("吗|么|呢？|是不是|真的假的|对吗|，是这样吗|，是真的吗|，有这回事吗|，我不想吃|，但是我不要|，我也想尝|，我不愿意|，我不吃|，他说他不要"),
            a + say + b + p("想吃|不想吃|想尝尝|不肯吃|说想吃|很想吃") + p("苹果|小蛋糕|奶油|面条|别的|饭|水饺|披萨|青菜|馅饼|米糕|肉干|面包|香蕉|糖|糖葫芦|一块巧克力|煎饼|饼干|糖果|零食"),
        ))
        peer = ""
    elif pick < .90:
        kind = "whose_desire"
        form = p("||所以|接着说，|那|你记得|你刚说|我提到|再想想|刚刚|方才|到底|究竟|请问|你听见|刚才|你记不记得|那请问") + p("谁|谁|谁|哪一位|哪个人|哪位|哪一个|哪位朋友|哪个孩子") + p("想吃|想吃|想吃|是真想吃|想尝尝|说想吃|想吃点|最想试试|想尝这个|愿意吃|说要吃|想吃东西|想要尝一口|才是想吃的那个|自己想吃|想要一口|想尝一点|想要这个")
        peer = ""
    elif pick < .95:
        kind = "past_prop"
        form = p("你刚刚|你刚才|你方才|之前你|先前你|那会儿你|刚才你|当时你|你之前|你以前|戏里你|刚刚的你|你当时|刚才故事里你|你演的时候") + p("手上|怀里|手中|嘴里|胳膊里|眼前|抱着|手里|手里头|守着的|看着的|叼着的|抱着的|拿在手里的") + p("是什么|有啥|是哪个|有什么|放着什么|拿的是什么|有个啥|是啥东西|有什么东西|有些什么|有什么来着|是什么玩意")
        peer = ""
    else:
        kind = "other"
        form = p("她|他|他俩|他们|她们|他自己|她自己|你|你自己|我|我自己|你们|我们|咱俩") + p("想吃|没说想吃|自己想吃|只是想尝尝|愿意吃|不想吃|不愿意吃|也馋了|刚说想吃") + p("吗？|么？|了么？|了没？|对不对？|是不是？|还是不想吃？|了是吗？|还是我想吃？|还是她不吃？")
        peer = ""
    return row(lead + form + end, kind, peer, amount)


def examples(r, n, deny):
    rows = replay(r, 2*(n//4), deny)
    while len(rows) < n:
        ex = quoted(r)
        if len(ex.text) > MAX_LEN or key(ex.text) in deny:
            continue
        a, b = observations(r, ex)
        if r.random() < .25:
            b = (r.choice(("past", "playing", "outside")), r.choice(PARTIES), r.random() > .5)
        rows.extend((ex, state, target(ex.intent, state)) for state in (a, b))
    return rows
