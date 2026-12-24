"""Interleave observation, recollection, unverified alternatives and quoted fiction."""

from .native_span_course import core, deny, sample, within
from .native_telling_data import THINGS


def contrast(r, kind):
    pick = lambda s: r.choice(s.split("|"))
    if kind == 0 and r.random() < 0.7:
        obj = r.choice(THINGS)
        places = r.sample(
            "储藏间 车库里 走廊里 阳光房里 学校里 操场上 地面上 后台 草地上 房间里 礼堂里 门口 展柜里 冰箱里 门边 书店里 钢架上 河边 宿舍里 床头 走廊上 台阶上 木桶里 水缸里 红包里".split(),
            2,
        )
        a, b = (obj + "在" + x for x in places)
    else:
        a, b = core(r, kind)
    pre = pick("||咦，|对了，|说起来，|等一等，|先别动笔，|我想起来了，|再跟你说一声，|啊，|慢点，")
    div = pick("。|，|，|；|，可|。但|，但是|……|。可是|，结果|。后来|，然而|——")
    last = pick("。|！||。就这样|，以这个为准|呀|的|，没有记错|，这才对|，刚弄清楚的")
    note = pick(
        "本子上写着|有人和我讲|我原先以为|通知说|纸上写的是|他记着|手账记着|她发消息说|我抄到的是|笔记里写的是|最早报告写着|卡片上写的|上回说|老记录上是|报告上写着|旧表格记成|别人都以为|他刚发来一句|群里都说|原文里写着|账本上是|听说|我印象里|上次的记载是|邻居提到|你说过"
    )
    check = pick(
        "我到现场确认过|我再去瞧了一眼|我仔细看了|我又去看了一次|我查了一下|刚亲自去看过|我问过本人|我对过原件了|我特意回去看了|现在弄清了|我自己核实了|我跑回去一看|我重新看过|我正看着呢|仔细一瞧|我检查过了|就刚刚我亲眼看见|后来才知道|我又想了想|亲眼所见|我能确认|我看到的却是|真正看到的是|我只敢肯定|这回看清了"
    )
    lead = check + pick(
        "，|，其实|，是|，明明是|，发现|，确实|：|，原来|，分明是|，结果是|，实际是|，倒是|，应该是|，最后发现|，原来是|，明明就|，现在确定|，真实的情况是"
    )
    end = pick(
        "都不准|这两条记录都不可靠|全是猜的|但都没确认|两种说法都没核实过|我还得问问清楚|两种说法都不一定|到底哪种对呢|都是假消息|我不敢肯定|我还没来得及去看|都不能信|我也不知道哪句话可信|都没有根据|我可没去核实|只是我编的|都先别记"
    )
    story = pick(
        "故事里|小说中|作文要求|剧本安排|他们排练时|剧中的人物|这段戏里|小品里|台词是|朗读时|练习时|讲笑话时|他编的故事里|电影中|在这个虚构的场景中|为了练习发音|录音练习让他|举个例子，|造句时|背台词时|我让他复述|老师要他模仿"
    )
    join = pick(
        "再说|之后又说|然后念|接着说|还念了|，后来补了一句|，转头就说|，接着讲|，第二句是|跟着念|，之后说|，还要再说|再念|，第二句说|，又让她说|，还说|，又改口说|再补一句"
    )
    role = pick(
        "她先说|先来一句|他先念|有人说|先说|她先念|他先说|对方讲|先念|小朋友说|第一句是|第一句说|先要说"
    )
    reject = pick(
        "我搞混了|说错啦|不对|先前是口误|看反啦|我说反啦|记岔了|我当时弄混了|刚才讲错啦|这句有误|我给弄反了|是我看岔了|我弄反了|别信这句|我嘴瓢了|我说错了|我颠倒了|话说反了|别记前面这句"
    )
    # Preserve both the order and the vocabulary when changing epistemic force.
    yield within(pre + note + a + div + lead, b, last)
    yield within(
        pre + lead,
        a,
        div
        + note
        + b
        + pick(
            "是假的|只是听说|，这个别当真|，那是旧说法|，那不可靠|，这条不对|，不可信|就算了|这句早就不对了|是误会"
        )
        + "。",
    )
    yield within(
        pre + a + pick("？|。|？|，|！") + reject + pick("。|。|，|！|，其实|，应该是|——"), b, last
    )
    yield deny(
        pre
        + note
        + a
        + div
        + pick(
            "你却觉得|又有人说|还有人认为|我还听到|也有人说|也有记录说|还有个版本是|大概是|另一张写着"
        )
        + b
        + "，"
        + end
        + "。"
    )
    yield deny(pre + story + role + a + join + b + pick("。|！||，后面就没了|，就这两句|。这段演完了"))
    yield deny(pre + story + role + note + a + div + lead + b + "。")
    yield deny(
        pre
        + story
        + role
        + a
        + join
        + b
        + pick("，这样演可以吗|，怎么改|，可以吗|，这样写如何|，该怎么读")
        + "？"
    )


def course(r):
    yield from sample(r)
    for k in (0, 0, 2, r.randrange(5)):
        yield from contrast(r, k)
