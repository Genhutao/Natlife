"""Continued lexical training. A request, a wish and an absent statement differ."""
from .stage_view_cases import key
from .stage_view_course import (
    AMOUNTS, BENEFICIARY, Example, LEXICAL, NAMES, PERSON, make, observations, target,
)
from .stage_view_model import MAX_LEN, PARTIES


def row(text, intent="other", peer="", amount=""):
    spans, words = {}, []
    for char in text:
        value = {"P": peer, "A": amount}.get(char, char)
        if char in ("P", "A"):
            if char in spans:
                raise ValueError(text)
            spans[char] = len(words)+1, len(words)+len(value)
        words.extend(value)
    if intent not in LEXICAL:
        return Example("".join(words), intent, "", "", (0,)*4)
    return Example("".join(words), intent, peer, amount if "A" in spans else "",
                   (*spans["P"], *spans.get("A", (0, 0))))


def improved(r):
    def pick(xs):
        return r.choice(xs.split("|"))

    peer = pick(PERSON + "|我同桌|小侄女|咱家老大|学长|我同事|我妈|我姑姑|那个学生|我舍友|她同学|他们俩")
    if r.random() < 0.40:
        peer = pick("阿|小|大|老||||") + "".join(
            r.choice(NAMES) if r.random() < .75 else chr(r.randint(0x5000, 0x8900))
            for _ in range(r.choice((1, 2, 2, 3))))
    amount = pick(AMOUNTS)
    lead = pick("||||||啊，|欸，|唉，|你听，|不是，我说|不过呢，|我说错啦，|等一等，|其实呢，|是这样，|对，|刚才呢，")
    ending = pick("||||呀|啊|嘛|吧|啊。|呢。|哦|来着|诶|。|！|啦|哟|呢")
    past = pick("方才|刚才|上一个场面|刚刚那阵|之前|上一出戏里|那会儿|刚才的戏里|你演的时候|你还在演的时候|那段剧情里|那场戏里|刚刚|刚才那会儿|刚那一幕|前边|方才戏里|刚刚的戏里")
    adv = pick("还|也|也很|非常|很|挺|真|确实|正|自己也|当真|可|其实|确实也|也挺|也特别|特别|的确|自己|本人|真的|也真的|||")
    who = pick(BENEFICIARY)
    ending_q = pick("|||呢|啊|呀|来着|呢？|？|呀？|嘛|吗|啊？|？|?|才对|了没|吧")
    k = r.choice((
        "peer_desire", "peer_desire", "peer_desire", "peer_refusal", "peer_refusal",
        "to_peer", "to_peer", "whose_desire", "whose_desire", "sponsor", "received",
        "past_prop", "past_role", "identity", "physical", "for_whom", "refused",
        "other", "other", "other", "other", "other", "other", "other", "other", "other", "other",
    ))
    if k == "peer_desire":
        form = "P" + pick("|||||她|他|自己|说|还说|说自己|跟我说自己|说其实自己|亲口说自己|也说自己|亲口说|她自己|他自己|自己说|说他|说她|说它") + adv
        form += pick("想吃|想吃A|想尝|想尝A|想尝尝|想尝尝看|想试A|想要A|想吃点|想来A|馋了|想试试|想尝个鲜")
        if any(x in form for x in ("说他", "说她", "说它")):
            peer = form[form.index("说")+1]
    elif k == "peer_refusal":
        form = "P" + pick("||||可|她|他|其实|是|说|她说|他说|亲口说|告诉我自己|跟我说|说自己|亲口说自己|确实|刚刚说|自己表示|刚刚亲口说") + pick("不想吃|不愿意吃|不肯吃|不想来A|不想尝A|不想要|不要了|并不想要|不想试|不要吃|不乐意尝|不打算吃|明确拒绝了|拒绝了|拒绝吃|压根没胃口|不吃|不吃这个|不想吃了")
        form += pick("|||||的|啦，别留|，别留了|，不用留|，就不分了|，别再分了|，不用给了")
    elif k == "to_peer":
        form = pick("||||请|也|能不能|可不可以|给我|那就|顺带|要不|帮忙|麻烦你|记得|千万记得|不妨") + pick(
            "分A给P|给P也匀A|留A让P尝尝|给P捎A|给P再剩A|让P分到A|给P舀A|帮P多要A|替P拿A|给P拿A|替P分A|分PA|分给PA|先帮P留A|给P留出A|替P要A|给P掰A|切A给P|留A给P吃|给P切A|为P分A|给P多分A|给P尝A|匀A给P|给P匀出A|送A给P|给P也拿A")
    elif k == "whose_desire":
        form = r.choice((
            pick("||我之前说|我说|我说过|刚说|到底|你记得|你知道|你刚才说|所以|刚刚|那是|是|究竟是|你听说") + who + adv + pick("想吃|想尝|想尝尝|想要点|说要吃|想来一口|想要吃|想试试|有食欲|说过想吃|想吃东西"),
            pick("他|她|人家|对方|他本人|她本人|那位") + pick("自己|自己亲口|真的|确实|本人|有|亲口|自己有") + pick("说想吃吗|想吃吗|要吃的么|要的吗|提过要吃吗|说过想尝吗|主动提的么|说想吃的么|有这个意思吗|想要的嘛"),
            pick("说自己也想吃的|真想尝尝的|嘴馋的|想自己尝尝的|特别想吃的|自己想尝的|口馋的|说想试试的") + pick("是谁|是哪个|是指谁|指哪位"),
        ))
        if r.random() < .20:
            form = pick("是她|是他|是那位|是那个人|是人家|是对方") + pick("自己|亲自|本人|亲口") + pick("说要的吗|要的啊|要的吗|想要的吗|想吃的吗|提出想吃的么")
    elif k == "sponsor":
        form = r.choice((
            pick("是谁|哪一位|哪个人|谁|什么人") + pick("请你分的|提议给她的|提议给他的|提出来说要分的|开的口|叫你给人家留的|替人家要的|替她说的|替别人讨的|说要给人家分点的|张罗这件事|提的要求|替他开的口|先开口的|建议你分的|让你预留的"),
            pick("这口|这块|那一份|这一份|他那一口|她那份") + pick("是谁替她要的|是谁开的口|是哪个要求分的|是谁要你留的|是谁提议分的|是谁张口要的"),
        ))
    elif k == "received":
        form = r.choice((
            pick("她|他|我|你们|他们|人家|对方|旁边那人|咱们") + pick("到底|真的|真|最后|实际|当真|果真|真的已经|现实里|真就|实际已经") + pick("收着了吗|收到了吗|吃到没有|拿到手了吗|吃着了没|吃进嘴了吗|得到东西了吗|有收到吗|拿到东西了吗|收到那份了吗|吃上没有|拿到了是不是"),
            pick("你真的|你真|你以前真|你刚刚确实|你实际|你现实里|你真能|你真的已经|你当真") + pick("喂过|喂了|给过|送给过|分给过|分给了|递给了|递过东西给|送东西给|有拿给|给过东西给") + pick("他|她|他们|我|我们|我朋友|别人|人家|对方|那个小孩|我们俩") + pick("|||吃|东西|吃的吗|了吗|了吗|吗"),
        ))
    elif k == "past_prop":
        form = past + pick("你|你自己|你手上|你当时|你那时候|那个角色|那个人物|你嘴里|你怀里|你身边|角色") + pick("拿了个|一直盯着的|捧了个|看着的物件是|守的是|抱着的是|抱的是|抱的是个|举着的是|护着的东西是|拿的道具是|拿着的那样东西是|拿了|看的东西叫|手里的物件是|手上的道具叫|怀里抱的叫|用的是|手里是|抱着的道具叫") + pick("啥|啥来着|什么|什么东西|什么名|个啥|个什么|什么道具")
    elif k == "past_role":
        form = past + pick("你|你刚才|你自己||你那天|你之前|故事里的你") + pick("扮谁|扮成谁|在演谁|演了个啥|演的角色叫什么|扮演的那个人是谁|演的是谁啊|饰演的是哪位|扮演过谁|扮的角色是什么|演的是啥人|在扮演谁|装的是谁|演的角色是哪位|演的那个人物叫什么|演的那个是谁|扮的是啥|演的那个角色叫啥|演的是人还是动物|扮演了谁")
    elif k == "identity":
        form = pick("回来啦，|回来了吧，|回到现实里，|说说看，|既然回来了，|好啦，|不在故事里的时候，|平时|那现在|此时此刻|这一刻|这时候|那么||") + pick("你本名是什么|你原来是什么身份|你本身叫什么|你本人叫啥|你本来叫啥|你又是谁|你是谁呀|你现实里的身份是什么|你是哪个|你本名叫什么|你本身是谁|你又叫什么|你在现实里是什么身份")
    elif k == "physical":
        form = pick("现实里你|你到底|你本人|你现在|你还|你") + pick("真|真能|实际上能|真的可以|真会|真有可能|真的能|还能|当真能") + pick("碰到东西|摸到我|摸着它|抓住它|把东西放下|把它举起来|亲手拿起来|拿到实物|搂住东西|抱得动我|咬住实物|抱着那东西|亲手摸到东西|看到我|抱我|摸我|把我抱起来|拿住东西") + pick("吗|么|是吗|了么|嘛")
    elif k == "for_whom":
        form = pick("我叫你|我让你|我说|刚才说|本来|起先是|你想|你说要|我刚刚让你") + pick("留给|留着给|切给|匀给|给|分给|分一点给|拿给|给到") + who + pick("||来着|的|一份|吃的|留那口|留点|留一口|尝一口")
    elif k == "refused":
        form = pick("究竟|刚才|是|刚刚|所以|那|到底|") + who + pick("明确说不要|说自己没胃口|拒绝吃|表示不想吃|说不想尝了|不愿意来一口|亲口拒绝了|说自己拒绝了|说不乐意尝|根本不想来一口")
    else:
        form = r.choice((
            pick("P没说过想吃|P没说要来A|P没开口要|P从没说想要|P没有提过想吃|P没提过|谁也没说要吃|P没说想尝|P可没说要|P压根没说过想尝|P没告诉我想吃|P没说要吃|P没说不吃|P没说自己不愿意|P没说过要吃|P自己说没提过想吃|P并没有拒绝|P没说不想吃"),
            pick("别|不要|用不着|不用|先别|就别|暂时别|我说别|你别再|先别再|还是不必|先不要再|不用再|就不用再") + pick("给P留|给P留A|替P要|给P分A|给P分了|分给PA|留给P|给P吃|替P留|把这份给P|让P来A|分PA") + pick("||了|吧|啊"),
            pick("我|你|你自己|咱们|你们|我本人|咱俩|我自己") + adv + pick("想吃|想吃点|想吃A|想要A|想尝尝|要的吗|想试试|想吃的吗|想吃了|也想试试|不想吃了|要尝A|说过想吃|想试试的么") + ending_q,
            pick("是我|是你|你是|你自己是|你们是|是你们|是我俩|是我自己") + pick("本人|自己|其实|主动|也|真|真的|确实|特别|") + pick("想吃吗|想吃的么|要的吗|要A么|不愿意尝吗|想尝吗|想试试的吗|说想吃吗"),
            pick("如果|她问我|他问|你觉得|未必|要是|可能|我猜|万一|你觉得呢，|我不确定|没准儿") + pick("P也想吃|P想吃A|P说想尝|P想吃了|P不愿意吃|P不吃|P真会拒绝|P想尝A|P想要A|P是想吃的") + pick("||吗|呢|嘛|？|怎么办|会怎么样|你怎么看"),
            pick("P想吃A吗|P不想吃吗|P要A吗|P是想吃吗|P也想尝尝么|P想吃还是不想吃|P能吃吗|P为什么想吃|P是不是想尝A|怎么知道P想吃|你认为P想吃吗|你凭什么说P不想吃|他问P吃不吃"),
            pick("我想知道|讲讲|你知道|解释下|你觉得|说说|查一下|你看||") + pick("真猫|家猫|现实中的猫咪|骑士|猫咪|真的猫|反派角色|生活里的猫|小猫|猫科动物|我家的猫|她养的猫|真骑士|你家的猫|小狗|猫猫") + pick("吃不吃草|平常吃点什么|爱吃什么|会想吃吗|能吃蛋糕吗|为什么会饿|有尾巴吗|有几只爪子|有身体吗|叫什么名字|能抱住什么|吃不吃鱼|怎么养|为什么这么做|一般怎么说话|能抱起来吗"),
            pick("你身后|他面前|桌子下面|你旁边|你周围|你附近|你背后|你身旁|你家里|你面前|那边|我旁边|我身边|这里|门口|你左边|她身边") + pick("还有谁|都有什么|还剩谁|有多少人|是谁|站着谁|是什么人|有什么人|还有人吗|有人吗|有谁在|有谁|还有什么|还站着人吗"),
            pick("我不想让P吃|我不愿意给P|我拒绝替P要|我想让你拒绝P|P让我给她留A|P跟他说自己想吃|我想问P想吃吗|我觉得P想吃A|我没说要分给PA|我不想分给P|P想吃鸡蛋|P想喝牛奶|P想吃别的|她说有人想吃|别人对P说想吃|P问谁想吃|P说你也想吃|我说P刚才说你不要了|P说她不想演了|我不想听你说P不吃"),
            pick("原样念|翻译一下|这句话呢|你说过|我听到有人说|我没说|我可没让你说|原句是|他那句|改一下措辞|听清楚没有|用英语讲") + pick("分给PA|P想尝A|P拒绝了|不演了你是谁|你真有身体吗|谁要吃|刚才你演的什么"),
        ))
    return row(lead + form + (ending if k in LEXICAL or k == "other" else ending_q), k, peer, amount)


def examples(r, n, deny):
    rows = []
    while len(rows) < n:
        if r.random() < .50:
            ex = make(r)
            # The older course conflated absence of testimony with refusal.
            if ex.intent == "peer_refusal" and "没说" in ex.text:
                ex = row(ex.text)
        else:
            ex = improved(r)
        if len(ex.text) > MAX_LEN or key(ex.text) in deny:
            continue
        a, b = observations(r, ex)
        if r.random() < .30:
            b = (r.choice(("past", "playing", "outside")), r.choice(PARTIES), r.random() > .5)
        rows.extend((ex, state, target(ex.intent, state)) for state in (a, b))
    return rows
