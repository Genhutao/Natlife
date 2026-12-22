"""Contrastive premise, source, question scope and unseen compound names."""

from .claims import RELATIONS
from .claims_lessons import (
    ASK,
    LABEL,
    PEOPLE,
    VERBS,
    item,
    literal,
    pick,
    render,
    sample,
)

HAN = "春夏秋冬霜白银蓝花道明阳南北林子童山文达向依念辰嘉梦如风寒泽佳桔荷朵叶荷笙川大千海成苒行子新青英锦暖天西云旭"
CC = "一二三四五六七八九十"


def fresh(r, rel):
    if rel in ("birthday", "date"):
        n = r.choice(CC)
        mm = n + pick(r, "月|月初|月")
        return pick(
            r,
            "上周五|今天|明天|后天|本周四|这个星期六|下周一|礼拜天|五月底|下个月初|本周末|农历正月初八|除夕|元旦|端午节|十一月初|每年三月|儿童节|本周日|大后天|周六|下礼拜五|这月十五|这个月的最后一天|星期日|"
            + mm
            + pick(r, "十|二十|")
            + r.choice(CC)
            + pick(r, "号|日")
            + "|"
            + pick(r, "十|二十|")
            + r.choice(CC)
            + "号|"
            + str(r.randint(1, 12))
            + "月"
            + str(r.randint(1, 28))
            + "日",
        )
    if rel == "time":
        return pick(
            r,
            "上午八点|一点十五分|下午三点半|傍晚六点|晚上九时|十点|12:30|8:15|十二点整|中午十一点|凌晨四点|七点半",
        )
    if rel == "length":
        return pick(r, "半个钟头|一个半小时|八小时|三刻钟|十几分钟|两分钟|一小时零五分|九分钟|半小时")
    if rel == "price":
        return pick(r, "一百二|十来块钱|五十元|一千九百元|四十二块|两块五|五百元|两块钱|三十九元|八毛钱")
    return literal(r, rel)


def alternate(r):
    if r.random() < 0.38:
        return sample(r)
    relation = r.choice(RELATIONS[1:] + ("birthday", "date", "birthday", "time", "venue"))
    action = pick(
        r,
        "ask|ask|basis|basis|assumed|missing|missing|statement|statement|verified|verified|corrected|guess|report|report|conditional|conditional|conditional|withdraw|deny|test|skip|skip|source",
    )
    value = fresh(r, relation) if r.random() < 0.71 else literal(r, relation)
    x = item(r, relation)
    if relation == "birthday" and r.random() < 0.72:
        x = pick(r, "小|阿|方|安|林|季|周|艾|王|") + "".join(r.choices(HAN, k=r.choice([1, 2])))
    if relation == "name" and r.random() < 0.25:
        x = pick(r, "新来的助理|歌名|这个凉亭|那条河|新养的兔子|新出的游戏|家里的仓鼠")
    if relation not in ("birthday", "name") and r.random() < 0.38:
        x = (
            pick(
                r,
                "新的|那个|三号|那场|小组|学校的|咱们的|之前的|春季|红色|小号|蓝色|特价|上午的|上次的|这次的|五月的|下周的|年底的",
            )
            + x
        )
    person = "individual"
    if relation == "birthday" and r.random() < 0.14:
        person = pick(r, "user|agent")
        x = "我" if person == "user" else "你"
    speaker = r.choice([p for p in PEOPLE if p != x])
    lead = pick(
        r,
        "先不说其他的，|不是还有一条吗，|说到这个，|刚才我们还在聊这个。|等会儿。|先听我说完，|别急，|那好，|顺便提一下，|嗯嗯，|我还有一个问题，|还有一件事，|这件事是这样的，|你问的那个啊，|欸，|对了，|所以说，|还有，||||",
    )
    if r.random() < 0.13:
        lead = pick(
            r,
            "你说过“还缺依据”，|你刚才回答「不清楚」，|刚刚你说了‘也许吧’。|你说你不知道，那么|你说「我也记不清」，|你提到「没给出具体信息」。|你刚才的原话是“等你核实”。|说回我刚问的事，",
        )
    sep = pick(r, "的|的||")
    name = pick(r, LABEL[relation])
    label = "X" + sep + name
    part = label + pick(r, "是|在|定在|为|就是|安排在|确实是|就选|") + "V"
    question = label + pick(r, "是|到底是|究竟在|在哪个时候，是|会是|又是|") + pick(r, ASK[relation])
    if r.random() < 0.52:
        part = pick(r, VERBS[relation][0])
        question = pick(r, VERBS[relation][1])
    if action == "skip":
        quote = part.replace("X", x).replace("V", value)
        return render(
            pick(
                r,
                "请把“Q”逐字念出来|假如你是个诗人，给我写一段生日祝福|把这句话翻成英语，「Q」|他说‘Q’这句中文有语病吗|原样重复Q|那个会议室在哪|你还记得我刚才说的心情吗|钥匙在包里|不要复述我刚才说的|生日礼物买什么比较合适|给我设计个生日惊喜|我准备参加聚会|能告诉我今天日期吗|今天是星期几|你说的这句话是什么意思|这件衣服搭什么颜色好看|你觉得这种颜色好看吗|你有多喜欢我|改写「Q」这个句子|朋友说‘Q’，我应该怎么接话|我上次过生日吃了什么|关于Q，翻译一下|我说‘Q’时语气应该怎样|帮我用Q这句话写个小故事",
            ).replace("Q", quote)
        )
    if action in ("test", "basis", "ask", "assumed", "source"):
        tail = pick(r, "|？|呢？|呀|呢|啊？|。|呀？|，你还记得吗")
    else:
        tail = pick(r, "。|，你先听着|，先说到这里|，就这样|，我先告诉你一声|啊|！|哦|||")
    if action == "basis":
        template = pick(
            r,
            "这么说，L能确定了吗，为什么|现在L能不能确定呢，给个理由|L能确认吗，怎么知道的|什么能证明L|你是根据什么得出L的|L到底有没有依据，为什么|到底有没有确定L的证据|那L是否属实|L究竟是推断还是真实情况|我想知道L为什么还不能定下来|Q，我说过依据吗|L这件事还差什么才算证实|说一说L还缺哪些证据",
        )
        if r.random() < 0.62:
            return render(
                lead
                + pick(
                    r,
                    "哪些话来自我，哪些是猜的|哪些是我亲口说的，还有哪些没证实|我说的和你推测的分别是什么|我给过确切的信息吗|咱们现在能确定什么，哪些还说不准|这事有哪些依据|这是我说的还是你猜出来的|凭刚才的话能推断出来吗|哪部分是猜的，哪部分有证据|是已知条件还是你自己想的|你缺的是哪些信息|是我提供的事实吗|那你做判断还需要什么条件|哪些是我明确说过的|怎么区分真正发生的和推测的|这里已知的信息有哪些|你说是猜测，那还缺什么|哪些说法没有得到验证|有哪些是你自己的判断",
                )
                + tail,
                action,
            )
    elif action == "ask":
        template = pick(
            r,
            "所以Q|L到底是怎么定的|最终决定的L是什么|现在有足够的信息确定L了吗|L现在到底能不能肯定|你有没有听我讲过Q|能不能确定Q|可以肯定Q了吗|请告诉我Q|我到底说没说过Q|有了这些消息，你知道Q了吗|那L定了没",
        )
    elif action == "assumed":
        template = pick(
            r, "假定的L是什么|我当时怎么假设L的|就按最开始的设想，Q|先放下最后的结论，当时假定Q"
        )
    elif action == "test":
        template = pick(
            r,
            "S，是这样的吗|我记得S，对不对|我不确定S是否属实|会不会S|S，有证据吗|S这话可靠吗|能肯定S么",
        )
    elif action == "source":
        template = pick(r, "前面是谁提过L|谁和我讲过L|谁最早说起L|L是谁说的来着")
    elif action == "verified":
        template = pick(
            r,
            "我刚看完登记表，S|我回头问了负责人，确定S|这回核对完信息了，S|翻了份档案，确认S|对照过原件以后发现，S|我去问过当事人了，S|看了最终版通知，S|我去查了下，S|刚看完证件，S|我刚查了一下，S|查过凭据了，S|拿到官方回信了，S|有证据确认，S|我重新检查了，S|我看过记录，L确实是V|亲自核实过，L是V|S，我已经查证了",
        )
    elif action == "statement":
        template = pick(
            r,
            "S|我知道S|S，我今天才告诉你的|我来补个信息，S|我想告诉你S|我要说的是S|S，跟你提一句|我补充一点，S",
        )
    elif action == "corrected":
        template = pick(
            r,
            "原来的说法有误，应当是S|勘误，L应为V|我改口，S|前边弄错了，S|L改到V了|刚才那个错了，S|那条有误，L应该是V|抱歉，正确的是S",
        )
        if r.random() < 0.34:
            wrong = literal(r, relation)
            return render(
                lead
                + pick(
                    r,
                    "不是Z，是V|更正为V，之前记成Z了|刚才弄反了，应该是V|我弄错了，更准确的是V|纠正为V，Z是写错的|别按Z了，改成V|不是之前那天，是V",
                ).replace("Z", wrong)
                + tail,
                action,
                value=value,
            )
    elif action == "withdraw":
        template = pick(
            r, "L的那条消息要撤回|忘掉刚说过的L|之前给你的L有问题，先作废|刚才提到的L有误，撤回"
        )
    elif action == "deny":
        template = pick(
            r, "L绝不可能是V|L肯定不在V|关于L是V的消息已经辟谣|现在已排除L是V的可能|现在知道L并非V"
        )
    elif action == "missing":
        template = pick(
            r,
            "我没跟你说过L，能推得出来吗|别忘了，我没有讲过L|我没有说过L，你清楚吗|我从来没说过L。我想知道q|没有告诉你L，能回答q吗|我可没给出L|我压根没讲过L|目前还没公布L|记录里没有L|L还不清楚|L至今没有确定|L并没敲定|L未知，你能知道q吗|没给任何L的信息，你能回答吗|我并没有提到L。那q",
        )
        pronoun = pick(r, "他|她|那个人|我说的这个人|" + x)
        template = template.replace("q", question.replace("X", pronoun))
    elif action == "conditional":
        template = pick(
            r,
            "姑且当作S|我们假装S|拿一个假设来讲，S|就假设S|咱们暂时当S|我随便举一个例子，S|比如，S|如果S|假如说S|假设L就在V|比方L是V|要是S|先把L设成V|假设一下，S",
        )
        template += pick(
            r,
            "，我们可以过两天再出发|，我就去买一件礼物|，我们提前准备一下|，就去订位|，咱们就可以一起庆祝|，那会怎么样|，那我就买了|，我会提前通知大家|，我们就安排聚餐|，我就订一份点心||",
        )
        template += pick(
            r,
            "。当然，我还没确定|。只是假设而已|，这仅仅是个设想|，我只是随口举的例子|。我不是说这是真的|，但事实还不知道|，只是想想罢了|，你可别当真|。这个条件不一定成立|，你先别把它当成真的|||",
        )
    elif action == "guess":
        template = pick(
            r,
            "我纯粹瞎蒙，S|我随口猜的，S|我估摸着S|我瞎猜的，S|八成S|S，我也说不准|据我猜测S|L说不定是V|我怀疑S",
        )
    elif action == "report":
        template = pick(
            r,
            "P昨天告诉我，S|据P透露，S|P跟我提起过S|听P讲的，S|P在信里写道，S|同事P说过，S|P上次提到，S|P转告我，S|P刚发来一句话：「S」|P说，S，尚待查证|有人跟我提过S|听人说S|有个未经证实的说法，S",
        )
    else:
        raise ValueError(action)
    text = lead + template.replace("S", part).replace("Q", question).replace("L", label) + tail
    return render(text, action, relation, person, x, value, speaker)
