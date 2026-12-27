"""Current-utterance sampling for one joint reader. No held-out text is imported."""

from .occasion_lessons import BANK, SKY, TAG, clock, draw, pick
from .occasion_model import ASK, DAYS, PERIODS, WORDS
from .trace_context_admission import ACTS, TAGS
from .trace_context_lessons import named
from .trace_context_repair import FIELDS
from .trace_context_revision_lessons import sample as amendment
from .trace_context_shared import TARGETS
from .trace_context_shared_lessons import sample as historical


def encode(text, action, target="none", day=-1, period=0, weather=0):
    body, labels, flags, offset = [], [], [0] * len(TAGS), 0
    for found in TAG.finditer(text):
        field, word = found.groups()
        gap = text[offset:found.start()]
        kind = TAGS.index(field) + 1 if action != "defer" else 0
        if kind:
            if flags[kind-1]:
                raise ValueError("two spans share a semantic role")
            flags[kind-1] = 1
        body.extend((gap, word))
        labels.extend([0] * len(gap) + [kind] * len(word))
        offset = found.end()
    body.append(text[offset:])
    labels.extend([0] * (len(text)-offset))
    return "".join(body), (ACTS.index(action), ASK.index(target), DAYS.index(day), period, weather,
                           *flags), labels


def defer(text):
    return encode(text, "defer")


def spelling(r, field):
    if field == "food":
        if r.random() < 0.33:
            body = r.choice(BANK[field])
        else:
            # Mix arbitrary glyphs and probable dish suffixes. The label is
            # the whole dish and never a prefix chosen by word frequency.
            chars = "芝麦蓝红枣麻糖苏香酸米红糖肉石蓝春山橙绿青海冰手鱼牛油香菇奶雪花软金枇杏仁榛羊虾鲜鱼黄白黑芋松子花甘蟹西柚青银土南东蒸沾干汁味炸焦彩"
            if r.random() < 0.24:
                chars += "".join(chr(r.randrange(0x4e00, 0x9a00)) for _ in range(50))
            base = "".join(r.choices(chars, k=r.choice((1, 2, 2, 2, 3, 3, 4, 5))))
            ending = pick(r, "汤|卷|包|羹|米饭|粥|面|蛋糕|鱼|丸|糕|蛋|菜|糕点|饭|冻|奶酪|肉|饼|坊|粉|馅饼|叉烧|干|茶|藕|木耳|米糕|烙饼|果|饼干|豆浆|花|饮|豆腐|布丁|酿|糖|派|羹|饺子|虾|牛排|酸奶|饼|锅|牛肉|酥")
            body = base + ending
        return "<food>" + body + "</>"
    if field in ("person", "place"):
        return named(r, field)
    return draw(r, field)


def scoped(r, body):
    def p(s):
        return pick(r, s)
    phrase = r.choice((
        p("节目中的旁白是|书中说|练习造句，我会说|同桌的原文是|排练时台词是|例句是|你看这句|学生的发言稿上写着|他说|听团队里的人提过|小方在群里发|传闻有人讲|短篇小说中有句|我读到这样一句|妈妈告诉我|录音中说|她刚说的原话是|我上课念的句子|帮我看看这段台词|给你展示个反例|如果|要是|假设真的|设想一下|万一|我从没讲过|我没有说|不是说|不是让你记住|我不能保证|我想问是不是|我猜|我不太确定是不是|未必真的是|别急着说|我不确定|我很难相信|小声读一下|把下一行翻译成英文|我用他的语气学一下")
        + p("||：|：|，|……| ") + body + p("||？|。|这种情况该怎么说|我可没去|的话就完了"),
        body + p("，可没这回事|，那句别当真|，整句帮我改成第三人称|，把上面一整句话念给我听|，这句话缺了哪个成分|，给我看看语法|。分析一下这句的语气|，只是个比方|，这是例子|，我是照着信上的字念的|，能照读一下吗|，这一句写错了没|。请改写成别的口吻|。改成问句|。帮我标出句子里的名词|，到底是不是呢|，可能我记岔了|，但我不敢确定|。我乱说的，没这回事|，可我没等到那天|，我哪记得清楚|。我说的是别人|。先不要改|，后面那句只是个假设|，有可能吗？|，只是我写的台词|。这句译成德语|，能记得前面怎么说的吗|，还是另一次来着？"),
        p("我是不是说过|我有没有讲过|究竟是不是|请问是不是|让我想想，难道|我印象中好像是|那小孩问我|我同事发短信说|我不知道是不是|我搞不清是不是真有这么一回|她说她最初以为|我不敢肯定") + body + p("？|吗？|吗|吧|，是这回事不|，只是推测哦"),
        p("也许|设想下|前提是|打个比方|如果有一天|假如|万一|倘若|要是|想象一下，要是|试想|假定|这句话如果写成|要真有一回") + body + p("，你会怎么办|这可能吗？|，该多好啊|，应该很开心吧|，你怎么想|，不就好了|，那该怎么办|，是不是就说得通了|，你信不信|，那得多巧|，你觉得呢|，会发生什么"),
        p("这叫做|故事里的那个人说|老师念的是|并不是|他写来的是|我读读原文|我来演这一段|请你演朋友|把|假如我说|如果我们说|麻烦把|他补了一句|我没说过|说句假话，|模仿他说话，") + "“" + body + "”" + p("，可以吗|，听着自然不|这句话|翻译出来|改一个字|整理成一段对白|。|这句怎么样|，听懂了没"),
    ))
    return defer(phrase)


def patient(r):
    def p(s):
        return pick(r, s)
    day = r.choice((-1, -1, -1, 0, 0, 1, 1, 2, 2, 3, r.randint(4, 31)))
    period = r.choice((0, 1, 1, 2, 2, 3, 4, 4, 5))
    weather = r.randrange(1, 9) if r.random() < 0.84 else 0
    date = clock(r, day, 0)
    time = r.choice((PERIODS[period], clock(r, -1, period)))
    climate = r.choice(SKY[weather]) if weather else ""
    who, where, dish = (spelling(r, field) for field in WORDS[:3])
    company = p("跟|和|跟|陪|同|叫上|约上|约了|和|与|拉着") + who + p("||||||一同|一起|一块儿|碰了面")
    venue = p("在|在|在|去|去到|到|跑到|去了|走到|到了|在") + where
    order = p("吃了|吃的|吃过|吃的就是|吃的是|吃了一碗|尝了|品尝了|点的是|要了|要的是|点了|点了|点了份|吃的是|买了份|点了一份|吃了份|吃了块|吃的那样叫|吃的这道是|吃了一个|点过|喝了|吃的是|选的是") + dish
    if r.random() < 0.77:
        event = r.choice((company + venue + order, venue + company + order, company + venue + order,
                          company + venue + p("，|吃饭，|碰面，|见了面，|，一起|坐了会儿，|吃饭，自己|坐下，|，然后") + order,
                          company + order + p("，就在|，那时在|，是在|，去的是|，约在") + where))
    else:
        event = r.choice((company + order, venue + order, company + venue + spelling(r, "activity"),
                          venue + company + spelling(r, "activity"), venue + spelling(r, "activity")))
    if r.random() < 0.16:
        event += p("，心情|，感觉挺|，我心里有点|，心情特别|，当时很|，心里觉得很|，那会儿有点") + spelling(r, "feeling")
    me = p("我|我|我||我|我自己|我本人|")
    first = p("|||||我记得|打个岔，|顺手记一下，|说起来，|事情是这样，|话说|忽然想到，|对，|和你说一下，|分享一件小事，|还有一件事，")
    if weather:
        air = p("|||天气|外头|外边|天儿|外面|那会儿|当时|那会|那时|当天|那一阵儿|外面正|那天|外边还|外面一直|路上|刚好|恰好|出门时|出门的时候") + climate
        body = r.choice((
            date + air + p("，|。|，到了|，到|，等到|，那天|，就在") + time + me + event,
            date + air + "，" + me + time + event,
            date + "，" + air + p("。|，|，等到|。到了") + time + me + event,
            date + time + me + event + p("，|，|。|。当时|，当时|，|，后来") + air,
            me + date + time + event + p("，|，|。|。当时|，当时|，|，后来") + air,
            me + date + time + event + "，" + air,
            date + time + air + p("，|，于是|。") + me + event,
            air + "，" + date + time + me + event,
        ))
    else:
        body = r.choice((me + date + time + event, date + time + me + event))
    line = first + body + p("|||。|。|！|呢|来着|嘛|啊|啦")
    if r.random() < 0.35:
        return scoped(r, line)
    return encode(line, "record", day=day, period=period, weather=weather)


def revision(r):
    def p(s):
        return pick(r, s)
    # Retain original supervision for corrections and its interleaved scope foils.
    text, (k, old), seq = amendment(r)
    if not k:
        return defer(text)
    field = FIELDS[k]
    entity = WORDS.index(field)
    tags = [len(TAGS) if i == 1 else entity + 1 if i == 2 else 0 for i in seq]
    flags = [int(ki == entity) for ki in range(len(WORDS))] + [old]
    if r.random() < 0.29:
        if r.random() < 0.55:
            return scoped(r, text)
        return defer(p("我上周有一次也|去年的事，|我刚才说的是更早的那回，|我朋友说|他表示|我哥说他|你以为|去年那次|前个月的那回，|这不是这次，是前几天的。|说个不相关的事，|上个月提到的那件事，|我说的是之前另一天，|和上一条无关的那个，|小陈说她|旁边有人说他|朋友之前讲过|我不敢肯定是不是|我不觉得|我也不确定是否|另外那顿饭，|还记得去年的事情吗，") + text)
    return text, (4, 0, 0, 0, 0, *flags), tags


def query(r):
    def p(s):
        return pick(r, s)
    person, place, dish, act, emotion = (spelling(r, k) for k in WORDS)
    target = r.choice(("food", "food", "food", "feeling", "feeling", "feeling", "activity", "place", "person"))
    usual = r.random() < 0.22 and target in ("food", "place", "person")
    day = -1 if usual else r.choice((-1, -1, -1, 0, 1, 1, 2, 3, r.randint(4, 31)))
    slot = r.choice((0, 0, 0, 1, 2, 3, 4, 5))
    time = clock(r, day, slot)
    who = p("和|跟|同|陪|与|约了|见了|碰见") + person + p("||||一块儿|一起|一同|碰头|见面")
    where = p("在|去了|去|到|去过|到了") + place
    companion = p("我跟|我和|和|跟") + person + p("吃饭|碰面|一道吃饭|一起去|见到面|出去|约饭|约着见面")
    link = p("|那次|那回|的时候|那一回|那一趟|那一顿|那会儿|那会|那一天|时|那阵子")
    adverb = p("每回|经常|一般会|通常会|大多数时候|多半|往往会|平常都|平日里|总爱|每次都|通常|平时|平时会|大多时候会") if usual else ""
    topic = {
        "food": (who, where, who + where, where + who, companion, person + "和我见面", place + "吃饭"),
        "activity": (who, where, where + who, who + where),
        "place": (who, who + "吃" + dish, "吃" + dish, who + act, act),
        "person": (where, where + "吃" + dish, act, "吃" + dish, where + act),
        "feeling": (where + act, who + act, who, where, who + where + act, act, where + "吃" + dish),
    }
    focus = r.choice(topic[target])
    question = p({
        "food": "吃的东西叫什么|点的是啥|吃的是啥|吃的是哪样|吃的那碗是什么|吃些什么|吃的是个啥|吃啥呀|吃的什么东西|点的是哪道|点了个啥|选了什么吃的|吃啥|吃的啥|点的哪一样|自己吃了啥|点什么|自己那份是什么|吃了什么来着|吃的是哪种|吃什么来着|点什么菜",
        "activity": "做过啥|去干嘛了|在忙啥|做的事是什么|做了点啥|干了什么事|在干什么|忙了什么|一起去做什么了",
        "place": "去哪里了|在哪儿|去了哪家|去的地方叫啥|去的什么地方|地点是哪里|是在哪个地方|我们去了哪儿|约在哪",
        "person": "和谁一块儿|同伴是谁|是谁陪我的|和哪位去的|跟谁一起|一起去的是哪位|跟谁去的|跟谁吃的|见的谁|边上还有谁|和谁一起来着",
        "feeling": "当时什么感受|心情怎么样|心情是怎样的|心里感觉如何|当时情绪怎样|心里什么感觉|我是什么心情|是什么感受|当时感觉怎么样|心情咋样|情绪如何|是什么感觉|我心情好吗|感觉怎么样啊|是啥心情",
    }[target])
    opening = p("||||顺便问下，|仔细想想，|你还记不记得|你能想起|你记不记得|回忆下，|所以说|问个事，|我其实想知道，|你还能想起来吗，|让我想想，|就那次，|那|那我再问一句，")
    if not usual and day >= 0 and r.random() < 0.29:
        opening = p("不管平时，问的是|不是平常，单问|不说我一般吃啥了，我问的是|先不管通常怎样，|没问我平时的情况，问的是|别想之前几次了，就说|不说平时，就问")
    line = opening + r.choice(("我" + time + focus, time + "我" + focus, time + focus)) + link
    line += p("||，|，我|，又|，我自己|，那时候|，你说我|，我当时") + adverb + question + p("？||?|啊|来着|来着？|呀|呢|呀？")
    if r.random() < 0.13:
        return scoped(r, line)
    return encode(line, "habit" if usual else "query", target, day, slot)


def sample(r):
    fate = r.random()
    if fate < 0.32:
        text, (action, target, day, period, climate, *mask), tags = historical(r)
        return text, (action, ASK.index(TARGETS[target]), day, period, climate, *mask, 0), tags
    if fate < 0.60:
        return patient(r)
    if fate < 0.82:
        return revision(r)
    return query(r)
