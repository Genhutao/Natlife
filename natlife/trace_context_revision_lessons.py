"""Synthetic correction transfer. Changed referents, reversals, degree and speaker scope."""

from .occasion_lessons import pick
from .trace_context_repair import FIELDS
from .trace_context_repair_lessons import sample as original
from .trace_context_repair_lessons import value


def sample(r):
    if r.random() < 0.46:
        return original(r)

    def p(inputs):
        return pick(r, inputs)

    field = r.choice(FIELDS[1:])

    def operand():
        core = value(r, field)
        if field == "feeling":
            return (
                p(
                    "||||挺|有点|略感|格外|比较|特别|特别地|有些|十分|稍微|相当|隐隐有点|很|相当的|不太|颇为"
                )
                + core
            )
        if field == "food" and r.random() < 0.65:
            return (
                p(
                    "青豆|桂圆|蜜桃|萝卜|八角|花生|杏仁|桂花|梅子|酸菜|鲜虾|辣子|香叶|咸肉|油泼|龙眼|莲子|木瓜|红糖|素|奶油|芝麻|五香|豆沙|春笋|玉米|芋头|干果|虾仁"
                )
                + core
            )
        return core

    new, old = operand(), operand()
    while old == new:
        old = operand()
    subject = p(
        {
            "person": "我说的朋友|我见到的那位|陪我的人|和我碰头的|同行的|同去的|陪我过去的朋友|和我一起的那个|当时身边那人|我那位同伴|我同桌那位|我说的那一位|跟我同行的人",
            "place": "当天到的地方|店铺名|见面的店|约的地点|我去的地方|去的那间铺子|那家店的名字|餐厅的名字|楼下那家|当时去的那家店|我说的店名|去了的地方|目的地|那个路口",
            "food": "我的那一份|我那份饭|我的主食|那份饭|我点的那道|我自己点的|端给我的|我那一碗|我那碗东西|我的那道菜|那份小吃|我的饭|我实际吃的|我那份|我吃的|我的那份|我那一份",
            "feeling": "我的情绪|我那阵的情绪|我的感觉|当时我的心情|我的感受|我当时的状态|我那时候的感觉|我的真实感受|那时我的心情|我的情绪反应|我当时心里|我那时的心境",
        }[field]
    )
    begin = p(
        "|||啊呀，|等下啊，|稍等下，|唉，|哎等等，|嗯？|对了啊，|先等下，|噢，|抱歉，|哦不，|哎哟，|不好意思，|等等啊，"
    )
    marker = p(
        "前面那句有误|我上条有个地方不准|刚才不准确|我那句话有问题|上面那个有点问题|上一句有错|刚提的有点不对|我刚刚没讲准|我没形容准确|之前表述不当|刚才那条不对|上一条有处错误|上句话有点偏差|刚才报反了|搞反啦|弄错啦|讲岔啦|写反了|说反了|填反了|记岔啦|我错了|我记串了|我要改一下|更正下|修正下|改一下|改个地方|前面记反了|我说错了|刚才说错了"
    )
    connector = p("，|。|，| |：|……|啊，|了，|，其实|，重来，")
    link = p("其实是|就是|应该是|实际是|其实叫|得是|该是|实际上是|才是|真的叫|是|是|叫|应当是")
    tail = p("||。|才对。|。|呀。|！|，我刚刚记反了。|，刚才说错了。|才是。|，抱歉啊。")
    neg = p("并不是|可不是|不是|不是|不叫|并非|并不叫")
    after = "《" + new + "》"
    prior = "≪" + old + "≫"
    form = r.choice(
        (
            subject + link + after,
            subject + link + after,
            subject
            + neg
            + prior
            + p("，是|，是|，应当是|，实际上是|，而是|，其实叫|，真正是|，应该是")
            + after,
            subject + link + after + p("，不是|，不是|，不叫|，并非|，并不叫") + prior,
            subject
            + link
            + after
            + p(
                "，刚才误报成|，我记成了|，我上句说成了|才对，前面写成|，前面报成了|才对，我说成了|，上条讲成了|，上面我错写成|，我刚刚填成|，刚才写成了|才对，刚才误写为|，我错说成"
            )
            + prior,
            subject
            + p("错写成了|报成了|刚说成了|刚才写成了|我报成了")
            + prior
            + p("，其实是|，应该是|，是|，正确的是")
            + after,
        )
    )
    text = begin + marker + connector + form + tail
    if r.random() < 0.42:
        other = p(
            "她|他|我家那位|小崔|同学|咱们同事|阿泰|故事主人公|李老师|我哥|你|你们|小李|那个人"
        )
        wrapped = r.choice(
            (
                p(
                    "故事里有人说|下面是台词|我只是在模仿|请把这段话重写一遍|你听过这句话吗|用这句造个句子|我写的例子是|我在念稿|演戏的时候说|台本上有句|随口举个例子|如果我说|比如我来一句|你只需要翻译|请转述"
                )
                + text,
                text
                + p(
                    " 我是举个例子。|我在照本宣科念台词。| 帮我译成法语。| 这只是剧中对白。| 这是书上的原句。| 这句自然吗？| 这个句子可以怎么改？| 你能读一遍吗？| 这个说法有道理吗？| 你别照这个改。| 我没确认过。| 但我不能确定。| 是不是啊？| 你觉得可信吗？| 还是先别改了。"
                ),
                other
                + p(
                    "曾经提过|刚刚表示|在场时说|模仿我的语气说|告诉过我|原话是|之前讲|说她自己|的意思是"
                )
                + text,
                begin
                + marker
                + connector
                + p(
                    "我也不清楚|说不准|我拿不准|我不确认|我不敢确定|我不觉得|从没说过|别写成|我没说过|并不能说明|不是说|难不成|也许|是真的吗，"
                )
                + form
                + tail,
                p(
                    "上一回我其实没说错，问的是上个月那次。|其他人的事，|说的是他自己的那次，|想起去年有次|说到另一天，|另一顿饭的事。|我说的不是刚才那次。"
                )
                + text,
            )
        )
        plain = wrapped.translate(str.maketrans("", "", "《》≪≫"))
        return plain, (0, 0), [0] * len(plain)
    tags = []
    mode = 0
    markers = {"《": 2, "》": 0, "≪": 1, "≫": 0}
    for ch in text:
        if ch in markers:
            mode = markers[ch]
        else:
            tags.append(mode)
    plain = text.translate(str.maketrans("", "", "《》≪≫"))
    assert len(plain) == len(tags) and 2 in tags
    return plain, (FIELDS.index(field), int(1 in tags)), tags
