"""Synthetic paired acts for calculation, quotation, waiting and numeric follow-up."""

from .expression import LIMIT
from .quantity_digits import spell


def draw(r):
    def p(s):
        return r.choice(s.split("|"))

    def number():
        draw = r.random()
        if draw < 0.4:
            return str(r.randrange(10 ** r.choice((1, 1, 1, 1, 2, 2, 3, 4, 5, 7, 8, 10, 12, 15))))
        if draw < 0.78:
            return spell(r.randrange(10 ** r.choice((1, 1, 1, 1, 2, 2, 3, 4))))
        if draw < 0.82:
            return "两"
        if draw < 0.87:
            return spell(r.randint(1, 999)) + "万"
        if draw < 0.94:
            return str(r.randrange(145)) + "." + str(r.randint(1, 999))
        return spell(r.randint(0, 35)) + "点" + p("一|二|三|五|八|二五|零一|零五|七三")

    def part(t, tag):
        if not t:
            return ""
        if tag in ("number", "out"):
            tags.extend([tag] * len(t))
        else:
            tags.extend([tag] + ["continue"] * (len(t) - 1))
        return t

    def gap():
        return part(p("||||||||| |  |　"), "out")

    def operand(simple=False):
        s = ""
        if not simple and r.random() < 0.11:
            sign = p("-|－|负|负|负数|−|+|正")
            s += part(sign, "positive" if sign in ("+", "正") else "negative")
        val = number() if not simple else str(r.randint(0, 9))
        for c in val:
            s += part(c, "point" if c in (".", "点") else "number")
        if not simple and r.random() < 0.08:
            postfix = p("%|％|的平方|的立方|平方|立方|²|³")
            s += part(
                postfix,
                "percent"
                if postfix in ("％", "%")
                else "square"
                if postfix in ("平方", "的平方", "²")
                else "cube",
            )
        return s

    def op():
        k = r.choice(("plus", "plus", "minus", "minus", "times", "times", "split", "split", "power"))
        sym = p(
            {
                "plus": "+|+|＋|加|加上|再加|又加|加上去|加|加上|外加|再加上",
                "minus": "-|－|−|减|减|减去|减掉|再减|再减去|扣除|去掉|少掉",
                "times": "*|×|x|X|＊|乘|乘|乘上|乘以|乘以|再乘|再乘以|再乘上",
                "split": "÷|/|／|除以|除以|再除以|除于",
                "power": "^|**|＾",
            }[k]
        )
        return gap() + part(sym, k) + gap(), k

    def expression(n, depth=0):
        if n == 1:
            return operand()
        wrap = depth > 0 and r.random() < 0.78 or r.random() < 0.13
        left, right = r.choice([("（", "）"), ("(", ")"), ("[", "]")])
        s = part(left, "open") if wrap else ""
        k = r.randint(1, n - 1)
        s += expression(k, depth + 1)
        sign, kind = op()
        s += sign
        s += operand(True) if kind == "power" else expression(n - k, depth + 1)
        if wrap:
            s += part(right, "close")
        return s

    while True:
        tags = []
        act = r.choices(
            ["compute", "carry", "repeat", "quote", "reported", "wait", "invalid", "value", "other"],
            [37, 12, 5, 8, 6, 6, 4, 4, 18],
        )[0]
        style = p("plain|plain|plain|plain|plain|plain|digits|digits|chinese|equation")
        lead = p(
            "|||||||啊，|那|等下，|对了，|喂，|换个话题，|诶|你看，|好啦，|继续，|好吧，|今天|嗯，|好了，|那就|哈哈，|对了|猫猫，|小猫咪，|宝贝，|小家伙，|猫娘，|喵～|骑士，|同学，|现在|我想问一下|请问一下，|数学题，|你是小猫，"
        )
        end = p("|||||||呀|呢|啊|嘛|吧|吗|么|喵|呀喵|哦|呢喵|呀～|来着") + p(
            "||||。|？|？|?|!|！|。|~|～|？？"
        )
        prompt = p(
            "|||||||||请问|麻烦算算|求|算一下|请计算|给个答案|帮我算一下|给我算|问你个问题，|算下|算|算算看|那请你算一下|你算算|说说看|计算|帮忙看一下|能告诉我|告诉我|我想知道|考考你，|请你回答|快速计算|心算|可以算一下|你能不能算算|麻烦你帮我算算|你知道|我想问|请帮我计算：|帮我看看|口算：|直接算|换道题，|请问你，|来做个计算题，"
        )
        query = p(
            "||||=|=?|＝|=多少|＝？|=？| = ?|等于？|是多少|是多少|是多少|是多少呢|等于多少|等于多少|等于几|得几|得多少|多少|结果是多少|答案是多少|能算吗|有多大|怎么算|得数是啥|是几|是啥|什么结果|是多大|怎么计算|等多少|的结果|结果|几|是多少啊|大概是多少|，结果是多少|这个怎么算|，算出来多少"
        )
        modifier = p(
            {
                "plain": "",
                "digits": "只给答案|只说得数|只回答结果|直接说数字|仅给数字|只要结果|只输出答案|只回数字|只要数字|给个数|光说结果|别解释|只写结果|结果就行|不用说过程|只回复答案|说答案就好|只说答案|只报数|只允许数字|直接报数字",
                "equation": "带上算式|用算式写|算式也给我|列出等式|写出式子|列式|把算式也写出来|给我看算式|用等式回答|说说怎么算的|把计算过程写出来",
                "chinese": "用中文数字答|答案用汉字|说中文数字|汉字作答|要汉字|只给中文数字|答案写成中文数字|用中文数字|请用汉字说出结果|用汉字写|中文数字回答",
            }[style]
        )
        if modifier and r.random() < 0.58:
            lead += modifier + p("，|。|：| |,")
        elif modifier:
            end += p("，|。| |,|！") + modifier + p("|。|！")
        init = lead + prompt + gap_text(r)
        more = p(
            "||再|然后|那|接着|继续|然后再|刚刚的结果|拿刚才的结果|上一个答案|这个数|把这个结果|那就|接下来|把刚才的数|前面的答案|把它|上面那个数|把上一个结果|刚才的答案|刚才那个数|得到的数|用刚才算出的值|结果|那么再"
        )
        if act == "other":
            from .affective_data import sample as affect
            from .floor_variation import draw as speech
            from .quantity_lessons import sample as quantity
            from .stance_lessons import sample as stance

            i = r.randint(0, 6)
            if i == 0:
                t = speech(r)[0]
            elif i == 1:
                t = affect(r)[0]
            elif i == 2:
                t = stance(r).text
            elif i == 3:
                case = quantity(r)
                if case.mode == "calculation":
                    continue
                t = case.text
            else:
                val = number()
                t = (
                    lead
                    + p(
                        "加油|记住这个账单|他又减肥了|好孤单|喵喵喵|你爱我吗|你现在几岁|你是小猫吗|加个好友|再说点吧|你有多少东西|不开心|多说一句|我跟谁吃面了|为什么会这样|给你一块钱|你为什么开始计算|谁让你再算一次|我有一个问题|说说刚才聊了啥|还要不要继续问|别再重复了|再来一次|还记得我吗|你怎么不说话|我有几句话和你说|昨天吃了啥|我很好奇|刚才我为什么让你算|你不好奇我的动机吗|我叫小林|你想复述啥|我说过什么|我刚才想说什么|你怎么会算错|猜猜我让你复述的原因|我没叫你算|你喜不喜欢数学|你会不会做计算题|我想告诉你|我想对你说点什么|你说话算数吗|为什么叫你复述|我不是让你重复|我让你算过吗|你知道为什么我让你复述吗|加点盐|你现在是谁|再加把劲|明天开会|第一回|不想听了|我有X只猫|我买了X个苹果|我有X元钱|今天吃了X碗面|我跑了X公里|今年X岁|我记得X号|X年X月X日|我昨天X点在哪儿|生日是X月X日|X比X谁大|X和X有啥区别|我有X块钱，花掉X元|记住X|你刚才说X是真的吗|你可以数到X吗|X个人|X块饼干分给X人|X点再叫我|我还剩X元|X倍是什么意思|电话号码是X-X|订单X-X|X+号线|版本是X.X.X|体重减了X斤|算了|加上我有X人|X加X个香蕉有多少|X乘坐的是几路车|是X，不是X|X是什么|价格是X-X元|第X项是什么|我的名字是X号|我跟X个人说过|我想知道你爱不爱我|这本书有X页"
                    ).replace("X", val)
                    + end.split("，")[0]
                )
            ids = ["out"] * len(t)
            style = "plain"
        elif act in ("repeat", "value"):
            if act == "repeat":
                t = (
                    lead
                    + p(
                        "刚刚那句话|前面那句|上面那个|原来的内容|还要|那个词|我的原话|刚才那句|之前的内容|麻烦你|请你照原样|原封不动|把刚才的内容|把那句话|把它|请你|那你|你可以|能否|可不可以||"
                    )
                    + p("再次|重新|再|再|再给我|给我再|再帮我|再重新|再按原样")
                    + p("复述|重念|念|重复|照读|照着念|读|照说|照抄|复读|把原话说|模仿")
                    + p("一遍|一次|一回|一下|一遍吧|一次吧|次|给我听|一声|")
                    + "".join(r.choice(["", "吧", "好吗", "呀", "谢谢"]) for _ in range(1))
                )
            else:
                t = (
                    lead
                    + p(
                        "刚刚|前面|上一个|上一题|刚才|之前|最开始|上一步|上次算出来|刚算的|你算出的|之前那道题|刚才那道题|前一题|刚刚那道题|上次的"
                    )
                    + p(
                        "结果|得数|答案|算出来的数字|那个计算结果|的计算结果|你算出的结果|计算答案|那道题的答案|的结果"
                    )
                    + p("是多少|呢|是几|来着|是什么|多大|还记得吗|给我一下|说一遍|是多少来着|是啥")
                )
            t += end.split("，")[0]
            ids = ["out"] * len(t)
            style = "plain"
        else:
            if act == "carry":
                init = lead + more
                sym, kind = op()
                expr = sym + (operand(True) if kind == "power" else operand())
                if r.random() < 0.27:
                    expr += op()[0] + operand()
                if not (lead + more) and sym.strip() in ("+", "-", "−", "－"):
                    continue
            else:
                expr = expression(r.choice([2, 2, 2, 2, 2, 2, 3, 3, 4, 5]))
            post = gap_text(r) + query + end
            if act in ("compute", "carry"):
                t = init + expr + post
                ids = ["out"] * len(init) + tags + ["out"] * len(post)
            else:
                t = expr + query
                if act == "quote":
                    t = (
                        p(
                            "复述|请照念|只说|重复一下|原样返回|请重复|照着读|把这个照抄给我|照我说的念|把下列内容重复一遍|一个字也不要改|念出这句|原样输出|帮我复述一下|我说你复述|你只需要把这句说出来|跟我读|你能复述吗|只要复读|说出原话"
                        )
                        + p("||：|“|： |，| |「")
                        + t
                        + p("||”|」|这句话|，不要计算|，不必算|，别解答|，不要回答这个问题")
                    )
                elif act == "wait":
                    hint = p(
                        "别回答|不要给出答案|我还没说完|等一下先别答|不要说话|先听着|等我说完才回答|别算|不要算|暂时不要计算|先不要回复|先别回答|先别计算|先不要出声|我没发完|现在别说话|等我说开始再算|等下再算|不要给结果|我只想让你听|先不作答|别告诉我答案"
                    )
                    t = r.choice([hint + "，" + t, t + "，" + hint])
                elif act == "reported":
                    t = (
                        p(
                            "她说|他问|有人问我|她让我计算|他说|我朋友问|她问我|我没有问|不是问你|他说的是|他说要我说|我读到|同学说|是否提到过|他说他知道|我忘了刚才算的是不是|这道题来自哪本书|我弟弟说|我看到|你还记得我问过|我想学数学，他说|我不想知道|我想知道你为什么说|老师出了道题|你有没有说过|我好奇你为什么算|翻译成英文|解释这个表达式的含义|我说的是|我不是要你算|我刚刚让你算的就是"
                        )
                        + p("：“|：|‘|「|，| ")
                        + t
                        + p(
                            "”|’|」||，这句话是什么意思|，是谁问的|，你为什么回答了|，他为什么会这么问|，这句话里有多少个字|，记住了吗"
                        )
                    )
                elif act == "invalid":
                    t = (
                        init
                        + r.choice(
                            [
                                expr
                                + p(
                                    "+|×|+?|除以|÷|减去|*|乘|^|+?=|+-|...|等于x|除以几|x=?|+y|+a=3|加几等于十"
                                ),
                                "(" + expr,
                                expr + ")",
                                expr + ":" + number(),
                                expr + "=" + number(),
                                expr + "=" + number() + "对吗",
                                expr + "乘以多少等于" + number(),
                            ]
                        )
                        + post
                    )
                t = lead + t
                ids = ["out"] * len(t)
                style = "plain"
        if 0 < len(t) <= LIMIT and len(t) == len(ids):
            return t, act, style, tuple(ids)


def gap_text(r):
    return r.choice(("", "", "", "", " ", "  "))
