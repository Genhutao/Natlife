"""Second curriculum. Extend syntactic variety without importing any benchmark or personal records."""

from .quantity_digits import spell
from .quantity_lessons import (
    CHARS,
    CONSTRAINTS,
    ENDINGS,
    INVENTORY,
    MINUS,
    PEOPLE,
    PLACES,
    PLUS,
    QUESTION,
    START,
    STATUS,
    choose,
    construct,
    sample,
)


def broader(r):
    if r.random() < 0.50:
        return sample(r)

    def pick(text):
        return choose(r, text)

    def name():
        return (
            r.choice(PEOPLE)
            if r.random() < 0.45
            else "".join(r.choices(CHARS, k=r.choice((2, 2, 3, 4))))
        )

    def number():
        x = r.randrange(1, r.choice([13, 45, 800, 1328]))
        return str(x) if r.random() < 0.60 else spell(x)

    owner, other = name(), name()
    if owner == other:
        return broader(r)
    unit, *items = r.choice(INVENTORY).split()
    item = r.choice(items) if r.random() < 0.65 else "".join(r.choices(CHARS, k=r.randint(1, 5)))
    a, b = number(), number()
    v = {"a": a, "b": b, "item": item, "unit": unit, "owner": owner, "other": other}
    A, B, I, U, O, T, K = [(k,) for k in ("a", "b", "item", "unit", "owner", "other", "note")]
    prefix = pick(
        START + "|重新讲一遍。|对，开始。|再来个小事。|换一个，|别忙，|刚想起来。|等一下，|另外，"
    )
    sep = pick("，|，|。|。|、| |；|,")
    stop = pick("。|||。|！|呀")
    form = r.choice(("digits", "digits", "digits", "normal", "chinese", "equation"))
    end = pick("？|？|?|呢？|。||啊")
    if form != "normal":
        suffix = {
            "digits": "直接给我结果|写最后的结果|只输出一个数|写个数字就好|只需数字|报出得数就行|仅给我结果|报数|用阿拉伯数字写结果|仅说数字|只说最后的数字|直接说结果|别写单位|用数字作答|返回整数",
            "chinese": "只输出中文数词|给汉字数字|用中文数值表示",
            "equation": "要算式|列出式子给我|给我完整等式|用算式回答",
        }[form]
        end += pick("，|| |") + pick(ENDINGS[form] + "|" + suffix + "|" + suffix) + stop

    def question():
        return (
            pick("总会|算一算|后来|此时|那就|还能|这样|现在|到这时||")
            + pick(QUESTION).format(u=unit, n=pick("有多少|剩几" + unit + "|还剩多少"))
            + end
        )

    def finish(parts, op, m="event", f=form):
        row = construct(parts, v, op, m, f)
        return row if len(row.text) <= 86 else broader(r)

    part = r.randrange(10)
    if part == 0:
        # Some count-like turns bind no persistent event.
        body = (
            pick(
                "我买好A件行李想让你提点建议|生日那天我买了A件礼物，你觉得惊喜吗|我一共准备了A本书，读哪本好|你可不可以推荐A本书呀|我刚交了A个朋友，很高兴|我准备跟A个同学出去走走|我想做个手工，有什么建议|他有A个妹妹，怎么翻译|昨天我开了A场会，脑袋疼|你会写个程序吗|你能想出一个不同的办法吗|你愿意陪我去一天吗|先给我A个建议|你还欠我一个道歉|我想去散步，走路方便吗|你能陪我几天|你有几种想法呢|怎么让大家都记得我|我B岁的时候搬到了另一个地方|我要做一份晚餐，给点意见|你上次建议我带什么东西|你猜我明天会收到几个礼物|我买了A件衣服去拍照感觉不错|我有A场考试要准备|我有A件事，想慢慢说|你还知道我有多少心事吗|下周我有几个安排|一个人真的很累|要么陪我去哪儿吧|我得拿上一个书包出门|我刚才都讲了什么|我今天要走A公里，帮我规划一下|请把A个小朋友的故事讲完|听到这句话，我整整哭了A分钟|今天是几号了|你能解释为什么吗|我们周末能出去吃饭吗|周六要出门，想个快一点的方案|我刚才说的第一句话是什么|今天我就学了A小时英语，焦虑"
            )
            .replace("A", a)
            .replace("B", b)
        )
        return finish([prefix, body, stop], "none", "event", "normal")
    if part == 1:
        candidates = (
            CONSTRAINTS
            + "|脚疼|车满了|钱不够|路偏远|店关门了|怕冷|风挺急|没灯|怕被晒|不认识路|时间短|我得看店|雨很大|会打滑|书太沉|很烫手|电梯坏了|有小孩|家人晕车|船太晃|天太黑|堵车|门太窄|我得拎东西|没水|这里不好打车|坡有点高|外面挺闷|得带伞|台阶有点陡|我怕坐飞机|都没开门|他太小|我晚上要上课"
        )
        v["note"] = pick(candidates) + pick("，|，|，而且|，还|，也|；|，") + pick(candidates)
        quote = pick(
            "你说「"
            + pick(
                "要走路|先买个本子|再看看|我来试试|晚上坐公交|休息一会|吃点东西|你可以打车过去|先放起来|换成玻璃杯|抓紧走吧|我们早点走|提前半小时出门|你是怎么想的？"
            )
            + "」。|先前你问「"
            + owner
            + "呢？」。||"
        )
        return finish(
            [
                prefix,
                quote,
                pick("可|不过|但现在|可是|但困难在于|难处就是|问题是|可惜|但是|偏偏|可我觉得"),
                K,
                pick(
                    "。那你有什么主意？|，可以调整下吗？|。这要怎么处理？|。怎么好呢？|。这个怎么办呀？|，你会怎么安排？|。如何解决？|，那就行不通了吧？|。能换个方法不？|，这得想个办法。|。"
                ),
            ],
            "note",
            "event",
            "normal",
        )
    if part == 2:
        body = [
            prefix,
            O,
            pick("本来有|有|现有|拿到了|存着|买了|最初有|原本有"),
            A,
            U,
            I,
            sep,
            pick("后来|接下来|后面|一会儿|之后|又|半路上|就在刚才|不过后来|却|后来又|结果|"),
            pick(
                "弄掉了|送走了|拿出去|递出去|借给别人|多了一点儿，有|丢了|卖给同事|吃了|分给朋友|没了|消耗了|交出|捐了|送出去|卖出去|放进去|放走|用掉|加上|买来|扔掉|拿了|发出|不小心弄坏|喝了|摔碎了|拿走|收进来"
            ),
            pick(
                "一点|一部分|一些|几个|几"
                + unit
                + "|一些"
                + item
                + "|一些但没仔细数|若干|好几"
                + unit
                + "|一小部分|好些"
            ),
            sep,
            question(),
        ]
        return finish(body, "unknown")
    if part == 3:
        stem = pick("又|后来又|刚刚|转身|还|随后|又一次|刚才|现在||")
        action = pick(
            "还给|转送给|移交给|交还给|拿给|分发给|借给|退给|赠给|划给|卖给了|传给|交给了|分给|留给|托付给|转给|发给|转给了|寄给|让给|交付给|捐给|拨给了|转手给|赠送给|给"
        )
        return finish(
            [prefix, O, stem + action, T, A, U, pick("||") if r.random() < 0.25 else I, stop],
            "send",
            "event",
            "store",
        )
    if part == 4:
        inventory = r.choice(
            [
                O,
                r.choice(PLACES),
                pick(
                    "凳子下|教室中|货柜上|篮筐内|盒子上|木桌旁|凳子上面|桌子上面|门旁|桌边上|书房里|橱窗旁|后院里|家里|花园里|箱子底下|手边"
                ),
            ]
        )
        first = pick(
            STATUS
            + "|最早有|起先我有|原先有|现在放着|原有|开始有|原来放了|原先收到|先买来|先拿到|凑了|先抱来|拿到手|备好了|收到了|先买了|买到|放着|购买了|拿到|提来|带了|买了|存入|新收了"
        )
        op = r.choice(("plus", "minus"))
        action = pick(
            PLUS
            + "|又捡到|再买入|又带回|又增加|多出来|塞进|买进|填入|补上|别人又送来|赢得|又领到|又收了|多买|又得到了|还领了|存进去|又收藏了|再收到"
            if op == "plus"
            else MINUS
            + "|卖掉了|已经使用了|借出了|捐出|再分出去|捐给别人|不小心弄丢了|再拿出|赔了|用掉|送掉|丢了|取出了|又吃掉|跑了|退了|吃掉了|开封了|剩下的分出去|掉了|被别人拿去|扔了|又发出了|丢失了|坏了|喝掉"
        )
        return finish(
            [
                prefix,
                inventory,
                first,
                A,
                U,
                I,
                sep,
                pick("接着|后来|然后|之后|这时候|接下来|一会儿|随即|紧接着|今天|后来又|||") + action,
                B,
                unit,
                sep,
                question(),
            ],
            op,
        )
    if part == 5:
        op = r.choice(("plus", "minus"))
        tail = pick(
            "丢了|被人拿走|不见了|碎了|坏掉了|被送人|送掉了|卖掉了|送给别人|掉了|用掉了|被我吃掉了|给了朋友|拿去用了|跑掉了|找不到了|被用掉了|被吃掉了|给了同学|被卖了|被借走|打碎了|不小心坏了|被偷了|飞走了|给别人了|借出去了|被拿走了|卖出去了|拆了|走了|拿去送人了"
            if op == "minus"
            else "又添进来|再加上去|是新来的|补充进来|又放进去了|也放进来|送来了|新送到|从外面带进来|又运到了|加进去了|又进来了|刚买回来|新到了|刚到货|收进来|也加进来"
        )
        return finish(
            [
                prefix,
                r.choice([O, r.choice(PLACES)]),
                pick(STATUS),
                A,
                U,
                I,
                sep,
                pick("里面有|有|其中有|这时|后来|另有|过了一会有|接着有|还有|后来有|其中||"),
                B,
                unit,
                pick("||" + item + "|") + tail,
                sep,
                question(),
            ],
            op,
        )
    if part == 6:
        if r.random() < 0.5:
            return finish(
                [
                    prefix,
                    O,
                    pick(
                        "现在还有|还有|手里还剩|那里还存了|一共还剩|原先有|目前有|还剩下|有|手里有|那儿还有|正在拿的有"
                    ),
                    pick("几|多少"),
                    U,
                    end,
                ],
                "ask",
            )
        return finish(
            [
                prefix,
                pick(
                    "重新点了一遍，|更正，我刚才弄错了。|我重新数了，|我之前说错了，|不好意思记混了。|改一下数，|我又数过了，"
                ),
                I,
                pick(
                    "只剩|实际上是|共有|才有|刚好|只剩下|还剩|合起来有|就|现在共计|实际有|总共有|只有|一共是"
                ),
                A,
                U,
                stop,
            ],
            "set",
            "event",
            "store",
        )
    if part == 7:
        mode = r.choice(["event", "hypothesis"])
        op = r.choice(("plus", "minus"))
        cond = (
            pick("假如|如果我|万一|假设我|要是我|要不|假如现在|要是|如果")
            if mode == "hypothesis"
            else ""
        )
        return finish(
            [
                prefix,
                cond,
                pick("现在|随后|之后|当时|回头|再|又|然后|这会儿|刚刚|接着|后来又|"),
                pick(PLUS if op == "plus" else MINUS),
                A,
                U,
                sep,
                question(),
            ],
            op,
            mode,
        )
    if part == 8:
        owner = r.choice([O, r.choice(PLACES)])
        return finish(
            [
                prefix,
                owner,
                pick(
                    STATUS
                    + "|先买了|有了|手上有|手里还剩|原本就有|手中还有|手里有|买了|买回来|拿着|有|先有|刚买了|有|手头有|正拿着|买到了|这会儿有|带了|已经有|这里有"
                ),
                A,
                U,
                I,
                stop,
            ],
            "set",
            "event",
            "store",
        )
    return finish(
        [
            prefix,
            pick(
                "回忆一下|先回到上次说的事。|回到上一个方案，|先别说数字了，|回到上个话题里，|回头想想，|继续最早那个问题，|接着聊开始的事，|那|"
            ),
            pick(
                "我说过|咱们说过|你还记得我说过|前面提到过|我当时提到|我之前说|一开始我提了|我最初说的|刚才|原来|之前|当时我提了"
            ),
            pick(
                "什么麻烦|哪里难办|哪些麻烦|什么拦着我|有何不便|哪儿不合适|什么问题|哪些限制|哪些困难|什么难题|哪件事不好办|什么事不方便|什么难处|什么让我没法照做|有什么不妥|的困难是什么"
            ),
            pick("？|，你记得吗|了呢|来着|没？"),
        ],
        "recall",
        "event",
        "normal",
    )
