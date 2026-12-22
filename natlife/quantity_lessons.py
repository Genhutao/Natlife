"""Compositional quantity and context lessons. No audit conversations or logs are inputs."""

from typing import NamedTuple

from .quantity_digits import spell
from .quantity_net import FORMS, MODES, OPS, SLOTS

INVENTORY = (
    "个 桃子 草莓 贝壳 皮球 风筝 纸杯 闹铃 橘子 漂流瓶 布偶 茶包 饭盒 扳手",
    "颗 葡萄 松果 弹珠 糖果 珍珠 星星 钉子 纽扣",
    "枚 邮票 硬币 徽章 金币 印章 纪念币 图钉 别针 硬糖 奖章",
    "本 杂志 册子 课本 漫画 字典 小人书 画册 日记本 食谱",
    "张 照片 便签 明信片 扑克牌 门票 贴纸 海报 奖状 折扣券 图纸 标签",
    "支 粉笔 蜡烛 毛笔 钢笔 画笔 圆珠笔 温度计",
    "件 作品 卫衣 衣服 货物 玩具 装备 纪念品",
    "块 木头 零件 石头 蛋糕 饼干 肥皂 巧克力",
    "只 夹子 气球 鸭子 兔子 茶杯 纸鹤 鞋子 手套 碟子",
    "根 蜡烛 木棍 棉签 丝带 胡萝卜 香蕉 彩笔",
)
PLACES = [
    "窗台上",
    "柜子里",
    "书包内",
    "山坡上",
    "库房里",
    "我手里",
    "篮子里",
    "口袋里",
    "纸箱里",
    "盘子里",
    "那个袋子里",
    "这儿",
    "我这里",
    "小屋里",
    "墙角",
    "他的抽屉里",
    "货架上",
    "展柜里",
    "车厢里",
    "院子里",
    "竹篮里",
    "台面上",
    "花坛旁",
]
PLUS = "再装进|后面放入了|刚放进|后来加了|接着买来|又添上|又多了|新加了|再拿来|又找到了|朋友拿来了|多放|又放了|再放进去|又买了|又加上|追加|再补充|放上|又摆上|新摆进|加了|再添|再给我|又收到|再补了|加上|多了|涨了|新到|多摆了|再摆上|又放回去|还要再加|再送来|增加|增加了|补了"
MINUS = "再拿走|后来丢了|后来少了|取走了|其中拿去|送出去|拿掉|卖出|跑掉|取走|被拿走|减去|送人了|又减少|花掉|人家取了|用完了|少了|搬走|丢掉|刚消耗|给了别人|吃了|分走|坏了|扣除了|用掉了|撤掉|发出|送出|借走了|用去|减掉|又卖掉了|又送走了|不见了"
STATUS = "有|有|原本有|一开始有|原先摆着|最先放了|起初放有|我数到|合计有|总共是|总共有|放了|现在存着|堆着|眼下有|一开始放了|存了|摆了|还剩下|原来有|本来放着|现有|一共放着|备着|收着|算下来是|原来存了|目前有|一共是|共有|放着|有着|仅有"
PEOPLE = [
    "安岚",
    "少芳",
    "童童",
    "苏亮",
    "艾嘉",
    "大熊",
    "明江",
    "陈师傅",
    "小童",
    "李茜",
    "小航",
    "老吴",
    "悦悦",
    "静安",
    "香香",
    "陆伯伯",
    "任然",
    "君君",
    "虎子",
    "妈妈",
    "阿瑛",
    "小杰",
    "邻居",
    "苗苗",
    "老虎",
    "小丽",
    "我",
    "你",
    "姐姐",
    "哥哥",
    "大哥",
    "梅梅",
    "丁丁",
    "同桌",
    "校长",
    "那个男孩",
    "小黄",
    "小吴",
    "丽姐",
    "学姐",
    "小云",
]
CHARS = "云芷容梨末理秋和烟光路杉海风叶桥音琴图雨燕草羽新楼倩林周珍羽梨安木石墨红黄杏梦云白衣星阳夜雪蓝荔果古歌夏虹梨音声金岩火文晗岚飞松湘博紫绿花桃靛明"
START = "我想问问，|听我说，|算一笔账，|说个别的。|咱们算一下。|出个小题。|我考考你，|帮我看看。|说起来，|等等，|请记下，|对了！|你看看，|我重新数过了，|改口，|我弄错了。|再确认下，|再问一个，|不聊刚才的了，|换个话题，|好，咱们换一下。|对啦。|我确认过了，|还有一件事，|再来一道！||||||||||||||||"
QUESTION = "一共{n}|有几{u}|有多少{u}|共几{u}|合起来几{u}|现有多少|剩下多少|算起来多少|有多少了|最后{n}|总共{n}|加起来{n}|还剩几{u}|还剩下多少{u}|余下几{u}|总数为多少|一共有几个|总共有几{u}|现在合计{n}|合计多少|是几|结果是几|得多少|一共还有多少{u}|最后剩几{u}|最后余下几{u}|这下有几个|这会儿有几{u}|剩下几{u}|现在总共多少{u}|有多少{u}了"
ENDINGS = {
    "digits": "数字就行|只要数字答案|直接给个数|就答数字|直接打数字|不要字，数字就行|仅回答数字|回我一个数字|只用数字回答|请用阿拉伯数字|只输出数字|只报数字|直接给数|别解释，只回数字|只给结果|只要最后的数|请直接写出数字|用数字就好|阿拉伯数字即可|报数就好|只写阿拉伯数字",
    "chinese": "请用汉字写数字|大写不用，写中文数字|用中文数词|答案用中文数字就好|用汉字回答|不要阿拉伯数字，写成汉字|只写汉字|中文数字就好|用汉字报数|直接说中文数字",
    "equation": "写出算式|列式计算|给我个算式|算式和结果一起给|给我看等式|过程也写一下|请列出等式|写成数学算式|怎么算的|写出计算式|列一下式子|告诉我你怎么算的",
}
CONSTRAINTS = "我有点赶时间|要推婴儿车|今天下雨|我不会开车|手头只有二十块|附近很吵|爸妈不太方便走路|机器有些漏水|我没有备用电池|我得赶地铁|今天人特别多|我带着小朋友|要过两座桥|风大得很|我膝盖不舒服|只有晚上有空|公园离我家太远|没地方停车|背包不太能装|我有三件行李|背着个大包有点累|衣服洗了还没干|我没带口罩|没带水|连电梯都没有|还要带一只小狗|天黑得太快了|只有一个小背包|我不敢骑车|这边路不平|我不吃辣|我家没有锅|我没地方放|篮子破了|路上要很久|我不会说英文|孩子怕黑|时间还不确定|我晕车|隔壁在施工"
DISCARD = "你好啊|我一上台就紧张|重新来一次|不是这回事|不要回答|你现在能听懂了吗|我不觉得你说得对|你为什么这么说|昨日我一共跑了两圈|我好开心|我的电话号码里有A|第A章写了什么|现在是A点B分|明天下午A点见|给我讲A个故事|能扮演小猫吗|甲一共给我说了A句话|我早上吃了三个烧饼|我考了A分有点失落|我一共来过这里A次|A楼有什么店|A号是你生日吗|你今年几岁啦|你喜欢几只猫|我从没提过你的生日|明天是A月B号|我最喜欢数字A|你能打出数字B吗|我第一件事是去买面包|把小球放在花架上|我买个橘子有多少钱|我叫阿一|请写一个A字的故事|帮我翻译这段英文|我饿了，给我几个建议|我不需要你解释，先别给建议|你是谁|一加一是一个词吗|第一个是小白，第二个是老李|我打算去游泳，你有什么好主意|纸张现在在哪儿|我的钥匙放在哪儿|你能理解我的话吗|你喜欢什么|加油！|我想你了|你还知道我说过什么吗|我手疼|帮我复述一下我之前说的|我应该给他买什么|她说你来教我|我准备给妈妈送礼物|好，我说完了|先安静一下|那后来呢|算了|我原以为是你|他把A个东西放哪儿了|什么地方最方便|我家住在哪儿来着|以前这件事是什么时候|回到刚才的问题|你刚才不是还说B吗|对，我听着|小王去那边了|A+B是什么意思|告诉我你看到几个数字|它叫什么名字|你提到的那个地方在哪里|只回答能不能|我下次什么时候能去"


class Sample(NamedTuple):
    text: str
    op: str
    mode: str
    form: str
    spans: tuple

    def target(self):
        return OPS.index(self.op), MODES.index(self.mode), FORMS.index(self.form), self.spans


def choose(r, options):
    return r.choice(options.split("|"))


def construct(parts, v, op, mode, form):
    text = ""
    spans = {k: (0, 0) for k in SLOTS}
    for part in parts:
        if isinstance(part, tuple):
            key = part[0]
            val = v.get(key, "")
            if val:
                spans[key] = (len(text) + 1, len(text) + len(val))
                text += val
        else:
            text += part
    return Sample(text, op, mode, form, sum((spans[k] for k in SLOTS), ()))


def sample(r):
    def pick(s):
        return choose(r, s)

    def name():
        return r.choice(PEOPLE) if r.random() < 0.67 else "".join(r.choices(CHARS, k=r.randint(2, 4)))

    def num(x):
        if r.random() < 0.25 and x < 10000:
            return "两" if x == 2 and r.random() < 0.5 else spell(x)
        return str(x)

    unit, *words = r.choice(INVENTORY).split()
    item = r.choice(words) if r.random() < 0.66 else "".join(r.choices(CHARS, k=r.randint(1, 5)))
    owner, other = name(), name()
    if owner == other:
        return sample(r)
    ceiling = r.choice([12, 22, 34, 56, 97, 128, 1600, 9900, 34000])
    x, y = r.randint(1, ceiling), r.randint(1, ceiling)
    a, b = num(x), num(y)
    v = {"a": a, "b": b, "item": item, "unit": unit, "owner": owner, "other": other}
    A, B, I, U, O, T, K = [(k,) for k in ("a", "b", "item", "unit", "owner", "other", "note")]
    prefix = pick(START)
    stop = pick("。|！|。|||呀|。")
    p = r.random()
    form = r.choice(("digits", "digits", "normal", "normal", "normal", "equation", "chinese"))
    mode = "event"
    end = pick("？|?|？|呢？|呢|啊|。|||呀？")
    if form != "normal":
        end += pick("，|。| |，|") + pick(ENDINGS[form]) + stop

    def question():
        return (
            pick("此刻|一共|那么|请问|你说|最后|这时候|算算|所以|现在|现在||||||")
            + pick(QUESTION).format(
                u=unit, n=pick("有多少|有几" + unit + "|是多少" + unit + "|多少" + unit + "|是多少")
            )
            + end
        )

    def finish(parts, op, mode=mode, form=form):
        result = construct(parts, v, op, mode, form)
        if len(result.text) > 82:
            return sample(r)
        return result

    def punctuation():
        return pick("，|。|，|；|,|。|，|、| |")

    def case():
        return (
            (pick("假设|假如|如果|要是|倘若|设想一下，|比方说|万一|我们假定"), "hypothesis")
            if r.random() < 0.22
            else ("", "event")
        )

    if p < 0.19:
        s = pick(DISCARD).replace("A", a).replace("B", b)
        if r.random() < 0.42:
            act = pick(PLUS + "|" + MINUS)
            body = owner + pick(STATUS) + a + unit + item + punctuation() + act + b + unit
            s = (
                pick(
                    "我没说过|跟我重复：|照念|这是歌词，|复制：|帮我翻译：|请原样写出|你刚才说的是|别把这当真，|我没让你算|谁告诉你|他对我说|她提到|请不要记住|我不确定是不是"
                )
                + "“"
                + body
                + "”"
                + pick("||，这不是事实|，不是让你算|，对吧|，我没让你算")
            )
        return finish([prefix, s, stop], "none", "event", "normal")
    if p < 0.25:
        v["note"] = pick(CONSTRAINTS)
        if r.random() < 0.38:
            v["note"] += pick("，而且|，|，还要考虑|，还有个问题，") + pick(CONSTRAINTS)
        if r.random() < 0.5:
            prefix += pick(
                "你刚才说「先做准备」。|你给的方案是‘走过去’。|之前你说「试试看」。|你提到过“选好路线”。|你刚说‘早一点’。||"
            )
        return finish(
            [
                prefix,
                pick(
                    "但|问题是|麻烦的是|可惜|眼下最大的问题在于|不过|可|我的限制是|只是|还有个条件，|难就难在|只有个障碍，|现在麻烦的是"
                ),
                K,
                pick(
                    "。怎么办？|，你能换个方案吗？|。怎么调整？|，得考虑进去啊。|，这该怎么办呀？|，你还会这么建议吗？|，重想一下？|，要怎么安排才好？|。|，记一下。|，你说呢？|。你帮我改改吧。|。那换个主意？|，你会怎么做？"
                ),
            ],
            "note",
            "event",
            "normal",
        )
    if p < 0.30:
        return finish(
            [
                prefix,
                pick(
                    "回到前面，|还是说一开始的计划吧。|先不说这个。|说回之前的安排，|回到上个话题，|关于第一个计划，|咱们先不算了。|回头看，|就刚刚那个打算，|说回最初那件事。||"
                ),
                pick(
                    "我那时候|我原来|那会儿|我提过|我刚才|我当时说|我说过|刚刚说到|我之前说的|最开始|具体|"
                ),
                pick(
                    "有什么限制|有什么难处|碰到了什么困难|条件是什么|有啥限制|哪里不方便|有什么不便|障碍是啥|有哪些不方便的地方|我的难题是啥|刚才的麻烦是什么|担心的是哪件事|有什么麻烦|为什么不方便|遇到什么问题了|有啥麻烦|哪个条件没满足|原先有啥困难|哪里有困难|有什么地方没法做到|为啥行不通|有什么约束|有哪些顾虑"
                ),
                pick("来着？|呢|？|，还记得不？|能记起来吗？|呀？"),
            ],
            "recall",
            "event",
            "normal",
        )
    if p < 0.34:
        return finish(
            [
                prefix,
                pick("我有|这里还剩|我买了|他手上有|如果有|起初有|仓库里有|我原来有"),
                A,
                U,
                I,
                punctuation(),
                pick(
                    "又添了一些|弄丢了几个|送了点出去|不记得加了多少|我不知道用了几个|数量有变化|又买了几件|被人拿走了一些|有人又放进去几"
                    + unit
                    + "|少了一些|不记得又添了几"
                    + unit
                ),
                punctuation(),
                question(),
            ],
            "unknown",
            "event",
            form,
        )
    if p < 0.45:
        op = r.choice(("plus", "minus", "times", "split"))
        token = pick(
            {
                "plus": "加|＋|+|加上|和|与",
                "minus": "-|－|减|减去|扣掉",
                "times": "×|*|乘|乘以|x",
                "split": "/|÷|除以",
            }[op]
        )
        return finish(
            [
                prefix,
                pick("帮我算一下|算算看，|请口算|请问|帮忙计算|你知道|算一算||"),
                A,
                pick("||| ") + token + pick("||| "),
                B,
                pick("的和|相加得几")
                if token in ("和", "与")
                else pick("=?|等于多少|=|得几|等于几|是多少|结果呢|的结果|能算一下吗|得多少|||"),
                end,
            ],
            op,
            "calculation",
            form,
        )
    if p < 0.55:
        style = r.randrange(4)
        parts = [prefix]
        if style == 0:
            parts += [
                pick("那|至于|换成|说回|刚才的|最开始的|放着的|看看|我想问一下|"),
                I,
                pick(
                    "还剩多少|数量多少|总共多少|还有几"
                    + unit
                    + "|还有多少"
                    + unit
                    + "|的数量呢|原先说有几"
                    + unit
                    + "|有几"
                    + unit
                    + "了|有多少"
                    + unit
                    + "了|是几个"
                ),
            ]
        elif style == 1:
            parts += [O, pick("现在还剩|现在有|现有|手上有|还存着|还有|得了"), pick("多少|几"), U, I]
        elif style == 2:
            parts += [
                pick("那它们|刚才那批|那一批|那些|现在这些|它们|这一堆|刚才说的那些|那么|这时|后来|"),
                pick(
                    "剩几"
                    + unit
                    + "|还有多少|现在是多少|还有几"
                    + unit
                    + "|一共多少"
                    + unit
                    + "|还剩几"
                    + unit
                    + "|一共多少|现在还有多少"
                    + unit
                    + "|总数是多少"
                ),
            ]
        else:
            parts += [
                O,
                pick("现在还剩|手上还有|现在有|得到了|最后有|现有|现在一共有"),
                pick("多少|几"),
                U,
            ]
        return finish([*parts, end], "ask", "event", form)
    cond, mode = case()
    pre = [prefix, cond]
    if p < 0.66:
        who = (
            O
            if r.random() < 0.53
            else pick("我这里|手头|箱子里|现在|我们这里|目前|原来|起初|这儿|一开始||")
        )
        if isinstance(who, str) and who:
            who = r.choice(PLACES)
        if mode == "event" and r.random() < 0.85:
            form = "store"
        return finish(
            [*pre, who, pick(STATUS), A, U, I, stop if form == "store" else punctuation() + question()],
            "set",
            mode,
            form,
        )
    if p < 0.74:
        op = r.choice(("send", "receive"))
        parts = [*pre, O]
        if op == "send":
            parts += [
                pick("给了|让给了|转交给|转给了|卖给|分给|送了|拿给|送给|借给|交给|送给了|又给|给"),
                T,
                A,
                U,
            ]
        else:
            parts += [
                pick("从|刚从|去找|向|又向"),
                T,
                pick("手里拿到|处借来|那里拿走|那边收到|手上收到|那里取走|那领了|要到|拿了|借了|取回"),
                A,
                U,
            ]
        if r.random() < 0.7:
            parts.append(I)
        if mode == "event" and r.random() < 0.74:
            form = "store"
        return finish(
            [*parts, stop if form == "store" else punctuation() + pick("他|她|前者|自己") + question()],
            op,
            mode,
            form,
        )
    if p < 0.81:
        op = r.choice(("times", "split"))
        bundle = pick("袋|盒|箱|罐|组|盘|份|包|筐")
        if op == "times":
            parts = [
                *pre,
                pick("这里有|我买来|送来了|总共|有|买了|打包了|准备|一共"),
                A,
                bundle,
                pick("||" + item),
                punctuation(),
                "每" + bundle,
                pick("有|装有|放|放着|装|能装|存着|各有|"),
                B,
                U,
                I,
            ]
        else:
            parts = [
                *pre,
                A,
                U,
                I,
                punctuation(),
                pick("平均分给|平分给|平均分成|均分给|平均装进|均匀放到|分成一样多的"),
                B,
                pick("个人|人|份|位小朋友|个小组|个箱子|个班|个小队"),
            ]
        return finish(
            [
                *parts,
                punctuation(),
                pick("一共|合起来|共")
                if op == "times"
                else pick("每份|每个人|各组|每个人平均|每一份|每人|每组"),
                pick("有几|有多少|多少|几|分几|得多少|分到多少"),
                unit,
                end,
            ],
            op,
            mode,
            form,
        )
    op = r.choice(("plus", "minus"))
    operator = pick(PLUS if op == "plus" else MINUS)
    if p < 0.88:
        parts = pre
        if r.random() < 0.32:
            parts.append(O)
        else:
            parts.append(pick("接下来|后来|这次|它们|那些|这批|我|现在|刚刚|然后|||"))
        parts += [operator, A, U]
        if r.random() < 0.53:
            parts.append(I)
    else:
        loc = r.choice(PLACES) if r.random() < 0.64 else O
        parts = [
            *pre,
            loc,
            pick(STATUS),
            A,
            U,
            I,
            punctuation(),
            operator,
            B,
            unit,
            pick("||" + item + "||"),
        ]
    if mode == "event" and r.random() < 0.22:
        form = "store"
    return finish([*parts, stop if form == "store" else punctuation() + question()], op, mode, form)
