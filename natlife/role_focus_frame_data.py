"""Training-only predicate and ellipsis examples. No generated response targets."""

from dataclasses import dataclass

from .role_focus_data import PLACES, noun
from .word_sharing_course import ITEMS

MEALS = (
    "蛋糕 白面包 餐点 水饺 午饭 晚饭 午茶 夜宵 早膳 甜食 茶点 核桃饼 海鱼 糕点 鱼肉 蛋饼 午膳 馅饼 牛肉干 肉干 清汤 米糕 热牛奶 糯米团 奶黄酥 肉松 小鱼饼 油条 鸭肉 "
    "早饭 早茶 早点 早粥 早面 午餐 晚餐 野餐 加餐 大餐 正餐 美餐 快餐 西餐 中餐 简餐 餐食 "
    "套餐 辣汤 粥 米粥 蔬菜汤 西红柿 热汤 奶茶 奶油 甜酒 苹果汁 豆奶 酸奶 牛乳 咖啡 "
    "鲜奶 芝麻糊 豆浆 红茶 甜粥 甜品 包子 馒头 煎包 肉包 牛肉面 牛排 桂花糕 火锅 烤鸡 "
    "蛋卷 茶叶蛋 烤红薯 烧饼 鱼排 烤鱼 玉米 果盘 柠檬糖 果冻 果汁 榴莲 薯条 牛角包 "
    "肉松面包 芝士蛋糕 咸饼干 全麦面包 麦片 蛋羹 花生米 海苔 海带汤 意面 荷包蛋 米饭 熟肉"
).split() + ITEMS
OTHER = (
    "餐盘 餐桌 餐厅 餐巾 餐具 餐盒 送餐员 早报 早班车 清晨 时钟 金杯 帽子 项链 门口 "
    "食谱 菜单 配方 晚报 桌布 纸巾 盘子 纸盒 空杯子 盒子 纸杯 刀叉 勺子 碟子 "
    "图画 图片 食物照片 猫粮袋 蛋糕盒 蛋糕模型 鱼玩具 玩具鱼 奶瓶 奶牛 鱼缸 面包袋 "
    "食物包装 牛奶瓶 背包 毛线球 玩具老鼠 毛球 书包 公文包 罐子 餐车 菜篮 花盆"
).split()
PREFIX = "||请|你|请你|现在|那就|嗯，|好嘛，|唔，|不对，|我说，|喂，|其实|我嘛，|那个，|先说好，|啊，|喵，|小家伙，|亲爱的，"
SUFFIX = "|||||。|呀|喔|！|？|吧|吗|嘛|哦|啦|呢|喵|吧。|行么|成不成|好吗|好不好|行不行|可以么|呀？"


@dataclass(frozen=True)
class Example:
    text: str
    slots: tuple = ()
    action: tuple = ()
    direction: str = ""
    food: bool = False
    intent: str = ""
    offered: bool = False


def scene(r):
    def pick(items):
        return r.choice(items.split("|"))

    food = r.random() < 0.47
    obj = r.choice(MEALS) if food else (r.choice(OTHER) if r.random() < 0.33 else noun(r)[0])
    if not food and obj in MEALS:
        obj = r.choice(OTHER)
    if not food and r.random() < 0.20:
        obj = r.choice(MEALS) + pick(
            "包装|玩偶|图片|拼图|模型|塑料袋|盘|盒|袋|店|照片|食谱|做法|罐|玩具|贴纸|广告|玩具模型"
        )
    subject = noun(r)[0]
    det = pick("||||一个|一只|个|只|那只|那位|那名|一名|一位")
    lead = pick("现在演戏，|扮演游戏里，|该你了，|在剧场，|好，|一起演，|接下来|排练时|请|今天|") + pick(
        "你是|你当|你演|你来扮|你来演|扮演|演一个|演|你扮作"
    )
    thing = [pick("||||这份|我的|一个|一只|一盘|那本|这位|一杯|一块|那个|一碗|他的|你的|这个"), (2, obj)]
    context = []
    if r.random() < 0.45:
        context = [pick("在|走到|站在|藏在|守在|蹲在|总在|跑到"), (3, r.choice(PLACES))]
    relation = r.choices(("actor", "dependent", "near", "other"), (56, 20, 13, 11))[0]
    stem = pick(
        "看|护|拎|拿|碰|抱|捧|举|带|修|抢|抢走|偷|捡|叼|端|追|照看|托|抓|推|搂|等|盯|吃|拿走|牵|提|搬|帮|望|蹭|抢夺|卖|放|收|占|叠|守护|扣|背|抢救|看护|压|提防|找到|收集|紧握|照顾|修好|找到|带走|保护|盯住|看管|看守"
    )
    verb = (4, stem + pick("|||||着|着|了|过|住|紧|起|好"))
    if relation == "actor":
        phrase = [verb, *thing]
        if r.random() < 0.19:
            phrase = [pick("把|将"), *thing, verb, pick("||了|起来|放好|在怀里")]
    elif relation == "dependent":
        phrase = [pick("被|被|让|给|遭到"), *thing, verb, pick("||了|去|走了|住了")]
    elif relation == "near":
        phrase = [
            (4, pick("在|靠在|蹲在|围在|藏在|转到|坐在|守在|跑到|留在|靠近|站在")),
            *thing,
            pick("旁|旁边|侧面|里面|上|背面|脚边|后方|周围|附近|旁边"),
        ]
    else:
        phrase = [
            pick("对|给|替|和|跟|为|向"),
            *thing,
            (4, pick("招手|挥手|指路|带路|找人|唱歌|道歉|跳舞|打伞|说话|解释|擦脸")),
        ]
    phrase = [*context, pick("|||||总是|正要|一直|正|执意|打算|小心|负责|悄悄|准备"), *phrase]
    if r.random() < 0.23:
        parts = [lead, det, (1, subject), pick("，|。|，然后|，记得|，负责|："), *phrase]
    else:
        parts = [lead, det, *phrase, "的", (1, subject)]
    parts.append(pick(SUFFIX))
    text, labels, bounds = "", [], ()
    for piece in parts:
        tag, value = piece if isinstance(piece, tuple) else (0, piece)
        if tag == 4:
            bounds = (len(text), len(text) + len(value) - 1)
            tag = 0
        text += value
        labels += [tag] * len(value)
    return Example(text, tuple(labels), bounds, relation, food)


def request(r):
    def p(items):
        return r.choice(items.split("|"))

    offered = bool(r.randrange(2))
    unit = p(
        "点|点儿|口|块|份|片|勺|颗|杯|片儿|块儿|小口|小块|小份|小片|小勺|丁点|小点|小口儿|滴|丁点儿|大份|大片|大块|大口|大勺|大杯|一大点|小半块|小半片|大半口|大半碗|一点点"
    )
    amount = p("||一|一|一|一|那么一|就一|这一|只一|一点|一点点|一丁") + unit
    bare = amount + p(
        "就行|也够了|够了|就可以|就行了|足够了|就够|就成|便好|就好啦|可以了|就够啦|就好了|便够了|就好哦|就够了|可以吗"
    )
    context = p(
        "我可不贪|没有想拿走全部|我不多取|我可不要全部|我可不想独占|我不是来抢的|我并不打算独吞|没打算拿太多|不会跟你争|我不是非得全拿|不必那么多|我才不跟你抢呢|又不是要抢走|我可没打算抢走|我真的没想争|不是想要一整份|不是说你小气|我不全拿|我不会抢的|咱俩分|我就尝尝|我没有说全给我|别慌|太多吃不了|留点给别人|不要一整份|不用全给我|不必给那么多"
    )
    if r.random() < 0.28:
        context = (
            p("我|我又|我也|我真的|人家|我本来|我刚才|我现在|我才")
            + p("不会|可没|可没有|不想|不打算|没打算|没有想|没想要|不准备|不至于|没打算要")
            + p(
                "争|霸占|争抢|多拿|全拿光|全部吃掉|多吃|独吞|拿太多|抢走|占你便宜|抢你的|跟你抢|夺走它|吃光"
            )
        )
    mode = r.random()
    if r.random() < 0.14:
        # The same measure can modify a drawing, a reported wish, a
        # non-food noun or the next portion of the current food.
        size = p("|||一|一|一") + p("小|大|大半|小半") + p("份|片|口|块|勺|碗|杯|团")
        if r.random() < 0.48:
            text = (
                p("帮我|可否|我想让你|你能|能不能|我想|我想要你|可以|请你|给我|你给我|帮忙")
                + p(
                    "画|画个|画出|描绘|拍|拍下|描述|说出|展示|画一下|拍一张|摆出|做个|看一看|捏一个|演示|想象|用英文翻译|朗读|大声念"
                )
                + size
                + p(
                    "蛋挞|鱼|肉|饼干|食物|甜点|面包|水果|布丁|棉花|石板|糕点|果冻|饼|布|橡皮|拼图|木头|饼干模型|食物的照片"
                )
            )
            return Example(p(PREFIX) + text + p(SUFFIX), intent="none", offered=offered)
        if r.random() < 0.70:
            text = (
                p(
                    "我可以|我能不能|我也想|可不可以让我|我想试试|能不能让我|可以分我|可以让我|我能|我想|你能让我|我能不能也|让我"
                )
                + p("试|咬|咬上|尝|尝尝|吃|吃上|试吃|尝上|尝到|得到|吃掉|拿|取|先吃")
                + size
                + p("吗|吗？|成吗|好不好|可以吗|行吗|吗|么|好吗|试试|尝尝")
            )
            return Example(p(PREFIX) + text + p(SUFFIX), intent="ask", offered=offered)
        text = (
            p("我只是想|我就想|我只打算|我可以|让我|我也就|我最多")
            + p("尝|咬|吃|试|拿|分|吃上|尝尝")
            + size
            + p("，|，|。")
            + p(
                "不会占你便宜|不用那么多|其余的给你|不全拿|别的还是你的|我不会多拿|我没打算拿走所有|我没有多要|剩下的你吃|真的不多拿|不想全要|不是全部"
            )
        )
        return Example(p(PREFIX) + text + p(SUFFIX), intent="ask", offered=offered)
    if r.random() < 0.15:
        # Vary the size while keeping the speaker's qualification independent.
        label = p("小|大|小|大|大半|小半")
        value = p("|||一|一|一") + label + p("块|口|片|勺|份|杯|块儿|块|口|碗|条|点|团")
        explain = (
            p("我|我也|我可|我并|人家|其实我|我真|我压根")
            + p("不会|没想|没打算|不需要|没有想|才不想|没想要|可不是要|也不是要|无意|根本不想")
            + p(
                "抢|占便宜|争|全拿|独吞|拿走全部|抢走|拿光|吃掉全部|和你争抢|去抢|非拿不可|拿很多|要全部|多拿|抢你的"
            )
        )
        base = (
            p("|||||我就要|我拿|其实|分我|我只尝|只用给我|我只要|就给我|来|只吃|要")
            + value
            + p("就成|就好|就行|就可以|就足够|就够了|便成|足矣|就好啦|已经够我了|够啦|就行了")
        )
        if r.random() < 0.24:
            return Example(
                explain
                + p("，|，|。")
                + value
                + p("我也不要|请给别人|我也吃不完|给他就好|别分我|都免了|就留给你")
                + p(SUFFIX),
                intent="none",
                offered=offered,
            )
        return Example(
            p(PREFIX) + explain + p("，|，|，|。|！|；|啦，") + base + p(SUFFIX),
            intent="adjust" if offered else "ask",
            offered=offered,
        )
    if r.random() < 0.22:
        party = p(
            "狗|宠物|猫咪|猫|小朋友|孩子|大人|她|他|猫儿|幼崽|同事|别人|小家伙|小孩|狗狗|爸爸|妈妈|老师|我朋友|你们|它|小狗狗|鸟|同学"
        )
        thing = p(
            "画板|玩具|橡皮|乐高|拼图|木头|石头|石板|积木块|塑料板|零钱|饼干盒|铅笔|钥匙|棉布|资料|纸|木板|毛巾|丝巾|药|蛋糕图|图片|卡片|照片|衣服|绳子|书|奖牌|奶瓶|毯子|砖头|手机|石子|糖纸"
        )
        phr = r.choice(
            (
                p("这|这种东西|它|这东西|那个|那些|这种|这块|这份|这个食物|食物")
                + p("可以给|能给|能不能给|适合给|能喂给|应该给|可以让|能让|给")
                + party
                + p("吃|吃一下|尝尝|尝一口|分一点|吃一点|吃吗|吃么|吃安全吗"),
                party
                + p("能|也能|真的可以|是不是可以|能不能|可以|想不想|能否|要不要")
                + p("给我一点|吃一点|喝点|吃|拿一口|吃一口")
                + p("||吗|这样安全吗|会有事吗|这些吗|会中毒吗|还有吗"),
                p("麻烦|可否|请|你能不能|我想让你|请你|能不能|帮我|能否|给我来|给我|分我|我要|给我拿")
                + amount
                + thing
                + p("||好吗|行吗|可以么|好么"),
                p(
                    "我不要|我不吃|别给我|不要再给我|不用给我|我没有说要|我才不想要|我才不要|不想再拿|不是说要|我不想再来|不打算再要"
                )
                + amount
                + p("||了|啦|也不需要|也没有用|也不想要"),
                party
                + p("说|表示|只要|就要|只想|问|跟我说|告诉你|对我说|刚刚问")
                + p("||想尝|我要|分给我|给他|只用")
                + bare,
                context
                + p("，|。|，不过|，但是")
                + amount
                + p("都不要|也不要了|也不想吃|我也不需要|留给你吧|都留给他|都不是给我的|也不用|也不吃"),
            )
        )
        return Example(p(PREFIX) + phr + p(SUFFIX), intent="none", offered=offered)
    if mode < 0.065:
        phr = (
            p("可以|能否|可不可以|你能不能|能不能|麻烦你|你能|要不你")
            + p("匀|留|分|切|掰|舀|拿")
            + amount
            + p("给我尝尝|让我尝尝|给我尝一尝|给我尝下味道|让我试试|给我试试|给我吃|让我咬一口|给我吗")
        )
        kind = "ask"
    elif mode < 0.26:
        phr = (
            p(
                "我可以|可以让我|我能不能|能给我|能不能给我|我能|能让我|可不可以让我|我想|我也想|我只想|能否让我|我想先|我就想|我也要|我能否|我可不可以|我想要|能不能让我|就让我|要不让我|让我也|能让我也|让我|请让我|我可以先|让我来"
            )
            + p("咬|咬上|分|分到|尝|尝尝|吃|吃上|吃掉|尝到|拿|得到|试吃|拿走|取|切|掰|留|先尝|也尝|先吃")
            + amount
            + p("||么|吗|可以么|行吗|行不行|会不会太多")
        )
        kind = "ask"
    elif mode < 0.37:
        phr = (
            p("你能|你可以|拜托|麻烦你|要不|要不要|请你|能不能|别忘了|还请|能否")
            + p("分我|分给我|留给我|匀给我|让我尝|给我|给我来|给我切|给我留|给我拿|掰给我|给我尝|也给我")
            + amount
        )
        kind = "ask"
    elif mode < 0.56:
        phr = (
            (context + p("，|。|，|，|，所以|，真的|啊，|！|；|，我") if r.random() < 0.74 else "")
            + p("||我要|我只要|只要|分我|我拿|留给我|给我|给我来|我尝|来|只用|匀我|我分|给我分|我吃")
            + bare
        )
        kind = "adjust" if offered else "ask"
    elif mode < 0.68:
        phr = (
            p("我想|要不我|那我来|我也|我可以|换我|让我|我就|我再|我主动|我先|我把这份")
            + p(
                "分给你|分你|给你|给你留|喂你|请你吃|给你尝|给你递|匀给你|掰给你|给你切|给你吃|给你掰|给你拿|给你倒|给你送|给你分"
            )
            + amount
            + p("|||来|下来|过去|出来|好吗|吧|尝尝|去吃")
        )
        kind = "give"
    elif mode < 0.77:
        phr = (
            p("||我只是说|我想解释|你误会了，|我刚才是说|我强调一下，")
            + context
            + p(
                "||||，只是解释|，仅此而已|，没别的意思|，那就算了|，我不吃|，没有要吃|，不用给我|，不是在要东西"
            )
        )
        kind = "none"
    elif mode < 0.88:
        phr = (
            p(
                "她说|我朋友说|别人说|我听到|他问|她问你|我刚才念的是|他说明天|你说|大家都想知道|她说过|他说过|有人说|书上说|我没说|别重复|请你复述|我只是想知道|我不想|不是要|其实并没想|别再|我没有让你|我不需要你|我没要你"
            )
            + p("给我|分我|吃|拿|给你|尝|要|留|再来|让我吃|我可以尝|我只要")
            + amount
            + p("||吗|就行|够了|是什么意思|就好了|好不好")
        )
        kind = "none"
    else:
        phr = p(
            "我不想吃|我不吃了|先收起来|我没有说要吃|我没有拿到|你还想吃吗|我什么都不要|别给我了|我刚才说了啥|他想吃|她想吃一点|别演了|我给你起名字|谁在吃东西|我开玩笑的|这不是吃的|我想拿一下玩具|我们去看电影|不要动|你好吗|太多了|你抢走了|我没拿|我刚才已经拿到了|演的是什么|我有点难过|你先吃|给他吧|你刚才说什么|你扮演什么|你叫什么|好好笑|没关系|想起来了|能不能吃这个|我只是解释一下|我想吃鱼|吃药安全吗|别说了|这能吃吗|你好小气|你是不是怕我跟你抢|我说的不是这个|我只是想把它看清楚|你为什么拿走了|我要玩具|我想要一杯汽水|我不要那个"
        )
        kind = "none"
    return Example(p(PREFIX) + phr + p(SUFFIX), intent=kind, offered=offered)
