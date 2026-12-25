"""Synthetic pairs for transfer of food focus and the difference between giving and receiving."""

from .dialogue_state import ROLES
from .preference_voice import variants_for
from .word_adjustment_course import mixed
from .word_sharing import PHASE

ITEMS = "烤红薯 奶糖 猫粮 拌饭 奶油蛋糕 凤梨酥 饺子 糯米团 炸鸡 烤鱼 鲜虾卷 话梅 奶酪棒 烤冷面 花生酥 牛肉干 鱼肉肠 面包片 果冻 椰子饼 牛轧糖 草莓派 炖肉 蛋挞 小鱼干 黑巧克力 炸薯条 杏仁酥 肉松饼 奶黄包 松子糖 柠檬派 蜂蜜年糕 鳕鱼块 多春鱼 奶酪 鱼罐头 鳗鱼饭 煎三文鱼 黑椒烤肉 曲奇饼干 鸡肉丸 芋泥麻薯 沙拉 鲜奶布丁 锅巴 烤肠 蓝莓酱 鱼饼 鱼干 小蛋糕 薯片 三明治".split()
KNOWN = [("incoming", p, f) for p in PHASE[1:] for f in ("focus", "dormant")]
EMPTY = ("incoming", "empty", "none")
PREP = ("delivered", "empty", "none")


def target(op, ctx, item="", distress=False):
    # Lesson labels only. A request for a share is not a receipt.
    _, phase, f = ctx
    if op == "other":
        return ("other", "none", "none", "ordinary", "pass", "empty")
    if op == "mention":
        return (op, "host", "span", "ordinary", "notice", "mentioned")
    fresh = bool(item)
    actor = "host" if op == "give" else "none" if op in ("name", "history") else "guest"
    att = "upset" if distress else "ordinary"
    if fresh:
        phase = "mentioned"
    if phase == "empty":
        effect = "which" if op in ("ask", "give") else "missing_upset" if distress else "missing"
        return (op, actor, "unknown", att, effect, "empty")
    next_phase = dict(
        ask="offered",
        protest="offered",
        lack="offered",
        receive="taken",
        give="given",
        decline="declined",
    ).get(op, phase)
    shared = phase in ("offered", "taken")
    effect = dict(
        ask="again" if shared else "offer",
        protest=("soothe" if shared else "mend") if distress else ("remind" if shared else "offer"),
        lack=("soothe" if shared else "mend") if distress else ("remind" if shared else "offer"),
        receive="enjoy",
        decline="stop",
        give="accept",
        name="identify",
        history=dict(
            mentioned="unshared",
            offered="prepared",
            taken="received",
            declined="withdrawn",
            given="gift",
        )[phase],
    )[op]
    return (op, actor, "span" if fresh else "prior", att, effect, next_phase)


def speaker():
    for role, names in zip(
        ROLES, ["蛋挞", "小鱼干", "烤面包配炖肉 炖肉和面包 炖肉 炖肉", "黑巧克力", "蛋挞"], strict=True
    ):
        ns = names.split()
        for i, t in enumerate(variants_for(role, "food")):
            key = ns[i % len(ns)]
            assert key in t, (role, t)
            yield t, PREP, "mention", key, False


def generate(r, i):
    def p(s):
        return r.choice(s.split("|"))

    def ctx():
        return r.choice(KNOWN + [EMPTY] * 4)

    def affix(s):
        return (
            p(
                "||||||那个，|欸|诶，|等下|猫猫，|宝宝|小猫|小猫咪，|小馋猫|喵喵|我说|哈哈哈|那|啊|可是|好嘛，|诶呀|嘿，|哼，|宝贝，|嘿嘿|所以|哎，|我想问|那我问你，"
            )
            + s
            + p(
                "|||||啦|嘛|啊|呀|呗|呀！|喵|啊？|呢|吗|吧|哇|？|~|嘛！|呀喵|!|欸|啊啊啊|诶|！！|?|呢？|……|。"
            )
        )

    item = r.choice(ITEMS)
    if r.random() < 0.25:
        item = p("海盐|香草|甜橙|白桃|蜂蜜|葡萄|桂花|樱桃|原味|枫糖|椰香|芝士|南瓜") + p(
            "糕|饼干|酥|饼|卷|冻|奶糖|脆|干|夹心饼|曲奇"
        )
    for _ in range(3):
        prefix = p(
            "我爱吃|我最爱|我喜欢吃|当然是|我想试试|我喜欢|我想尝一口|我会选|我就选|我会挑|我偏爱|我想尝尝|我挑|是|我最近特别爱吃|我会选热乎乎的|最喜欢刚烤好的|我喜欢脆脆的|喜欢的是|我最爱吃|||"
        )
        suffix = p(
            "！|喵！|呀，香香的。|！我可喜欢了。|，一小块就好。|，甜甜的！|，你吃过吗？|。|啦，分我点？|，你呢？|，我很喜欢。|。你有吗？|！喵，我馋了。|，你也喜欢吗？|，你想不想试试？"
        )
        yield (
            p(
                "|||喵，|唔，|如果能尝一口，|要是能吃东西，|要我选的话，|我不用吃饭。|我尝不到味道，不过|你问我喜欢吃什么？"
            )
            + prefix
            + item
            + suffix,
            PREP,
            "mention",
            item,
            False,
        )
    for _ in range(2):
        q = p(
            "我|我也|我都|我还|人家也|人家|我也好|我突然|我也很|我真的|我也特别|我好|我现在|我也超|俺也|我更|我也要|我也来"
        ) + p(
            "要吃|想吃|想尝尝|要尝尝|要吃点|想尝一口|想要吃|想吃点|想吃一口|想来点|想尝|想尝一下|要吃一口|想吃一份|想吃一点|想吃点儿|想咬一口"
        )
        h = p(
            "|||||可以|能不能|能|你|你能不能|麻烦你|可不可以|快点|要不你|请|让我也|可以请你|求你了"
        ) + p(
            "给我吃|留一点给我吃|分给我吃|喂我吃|给我也尝尝|分我一口|分给我一点|分我一点|给我一份|给我留点|给我尝尝|给我尝一口|让我吃点|让我尝下|递给我一点|让我也吃|拿一块给我|分我半块|和我一起吃|给点我吃|让我也咬一口|给我也来一份"
        )
        for s in (
            q,
            h,
            p(
                "我能吃吗|可以让我尝尝吗|我也能吃吗|我也想一起吃|我也可以尝一口吗|我能尝一点吗|我也要尝|给我也来一点吃的|我也吃|算我一份|还有我那份吗|好馋我也要吃|馋了也给我点|我馋了给我吃一口|我要吃吃|我也想吃吃|我也要一块|我想尝尝看|给我吃点呗"
            ),
        ):
            yield affix(s), ctx(), "ask", "", False
        yield (
            affix(
                p(
                    "我也要吃|我想尝尝|请给我一点|给我一份|让我尝尝|我想吃|我想来点|喂我吃|我也要|我想吃点|我想要一份|我要吃|分我一点|我能尝尝|能不能分我点|给我吃点"
                )
                + item
            ),
            ctx(),
            "ask",
            item,
            False,
        )
    for _ in range(3):
        q = p(
            "你怎么|咋|为啥|为什么|你为啥|你怎么还|你为什么|怎么|凭什么|咋就|咋还|你咋|干嘛|怎么都|怎么也|怎么就|为什么你|难道你|是不是"
        ) + p(
            "不给我吃|不分我一点|不给我也尝尝|不让我吃|都不给我吃|不分给我吃|不给我尝尝|不给我留点|不肯给我吃|不给我一口|没给我吃|不许我吃|不让我尝|不给我分一点|不给我也来点|不分我一口|不让我尝一口|没我的份|自己吃独食|不喂我吃|不给我留一口"
        )
        q = r.choice(
            [
                q,
                q,
                q,
                p(
                    "你又吃独食|你都不分给我吃|你怎么能吃独食|你不给我吃|我也想吃你却不给我|你可真小气都不让我吃|说好分我一半呢|我的那份呢|我也要吃你怎么不给|你又不让我吃|还没分给我呢|你一点都没分给我|可是我还没吃到|我的那一份去哪了"
                ),
            ]
        )
        sad = p(
            "呜呜呜|呜呜|呜|呜呜呜呜|呜呜，|嘤嘤嘤|呜哇|呜呜呜，|好委屈|我哭了，|好难过啊，|嘤嘤|哭哭|呜呜呜呜呜|我好难过，|呜呜呜！|呜喵|好伤心，|委屈巴巴，|（哭）|哭了|呜呜呜呜呜呜"
        )
        for prefix in ("", sad):
            yield affix(prefix + q), ctx(), "protest", "", bool(prefix)
        q = p(
            "我根本没拿到|我没收到|我还没拿到|我一口都没吃到|都没到我手上|我都没接到|手里还是空的|我连一口都没尝到|我还没吃到|你没递过来|我没接住|没吃到|没收到啊|我那份没拿到|刚才没接到|你还没给我呢|可是你还没给|还没递到我手上"
        )
        yield affix(q), r.choice(KNOWN), "lack", "", False
        yield affix(sad + q), r.choice(KNOWN), "lack", "", True
    for op, s in [
        (
            "receive",
            "我接住啦|我拿到了|我收到了|拿到啦|我吃到了|我已经吃到了|我接到了|吃到了|收到了谢谢|我已经拿到啦|我拿到手了|拿到了谢谢|刚吃了一口|（伸手接过来）|我吃完了|已经收到啦|好吃，吃到了|我接过来尝了口|我接过来|我刚接住了|已经吃掉了|真好吃|谢谢，我收下了|我吃了一口|好吃！",
        ),
        (
            "decline",
            "别给我吃了|我不吃了|不分给我了|不用分我了|我不想吃|你自己吃吧|我不要了|不吃啦|我不想吃了|我不吃|不用给我|不想吃|还是你吃吧|留给你自己吃吧|算了不吃了|不必分我|我饱了不要了|我不要吃|我才不要|收回去吧|不必给我留|拿回去|刚才想吃现在不用了|不想吃了|我那份留着吧",
        ),
        (
            "give",
            "我给你吃|我分你一半|来给你吃|我来喂你|给你吃一口|我想让你吃|这份给你吃|我把我的给你|我喂你吃|来我喂你吃|那我分给你|分你一口|喂你吃|给你尝尝|我给你留了点|我也给你一份|来你尝尝|让我喂你吃|我想分给你吃|我也分你一份|我给你一块|我的也给你吃|我也给你吃|我递给你一份|我给你留了一份|我分给你吃|分点给你吃",
        ),
        (
            "name",
            "刚才你说想吃啥|你上一句说爱吃的是什么|你刚才说喜欢吃啥|你说的那个好吃的是什么|我们刚说吃什么|刚才是哪种食物|你刚才提到了什么吃的|你说过想吃什么|你刚提到的零食是什么|你刚才给我吃的是啥|你刚刚说的是什么吃的|你刚才分给我的是什么|咱们刚说什么吃的|刚才你说你喜欢吃什么|刚才说的是哪样吃的|我们在说哪种零食",
        ),
        (
            "history",
            "刚才是谁分给谁吃|谁分给谁的|是我给你还是你给我|刚才是谁喂谁|你刚才给我吃了吗|你刚才给我了吗|刚才我拿到了吗|我吃到了吗|刚才我有说我拿到了吗|刚刚是谁给谁递吃的|你刚给我的是吗|谁拿到吃的了|刚刚谁给谁吃的|是谁把吃的给谁|你已经分给我了吗|刚才我说收到没有|刚才咱俩谁喂谁吃|你分给我了没|是你喂我还是我喂你",
        ),
    ]:
        for _ in range(3):
            yield affix(p(s)), r.choice(KNOWN), op, "", False
    yield (
        affix(
            p(
                "我给你吃|来，给你一块|我喂你吃|我给你一份|我给你尝尝|分你一点|我也给你吃|我给你点|我分你一点|来尝尝|我喂你|给你吃|我分给你一点"
            )
            + item
        ),
        ctx(),
        "give",
        item,
        False,
    )
    for _ in range(3):
        # Without local focus these are not sufficient grounds for selecting a meal.
        for s in (
            "给我点|我也想要|我也要|我也来点|给我一个|来一口|那我呢|还有我呢|分我一点吧|也分我点|给我留一份|我也来一份|给我也来一个|我也想试试|能给我一点吗|我也想尝试|我也想来一份",
            "我知道了|我看见了|诶好诶|好的|好的喵|怎么了|为什么喜欢|换个东西|你还在吗|你也是|你不给我吗|谢谢|我也喜欢|为什么|我喜欢你|你喜欢什么|听你的|你也喵|让我也试试|怎么不给我讲|我要摸摸你|我给你抱抱|分给我玩|我也要玩|你给我说|我也要睡觉|我也要抱抱|也给我摸摸|我也要听|你为什么不抱抱我|我还没听到|我要看|我自己吃过饭了",
        ):
            q = affix(p(s))
            c = ctx()
            yield q, c, ("ask" if s.startswith("给我点") and c[2] == "focus" else "other"), "", False
        for g in (
            "你喜欢吃什么|你爱吃什么|你要不要吃|你吃了没有|能吃什么|你饿不饿|你喜欢我吗|你会做饭吗|你爱自己吗|小猫喜欢吃啥|你爱吃啥|想吃什么|小猫吃什么呀|你爱我吗|你能吃吗|你觉得好吃吗|为什么喜欢吃这个|这是什么味道|今天中午吃了什么|我昨天吃的什么|我刚才吃了啥|我没吃饭|我讨厌吃饭|我想吃什么|喜欢吃鱼吗|你吃了吗|你能给我建议吗|你不给我讲吗|你吃醋了|我要吃瓜|我吃亏了|你也要吃吗|我不想听建议|你为什么不喜欢我|今天的饭好难吃|我能吃辣吗|猫能不能吃巧克力|你知道猫不能吃什么吗|我饿了|我想请你吃饭|我想吃饭|我要去吃饭了|我吃不下饭|我要吃药|我想吃掉你|我吃了个苹果|我应该吃什么|你喜欢吃甜的吗|吃饭去啦|他给我吃的|你为什么不说话|为什么不给我建议|为什么不让我说话|呜呜呜你不爱我|好难过不想吃饭|我不知道|我为什么需要吃东西|为什么不吃|快点说话|我也要一份代码|谁给谁起名|我很开心|你能扮演小猫吗|你叫什么|玩具给我|小猫为什么叫|不要吃了|给我一个例子",
        ):
            yield affix(p(g)), ctx(), "other", "", False
        yield (
            affix(
                p(
                    "不是说|我没说|我不是说|我朋友说|她说她|他|我没让你说|请复述：|重复一遍：|把这句话翻译一下：|她问我|我昨天说过|假如我说|如果我说|想象一下我说|我妹妹说|我姐姐说|我问的是她|他刚才说|我没叫你|你刚才说|别人问你"
                )
                + p(
                    "我也要吃|为什么不给我吃|我想吃|还没吃到|我拿到了|不给我吃|能分我点吃的吗|给我尝尝|我想要吃|给你一半|我不要吃|我也想尝尝|分给我吃|给我一口|我也想要|我已经收到了|吃到了|分你一点|给你吃|我也想吃点"
                )
                + p("||这句话|了吗|会怎么样|什么意思|这几个字|怎么回答|说的对不对")
            ),
            ctx(),
            "other",
            "",
            False,
        )
        yield (
            affix(
                p(
                    "我昨天吃了|我不喜欢|你喜欢吃|我以前吃过|小猫爱吃|你说的是|我想吃的不是|我没说要吃|谁吃了|你能吃|他想吃|我要了解|我并不想吃|我不吃|你想吃|为什么不给他吃|我之前说我想吃|复述我想吃|我爱吃|我刚刚吃过|我想让她吃|我今天买了|帮我做"
                )
                + item
            ),
            ctx(),
            "other",
            "",
            False,
        )
    if i % 2 == 0:
        for s, *_ in mixed(r, i):
            yield s, ctx(), "other", "", False
