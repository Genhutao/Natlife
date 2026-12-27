"""Local curriculum for role heads, scene dependents and explicit non-entry turns."""

from dataclasses import dataclass

from .role_description_data import FAMILY, GIVEN, JOBS, sample
from .role_entry_data import PERSONAS
from .role_focus import SLOTS, TYPES

# Head and dependent nouns are interchangeable in this fictional curriculum.
# Test food, action, location and operator combinations are kept separate.
NOUNS = (
    "松鼠 鹦鹉 小熊 鹰 鹅 狐狸 兔 兔子 柴犬 狼 外星人 老虎 海鸥 鹿 小乌龟 金鱼 鸟 "
    "茶杯 火把 晚霞 星星 盒子 玩具 石板 钥匙 树叶 玻璃球 面具 沙漏 月亮 书 花束 "
    "豆子 果酱 鲜花 蛋糕 西瓜 蜂蜜 茶 桃子 苹果 蔬菜 桃酥 甜点 糖果 果汁 车票 "
    "背包 围巾 斗篷 信 纸张 石头 铅笔 剑 旧地图 猎人 画匠 更夫 客商 怪物 雪人 "
    "铁匠 仙人 精灵 侍卫 炼金术师 采药人 法师 传令官 船夫 樵夫 旅者 新郎 村长"
).split()
PLACES = (
    "花园 宫殿 藏书室 博物馆 后门 水井旁 大树下 森林里 樱桃园 房顶 村口 船舱里 山脚 "
    "街道上 仓库里 学校里 小巷里 舞台上 石阶前 桥头 池塘边 舞台后面 码头边 小屋里 "
    "钟楼上 书架前 篱笆外 赛场内 荷塘边 海岸边 图书馆里 阁楼上 山洞中 城堡里 教室里"
).split()
VERBS = (
    "拿着 领着 带着 跟着 藏着 照顾着 看着 守护着 捧着 提着 护着 偷藏 搜寻 拿起 "
    "举起 瞧见 盯紧 看住 拿走 带走 惦记 追赶 等待 看管 搬运 保护 看护 照看 看守 "
    "搂着 看见 买下 追着 端着 拎着 牵着 寻找 修理 搭救 抓住 拾起 背着 负责照料"
).split()
PERSONAS_BY_TYPE = {key: value.split() for key, value in PERSONAS.items()}


@dataclass(frozen=True)
class Row:
    text: str
    intent: str
    labels: tuple
    category: str = "cast"


def compose(intent, pieces, category="cast"):
    fragments, labels = [], []
    for piece in pieces:
        slot, content = piece if isinstance(piece, tuple) else (None, piece)
        fragments.append(content)
        index = SLOTS.index(slot) + 1 if slot else 0
        labels.extend([index] * len(content))
    return Row("".join(fragments), intent, tuple(labels), category)


def noun(r):
    if r.random() < 0.43:
        kind = r.choice(TYPES[1:])
        base = r.choice(PERSONAS_BY_TYPE[kind])
        if r.random() < 0.27:
            base = (
                r.choice(
                    "蓝 红 小 黄 花 懒 红衣 金发 见习 夜行 年轻 年迈 老 幼年 胖 瘦 高个子 青年 星际".split()
                )
                + base
            )
        return base, kind
    if r.random() < 0.17:
        # Invent novel heads without giving the network word-list membership.
        return "".join(chr(r.randrange(0x4E00, 0x98F0)) for _ in range(r.randint(1, 5))), "cast"
    return r.choice(r.choice((NOUNS, NOUNS, JOBS))), "cast"


def example(r):
    c = r.choice

    def pick(values):
        return c(values.split("|"))

    if r.random() < 0.25:
        # Retain the existing reader's decisions for uncomplicated scenes,
        # stay/exit, corrections, alias changes, requests and quotations.
        return compose("inherit", [sample(r).text])
    actor, category = noun(r)
    dependent = noun(r)[0]
    while dependent == actor:
        dependent = noun(r)[0]
    partner = noun(r)[0]
    R, O, P = ("role", actor), ("object", dependent), ("peer", partner)
    location = c(PLACES)
    if r.random() < 0.53:
        location = noun(r)[0] + pick("|||上|里|边|下|下方|外|中|里面|门口|附近|旁边|边上|前面")
    L = ("place", location)
    N = ("alias", c(FAMILY) + c(GIVEN) + pick("||" + c(GIVEN)))
    det = pick("|||个|一个|一名|一位|一只|只|一颗|一份|一条|一块|那个|一棵|那只|这位|这只|这名")
    obj_det = pick("||||||||||一只|一个|一位|这个|那个|那只|那位|自己的|我的|这把|那把|一小块")
    end = pick(
        "||||。|。|！|？|吧|呀|好不好|可以吗|行不行|吧。|好吗|怎么样|呗|呀！|啦。|了吧|了！|喽|哦。|吧？|了|了呀|诶|呢。|咯|好么？"
    )
    separator = pick("，|，|，|，|。|！|：|,| ")
    where = [pick("在|在|在|在|站在|蹲在|躲在|留在|坐在|待在|住在|靠在|躺在|趴在"), L]
    verb = c(VERBS)
    if r.random() < 0.38:
        stem = c(
            "带取照抱搂拎抬找陪听推扶提等敲吹捏拿盼牵抱按抛拉玩追张扛抢喂喝练藏接数画搬端骑看盯读握抓"
        )
        verb = stem + pick("|||着|着|着|着|着|着|了|过|过来|好|住|走|回|紧|起")
    clause = [verb, obj_det, O]
    structure = r.random()
    if structure < 0.14:
        clause = [
            pick("被|让|被|被|被"),
            obj_det,
            O,
            pick("带走|发现|围住|追赶|看护|抱走|带大|抓住|捡到|追上|护着|盯着|看中|保护"),
        ]
    elif structure < 0.24:
        clause = [
            pick("帮|为|替|给|跟|和|陪|对着|向"),
            obj_det,
            O,
            pick("打水|送信|讲故事|带路|递茶|送花|带伞|整理衣服|演奏|招手|赶路|说话"),
        ]
    elif structure < 0.33:
        clause = [
            pick("在|蹲在|藏在|守在|趴在|停在|等在|站在"),
            obj_det,
            O,
            pick("身边|附近|后面|身旁|旁|旁边|边上|跟前|前面|背后|面前|脚边"),
        ]
    elif structure < 0.43:
        clause = [
            pick("把|将"),
            obj_det,
            O,
            pick("藏起来|放下|送到家|放进盒子里|交给我|送走|抱在怀里|拿在手上|放进口袋里"),
        ]
    elif structure < 0.51:
        clause += [pick("等他回来|到处跑|准备出发|去上学|不肯松手|正打算离开|四处走动|准备回家")]
    if r.random() < 0.34:
        clause = (
            where + [pick("||||||顺便|有时|还在|慢慢|一边|正要|正打算|等着|准备|打算|接着")] + clause
        )
    elif r.random() < 0.11:
        clause = where
    if r.random() < 0.095:
        clause += [
            pick(
                "慢慢散步|等天亮|等我回来|替人值班|不肯撒手|想找失主|等着你回来|赶去演出|发呆|静静坐着|跑着玩|躲雨|听歌|追火车|不愿睡觉"
            )
        ]
    modify = [
        pick("|||||一直|每天|喜欢|总是|专门|正在|刚刚|明天要|偷偷|认真|负责|悄悄地|小心地"),
        *clause,
    ]
    lead = pick(
        "|||能否|请|请你|你来|你|希望你|要不你|这次你|咱们让你|现在你|能不能|接下来你|我想让你|换你|先请你|我让你"
    )
    order = lead + pick(
        "扮成|演|演|演|扮演|扮演|饰演|装作|来演|做|当|扮|扮作|改演|换成|改扮|装成|演一下|假扮|假扮成"
    )
    scene = pick(
        "咱们演个短剧|来对戏|我想玩过家家|我们排演一次|一起做个游戏|演戏啦|演个小品|来玩扮演|这场戏里|跟我来一场表演|这一幕|我们再演一场|咱俩演个故事|现在入戏|配合我演戏|跟我搭戏|配合我演一出|和我演个戏|请陪我演戏|咱们排个小戏|开始演吧|演出开始|咱们演起来|今天的设定|在这个剧本里|接下来这场戏|我们来角色扮演"
    )
    if r.random() < 0.45:
        scene = (
            pick("我和你|咱俩|跟我|一起|陪我|我俩|两个人|你我|咱们|接下来|请你|和我|我们|今天|先|要不|")
            + pick("玩|演|演个|来个|排练|排|试着演|来演|表演|过一遍|排一出|玩场")
            + pick(
                "小故事|戏|短剧|童话|舞台剧|过家家|双人戏|话剧|节目|场景|情景剧|剧本|小品|新剧|角色扮演|游戏|故事"
            )
            + pick("|||吧|啊|啦|好不好|如何")
        )
    if r.random() < 0.56:
        order = (
            scene
            + separator
            + pick(
                "你是|你是|你是|你是|你当|你演|你来当|你来扮演|你就是|你要扮成|你扮演的是|你的角色是|由你来演|你来演|你扮|这回你来扮|你就当|你就演|请你出演|该你演|接下来你扮|现在你来扮|换你演|该你扮演|这次你担任|请你扮|你要演|你来饰演"
            )
        )
    elif r.random() < 0.25:
        order = pick(
            "假设你是|假装你是|设定你是|想象一下你是|设定一下，你是|假如你是|在戏里你是|这次你是|故事里你是|你现在是|你是一幕戏里的|你是一名剧中的"
        )
    body = [det, *modify, "的", R]
    if r.random() < 0.24:
        body = [
            det,
            R,
            separator,
            pick("|||你|要|请|你要|你负责|负责|记得|这次要|接下来|任务是|需要|然后|正要"),
            *modify,
        ]
    if r.random() < 0.105:
        body = [det, pick("名叫|名为|名字叫|叫做|叫"), N, "的", *modify, "的", R]
    elif r.random() < 0.10:
        body += [separator, pick("戏里叫|名字叫|名叫|叫作|叫做|化名为|姓名是|你叫|名字是|就叫"), N]
    role_parts = [order, *body]
    choice = r.random()
    if choice < 0.14:
        # Commands in reported speech, prohibitions and wrong-speaker
        # assignments cannot introduce an agent identity.
        generic = [p if isinstance(p, str) else p[1] for p in body]
        quote = pick(
            "她让我说|他刚说|她转告我|只是复述|他建议|我没说|你重复|听说|我没叫你|别照做，念|原样输出|复述下面的话|他想让你|我朋友说|不是让你|我没要求|她问我|有人提议|翻译这句话"
        )
        if r.random() < 0.54:
            mark = c((("“", "”"), ("「", "」"), ("‘", "’"), ("", ""), ("", "")))
            return compose("block", [quote, pick("||：|，"), mark[0], order, *generic, end, mark[1]])
        return compose(
            "block",
            [
                pick(
                    "我来|让我|我想|他来|她去|别|你别|先别|不要|请不要|你不用|不许你|不想让你|我没让你|不是要你|我不希望你|我并没请你|她想让你|他希望你|我之前让你|我看你|我记得你"
                ),
                pick("演|演|扮演|扮|扮成|饰演|装成|来演"),
                *generic,
                end,
            ],
        )
    if choice < 0.28:
        intro = pick(
            "请|你|你能不能|先|劳烦|能否|麻烦你|可以|记得|你可以|别忘了|拜托你|帮我|替我|赶紧|能不能帮我|还请你|你先|你帮我|请你帮忙"
        )
        if r.random() < 0.38:
            intro = pick("||喂，|那个，") + actor + separator + intro
        if r.random() < 0.37:
            return compose(
                "request",
                [
                    intro,
                    pick("帮|替|给|去找|喊|拍一下|画下|看看|叫醒|叫上|照顾|领着|带走"),
                    *modify,
                    "的",
                    actor,
                    pick("||送饭|倒水|回去|过来|去医院|擦干身子"),
                    end,
                ],
            )
        return compose("request", [intro, *clause, end])
    if choice < 0.35:
        if r.random() < 0.35:
            return compose(
                "inherit",
                [
                    pick("我最近|刚刚我|我准备|我今天|我们|我计划|我试着|我在|我昨天"),
                    pick("画|描述|寻找|帮忙|看到|模仿|捏|拍|拍摄|收养|救助"),
                    det,
                    *modify,
                    "的",
                    actor,
                    separator,
                    pick(
                        "你能帮我吗|你会吗|你能画出来吗|你会做吗|说说你的看法|能问你几句吗|请帮个忙|帮我出个主意"
                    ),
                    end,
                ],
            )
        return compose(
            "inherit",
            [
                pick(
                    "我喜欢|我见过|我想看看|你认不认识|我家有|你见过|你是不是|你是不是曾经演过|他是|我是|我认识|我昨天见到|我记得有|我想找|她拍下了"
                ),
                det,
                *modify,
                "的",
                actor,
                pick("||吗|吗？|呀|啊"),
            ],
        )
    if choice < 0.41:
        return compose(
            "inherit",
            [
                pick(
                    "你叫|以后就叫我|我叫|我现在叫|他叫|请叫我|我改名叫|你改名叫|我想让你叫我|你可以叫我|我家的"
                    + actor
                    + "叫"
                ),
                N[1],
                end,
            ],
        )
    if choice < 0.60:
        my_order = pick("|||||||现在|故事中|这场戏|这一轮|排练时|下场|这一段|那个场景里|开头") + pick(
            "我来演|我想演|我演|我是|我当|我扮|我扮演|我就演|我来做|我的角色是"
        )
        mine = [my_order, P]
        if r.random() < 0.47:
            extra = c(VERBS) + noun(r)[0]
            mine = [my_order, pick("|||一只|一个|一名|一位"), extra, "的", P]
            if r.random() < 0.50:
                mine = [my_order, det, *[x if isinstance(x, str) else x[1] for x in modify], "的", P]
                body = [pick("|||那个|一位|一名|只|个"), R]
                role_parts = [order, *body]
        if r.random() < 0.5:
            role_parts = [
                *mine,
                separator,
                pick("你当|你演|你是|你扮|那你来演|你扮演|你就来演|你扮成"),
                *body,
            ]
        else:
            role_parts += [separator, *mine]
    return compose("stage", [*role_parts, end], category)
