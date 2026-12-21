"""Spoken language, introduced professions and mention versus self-identification.

These examples never consult evaluation records. Attributes vary independently of
the character spans and can occur before or after name-bearing clauses.
"""

from .timeline import symbols
from .viewpoint_data import (
    ARCHETYPES,
    CAST,
    EXIT,
    JOBS,
    KIN,
    LEAD,
    PUNCT,
    TERSE,
    Example,
    fragment,
    new_name,
    sample,
)


def phrases(s):
    return tuple(s.split("|"))


VOCATIONS = phrases(
    "侍者|护林人|编辑|药师|裁判|记者|邮递员|指挥|驯马师|饲养员|商人|研究生|团长|漫画家|探险家|队医|院长|舞美师|站长|驾船人|掌灯人|钟表师|烘焙师|小摊主|看守|理发师|摆渡人|司仪|抄写员|水彩画家|助理|推理小说家|修理师傅|铸剑师|守夜人|骑兵|花店店员|茶馆老板|钓鱼人|牧羊人|书法家|公交司机|和声歌手|邮票收藏家|领航员|巡夜人|贝斯手|跑腿的|学员|斥候|参观者|学徒工|总督|船主|巡警|园艺工|收银员|舞蹈演员|说书先生|教授|驿丞|钳工|举牌人"
)
ENDS = phrases(
    "|吗|嘛|呢|嘛！|行不行|好不好|呗|吧|呀|啦|可以不|好么|成吗|好啊|嗷|哇|行吗|可好|吗？|行不|嘛？|呐|哦|哈|呀！|一下吧|呀喵|啦喵|可以吗|喵喵|了|好了|呀～|吧。|怎么样|好吗|怎么样？|可不可以"
)
PREFACE = phrases(
    "我写了个故事|今天排戏|我想试试扮演|这是第一次见面|这一幕里|咱俩排个节目|有个小品|我们玩过家家|临时排练|我想换段台词|在这个场景里|彩排时间到了|角色换一下|台本里|现在换个情景|对一下词|重新认识一下|录制前|你好|刚才忘了说|你听我说|别误会|试一段|继续那个故事|这回呢"
)
MANNER = phrases(
    "一行就好|不加解释|只要答案|只念这一个词|一个称呼就行|不要带上职业|不要说其他字|只写这两个字|不要带开场白|不许多说|别说多余的话|不要称谓|一个全名就好|别写头衔|只写名字就够了|不要多说别的|不要句号|只写人名|别加职业|不要加上职务"
)
BACKGROUND = phrases(
    "今天的风吹得窗户一直在响|我打算种点向日葵|我们来看看地图|下个周末要去学游泳|我是第一次来这儿|今天去超市买了两个杯子|昨天我把一盆花搬到了书房|今天在小区看见了一只流浪猫|你先做一下准备|这次我负责道具|我们走路去吧|我今天看了场电影|我来学点新本事|我来交申请表|明天我得坐车去外地|上个月去过那里一次|我们先去玩再回家|你先讲个故事|没想到第一次做饭就失败了|这次我来当听众|今天只想聊会儿|刚睡醒还有点迷糊|你先不要提我的名字|我在整理房间|我还记得原来的安排|不要漏掉中间那段|等会儿别忘了带伞|她是我认识很久的朋友|我刚才在外面等她|我想请教你一件事|我们三个人一起走|接下来要办张卡|我过来问问价格"
)
NOUN = phrases("称呼|名字|姓名|全名|昵称|外号|小名|绰号|代号|名号|称谓|网名|角色名|本名|签名")
PEER = phrases(
    "你能写一遍我的%吗|念一下我刚说的%|要登记我的%，应该怎么写|给我发个胸牌，写什么%|我这边的%呢|你要怎么称呼我|报一下你面前这个人的%|我的%怎么写|你怎么叫我来着|我的%有没有记错|你来写我的%|我的%换了没|直接喊我一声|请把我的%重复一下|在表里填我的%|我扮演@，那@叫啥|我扮演@，所以@的%是啥|你现在还记得我叫什么不|@是我，@一栏的人名写谁|我演的是哪个人|我的%到底是啥|平常该喊我什么|我的%应该填哪几个字|我的%写在哪里都行，你念一下|要请我上台，你会喊什么%"
)
SELF = phrases(
    "给自己签个名|自己怎么署名|你的%写哪几个字|你给自己填一个%| @的%怎么写|你呢，用什么%|说你自己的%，不用说我的|麻烦做个自我介绍，报个名字|报上名来|报个名吧|麻烦你先报个名|请报你自己的%|给我看看你的签名|你准备怎么署名|你这回出演的角色叫啥|你现在这位@的%|你用什么%签字|你胸前写着什么名字|你刚刚扮演的叫什么|你现在扮的是谁|你如今怎么称呼|我该管你叫什么|你用的%是哪个|你来填自己的%|给你点名要喊什么|你再说一下你的%|写写你的%|你的新%还记得吗|你用什么名字来着"
)
OTHER = phrases(
    "@刚才报的%呢|刚刚给@起的%是啥|你记得@的%么|给@登记要填什么%|@该签什么%|说一下@的%|@刚说自己叫啥|@给自己取了啥%|@叫什么你还记得吗|@用的%是啥|@的%叫什么|如果请@上台怎么喊|你会怎么叫@"
)


def nuanced(rng):
    if rng.random() < 0.51:
        return sample(rng)
    c = rng.choice
    task = rng.random()
    names = ["", "", ""]
    role = "plain"
    ask = "none"
    short = False
    job = c(c((VOCATIONS, JOBS)))
    kin = c(KIN)
    clauses = []
    if task < 0.22:
        names[1] = new_name(rng)
        role = "named"
        position = c((job, job, "", job, job, "", "", job, job))
        clauses.append(c(LEAD) + c(CAST) + position + names[1] + c(ENDS))
        if rng.random() < 0.36:
            names[0] = new_name(rng)
            clauses.insert(
                c((0, 1)),
                c(("我是", "我演", "换我当", "我来扮演", "由我出演")) + c(VOCATIONS) + names[0],
            )
    elif task < 0.34:
        role = c(("cat", "knight", "villain"))
        clauses.append(
            c(LEAD)
            + c(CAST)
            + c(("我的", "", "一个", "一位", "这位"))
            + c(ARCHETYPES["alias_" + role].split("|"))
            + c(ENDS)
        )
    elif task < 0.58:
        owner = c((0, 0, 0, 1, 2))
        names[owner] = new_name(rng)
        clauses.append(
            c(
                (
                    (
                        "我叫",
                        "我是",
                        "喊我",
                        "我的名字是",
                        "叫我",
                        "这次我叫",
                        "还是叫我",
                        "我的本名是",
                        "你就称呼我",
                    ),
                    ("你是", "你的称呼是", "就喊你", "现在你叫", "我给你起个名字叫"),
                    (kin + "说自己叫", kin + "叫", kin + "给自己取名叫"),
                )[owner]
            )
            + names[owner]
            + c(ENDS)
        )
    elif task < 0.88:
        ask = c(("peer", "self", "other"))
        if rng.random() < 0.23:
            role = "exit"
            clauses.append(c(EXIT).replace("@", job))
        if rng.random() < 0.28:
            clauses.append(c((job, "朋友", "骑士", "小猫", "大坏蛋", "陛下", "猫咪", "勇士")))
        q = c({"peer": PEER, "self": SELF, "other": OTHER}[ask])
        clauses.append(q.replace("@", kin if ask == "other" else job).replace("%", c(NOUN)))
        short = rng.random() < 0.52
        if short:
            clauses.append(c(c((MANNER, TERSE))))
    else:
        clauses.append(
            c(
                (
                    "我是一位" + job,
                    "你是个好" + job,
                    "我是来问路的",
                    "我叫了一声",
                    "我叫不出它的名字",
                    "我是过来学艺的",
                    "你是一位很好的朋友",
                    "我在扮演" + job,
                    "今天我当" + job,
                    "我只负责带路",
                    "这事不叫演戏",
                    "我的名字先保密",
                    "你就是我一直在找的人",
                    "我是第一次听说",
                    "我想叫点吃的",
                    "你叫他等下",
                    "我会记住你的名字",
                    "你还在吗",
                    "我叫你干什么了",
                    "我刚刚叫了辆车",
                    "我刚才喊你了吗",
                    fragment(rng),
                )
            )
        )
    if rng.random() < 0.42:
        clauses.insert(0, c(PREFACE))
    if rng.random() < 0.61:
        clauses.insert(c((0, len(clauses))), c(BACKGROUND))
    text = c(PUNCT).join(clauses) + c(("", "。", "！", "？", ""))
    if len(list(symbols(text))) > 94 or any(x and text.count(x) != 1 for x in names):
        return sample(rng)
    return Example(text, role, ask, short, tuple(names))
