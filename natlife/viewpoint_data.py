"""Many simultaneous acts in one utterance. All labels and synthesis live on the training side."""

from dataclasses import dataclass

from .cast_practice import ASK, CLEAR
from .prop_curriculum import ROLES as ARCHETYPES
from .prop_curriculum import new_name
from .speaker_data import CIRCUMSTANCES
from .timeline import symbols


@dataclass(frozen=True)
class Example:
    text: str
    direction: str = "plain"
    query: str = "none"
    short: bool = False
    names: tuple[str, str, str] = ("", "", "")
    wipe: str = "none"


JOBS = "厨师|船员|队长|保安|向导|插画家|琴师|演员|邮差|信使|酒吧老板|书店老板|老板|歌手|店长|领队|糕点师|魔术师|售票员|校长|老师|水手|导游|工程师|设计师|旅客|修理工|快递员|剑客|乐手|警长|馆主|服务员|前台|小队长|掌门|将军|使者|调酒师|画家|绘图员|流浪诗人|诗人|侦探|王子|女王|国王|学徒|医生|护士|调音师|翻译|客栈掌柜|园艺师|农夫|飞行员|学者|研究员|程序员|船长|摄影师傅|电台播音员|主持人|主播|面点师|造船师|船夫|骑手|路人|旅行家|小贩|新人|商店店员|女主角|小精灵|狐妖|经理|车长|司机|月老|作家|精灵|裁缝|修鞋师傅|铁匠|快递小哥|管理员|守门人|茶艺师|顾客|古董商|吉他手|小号手|舞者|钢琴家|大夫|音乐家|医生|保管员|守林员|法师|冒险家|甜品师|老板娘|占卜师|猎人|童话作家|小提琴手|美食家".split(
    "|"
)
KIN = "她|他|小孩|女孩|孩子|客人|同事|朋友|邻居|家人|小伙伴|好朋友|室友|爸爸|哥哥|小叔|表妹|爷爷|母亲|奶奶|堂哥|弟弟|姐姐|妹妹|同桌|同学|同伴|新认识的伙伴|搭档|女儿|同事家的小孩|刚认识的朋友|小狗|小猫|宠物|养的猫|路过的小孩|狗狗|小兔子|玩具熊|监考老师|外甥".split(
    "|"
)
OBJECTS = "纸条|病历|书的扉页|名片|包装纸|桌子|封套|卡片|相片|日程表|报告|稿子|证件|手帐|账本|报名表|名单|日记|船单|作业|登记册|领奖台|学生证|牌子|门口的黑板|礼品|海报|演出单|留言簿|证书|证件照|笔记本|演讲稿|标签|盒子|门口|书签|信封|邀请信|车票|画布|信纸|纪念册|墙上|袋子|收据|菜单|封面|签名栏|通知书|信件|桌牌|行李|入场券|纪念章|徽章".split(
    "|"
)
FILLER = "天一亮我们就得动身了|这还是我第一次试|我妈让我带点东西回家|窗外的声音有点吵|上周我也来过这里|天气看起来不太好|你看前面那条小路|别担心我|我一会儿去拿行李|刚才那个词用错了|有人说门没关|她想来又没来|昨天风挺大的|昨天有个客人到了|我们见过吧|很高兴遇到你|我在这条街上班|我知道你也喜欢这件事|今天时间真快|下次可能来不了|我现在有点担心|我想你不会忘记的|再试一遍吧|这边好安静|天黑以后我得回去了|待会儿一起出发|你可能不太熟悉这里|我刚搬了家|我之前说错了一件事|你看那边的猫|不要说太多|我今天下班很早|我来找丢掉的东西|还挺有意思的|今天不讨论工作|我们进屋再说|我给你讲个小秘密|我觉得这里真漂亮|咱们进到故事里吧|我想和你聊聊|好，先说正事|欢迎回来|我从乡下来|我不喜欢排练|一会儿要表演|她说她更喜欢雨天|路边有好多花|最近我在准备考试|你在这里等我|我来找你帮忙|我等着你接我|刚才这个不算|我们明天一起吃饭|我们要演一场戏|想象一下|我给你安排个任务|咱们去城里|路过这附近就来看看|这边一直下雪|我正在学外语|今晚我负责看门|你先来段自我介绍|我们重新开始|以后就这么说好了|这个身份别弄错|做个带名字的介绍吧|我来参加活动|出门前别忘了带东西|接下来一起想想怎么出去|我和你都参加".split(
    "|"
)
PUNCT = ("，", "，", "。", "。", "；", "！", "、", "。然后", "，还有", "？", " ", "，对了，", "，不过")
SIMPLE = "我叫什么|我的名字呢|你要叫我什么|应该如何称呼我|你怎么称呼我|我是谁|你以前是怎么叫我的|我的名字记住了吗|称呼记住了没|我让你喊我什么|你记得我是谁吧|怎么喊我来着|给我报个名|我的全名还记得不|叫一遍我的名字|你能认出我吗，叫什么|你还记得我吗，我叫啥|你打算叫我什么|再喊我一声试试|我有名字吗|我自己是谁|猜猜我叫什么|呼唤我的名字|我的别名是啥|再说一遍我的姓名|我到底叫啥|你面前的我是谁|对话的人叫什么|我的名字你知道吗|记不记得我叫啥|我现在叫什么|我的真名是啥|我在这里叫什么|你最早怎么称呼我|我自我介绍时说了什么".split(
    "|"
)
ASK_SELF = "你是哪个角色|我该称你为什么|你的名字叫什么|你自己呢，你是哪位|先做个自我介绍|请说出你的名字|你现在扮谁|你的代号叫什么|你在这里叫什么|介绍一下你自己|请你报个名|你是谁啊|你的角色是什么名字|你的新名字呢|说自己的姓名|你给自己介绍一下|你刚才是怎么介绍你的|你还记得我给你的称呼么|你的名号呢|我喊你时喊什么|你再报一次自己的名字|你的代号是啥|你刚演的人姓甚名谁|你扮演的角色叫啥|自报姓名|你的角色呢|请签上你的大名|你叫什么来着|那你呢，你是谁|你呢，你的名字是|你叫什么来着|话说你是|怎么叫你比较好|你觉得我该喊你什么".split(
    "|"
)
MINE = "我叫#|我叫#|我叫#|我是#|我是#|我名叫#|我是#本人|你叫我#吧|喊我#|叫我#就可以了|你就管我叫#|我名字是#|我的昵称叫#|我在这里叫#|大家都叫我#|我的朋友叫我#|你以后就喊我#|你可以叫我#|你可以称呼我#|我名字叫#|你叫我#|称呼我为#|叫我#吧|我就叫#吧|我改名了，叫#|我给自己取名#|我扮演#|我的角色叫#|我才是#|我用的代号是#|我今天就叫#|这次你管我叫#|我的全名是#|我姓~，叫#|我想让你叫我#|重新介绍一下，我叫#|提醒你一下，我是#|别再叫我~了，改叫#|我说错了，我叫#|对了，我叫#|我已经改叫#了|我不是~，而是#|不对，请叫我#|不是~，是#，这是我的名字|刚才那个名字不对，我叫#|~是我朋友，#才是我|我的名字换成#|给我改个称呼，喊我#|我的新名字是#|你可以改口叫我#|记住我的名字，#|以后我叫#了|我今天换了名字，现在叫#|你叫错我了，我叫#".split(
    "|"
)
YOURS = "我叫你#|你的名字是#|我给你取个名字，#|你叫#|给你起个外号，叫#|我希望你叫#|我能不能喊你#|我能叫你#吗|我就叫你#了|给你起名#|你以后叫#|你换个名字，叫#吧|你改叫#合适吗|称呼你为#行吗|我想喊你#|给你个称号叫#|给你改成#|你不叫~了，现在叫#|我就喊你#吧|叫你#如何|你就叫#怎么样|你的新名字叫#|这回给你起名叫#|#这个称呼给你|我给你改名为#|不是~，你叫#|我管你叫#".split(
    "|"
)
EXIT = "不演了|退出这个身份|别演了|戏演完了|这段演完啦|角色扮演先结束|不用演下去了|你的角色到这里|你可以出戏啦|别再演戏了|把戏停下来|可以退出扮演了|现在恢复普通聊天|结束这个角色|去掉人设|你不用扮@了|别再演@了|不用再当@了|你暂时不扮@了|不当@了|停止扮演|从角色里出来|回到现实|别演@了|演出到此结束|停止表演|先不扮了|回到日常对话|我们恢复正常|正常说话吧|换回你原来的身份|回归原本的你|咱们不演戏啦|你回来吧|现在是戏外|下戏了|戏到这里结束|收工了|回到聊天模式|咱不玩角色扮演了|你退出全部角色|不做@了|回归普通模式".split(
    "|"
)
STAY = "还没让你出来|我没叫你回来|别结束|你继续演吧|不许出戏|别退出角色|还在演呢|我没有想让你变回来|你就按刚才的身份说|再演一会|先别停|我没让你出戏|继续扮@|角色别换了|不要变回去了|你先别跳出角色|我没有要你结束扮演|我还不想结束剧情|刚说的结束是台词|他们让你停是开玩笑的".split(
    "|"
)
CAST = "演|扮|扮成|来扮演|饰演|扮演|出演|演一个|扮一个|扮成那个|试试当|装作|假装是|做|担任|当|扮作|客串|演一演|出演|假装你是|当一回|当个|变成|现在是|换成|改演|换成演|做一回|现在改成|演一下|能当|会扮演|来做|代入".split(
    "|"
)
LEAD = "你|你|请你|来，|现在你|请|来|你来|你就|这次你|接着你|你改|还请你|劳烦你|帮忙|我要你|你能不能|假定你|你可以|换你|今天请你|等下你|这回你|你先|能不能|换成你|我想你|现在麻烦你|我让你|接下来由你|要不你|不如这回你|然后你|你可以帮我|你给我|可以|能否".split(
    "|"
)
TERSE = "只说名字|限一个人名|只要名字就好|不要解释|别多说|光说姓名|仅人名|别加其他的|人名就可以|只说称呼|一个名字就够|直接报名|就要两个字|只要姓名|不要加标点|只告诉我一个名字|只填名字|写个名字就行|只说一个词|不需要别的字|单独说名字|只写姓名|就答名字|只报姓名|单报名字|回答尽量短|别多打字|只讲人名|不需要介绍|只给名字|只念名字就好".split(
    "|"
)


def address(rng):
    c = rng.choice
    return c(
        (
            c(JOBS),
            c(KIN),
            c(
                (
                    "猫猫",
                    "骑士",
                    "大侠",
                    "坏家伙",
                    "小猫",
                    "魔王",
                    "大人",
                    "亲爱的",
                    "朋友",
                    "同学",
                    "先生",
                    "宝贝",
                    "主人",
                    "陛下",
                    "同伴",
                    "同桌",
                    "猫咪",
                    "守卫",
                    "伙伴",
                    "店长",
                    "采花人",
                    "@",
                )
            ),
        )
    )


def fragment(rng):
    c = rng.choice
    return c(
        (
            c(CIRCUMSTANCES),
            c(FILLER),
            c(FILLER),
            c(FILLER),
            c(("我", "她", "我的朋友", "那个人", "你", "小猫", "邻居"))
            + c(("在", "最近在", "正在", "刚才", "这两天", "突然开始", "喜欢", "准备", "我想", "想去"))
            + c(
                (
                    "买东西",
                    "收拾房间",
                    "唱歌",
                    "等你",
                    "逛街",
                    "打球",
                    "做作业",
                    "看电影",
                    "写诗",
                    "吃饭",
                    "玩电脑",
                    "看书",
                    "做饭",
                    "听故事",
                    "挑东西",
                    "说话",
                    "睡觉",
                    "过生日",
                    "研究一道题",
                    "上班",
                    "让人开心",
                    "学画画",
                )
            ),
        )
    )


def question(rng, who, kin, job):
    c = rng.choice
    noun = c(
        (
            "姓名",
            "名字",
            "全名",
            "称呼",
            "小名",
            "昵称",
            "姓名",
            "大名",
            "名字",
            "新名字",
            "名字",
            "名字",
            "代号",
            "外号",
        )
    )
    action = c(
        (
            "写一下",
            "写下",
            "念一下",
            "叫出",
            "记得",
            "说出",
            "单独写出",
            "说",
            "叫一下",
            "请说",
            "先告诉我",
            "应该填",
            "该写",
            "喊一遍",
            "重新说一次",
            "复述",
            "别忘了说",
            "写上",
            "念出",
            "填上",
            "再喊喊",
            "只报",
            "说说",
            "直接回答",
            "我只想听",
            "只回",
            "只要",
            "请只告诉我",
            "只说",
            "写",
            "只填",
            "请报出",
        )
    )
    if who == "peer":
        who_text = c(
            (
                "我的",
                "我的",
                "我自己的",
                "我真正的",
                "之前我用的",
                "我这个人的",
                "我最新的",
                "我刚刚说过的",
                "你给我的",
                "对我的",
                "属于我的",
                "我的",
                "我的",
                "你对我的",
                "我现在的",
                "你记下的我的",
            )
        )
        easy = c((*ASK["ask_my_name"].split("|"), *SIMPLE))
    elif who == "other":
        who_text = c(
            (
                kin + "的",
                "那位" + kin + "的",
                "刚才说的" + kin + "的",
                "我" + kin + "的",
                "那个人的",
                "他的",
                "她的",
                "我提到的那个人的",
                "之前那个" + kin + "的",
            )
        )
        easy = c(
            (
                kin,
                "我" + kin,
                "那个" + kin,
                "她",
                "他",
                "刚才的" + kin,
                "刚说的" + kin,
                "之前提到的那个人",
            )
        ) + c(
            (
                "叫什么",
                "名字是啥",
                "叫啥来着",
                "的名字你记住了没",
                "怎么称呼",
                "叫什么名字",
                "是谁呀",
                "的名字叫什么来着",
                "是谁",
                "你记得他叫什么吗",
                "的姓名呢",
                "该怎么喊",
            )
        )
    else:
        who_text = c(
            (
                "你的",
                "你的",
                "你自己的",
                "你刚才演的人的",
                "你的角色的",
                "角色的",
                "你的",
                "你现在的",
                "你这个角色的",
                "你那个角色的",
                "你用的",
                "自己在戏里的",
                "你的",
                "你的",
                "你现在这个角色的",
            )
        )
        easy = c((*ASK["ask_your_name"].split("|"), *ASK_SELF))
    if rng.random() < 0.38:
        return easy
    if who == "self" and rng.random() < 0.19:
        who_text = job + c(("的", "", "的"))
    box = c(OBJECTS)
    label = who_text + noun
    return c(
        (
            action + label,
            label
            + c(
                (
                    "是什么",
                    "呢",
                    "你还记得吗",
                    "该写什么",
                    "怎么写",
                    "是什么来着",
                    "是啥",
                    "还记得么",
                    "写哪个",
                    "怎么念",
                    "填什么",
                    "应该怎么写",
                    "你会说什么",
                    "报一下",
                    "告诉我一下",
                    "还记得不",
                    "怎么称呼",
                )
            ),
            "在" + box + "上" + action + label,
            "帮我在" + box + "上填" + label,
            "你要在" + box + "上写" + label + "，写什么",
            "要登记" + label + "该怎么写",
            action + label + "吧",
            action + label,
            "请你" + action + label,
            box + "上写" + label + "，怎么写",
        )
    )


def sample(rng):
    c = rng.choice
    kin = c(KIN)
    job = c(JOBS)
    title = address(rng).replace("@", job)
    fields = []
    role = "plain"
    wipe = "none"
    ask = "none"
    short = False
    words = ["", "", ""]
    action = rng.random()
    kind = c(("cat", "knight", "villain"))
    animal = c(ARCHETYPES["alias_" + kind].split("|"))
    if action < 0.11:
        from .speaker_data import draw

        while True:
            text, label, _, _ = draw(rng)
            if (
                label not in ("cat", "knight", "villain", "named", "role_exit", "role_keep", "identity")
                and len(list(symbols(text))) < 85
            ):
                break
        return Example(text)
    if action < 0.21:
        from .theatre_train import line

        while True:
            text, cue, _ = line(rng, True)
            if cue not in (
                "enter_cat",
                "enter_knight",
                "enter_villain",
                "enter_named",
                "exit",
                "stay",
                "identity",
                "my_name",
                "your_name",
            ):
                break
        return Example(text)
    if action < 0.39:
        words[0] = new_name(rng)
        fields.append(c(MINE).replace("~", new_name(rng)).replace("#", words[0]))
        if rng.random() < 0.26:
            words[2] = new_name(rng)
            fields.append(kin + "叫" + words[2])
    elif action < 0.455:
        words[2] = new_name(rng)
        fields.append(
            c(("我", "我的", "那位", "那个", "", "我们", "旁边的", "我认识的", "之前的"))
            + kin
            + c(("叫", "叫作", "名字是", "名叫", "小名叫", "叫做", "外号是", "的名字是", "的名字叫"))
            + words[2]
        )
    elif action < 0.625:
        op = c(LEAD) + c(CAST)
        if rng.random() < 0.50:
            role = kind
            if rng.random() < 0.35:
                words[1] = new_name(rng)
                fields.append(
                    op + c(("名叫", "叫作", "叫", "一个叫", "名为")) + words[1] + "的" + animal
                )
            else:
                fields.append(
                    op
                    + c(
                        (
                            "",
                            "一只",
                            "那只",
                            "一个",
                            "一个小",
                            "我的",
                            "我们这边的",
                            "凶巴巴的",
                            "神秘的",
                            "戴眼镜的",
                            "戴帽子的",
                            "故事里的",
                            "舞台上的",
                            "那个",
                            "失落的",
                            "会笑的",
                            "山里的",
                            "跟我一起冒险的",
                            "你最喜欢的",
                            "看守城堡的",
                            "不服输的",
                            "长头发的",
                            "藏起来的",
                        )
                    )
                    + animal
                )
        else:
            role = "named"
            words[1] = new_name(rng)
            fields.append(
                op
                + c(
                    (
                        job,
                        job,
                        job,
                        job,
                        "",
                        "名叫",
                        "叫",
                        job + "，叫",
                        job + "，名为",
                        job + "名叫",
                        "那个" + job,
                        "一名" + job,
                        "我们村的" + job,
                        "这位" + job,
                    )
                )
                + words[1]
            )
        if rng.random() < 0.22:
            words[0] = new_name(rng)
            fields.append(
                c(("我演", "我是", "我叫", "那我当", "我扮演", "而我是", "你叫我", "我在这里叫"))
                + words[0]
            )
    elif action < 0.675:
        words[1] = new_name(rng)
        fields.append(c(YOURS).replace("~", new_name(rng)).replace("#", words[1]))
        if rng.random() < 0.22:
            words[0] = new_name(rng)
            fields.append("我叫" + words[0])
    elif action < 0.745:
        role = "exit"
        fields.append(c(EXIT).replace("@", animal))
    elif action < 0.78:
        role = "stay"
        fields.append(c(STAY).replace("@", animal))
    elif action < 0.81:
        wipe = c(("peer", "self"))
        fields.append(
            c(CLEAR["erase_my_name" if wipe == "peer" else "erase_your_name"].split("|")).replace(
                "@", new_name(rng)
            )
        )
    if (
        not fields
        or (role == "exit" and rng.random() < 0.54)
        or (rng.random() < 0.065 and wipe == "none")
    ):
        ask = c(("peer", "peer", "self", "self", "other"))
        if rng.random() < 0.55:
            fields.append(question(rng, ask, kin, job))
        else:
            fields.append(question(rng, ask, kin, job))
            fields.append(c(TERSE))
            short = True
    if len(fields) > 1 and ask == "none" and rng.random() < 0.4:
        fields.reverse()
    if rng.random() < 0.45:
        fields.insert(
            0,
            c(
                (
                    title,
                    c(
                        (
                            "哎",
                            "刚才",
                            "话说",
                            "嘿",
                            "不对",
                            "请问",
                            "好",
                            "换一下",
                            "你好",
                            "我想了想",
                            "等等",
                            "好了",
                            "这次",
                            "来吧",
                            "另外",
                            "等会",
                            "朋友",
                            "没关系",
                            "对了",
                            "谢谢",
                            "哈喽",
                            "来玩个游戏",
                            "咱们做个练习",
                        )
                    ),
                    fragment(rng),
                )
            ),
        )
    if rng.random() < 0.67:
        fields.insert(
            c((0, 0, len(fields) if ask == "none" else 0, len(fields) if ask == "none" else 0)),
            fragment(rng),
        )
    if rng.random() < 0.16:
        fields.append(fragment(rng))
    text = c(PUNCT).join(fields) + c(
        ("", "。", "？", "！", "吗", "啊", "吧", "呀", "。", "呢", "喵", "~", "")
    )
    if len(list(symbols(text))) > 94 or any(t and text.count(t) != 1 for t in words):
        return sample(rng)
    return Example(text, role, ask, short, tuple(words), wipe)
