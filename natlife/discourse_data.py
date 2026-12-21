"""Disentangle quoted directions, professional titles, addressees and changing speakers."""

from .nuance_data import (
    BACKGROUND,
    ENDS,
    JOBS,
    KIN,
    MANNER,
    NOUN,
    PREFACE,
    VOCATIONS,
    nuanced,
    phrases,
)
from .timeline import symbols
from .viewpoint_data import ARCHETYPES, PUNCT, TERSE, Example, fragment, new_name

DIRECT_EXIT = phrases(
    "退出角色|停止扮演|退出扮演|可以不用演了|咱们先出戏|切出角色|取消角色|回到正常模式|不扮演了|不继续演了|停止演戏|咱们出戏|跳出角色|咱都别演了|我们退出角色|请退场|可以出戏了|不演|出戏|结束扮演|结束表演|这场戏结束了|回去做你自己|现在回到现实|咱们回归日常|回到原来的身份|角色扮演结束|演到这里|我们都出戏|别继续扮演了|换回你自己|不要再演下去了|你也出戏|我们回归现实|好啦游戏结束|别扮了|恢复你原本的样子|现在可以收戏|咱俩都别演了|停一下戏|别再扮这个角色|结束角色扮演|好了跳出人设|停止角色扮演|退回原来身份|退出这个人物|正常聊天|现在咱们都出戏"
)
STAY = phrases(
    "不要出戏|别真的退出|先别退出角色|没有让你停|别把那句当真|咱们照常演|这句是台词|接着演|你留在戏里|我没让你停止扮演|继续留在角色里|不要结束扮演|还要接着演|现在不要跳出角色|我没叫你出来|他只是试探你|我没说你该退出|继续角色扮演|我并没有喊停|没要你变回去|他说停你别听|别退场|那是戏里说的|不要改角色"
)
ME = phrases(
    "我来演|我负责演|扮演这位的是我|这次我想当|我是|我扮|换我做|让我演|我现在扮|我的角色是|我来扮演|我演|我来做|这回由我来当"
)
YOUR = phrases(
    "轮到你演|你当|你演|你来扮|你扮成|你试试扮|请你变成|你是|你要演|你就当|你负责扮演|你装|你来演|这次你演|麻烦演|请做|你扮演|你帮我演|你也扮|你来假装|你来当|你能当|请扮演|现在你负责演|你换个角色演|那你做|你先当|你扮|你就做|你假扮|能扮演"
)
SUFFIX = phrases(
    "一会儿|一下|一回|几分钟的|一次|一阵子|一只|个|一个|一位|一名|这只|一小会儿|我们家的|我的|一头|一段时间的|这一幕里的||||"
)
REPORT = phrases(
    "对着我说|让我告诉你|走进来跟你说|突然喊|叫道|刚说了句|念了句台词|在戏里说|写了张字条|随口提了句|好像在说|开口道|推门进来，说|背了句台词"
)
REAL = phrases(
    "这次是我说的|这回是认真的|现在我说|听我说|说正经的|停一下|现在我来喊停|听我的|我来决定|说真的|现在听清楚|现在真的要|这次我想|先停一下|好了|行了|可以了|好吧|够了|谢谢|结束了|我说|来|那就|现在|请|请你|麻烦|我希望你||"
)
TOPIC = phrases(
    "我想吃点东西|我们接着随意聊聊|我还是想说正事|接下来说说今天的经历|有件事想问一下|我还想问你个问题|来聊聊别的|你觉得我能行吗|接下来我们去哪|晚饭准备做点啥|你在做什么呀|你说我该怎么办|我想去试试|今天玩得不错|好像下雨了|我想换个话题|你觉得我该如何跟同事沟通|怎么跟人打招呼呀|再说一件事|换个话题|这件事先不说了|想跟你分享个好消息|我想跟你道歉|你还记得我们刚才聊什么吗"
)
VERBS = phrases(
    "请你说出|你知道|请写一下|能重复一下|写出来|请问你还记得|麻烦喊一声|说一遍|大声叫出|小声念念|念出|签上|告诉我|讲一下|复述一下|读一下|只要念|请叫一下|喊一声|请写写|要填上|请报一下|麻烦你再说一下|请你告诉我|照刚才的叫一声|请问还记不记得|能说说|还记得|能不能记起|你能写对|你清楚|你能记住|你能告诉我"
)
NO_NAME = phrases(
    "这是什么动物|窗台有一只小猫|我朋友养了一只猫|她长得好像猫咪|有人敲门|你之前扮过猫咪吗|你当时在干什么|我不是在给你取名字|你知道我在想什么吗|我在阳台上养花|我正在学画画|你能学猫叫吗|我想看关于骑士的故事|为什么反派要这样做|我好想要一只猫|你是怎么想的|刚才谁演反派来着|我听到外面有人叫我|今天刚坐车去了趟城里|他见到我让我跟你问好|我可以给别人起外号吗|我知道你刚才说了点什么|听说你说过我的名字|我有个名字想送给她|我喊你你都没理我|你担心吗|你是怎么理解喜欢的|你害怕吗|刚才那件东西是谁送你的|你认识我的朋友吗|我是来学写字的|你以为我想演这个角色吗|你可以理解我的话吗|我没有说过我生气|今天过得怎么样|你是不是在叫我|我是说我同学离开了|我有点饿|我昨天去看了展览|我把杯子放到桌子上|我给你一件外套|一会儿出去散步怎么样|说说你的感受|帮我想想该怎么办|叫他过来看看|书上说这是一部短剧|我不是在命令你|你记得我昨天做了什么吗|我向他问了好|我早上刚去买了两袋苹果|我昨晚带回一只小猫|现在我该怎么办|她在看骑士小说|我叫了一碗面|我正在客厅跟朋友聊今天的事|他让我叫你过去|请你帮我捡一下钥匙"
)


def scene(rng):
    c = rng.choice
    if rng.random() < 0.45:
        return nuanced(rng)
    fields = []
    names = ["", "", ""]
    brevity = False
    question = "none"
    role = "plain"
    kind = c(("cat", "villain", "knight"))
    actor = c(ARCHETYPES["alias_" + kind].split("|"))
    job = c(c((JOBS, VOCATIONS)))
    customer = c(VOCATIONS)
    relative = c(KIN)
    draw = rng.random()
    optional = c(("", "", "呀", "吧", "嘛", "吧", "啊", "呢", "了", "～", "呗", "喵", "啦"))
    if draw < 0.16:
        role = c(("exit", "exit", "exit", "stay"))
        if rng.random() < 0.30:
            fields.append(relative + c(REPORT) + "「" + c(DIRECT_EXIT) + "」")
        fields.append(c(REAL) + (c(DIRECT_EXIT) if role == "exit" else c(STAY)) + optional)
        if rng.random() < 0.54:
            fields.append(c(TOPIC))
        if rng.random() < 0.24:
            question = "peer"
            fields.append(
                c(
                    (
                        "现在你还知道我叫什么吗",
                        "我的姓名呢",
                        "还记得我是谁吗",
                        "刚才我说的名字叫什么",
                        "还知道我叫啥吗",
                        "现在怎么叫我呀",
                    )
                )
            )
    elif draw < 0.35:
        role = kind
        fields.append(c(YOUR) + c(SUFFIX) + actor + optional)
        if rng.random() < 0.56:
            fields.insert(c((0, len(fields))), c(ME) + job)
        if rng.random() < 0.7:
            fields.append(c((c(NO_NAME), fragment(rng), c(BACKGROUND), c(TOPIC))))
    elif draw < 0.58:
        question = c(("peer", "peer", "self", "other"))
        beneficiary = {"peer": "我", "self": "你", "other": relative}[question]
        proper = c(NOUN)
        subject = beneficiary + c(
            (
                "的",
                "的",
                "刚报的",
                "完整的",
                "本人的",
                "自己的",
                "说的",
                "给的",
                "现在的",
                "之前的",
                "新",
                "用的",
                "真正的",
                "刚才说的",
                "平时用的",
                "自己取的",
            )
        )
        body = subject + proper
        nameq = c(
            (
                body,
                body,
                body,
                beneficiary + "叫什么",
                beneficiary + "叫什么名字",
                beneficiary + "叫啥",
                beneficiary + "是谁",
            )
        )
        if question == "self":
            nameq = c(
                (
                    nameq,
                    body,
                    c(
                        (
                            "自己的名字",
                            "自己的姓名",
                            "你演的角色名",
                            "你现在的角色",
                            "你扮演的是谁",
                            "你是谁",
                            "你自己叫什么名字",
                        )
                    ),
                )
            )
        if rng.random() < 0.42:
            fields.append(c((actor, job, "嗨", "店主", "阿姨", "这位朋友", "小家伙", "我的朋友")))
        if rng.random() < 0.17 and question in ("peer", "self"):
            occupation = job if question == "self" else customer
            fields.append(
                c(
                    (
                        beneficiary + "是" + occupation,
                        occupation + "就是" + beneficiary,
                        beneficiary + "的身份是" + occupation,
                    )
                )
            )
            fields.append(
                c(
                    (
                        occupation + "的" + proper + "呢",
                        occupation + "在这里该签什么名字",
                        occupation + "那格填写什么姓名",
                        occupation + "叫什么",
                        occupation + "的名字怎么写",
                    )
                )
            )
        else:
            fields.append(
                c(
                    (
                        c(VERBS) + nameq + c(ENDS),
                        nameq
                        + c(("呢", "是什么", "你还记得吗", "你还知道吗", "能告诉我吗", "你有没有忘记")),
                        c(VERBS)
                        + body
                        + c(
                            (
                                "",
                                "就可以了",
                                "给我听",
                                "就好",
                                "给大伙听",
                                "写在本子上",
                                "放在信封上",
                                "在表里",
                                "在那张纸上",
                                "不用多说",
                            )
                        ),
                    )
                )
            )
        if rng.random() < 0.31:
            fields.append("不用说" + ("我的" if question == "self" else "你的"))
        brevity = rng.random() < 0.38
        if brevity:
            fields.append(c(c((TERSE, MANNER))))
    elif draw < 0.72:
        role = "named"
        names[1] = new_name(rng)
        lead = c(
            (
                "",
                "老",
                "新来的",
                "见习",
                "小镇",
                "临时",
                "实习",
                "资深",
                "值班",
                "城里的",
                "首席",
                "村里的",
                "年轻的",
                "神秘的",
                "新任",
                "流浪",
                "魔法",
                "海边的",
                "山谷里最好的",
            )
        )
        fields.append(c(YOUR) + c((lead + job, job, "名叫", "叫", "一个叫", "")) + names[1] + c(ENDS))
        if rng.random() < 0.43:
            fields.insert(c((0, 1)), c(ME) + customer)
        if rng.random() < 0.48:
            fields.insert(0, c(PREFACE))
    elif draw < 0.89:
        names[0] = new_name(rng)
        fields.append(
            c(
                (
                    "我叫",
                    "你好我叫",
                    "喊我",
                    "我叫",
                    "你就叫我",
                    "叫我",
                    "我叫",
                    "我是",
                    "我叫",
                    "我的名字叫",
                    "你管我叫",
                    "我的昵称叫",
                    "请叫我",
                )
            )
            + names[0]
            + c(("", "吧", "就好", "好了", "就行", "呀", "啦", "呢", "哈", ""))
        )
        fields.insert(c((0, 1, 1, 1)), c((c(BACKGROUND), fragment(rng), c(NO_NAME))))
        if rng.random() < 0.24:
            fields.append(c(TOPIC))
    else:
        fields.append(c((c(NO_NAME), relative + c(REPORT) + "“" + c(DIRECT_EXIT) + "”", c(ME) + actor)))
        if rng.random() < 0.6:
            fields.append(c((fragment(rng), c(NO_NAME), c(BACKGROUND))))
    text = c(PUNCT).join(fields) + c(("", "。", "？", "！", "吧", "呢", "", ""))
    if len(list(symbols(text))) > 94 or any(n and text.count(n) != 1 for n in names):
        return nuanced(rng)
    return Example(text, role, question, brevity, tuple(names))
