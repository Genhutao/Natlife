"""Training-only contrasts for the next event in a social exchange."""

from random import Random

from .affective_extend import wider

NAMES = "兰心 孟凡 栗子 冬青 阿留 何文 梁栋 周冰 程然 晨曦 安霖 阿萝 唐昊 方月 金溪 沙棠 褚青 白川 沐沐 乔禾 汉生 尹霏 佳禾 张旭 纪诚 蒋汐 凌舒 郑瑶 雨生 张静 沈知秋 齐秋水 丁雨涵 司徒安 欧阳羽 木子 夏晓梅 周青果".split()
MOODS = {
    "nervous": "绷得紧|慌了神|心里直打鼓|紧张|手心全是汗|慌了|乱了阵脚|抓瞎|有点慌|六神无主|忐忑|方寸大乱|慌得不行|心里发毛|心跳好快|像热锅上的蚂蚁",
    "worried": "放不下心|忧心忡忡|愁得慌|有点担忧|发愁|担心|心里没底|操心",
    "afraid": "害怕|吓得腿软|怕得要命|被吓到了|心惊胆战|吓坏了|胆战心惊|有点怕",
    "relieved": "放下心了|松了口气|如释重负|心里那块石头落地了|终于能喘口气了|轻松多了|踏实了|不再紧张了|缓过来了",
    "sad": "难过|失落|心里很不是滋味|心酸|想哭|伤心|心情低落|好沮丧|不开心|鼻子一酸|心里空落落的",
    "angry": "生气|一肚子火|气炸了|气不打一处来|火冒三丈|恼火|气坏了|气得发抖",
    "hurt": "委屈|心里憋屈|觉得冤|受伤|心里委屈极了|有苦说不出",
    "lonely": "孤独|觉得孤单|有点落寞|寂寞|感觉没人陪|觉得自己孤零零的",
    "happy": "高兴|开心|乐坏了|兴奋|心里美滋滋的|美得冒泡|特别激动|欢喜|喜出望外|笑得停不下来",
    "calm": "平静|心静了|心里很安宁|没什么波澜|心如止水|心态很稳",
    "tired": "累坏了|疲惫|精疲力尽|累得动不了|没劲儿|筋疲力尽|好累|又困又乏",
}
PRESSURE = "考试|汇报|比赛|面试|典礼|演讲|上课|答辩|直播|彩排|路演|录制|签约|集合|会议|展览|出发|答题|轮到我".split(
    "|"
)
MISS = "资料弄丢了|衣服忘带了|门票找不着|钥匙落在车上|台词全忘了|稿子没写完|手卡掉了|证件还在宿舍|电脑开不了机|文件坏了|找不到笔记|课本没带|车还堵着|手机关机了|道具不见了".split(
    "|"
)


def lesson(r: Random):
    def choose(words):
        return r.choice(words.split("|"))

    name = (
        r.choice(NAMES)
        if r.randrange(3)
        else "".join(
            r.choices(
                "张刘蓝梅风舟小周唐李安丁秦温何莫梁莹白玉许方叶琴齐花阳顾晓杨华清淮曾秋荷苏君茵贺绵熙蝶川岳萧茉",
                k=r.choice([2, 2, 3]),
            )
        )
    )
    who = r.choice((name, name, name, "他", "她", "对方", "我同学", "同事", "朋友"))
    actor = who if who == name else ""
    a, b = r.sample(list(MOODS), 2)
    x, y = choose(MOODS[a]), choose(MOODS[b])
    prefix = choose("||嗯，|那个，|其实|不对，|对了，|等一下，|你听我说，|唉，|怎么说呢，|好吧，")

    def mark(words, *args, ref="", me="keep", other="keep", ask="plain"):
        text = prefix + choose(words) + choose("||！|。|……|啊|呀|呢|？|吧。|~|？")
        return (text, me, other, ask, *args, ref)

    k = r.randrange(100)
    if k < 27:
        text, me, other, ask = wider(r)
        return text, me, other, ask, "base", ""
    if k < 38:
        lead = choose("我|我现在|我有点事，|我这边|我还|我想知道，||我这会儿|那我|有件事，")
        want = choose("可以|能|能不能|可不可以|方便|现在能|可否|可不可以先|可以再")
        way = choose("问你|问一下|请教你|请教一下|跟你说|问问你|跟你聊|请你听我说|问")
        thing = choose(
            "个事|一件事|个问题|个小问题|一点事情|一件事情|个事情|几句|点事|两件事|点别的|个傻问题|几个问题|点东西|句话|个私人的问题"
        )
        return mark(
            choose(
                f"{lead}{want}{way}{thing}吗|{lead}{want}{way}{thing}么|{lead}{want}{way}{thing}不|{lead}想{way}{thing}，方便吗|{lead}想{way}{thing}|打扰一下，有{thing}想{way}|你有时间听我说两句吗|让我问你{thing}好不好|我有{thing}想请教，可以吗|我如果说点事你愿意听吗"
            ),
            "invite",
        )
    if k < 48:
        return mark(
            f"谁的心情跟原来不一样了|和刚才比，谁的情绪有变化|后来谁的感受有了变化|谁改变了心情|谁刚刚修正了自己的感受|我们当中情绪变了的是哪一个|我们俩到底谁变了心情|谁的感受变了|刚刚改口的是谁|对比之前谁的心情有改变|心情有变的是我还是{who}|刚才谁的情绪变了|谁现在感觉和开始不同了|我俩谁的情绪前后不一样|我俩谁的心情变了|跟之前相比谁改了说法|谁的心境有了转变",
            "delta",
        )
    if k < 60:
        peer = bool(r.randrange(2))
        person = who if peer else "我"
        old = bool(r.randrange(3) == 0)
        if old:
            return mark(
                f"更正前{person}是什么心情|{person}先前心情如何|{person}一开始的感受呢|{person}上一种情绪是什么|之前{person}是什么感觉|改口之前{person}的感受是什么|那{person}原先呢，啥心情|在此之前{person}的情绪是什么",
                "prior_peer" if peer else "prior_self",
                ref=actor if peer else "",
            )
        return mark(
            f"只看{person}的情绪|你只分析{person}的感受|那{person}现在的感受呢|请只说{person}的心情|{person}现在什么感觉|单说{person}，心情如何|{person}现在感觉怎样|专门说下{person}现在的情绪|就说说{person}的感受|{person}当下是啥心情|那{person}是什么情绪|单独讲讲{person}现在的感觉|{person}心情怎么样|{person}的感受呢|我问的是{person}的情绪",
            "present_peer" if peer else "present_self",
            ref=actor if peer else "",
            ask="ask_other" if peer else "ask_self",
        )
    if k < 70:
        return mark(
            f"{who}说自己{x}，我倒是{y}|{who}说她{x}，我其实{y}|{who}刚说他{x}，我挺{y}的|{who}现在{x}，我反而{y}|{who}的心情是{x}，我的感受是{y}|我现在{y}，{who}却{x}|我说我{y}，{who}说自己{x}|{who}{x}，我{y}|我{y}，可{who}{x}",
            "report",
            ref=actor,
            me=b,
            other=a,
        )
    if k < 81:
        if r.randrange(2):
            return mark(
                f"刚才说反了，我是{x}|改一下，我现在{x}|我现在真的{x}|我说错了，其实我{x}|算了，跟你讲实话，我{x}|我现在的感受是{x}|我又开始{x}了|后来我{x}|现在换成我{x}|我{x}，真的|我没{y}，是{x}|我现在不是{y}，而是{x}",
                "report",
                me=a,
            )
        return mark(
            f"{who}说现在{x}|刚才没说清，{who}其实{x}|{who}说自己很{x}|{who}后来{x}了|{who}自己也说{x}|{who}此刻感到{x}|{who}说刚才讲错了，现在{x}|{who}看着挺{x}的|说错了，{who}是{x}",
            "report",
            other=a,
            ref=actor,
        )
    if k < 88:
        situation = r.choice(PRESSURE)
        issue = r.choice(MISS)
        lead = choose(
            f"{situation}快到了，{issue}|马上就要{situation}了，可是{issue}|还有两分钟就{situation}了，{issue}|{issue}，眼看要{situation}了"
        )
        mode = r.choice(("nervous", "nervous", "nervous", "relieved", "worried"))
        tail = choose(MOODS[mode])
        if mode == "relieved":
            lead += "，还好有人帮忙"
        return mark(
            f"{lead}，我这下{tail}了|{lead}，这可{tail}了|{lead}，我{tail}了|{lead}，我一下子{tail}",
            "report",
            me=mode,
        )
    # Close negatives include real questions, references to a role or name,
    # fictional feelings, negation, unrelated change and other speech acts.
    return mark(
        f"我想问你{name}叫啥|我能问问你几岁了吗|你可以问我一个问题|我问过你哪件事|你有事情想问我吗|我不想问你任何事|现在先别问|我想问{name}个事|我可以知道你的名字吗|我刚才问了你什么|你扮演谁来着|我能不能问问你喜欢什么|请重复你刚才的话|能理解我的话吗|{who}问我一个问题|你记得刚才谁喜欢我吗|谁的地点改了|谁的决定变过|刚才改的是谁的名字|谁先改变了目标|心情到底能不能改变一个人|为什么会有这种情绪|谁负责情绪观察|请你扮演一个{x}的人|如果我{x}你会怎么办|这次情绪测试几分|{who}说的那本书叫什么|这时候应该说什么|请问怎么做饭|{who}把什么带回去了|可以教我这个吗|我想问你之前的那个地址在哪里|我爱吃什么|我能问一下昨天几点了吗|请教下你是谁|你刚才扮演谁|你能问我件事吗|我说我{x}了吗|别老问我感受|那我呢|谁的东西变了|只复述{x}|把{x}翻译成英语|你还记得我的名字吗|请扮演我问你件事的样子|你叫啥|有人说我可以问你问题|我能问你件事吗这几个字怎么翻译",
        "base",
    )
