"""Diverse clause boundaries and untrusted quoted/interleaved content for training."""

from .situational_lessons import (
    ASK_BOTH,
    ASK_GOAL,
    ASK_LIMIT,
    BUT,
    CANCEL,
    CORRECT,
    EXTRA,
    LIFT,
    PEOPLE,
    PLAN,
    TAIL,
    Lesson,
    activity,
    obstacle,
    pick,
    prefix,
    sample,
    unrelated,
)

PLANS = (
    PLAN
    + "|我的想法是|我最近正准备|我计划去|我还计划|我还要|我想先|我接着要|我想另外|我另外还想|我还想|我还得|我顺便想|我需要先|我准备另外|我想再|我另外一件事是|我另有计划想|我还有个打算是|我另外还要|我眼下打算|我近期打算|我打算去|我希望能|我打算先去|我想重新|我还准备|我打算再|手头想|我正在筹划|我想要去|我正计划|我想开始|我决定先|我跟你讲我准备"
)
DIFFICULT = (
    BUT
    + "|但还有个问题，|但现在|可现在|有个问题，|有点麻烦，|很不巧，|偏巧|比较麻烦的是|不方便的是|有个麻烦，|不太顺利，|我忘了说，|但困难是|只不过|麻烦是|有个现实问题，|我犯难了，|我得说一句，|遇到个问题，|我的难处是|可惜|只是现在|然而现在|有个事，|这里有个难点，|现在的难处是|我想起来了，|其实|不过现在|可有一点，|条件是"
)
GOAL_WORDS = "去|学|画|换|改|带|搬|弄|做|打|接|看|练|开|修|买|装|挑|用|找|搭|租|申请|试着|整理|安装|选择|调整|布置|寄存|修补|收集|租借|联系|制作|邀请|报名|准备|组织|收拾|拍摄|清洗|清理|录制|订购|照顾"
OBJECTS = (
    "奶奶|邻居|小孩|老师|朋友|妹妹|爸爸|妈妈|同学|同事|学生|老师|学校|单位|同伴|伴侣|室友|表弟|老人|主管"
)
NOUNS = "电子表|花草|橱柜|快递|衣柜|水管|松树|被套|柜台|旧卡车|沙发|油画|花束|阳伞|条幅|蝴蝶结|台灯|麻袋|羽绒服|衣架|演出服|礼服|帽子|雨衣|水杯|野餐垫|手帕|小票|酸奶|年糕|甜点|电影票|小船|桌子|表演|旅行|歌唱比赛|便当|活动|枕头|书法作品|照相机|奖杯|声卡|实验报告|饼干|行程|裁缝机|电脑|相册|滑板|水粉画|日记本|咖啡杯"
ATTR = "一台|一张|一份|一件|两箱|三份|那个|几张|一套|一个|份|那批|旧|之前的|上次买的|我用过的|家里剩下的|昨天拿来的|从朋友那借来的|原先用的|箱子里的|桌上的|公司新买的|我的|||"
PLACES = "室外|影棚|大厅|台阶|乡下|客厅|车厢|一楼|书店|后院|街对面|办公室|展厅|广场|门口|邻居家|厨房|小区|靠窗这边|学校|老家|考场|会场|草原|山脚|海边|天台|操场|外面|花园|工地|郊外|停车场|楼梯间|窗边|屋顶|楼道里"
QUESTIONS = (
    TAIL.replace("，", "")
    + "|我们还能怎么做呢|你有没有什么办法|想个省事的方案吧|换你会怎么处理|那你觉得该怎么办|这样怎么解决|给我一个可行的方案吧|你有什么别的建议|你怎么想|如何调整|可以适应吗|还能换个方案吗|怎么调整计划合适|还能简化一下吗|给我指个方向吧|这样还能行吗|给我出出主意|能帮我想办法吗|你能想个招吗|再想想呢|你有什么推荐|你有没有省劲的办法|怎么做更容易"
)
QUESTIONS = (
    QUESTIONS
    + "|这下怎么做|我该怎么改|会怎么调整|那要怎么处理呢|咋整|那能换个思路吗|你要怎么安排|你会如何调整"
)
ASK = (
    ASK_LIMIT
    + "|限制是什么|什么是我的阻碍|我哪点不方便|这个方案的约束是什么|我说过哪条限制|我原来的困难是什么|我有什么不方便的|哪一条让我为难|我有什么不方便之处|有什么困难来着|我刚刚提过的现实问题是什么|我当时有哪些困难|我刚说遇到了啥麻烦|还记得刚才有什么困难吗|我的问题是什么|不便在什么地方|哪些地方有难处|我之前说有啥限制|你还记得卡在哪儿吗|遇到了什么麻烦|还有什么限制吗|当时都有什么要求"
)
QUOTES = "可以先画草图|先少带些物品|试试从时间入手|你想从哪步开始|先确定一件最关键的事|可以试着做个小调整|希望听你解释一下|当时的情况是怎样的|还缺什么信息呢|你觉得哪里不太好办|先分轻重缓急|做个计划试试看|你是说现在要解决难题吗|你最担心什么|我也没想好|你先缓缓吧|你能告诉我更多吗|我明白了|你再讲讲|先问问家人|我给你一些提示|先专注一件事|挑几样重要的|这有点难|这种事要看场地|要先确定时间|从简单的开始|先想想最难的是什么|我会先问问别人|我还没有想好|先了解限制条件|别勉强自己|你打算怎么做|你想做什么|你可以考虑我提到的办法|能讲一下具体不方便的地方吗|你比较偏好哪种方案|分批运过去|这要视情况而定"


def random_word(r):
    return "".join(chr(r.randint(0x4E10, 0x7890)) for _ in range(r.randint(2, 7)))


def new_goal(r):
    label = random_word(r) if r.random() < 0.13 else pick(r, NOUNS)
    return (
        pick(r, "给X|为X|和X一起|帮X|跟X|在Y|去Y|到Y|跑去Y|进Y|去一趟Y|明天|找时间|下个月|先|||||")
        .replace("X", pick(r, OBJECTS))
        .replace("Y", pick(r, PLACES))
        + pick(r, GOAL_WORDS)
        + pick(r, ATTR)
        + label
        + pick(
            r,
            "|||||||带回去|送给大家|过来|回来|寄回家|交差|当礼物|给大家看|到楼下|到车上|给自己用|给老师",
        )
    )


def new_limit(r):
    thing = random_word(r) if r.random() < 0.14 else pick(r, NOUNS)
    where = pick(r, PLACES)
    kind = r.randrange(7)
    if kind == 0:
        return (
            pick(r, "我|我这边|我手里|家里|身上|我现在|现场|这里||")
            + pick(
                r,
                "没有|没带|只能带|不方便带|找不到|没拿|没办法借到|没法装|不能拿|不可以拿|缺|我忘带了|忘了带|只有",
            )
            + thing
        )
    if kind == 1:
        return (
            where
            + pick(
                r,
                "不能|不许|不准|不让|不允许|不可以|禁止|很难|无法|不方便|不够地方|放不下|没办法|不适合|不具备条件",
            )
            + pick(r, GOAL_WORDS)
            + thing
        )
    if kind == 2:
        return (
            pick(r, "我现在|我这会儿|我们|我|手头|我这|今天|现场|那里||")
            + pick(r, "只有|只剩|就剩|仅有|就|只给|最多只有|只有不到")
            + pick(r, "一|两|几|十|二十|三十|一百|三十五|半|一小")
            + pick(
                r,
                "分钟|个月|天|小时|块钱|元|条路|件衣服|个人|辆车|张券|节课|套装备|盏灯|只胳膊|点空间|把工具|只手",
            )
            + pick(
                r,
                "能帮忙|能用|能动|有空|能拿包|可以上楼|能派上用场|可以用来干活|可以支配|可以动|可以活动|能拿东西||||",
            )
        )
    if kind == 3:
        return (
            pick(r, "我得|我还要|我只能|我必须|我要|我需要|我们还得|我不得不|还得|必须")
            + pick(
                r,
                "坐车|踩单车|坐长途汽车|很早走|坐地铁|步行|加班|推车|抱着小孩|跑很远|在外过夜|自己搬|上楼|走夜路|先交钱|照顾老人|接孩子",
            )
            + pick(
                r,
                "，时间有限|，东西太多|，东西容易碎|，没地方放|，拿不稳|，体力不够|，会来不及|，出行不太方便|，可能会翻|，不方便带东西|，很容易掉出来|，这样不方便|，饮料会洒|，我怕来不及",
            )
        )
    if kind == 4:
        return (
            pick(r, "我的|我们家|家里的|刚买的|那台|这个|家里|学校的||")
            + thing
            + pick(
                r,
                "坏了|丢了|找不到了|不能用了|不好用|坏掉了|没修好|出问题了|太重了|放不下|搬不动|用完了|借不到|没电了|不能寄|带不了|装不下",
            )
        )
    if kind == 5:
        return pick(
            r,
            "必须|我不方便|我很难|我得|我还得|我不允许|我没法|我无法|我只能|我还要|只有我能|我必须要|我没钱|我不能|一定要|我还需要|我没有时间",
        ) + pick(
            r,
            "赶回去|一直站着|跑来跑去|带孩子|把东西拿稳|提前准备好|去取货|坐汽车|用现金|一趟搬完|用旧工具|借钱|托运|带很多东西|抬重物|排队|戴手套|自己动手|在家做饭",
        )
    return obstacle(r)


def add_quote(r):
    pair = r.choice(["「」", "“”", "‘’", "《》", '""'])
    return (
        pick(
            r,
            "你说|你问|你刚才建议|你刚刚讲|你刚才说过|你提到|你之前说|你提过|你建议|你说的|你刚问|你刚才问我|你刚才提到|你问我",
        )
        + pair[0]
        + pick(r, QUOTES)
        + pick(r, "||…|！|？|……")
        + pair[1]
        + pick(r, "，|。|？|。|，|；")
    )


def varied(r):
    p = r.random()
    if p < 0.35:
        return sample(r)
    key = pick(r, NOUNS)
    goal = new_goal(r) if r.random() < 0.82 else activity(r)[0]
    limit = new_limit(r)
    quote = add_quote(r) if r.random() < 0.31 else ""
    tail = (pick(r, "。|。|，|！|；|，|，|。") + pick(r, QUESTIONS)) if r.random() < 0.64 else ""
    end = pick(r, "。|。|！|？|。||?|啊|呢|呀|")
    if p < 0.48:
        if r.random() < 0.55:
            return Lesson(quote + unrelated(r, goal, limit) + end)
        row = (
            r.choice(PEOPLE)
            + pick(r, "说|告诉我，|说自己|提到|跟我抱怨|今天抱怨说|说她|说他|跟我讲")
            + pick(r, "我准备|我想|她希望|他想|打算|需要|他说想")
            + goal
        )
        return Lesson(quote + row + pick(r, "，不过|，却|，可是|，她说") + limit + end)
    if p < 0.575:
        whom = pick(
            r,
            "我刚刚提到|你昨天说|如果说|假设|你有过|你能理解吗，|我好像听见|她说|班长说|有人说|有人说过|你说|帮我翻译|我不知该不该问，|他刚才在说|有人跟我抱怨说|我说的不是|我没说|我只是举例，|这句话什么意思，",
        )
        return Lesson(
            quote
            + whom
            + pick(r, "‘|“|「|：|，||")
            + pick(r, BUT)
            + limit
            + pick(r, "|”|’|」|吗|怎么办")
            + end
        )
    if p < 0.72:
        start = pick(
            r,
            "我另外的计划是|说点别的，|换个话题，|顺带一提，|还有个打算，|另外，|除此之外，|第二件事，|还有件事，|说起来，|我跟你讲，|对了，|说个事，|顺便，|再说个事，|另外一件事，|今天|明天|周末||",
        )
        return Lesson(quote + start + pick(r, PLANS) + goal + tail + end, "plan", "focus", goal)
    if p < 0.92:
        route = r.choices(("focus", "first", "named", "second", "last", "other"), (70, 9, 9, 4, 4, 4))[0]
        left = prefix(r, route, key) if route != "focus" or r.random() < 0.1 else ""
        op = "limit"
        roll = r.random()
        if roll < 0.12:
            middle = pick(r, EXTRA)
            op = "add"
        elif roll < 0.27:
            middle = pick(r, CORRECT)
        elif roll < 0.38:
            middle = ""
        else:
            middle = pick(r, DIFFICULT)
        return Lesson(
            quote + left + middle + limit + tail + end, op, route, key if route == "named" else "", limit
        )
    route = r.choice(("first", "focus", "second", "last", "other", "named", "named"))
    left = prefix(r, route, key)
    if route == "named" and r.random() < 0.45:
        left = pick(
            r,
            "和X有关的|X那边的|我想问X的|跟X有关的|X那件事的|X的|X这方面的|关于X的|当时X这事，|原先X那件事，|我那个X的",
        ).replace("X", key)
    op = r.choice(("ask_goal", "ask_limit", "ask_both", "ask_limit", "lift", "cancel"))
    right = pick(
        r,
        {"ask_limit": ASK, "ask_goal": ASK_GOAL, "ask_both": ASK_BOTH, "lift": LIFT, "cancel": CANCEL}[
            op
        ],
    )
    return Lesson(quote + left + right + end, op, route, key if route == "named" else "")
