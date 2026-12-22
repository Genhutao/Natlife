"""Independent surface fragments for role binding under arbitrary noun phrases.

Entity descriptions, surrounding clauses and time expressions vary separately.
This is a training-only module. It never reads evaluation or conversation files.
"""

from .claims import RELATIONS
from .claims_follow import sample as earlier
from .claims_lessons import ASK, LABEL, VERBS, item, literal, pick, render, unrelated
from .claims_variants import HAN, fresh

IDEAS = (
    "起先|最开始|刚才|先前|上次|原先|我最早|咱们起初|我们在前面|之前你听我",
    "假定|设想|猜想|举例|打比方|举例子|作为例子|做假设|作假设|推测|假想|假设|随口猜|随便设",
    "用的是|讲的是|时提到的|拿来当例子的是|考虑的是|里说的|的时候选了|假定的是|说的到底是|用的|里面提的",
    "哪一个|几号|哪天|哪里|哪一天|什么|哪种|哪个日期|哪个数字|哪个时候|哪儿|哪次|啥颜色|啥|哪个时间|哪项|什么日子|哪个地方|什么数|多少钱",
)
FROM = (
    "这个传言|这个消息|这事|那个信息|这件事|那个说法|刚才说的|当初那话|那个传闻|这条消息|这个情况|这番话|那次通知",
    "原先|一开始|当初|之前|是不是|究竟|是|说到底|最初|最早|最开始|当时|到底|",
    "从哪位那儿知道的|是听哪个人讲的来着|我听谁讲的|打哪位那边传过来的|是哪位说给我听的|是谁提起的|出自哪一个人|听谁讲起来的|最先是谁说的|谁传出来的|是哪位跟我说的|消息来源是哪位|谁在群里发的|是通过谁知道的|从哪位那儿传来的|听谁说的呀|谁跟你说起的|从谁那儿传出来的|谁告诉我的来着|从谁那得知的|哪个人给我的消息|是经谁的口传的",
)
NAMES = (
    "煦桦岩松河鸣之凡平颂绮林文佳铭谦俊航慈雪美万锦田涵潇羽洋陆衍榕黛晨紫月竹灵洺溪宇凡尧坤城桃年莹小金辛任苏绫哲岚时方飞雅魏游影森戴舒时宁熙橙木迟商绍雨蔓煜岑楠汐思浩齐人心喜长楼暖雅诗克星云清川山珊周肖丹"
    + HAN
)
EVENTS = "展 祭 科普展 灯节 招聘会 讲堂 雅集 竞赛 聚餐 春晚 集训 庆典 茶话会 迎新会 集市 论坛 交流会 典礼 冬令营 舞台剧 野营 晚餐 读诗会 大赛 课 体验日 大会 夏令营 见面会 营地 签售会 演出 开放日 朗诵会 年终会 试听 直播 抽奖 主题日 研讨会 比赛 会议 沙龙 活动 排练 教学日 校运会 公益跑 销售会 分享课 汇演".split()
FIRST = "中学 科技 高校 市里 合作社 街舞 夜间 棒球 公园 传统 美食 戏曲 翻译 露天 器乐 户外 街头 自行车 空手道 山里 春天 青少年 植树 拉丁舞 交响乐 职工 老年 西区 木偶 模型 天文 茶艺 读书 摄影 绘画 登山 划船 文艺 书画 集体 国庆 厨艺 围棋 野餐 假期".split()
TYPES = "家 楼 阁 店 楼下 广场 馆 里 东门 山顶 顶楼 操场 副楼 教室 市集 西口 西苑 城 河畔 礼堂 滨江 岛 道 院 厅 酒店 茶馆 洲 宫 台 剧场 会议室 亭 园 巷 北大街 入口 左岸 路口".split()


def noun(r):
    return pick(
        r, "小|阿|宋|墨|任|老|张|方|俞|沈|严|苏|申|唐|范|欧阳|林|陆|周|李|花|段|左|李|安|许|赵|韩|陈|||"
    ) + "".join(r.choices(NAMES, k=r.choice((1, 2, 2))))


def date(r):
    number = lambda n: (
        str(n)
        if r.random() < 0.42
        else ("二十" if n >= 20 else "十" if n >= 10 else "") + "一二三四五六七八九"[n % 10 - 1 : n % 10]
    )
    m = r.randint(1, 12)
    d = r.randint(1, 28)
    return (
        (number(m) if r.random() < 0.8 else pick(r, "上个|下个|本|这"))
        + "月"
        + (pick(r, "初||") if d < 10 else "")
        + number(d)
        + pick(r, "号|日|号|日|")
    )


def sample(r):
    if r.random() < 0.42:
        return earlier(r)

    def choose(x):
        return pick(r, x)

    lead = choose(
        "这么看，|我再捋一捋，|嘿，|那好吧，|那这会儿|所以说啊，|我再问一次，|诶，|我想请教一下，|既然这样，|到这步了，|我就问个事儿，|我想确认一下，|对了我想起来，|转个话题，|就问你，|嗯嗯，|所以呢，|那现在|可我还是想问，|那这下|那|再说一个，|我只想知道，|对，|||||||||"
    )
    tail = choose("？|呀|呢？|啊|？|啊？|呢|呢，你说|来着|来着？|呀？|，你能说下不|?|呢，记得吗||")
    p = r.random()
    if p < 0.135:
        return render(
            lead
            + (
                unrelated(r)
                if r.random() < 0.42
                else choose(
                    "你在生日那天会做什么|什么生日礼物你最想收到|能不能安排一场顺利的活动|已经很晚了，我去睡觉了|该怎么选活动场地|你喜欢过生日不|去年生日你吃了啥|我不记得她过生日时去哪里了|我明天过生日，请我吃饭吧|我想给她妈妈办个生日会|生日那天吃的是啥|我过生日那天去干嘛了|我该怎么办呢|我和她谁的生日比较早|那先帮我订个餐厅|上次记下的暗号是什么|假如你也有生日，你会怎么庆祝|换个称呼再喊我一次|你喜欢我吗|你跟他都喜欢我吗|我去开会了你先别回话|如果真的下雨我就不出门了|别再提日期了|讲一个古代的故事吧|明天要去江边散步|聚会还没开始，我焦虑得很|不要猜我的年龄|把这个消息告诉他|你真的能听懂我的意思吗|线索之间有什么关系|你该怎么做|我为什么要问你|她什么时候说过你傻|你刚刚讲的那个笑话不太好笑|那你知道我昨天去哪里了吗|你到底记不记得我|这两天时间很紧|过生日要花不少钱吧|昨天你讲过她的名字没有|我的生日愿望是什么|收到蛋糕我好开心|帮我把颜色改成红色|今天你有空么|你觉得周几搞活动方便|开会时要注意什么"
                )
            )
            + tail
        )
    if p < 0.205:
        return render(lead + "".join(map(choose, IDEAS)) + tail, "assumed")
    if p < 0.268:
        return render(lead + "".join(map(choose, FROM)) + tail, "source")
    if p < 0.325:
        return render(
            lead
            + choose(
                "为什么说不准啊|你看还需要什么样的证明|把有根据的部分讲清楚呗|你这么说有什么原因|你认为还欠什么依据|还需要补上哪方面的信息|现在缺个啥才能说准|为什么之前你还拿不准|用什么才能判断出来|能不能说明你缺什么|为什么这个事暂时定不了|怎么分辨出这是猜的|什么有实际证据什么只是个猜想|你刚才凭什么认为这个不明确|什么时候能确定，差什么|你怎么会知道呢|还少哪条证明材料|你又是怎么知道这事的|那这件事儿为啥没法确定啊|到底凭什么这么讲"
            )
            + tail,
            "basis",
        )
    relation = r.choice(
        RELATIONS[1:]
        + ("birthday", "birthday", "birthday", "birthday", "date", "venue", "venue", "time")
    )
    val = r.choice((literal(r, relation), fresh(r, relation)))
    x = item(r, relation)
    if relation in ("birthday", "date") and r.random() < 0.65:
        val = date(r)
    if relation == "birthday":
        x = noun(r)
    if relation in ("date", "venue", "time", "length") and r.random() < 0.9:
        x = (
            choose(
                "新的|公司|之前的|校内|那次|大区的|那场|这周的|县里|省外的|街道的|学校的|学生|镇上的|外地的|咱们的|春季|第二届|滨江|年度|暑期|||||||||"
            )
            + r.choice(FIRST)
            + r.choice(EVENTS)
        )
    if relation == "venue" and r.random() < 0.77:
        val = "".join(r.choices(NAMES, k=r.choice([1, 2, 2, 3]))) + r.choice(TYPES)
    person = "individual"
    actor = noun(r)
    if actor == x:
        actor += "老师"
    l = choose(LABEL[relation])
    label = "X" + choose("的|的|的||") + l
    stmt = label + choose("放在|确定为|是|就是|是|最终定为|定在|改成|在|定的是|定在|是|为") + "V"
    ask = (
        label
        + choose("具体是|选的是|究竟是|最后是|是|定在|定的是|确认是|现在是|是|在|")
        + choose(ASK[relation])
    )
    if r.random() < 0.52:
        stmt = choose(VERBS[relation][0])
        ask = choose(VERBS[relation][1])
    if relation == "venue" and r.random() < 0.75:
        stmt = choose(
            "X的会址在V|X最后选在V|X举办的场地在V|X就设在V|X在V进行|X要在V办|X应该在V举办|X会放到V去开|X要在V开|X地点定在V|X举办地点设在V|X准备在V举行|X的场地选了V|X办的地方选在V|X会在V举行|X在V办|X将于V召开|X的会场就定在V"
        )
        ask = choose(
            "X办在什么地方|X到底设在哪儿|X是选在哪里办|X会在哪办|X最终地址是哪里|X是在什么地方开的|X决定到哪里开|X在哪儿举行来着|X场地是哪个地方|X最后安排的会场是哪|X举办场地最后定了哪|X办的地方在哪儿|X最后的地点是啥|X定的会址在哪|X改成在哪里开|X具体是在哪儿办的|X地点敲定在哪儿|X准备在什么地方举行"
        )
    if relation == "date" and r.random() < 0.7:
        ask = choose(
            "X是哪日|X是在哪一天|X选了哪个日子|X最后安排在几号|X安排在哪天|X究竟是哪一天|X要在哪天办来着|X哪天办|X的日子是几号|X最后是在哪天|X挑的什么日子|X几月几号"
        )
    if relation == "birthday" and r.random() < 0.66:
        stmt = choose(
            "X过生日是V|X的生辰就在V|X的生日就是V|X是在V过生日的|X是V这天出生的|X的生日恰好是V|X生日正好在V|X生在V|X生日就在V|X过生日的时间是V|X是V过的生日"
        )
        ask = choose(
            "X的生日几号|X什么时候才过生日|X生日是什么日子|X生日几月几号|X哪一天过生日|X的生日是何时|X的生日到底哪天|X过生日是哪天|X的生日是哪一天|X的生日到底是哪一日|X啥时候过生日|X是几号过生日"
        )
    action = choose(
        "ask|ask|ask|ask|missing|verified|verified|corrected|conditional|conditional|report|report|assumed|source|source|statement|statement|deny|guess|test|withdraw"
    )
    if action == "ask":
        body = choose(
            "Q|Q|你清不清楚Q|你知道Q|咱们知道Q了吗|你还想得起来Q吗|你能说说Q吗|Q，你知道不|你现在有把握知道Q了吗|你知道Q了没|你记不记得Q|单说Q|所以Q|你能看出Q了吗|Q呢你还记得吗|L咱们确定了没|L有结论了没有|L你清楚了吗|你有把握确认L吗|你清楚L了么|L可以肯定了吧|L能确定下来没|L这下知道了没|现在知道L了吧|你是不是知道L了"
        )
    elif action == "missing":
        body = choose(
            "我还没给过你L|你没听过我说L，对吧|L我都没交代过|我一次也没讲过L|我不记得和你提过L|从来没说过L|以前没有交代过L|我还没提L吧|关于L我没提过|说起L，我没讲过|L完全没跟你说起过|你根本没听我讲过L|我故意没说L"
        ) + choose(
            "，你知道吗|，你能判断吗|，你能给个答复吗|，那你知道吗|。能猜到是哪天么|，所以你能说出来不|，现在能不能确定|，你能确定么|，你知道确切的消息么|，那你能猜吗|，你猜得出吗|，你有数吗|，能肯定吗|"
        )
    elif action == "assumed":
        body = choose(
            "原先的例子里Q|最早做的那个假设里面Q|按原先猜的Q|只是问假设中的L|之前L你是假定成什么来着|把最开始举例的L再告诉我一下|举例时L指的是哪个|起先我们设想的L是什么"
        )
    elif action == "source":
        body = choose(
            "我听哪个人讲起过L|L是谁跟我说起来的|打听L的那句话谁给我的|L的消息出自哪一位|L是我从谁那听说的|说L的人是哪位|L最先是听谁讲的|L是哪个人说过的|我从哪位那儿知道L的|提起L的是哪位|L是哪位告诉我的|我之前是听哪位讲L的|谁原先说起L|我记得有个人跟我说L，是谁啊"
        )
    elif action == "test":
        body = choose("S是不是|S，对不对|L真的是V吗|S，是吗|L是V没有错吗")
    elif action == "verified":
        evidence = choose(
            "签到簿|登记单|户籍资料|原始凭证|公告栏|身份证|证书|报名表|通知|登记处的原件|原始文件|记录本|清单|相关资料|文件|电子档案|档案袋|群公告|户口簿|证明|海报|票据|名单|合同|新日历|老照片|手机里的记录"
        )
        body = choose(
            "我"
            + choose("问过|核实过|刚查过|翻看了|确认了|拿到了|刚看过|翻了|特地去核对了")
            + evidence
            + choose("才知道|的时候发现|才发现|之后才确认|才确定|之后才知道|，核实过了|，现在确认||")
            + "，S|我跟他本人确认了，S|我问过本人，S|我已经核实过，S|找人确认过了，S|经查证S|我亲自去确认过，S|我是核实过的，S|查明白了，S|我可以明确地说S|我打电话核实了，S"
        )
    elif action == "statement":
        body = choose(
            "S|S|我告诉你个事，S|我提醒一下啊，S|我记得很清楚，S|我先说一遍，S|我说的是S|S，能记下吗"
        )
    elif action == "guess":
        body = choose(
            "朦胧记得S|有没可能S呢，我瞎猜的|我感觉S|猜一下，也许S|印象里S|估摸着S|我不太有把握，可能S"
        )
    elif action == "corrected":
        body = choose(
            "记错了，改一下，S|刚才那句不准确，S|之前说错了，实际上S|我弄混了，重新确认，S|哦不，改成S|搞岔了，我纠正一下，S|之前写错了。更正后是S|更正一下刚才的话，S|把L改为V|L最后改到了V|L改在V了"
        )
        if relation == "venue" and r.random() < 0.5:
            body = choose(
                "X挪到V开了|X改到V办|X这回改在V开了|X另选了V做场地|X改在V办了|X改到V举行了|X改为在V举办"
            )
    elif action == "deny":
        body = choose("确定L并非V|L不会是V|之前听说S，那是弄错了|我说了L不是V|L不是在V|我否认S")
    elif action == "withdraw":
        body = choose(
            "我撤回前面讲的L|关于L的记录取消吧|刚才说的L当没听过|我想把L的说法收回|先前提过的L一笔勾销|刚才那个L有误，我先撤销"
        )
    elif action == "report":
        body = choose(
            "P之前跟我提过S|我听P说起过S|我是听P讲S|P跟我提到，S|按照P的话，S|我听P说是S|P跟我透露过S|P跟我说起S|照P说的，S|P刚刚打电话说S|P"
            + choose(
                "在群里|在电话那头|在路上|在微信上|发邮件|当时|在语音里|昨晚|前几天|前天在路上|打电话时|昨天跟我|告诉我|跟同学|过来跟我|以前跟我|特意|和我聊天时|悄悄地|今天才跟我"
            )
            + choose("说，|说过|讲过|讲，|告诉我，|说了一句，|提到，")
            + "S|据P描述，S|听P转述，S|听P讲S|据P说S"
        )
    else:
        body = choose(
            "我们暂时假设S|我先假想S|我们先当作S|先按S考虑|暂且设想S|不妨先假设S|就当作S|如果刚好S|假使S|倘若说S|举个例，S|算作S吧|姑且当成S|就算S好了|先把L当成V|把L设成V来想"
        ) + choose(
            "，先这么算|，先讨论一下|，假设而已|，可以提前准备|，我只说如果|，先设个条件|，只是为了举例|，别当真啊|，打个比方|，可以先安排一下|，先想想怎么做|，那再决定怎么安排|，那就去看看||"
        )
    if action not in ("test", "source", "assumed", "missing", "ask"):
        tail = choose("。|哦|啊|，还记得吗|，你先知道一下|，明白吗|，我跟你说一声而已|，就这样|||")
        if relation == "birthday" and stmt.endswith("V") and r.random() < 0.32:
            stmt += choose("那天|那一天|那一天的|这天")
    text = lead + body.replace("Q", ask).replace("L", label).replace("S", stmt) + tail
    return render(text, action, relation, person, x, val, actor)
