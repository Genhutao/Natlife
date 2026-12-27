"""Productive alternatives with the same predicates and reversed experiencers."""

from .listening import ASK, EVENTS, MOOD
from .listening_course import Example, emit, pick


def contrast(r):
    def p(s):
        return pick(r, s)

    other = p(
        "他|她|同桌|同学|我弟|我姐|朋友|我哥|室友|同事|我爸爸|我妈妈|我妹妹|小杨|阿衡|朵朵|小江|王老师|队友|搭档|我爸"
    )
    obj = p(
        "文件|计划|作业|设计|歌单|通知|作品|策划|安排|方案|视频|绘画|模型|成稿|论文|演讲稿|报表|文章|报告|清单|材料|图|草图|剧本|画|稿子|海报|演出单|表格"
    )
    subject = p("他们|所有人|大伙儿|领导|那帮人|负责人|对方|同事|她们|组里|主办方|其他人|那个人|老师")
    prep = p(
        "||||开会那天|回去才发现|到头来|到最后|刚才|结果|可最后|就这样，|后来才发现|你知道吗，|我怎么也没想到，|唉，|我才发现|说起来|反正|今天|到现场的时候|我一看，|那天|实际上|一转头|又想起来了，|更正，|说反了，|我刚才弄错了，"
    )
    connect = p(
        "，|，|，|。|但|可是|可|但是|，可是|，倒是|，可|；|……| |，不过|，而|，但|，偏偏|；反倒是"
    )
    end = p("|||。|！|呀|啊|……|唉|呢|啊。|，我还能说什么|，没想到吧")
    positive = p(
        "过了|考上了|考过了|进了|通过了|拿到了名额|面试通过了|成功入围了|入选了|被录取了|选上了|晋级了|被选中了|考核过关了|过关了|中选了"
    )
    negative = p(
        "没考过|落榜了|没选上|没通过|没进|没过|失败了|没考上|被刷掉了|没过关|没被录取|落选了|没能入围|被淘汰了|没拿到机会|面试没过|没通过考核|没中|没入选|被拒绝了|没进名单"
    )
    change = p("换|换掉|撤了|换走|丢了|扔了|换下|替换|更换|拿掉|改成了另一份|给换掉|改掉|删掉|撤掉")
    unasked = p(
        "没人告诉我|一句话没说|没先告知|连通知一声都没有|没问过我|连个招呼都没打|一声不吭|连句话都没跟我讲|压根没和我说|说也没说|我都不知道|连说都没说一声|都不通知我|也没征求我的意见|谁也没来跟我商量|都没提前说|我完全不知情|我根本不知情|先前没打过招呼"
    )
    decision = p(
        "方案|价钱|约定|位置|价位|结果|分工|安排|顺序|规矩|价格|时间|费用|地点|人选|日期|条件|报价|行程|事情|预算|购买的东西"
    )
    finished = p(
        "定下来了|决定好了|谈妥了|拍板了|给敲定了|定了|决定了|安排好了|确定下来了|说定了|定死了|给定好了|商量好了"
    )
    too_late = p(
        "等我想说话的时候|我还没开口|我刚准备发表意见|我还没来得及说|等我要说时|我才拿到话筒|我正要讲|轮到我的时候|我赶到时|等轮到我发言|也不问我的想法|还没听我的意见|等我到场的时候|没给我发言机会|我刚张嘴|我刚说了一句|我还没发表意见|我发言之前|我才要开口|我都没机会说话"
    )
    focus = p("我|我|我自己|我这边|我倒是|我这次|我是|我反而|我倒")
    mode = r.randrange(18)
    if mode < 4:
        good = positive
        bad = negative
        if mode < 2:
            a, b = (good, bad) if mode == 0 else (bad, good)
            short_n = (
                p("没|没有|没能过|就没那么幸运|没能如愿|没过|却没|没通过|没有过")
                if mode == 0
                else p("过了|通过了|成功了|如愿了")
            )
            first = r.choice((focus + a, focus + a, focus + a, focus + "倒" + a))
            second = other + r.choice((b, short_n))
        else:
            a, b = (good, bad) if mode == 2 else (bad, good)
            short_n = (
                p("没|没有|没能过|没过|却没|没能如愿") if mode == 2 else p("过了|顺利通过了|如愿了")
            )
            first = other + a
            second = focus + r.choice((b, short_n))
        text = first + connect + second
        label = "won" if mode in (0, 3) else "lost"
    elif mode == 4:
        good = r.choice((True, False))
        text = p("我|我这次|我最终|我还是|我居然|我也|我竟然|我压根儿|我倒是|") + (
            positive if good else negative
        )
        label = "won" if good else "lost"
    elif mode == 5:
        text = r.choice(
            (
                subject + "把" + obj + change + "了，" + unasked,
                subject
                + "换了"
                + p("另一份|一套新的|新|不同的|新的|别人写的|一份别的")
                + obj
                + "，"
                + unasked,
                subject + unasked + "就把我的" + obj + change + "了",
                "我的" + obj + "被" + change + "了，" + unasked,
                unasked + "，" + subject + "直接另用了别的" + obj,
                "我做的" + obj + "没用上，" + subject + "用了别人那份",
            )
        )
        label = "replaced"
    elif mode == 6:
        text = r.choice(
            (
                subject + "没有擅自换" + obj + "，还是照我的来",
                subject + "把我做的" + obj + "原封不动地" + p("用了|保留了|采纳了|留了下来"),
                subject + "用上了我的" + obj,
                subject + "选了我做的那份" + obj,
                "我写的" + obj + "被采纳了",
            )
        )
        label = "used"
    elif mode == 7:
        text = r.choice(
            (
                too_late
                + "，"
                + subject
                + p("都|已经|竟然|居然|早就|就|竟|早")
                + p("把|把这个|把我们的")
                + decision
                + finished,
                too_late + "，" + decision + p("都|已经|早就|早") + finished,
                subject + unasked + "，直接把" + decision + finished,
                subject
                + "拍板了，"
                + p("一点都没听我的意见|根本没让我说话|我只能接受|也没让我参与决定"),
            )
        )
        label = "excluded"
    elif mode == 8:
        text = (
            subject
            + p(
                "先征求了我的意见才把|等我提出想法再把|还专门问了我，才把|等我说完才把|听完我的意见才把|来找我商量，一块儿把"
            )
            + decision
            + finished
        )
        label = "included"
    elif mode == 9:
        text = (
            p("那家伙|对方|说好来的人|约我的人|那个人|他|她|人家|人")
            + p("到底|居然|竟然|始终|到现在|压根儿|结果|最后|一直|还是|后来|根本就")
            + p("没过来|没来|没赴约|没现身|没有出现|没露面|没到|没出现|没能来|爽约了")
        )
        label = "stood_up"
    elif mode == 10:
        text = (
            p("那家伙|对方|约好的人|他|她|说好来的人|人家")
            + p("最终|果然|居然|竟然|最后|还是|总算|后来")
            + p("赶来了|按时出现了|来见我了|赴约了|来了|没有爽约|到场了|没放我鸽子|没让我白等|来找我了")
        )
        label = "showed_up"
    elif mode == 11:
        item = r.choice(MOOD)
        text = (
            p(
                "可我|可我现在|但其实我|我心里|结果我居然|我这会儿|我到现在都|我承认我|说实话我|我突然|我真的|与此同时我|明明如此我还|而我|我却|我甚至|偏偏我|我"
            )
            + p(
                "挺|很|有一点|非常|觉得|有些|特别|有点|好|也有点|感到|还是有点|其实挺|比较|蛮|说不上来的|有种说不出的|隐隐有点"
            )
            + p(
                {
                    "hurt": "委屈|委屈得想哭|受伤",
                    "sad": "难过|伤心|失落|沮丧|难受|失望|郁闷",
                    "angry": "气愤|火大|生气|愤怒|恼火",
                    "relieved": "轻松|安心|如释重负|放松|庆幸|解脱",
                    "nervous": "忐忑|不安|害怕|焦虑|担心|紧张",
                    "happy": "开心|高兴|快乐|激动|兴奋",
                    "guilty": "愧疚|自责|内疚|过意不去|惭愧|负罪感|对不起他",
                }[item]
            )
        )
        label = item
    elif mode == 12:
        text = (
            other
            + p("说|突然说|当时说|告诉我|跟我讲|也觉得|刚刚说自己|有点|看起来|好像")
            + r.choice(
                (
                    positive,
                    negative,
                    "松了口气",
                    "很难过",
                    "有点惭愧",
                    "很自责",
                    "开心",
                    "委屈",
                    "生气",
                    "被忽略了",
                    "没被邀请",
                    "没被重视",
                    "高兴极了",
                )
            )
        )
        label = "other"
    elif mode == 13:
        text = r.choice(
            (
                other + "刚说‘" + emit(r, r.choice(ASK)).text + "’",
                "我没说自己" + r.choice((negative, positive, "很委屈", "没面子", "很生气")),
                "假设" + emit(r, r.choice(EVENTS)).text + "怎么办",
                "翻译这句话：" + emit(r, r.choice(EVENTS)).text,
            )
        )
        label = "other"
    elif mode == 14:
        text = other + "说" + p("我|我这次") + r.choice((positive, negative))
        label = "other"
    elif mode == 15:
        label = "why"
        text = (
            p("那你|你|所以你|现在你|听完你|你到底")
            + p("明白|听懂|理解|知道|听出来|能明白|能理解|能听出来|能不能体会|可知道|还记得|清楚|懂")
            + p("我刚才|我现在|我当时|我说完这些|这回我|我")
            + p("为什么|为啥|怎么会|干嘛|为什么会|为什么这么|为什么还")
            + p(
                "在意|难过|生气|这么开心|失落|不高兴|这样|难受|委屈|觉得过意不去|想不开|不舒服|有这种感觉|内疚|松一口气|自责|激动|担心"
            )
            + p("吗|了吗|没|嘛|么|了没有|吗？")
        )
    elif mode == 16:
        label = r.choice(ASK)
        text = (
            p(
                "就说这么多吧，|好了，讲完了，|我说完了，你说吧，|换你讲了，|好了，|现在轮到你，|我的事就这些，|你来讲，|那接下来呢，"
            )
            + emit(r, label).text
        )
    else:
        label = r.choice(("effort", "wait", "effort"))
        sample = emit(r, label)
        return sample
    return Example(prep + text + end, label)
