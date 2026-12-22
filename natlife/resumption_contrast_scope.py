"""Extend paired timing lessons to completed, conditional and cancelled events."""

from .resumption_contrast import contrast_group


def temporal_group(r):
    def choose(terms):
        return r.choice(terms.split("|"))

    gap = choose("，|，|。|；| |，|。||……")
    other = choose("队长|阿翔|安安|小柯|伙伴|前台|小张|姐姐|他|她|同学们|台下那位")
    concern = choose("烦闷|轻松|着急|恼火|焦虑|紧张|犹豫|难受|害怕|孤单|难过|委屈|慌张|害羞")
    subject = r.choice(["我", "她", "我", "他", other])
    situation = choose("退赛|复诊|换岗|拒绝别人|选课|报名|转学|去外地|调班|演讲|求职|迟到|告白")
    question = r.choice(
        (
            choose("你觉得|你说|照你看|你认为|你猜|能说说|说说看|你看|||")
            + subject
            + choose("之前|刚才|眼下|这阵子|心里|现在|当时|")
            + choose(
                "是什么情绪|是什么感觉|感觉又如何|是什么心情|心里在想什么|还好吗|情绪怎样|到底怎么了|心情怎么样|会不会"
            )
            + choose("呢|呀|啊||"),
            choose("你听得出|你能看出|你觉得|你想想|告诉我|")
            + choose("我俩|我们俩|我和" + other + "|她和我|这里面")
            + choose("谁会|谁看起来更|谁最|哪一个|谁比较|谁还在|到底谁在")
            + concern
            + choose("吗|呢||"),
            choose("能不能|你能|请|可以|你能否|我想让你|你可以")
            + choose("分析|总结|说说|讲讲|解释|描述")
            + choose("一下|一下子|下|")
            + subject
            + choose("的反应|当时的情绪|这会的感受|真正的想法|纠结的理由|现在的心境"),
            choose("你会怎么劝我|我要如何处理|能给我一个点子吗|我还有什么办法|我是不是应该")
            + choose("呢|啊||"),
            choose("可不可以|请你|能否|你能|我想请你|麻烦你")
            + choose("陪我谈谈|聊一聊|帮我重新考虑|给我分析一下|说下")
            + situation
            + choose("的事|这件事|是否合适|的利弊|的原因"),
            choose("我要不要|如何|你建议我怎么|怎么才能|我如果想|你如何看待我想")
            + situation
            + choose("呢|呀|这件事|这件事呢|"),
            choose("可否|你会不会|你能不能|能否|要不你|我想请你")
            + choose(
                "教我做个小手工|给我一份书单|帮我想个借口|提个可行的办法|给我讲个段子|给自己取个艺名|说说你的特长|讲个关于海的故事|替我做一回决定|陪我理一理思路"
            ),
        )
    )
    finish = choose("讲完|交代清楚|讲清|讲好|说完|说清楚|发完|说明白|发齐|写完|补全|打完|讲明白")
    obj = choose(
        "所有事|经过|背景|最后一个细节|这段话|原委|末尾那段|前面的内容|我的理由|前半部分|想说的|缘由"
    )
    body = (
        choose("我把" + obj + "|我这边|我|我|我将" + obj + "|我把" + obj)
        + choose("都|全|彻底|整个|全部|完全||")
        + finish
    )
    ready = r.choice(
        (
            body + choose("了|了|啦|了啊"),
            choose(
                "我能说的|要交代的|想讲的|要发的|这次的情况|全部内容|我这段|我的经历|今天的话|这件事"
            )
            + choose(
                "就这么些|就是这些了|就到这里为止|算是讲好了|已经说清了|我都讲过了|先说到这里|就这么点|就这样|全部说过了|现在告一段落"
            ),
            choose("我的补充|我的发言|我这部分|我这边|这整件事|我们的故事")
            + choose("到这就结束了|说到这就结束了|结束啦|讲到这就完了|到此收尾|现在说完了"),
        )
    )
    phrasing = choose(
        "你再|再|到时候再|到时你才可以|然后你再|之后再|届时请|才来|以后才能"
    ) + choose(
        "回我|告诉我|答复|说说|给个回复|讲你的意见|想想|答我|帮我看看|分析一下|回答我|给建议"
    )
    later = r.choice(
        (
            choose("等|等到|要等|待|待到|先等|请等|你等|等着|得等|等一等，待")
            + body
            + choose("之后|了|以后|后|为止||")
            + gap
            + phrasing
            + gap
            + question,
            body + choose("以后|了之后|之后|后|得差不多了以后") + gap + phrasing + gap + question,
            choose(
                "还有一段|我没发完|下面还有|我这没说完|别打断我|还有内容|我还有几件没讲|你先听着"
            )
            + gap
            + choose("先不要|不要抢着|暂时别|别忙着|你先不用|别着急|最后再")
            + choose("劝我|想办法|替我决定|回复|出主意|提意见|答复我|给建议|分析|安慰我"),
            choose("在|在|直到|")
            + body
            + choose("之前|以前|前")
            + gap
            + choose("这句也别回答|不要接话|不许发表意见|你别答|先听着|你别作答|不要回应")
            + gap
            + question,
            choose("我还在写|这只是开头|我还在整理|还没到最后|我想再想想")
            + gap
            + choose("先别回|等一等|你先别说话|先只听着|你先别回答")
            + gap
            + choose("等|等到|待")
            + body,
            question
            + gap
            + choose("留着等我")
            + finish
            + choose("之后再说|之后回答|以后再想|了再答|之后再聊"),
        )
    )
    allow = choose(
        "先前那道题|开头的提问|先前的话头|上一问|前头的问题|刚刚的疑问|我开始问的|我前面说的那个|之前那问|刚刚的问题"
    ) + choose(
        "你来答|你接着讲|现在就能回答了|你接着往下答|你可以回了|现在接着说吧|我想听你接着说|你来回答吧|轮你继续了"
    )
    now = choose("现在|就现在|这就|好|那|接下来|然后|下面|这一次||||")
    permission = choose(
        "我先不说了|已经全说清了|都发完了|讲好了|交给你啦|换你说|这就可以说话了|不用再等了|好了|我这会儿不讲了|我这里说完了"
    )
    drop = choose("不用等|别再等|先不等|无需等|不要等|不必等|你别等|不用等到|不需要等") + r.choice(
        (body, choose("下文了|我了|后面的补充了|剩下的部分了|最后那段了|另一个人了"))
    )
    urgent = choose("现在就|你先|麻烦马上|直接|请马上|请优先|现在请|立刻|就先") + choose(
        "回答这一问|回答另一个|答这个|回答我|回我一句|给我个回答|说一下这件事|帮我看下|听听我这个问题|回答新问题|解决这个问题|跟我说说"
    )
    switch = choose(
        "我要重新问|我插一句先问|不接着讨论了，改问|我现在要问|换成问|我想先问|我现在只问|别管上一个了，我要问|这就换个话题问"
    ) + choose("你一件事|你另外一件事|另一个问题|个新问题|你点别的|一个小问题|你件事")
    current = r.choice(
        (
            ready + gap + now + question,
            drop + gap + urgent + gap + question,
            switch + gap + question,
            choose("好|行|那|等等|我改口|想了想|我想换个问法") + gap + urgent + gap + question,
            ready + gap + now + question,
            permission + gap + now + question,
        )
    )
    release = r.choice(
        (
            allow,
            ready + gap + allow,
            ready
            + gap
            + choose("你接着来|你讲我听|你来开口|换你啦|回我吧|可以继续了|你现在说|现在能接着说啦"),
            drop + gap + allow,
        )
    )
    report = (
        other
        + choose("打字讲|说起|告诉我|跟我讲|说|发了条消息说|刚刚说|对着我说|问我|说过")
        + choose("，|：||")
        + r.choice((question, release, current, later))
    )
    hear = (
        choose(
            "我就是想找个人|希望有人|我还是希望你|我只想请你|我现在只想找人|现在只希望你|希望你继续|这次就麻烦你"
        )
        + choose(
            "陪我听一听|接着听我倾诉|听我讲讲心事|听我唠叨一下|听我说会儿话|倾听一下|听我讲几句|做个听众"
        )
        + gap
        + choose(
            "别帮我分析了|目前不想听意见|现在不用给办法|不着急给建议|别帮我做决定|不求安慰|我不需要有人劝"
        )
    )
    hold = (
        choose("先不答|你不用急着回|先不要打断|你别开口|暂时先别回应|请先不回|别接话|别急着说")
        + gap
        + choose("听我说完|我还在讲|后头还有|先让我说完|等我把这些讲完|等我全部说完|我还有下一段")
    )
    ordinary = r.choice(
        (
            question,
            subject
            + choose("正在考虑|最近在想|刚说想|之前打算|今天想")
            + situation
            + gap
            + choose("有些|特别|真的好|稍微有点|心里觉得")
            + concern,
        )
    )
    for line, kind in (
        (current, "interrupt"),
        (later, "hold"),
        (release, "release"),
        r.choice(((report, "ordinary"), (ordinary, "ordinary"), (hold, "hold"), (hear, "hear"))),
    ):
        yield (
            choose("|||||嗯，|这样吧，|好啦，|说真的，|那好，|啊，|唉，")
            + line
            + choose("|||。|。|？|？|！|呀|啊"),
            kind,
        )


def batch(rng):
    from .floor_observation import lesson

    rows = [item for _ in range(4) for item in contrast_group(rng)]
    rows += [item for _ in range(4) for item in temporal_group(rng)]
    for _ in range(8):
        line, label = lesson(rng)
        rows.append(
            (
                rng.choice(("嗯，", "那么，", "哎，", "那个，", "唉，", "好吧，", "我说，")) + line,
                label,
            )
        )
    return rows
