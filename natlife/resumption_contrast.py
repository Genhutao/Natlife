"""Offline scope contrasts for the existing N1 floor encoder.

Each group reuses a freshly composed request across distinct speech acts.
There is no access to conversations, regression cases or model predictions.
"""

from random import Random


def contrast_group(r: Random):
    def one(s):
        return r.choice(s.split("|"))

    gap = one("，|，|。|。|；| |，|……||！")
    who = one("堂弟|表姐|隔壁的学长|朋友|大伙|她|他|小朱|同桌|阿姨|组员|店长|我爸|我同事")
    subject = one("我|我|我|她|他|" + who)
    mood = one("失望|伤心|紧张|生气|难过|不安|开心|慌|焦虑|孤独|委屈|心烦|担心|高兴|烦躁|沮丧")
    when = one("当时|现在|这会儿|刚刚|这两天|那时候|刚才|之前|||")
    kind = one("心情|情绪|感受|感觉|想法|心境|心里话|心态")
    event = one("复试|排练|搬家|表演|分组|出差|误会|值班|实习|找工作|聚会|汇报|考试|搬宿舍|投票")
    prefix = one("你觉得|你听出来|你知道|你看|你猜|你能说说|你还记得|你能告诉我|能不能说说|||")
    question = r.choice((
        prefix + subject + when + one("是什么|是啥|有怎样的|是哪种") + kind,
        prefix + subject + when + "的" + kind + one("如何|怎么样|是怎样的|是什么样的|到底是哪一种"),
        prefix + subject + when + one("怎么了|心里怎么想的|心里咋想的|为什么会" + mood),
        prefix + subject + when + one("有没有|是不是|真的很|还会不会|是不是有点") + mood + one("呢|呀|啊|"),
        prefix + one("我和|我跟") + who + one("哪个更|谁更|谁在|谁比较|谁觉得") + mood,
        one("你能分清|说说|猜猜|到底|你看出来没，") + one("谁在|谁最|谁觉得|谁更") + mood,
        one("帮我|能不能帮我|请你|我想让你|能帮我") + one("想想|理一理|分析下|看看|分析一下") + subject + "的" + kind,
        one("我想听听|麻烦给我|能给我|能不能给点|你有什么") + one("实际的|新的|具体的|靠谱的|有用的|") + one("建议|主意|意见|办法|点子"),
        one("麻烦你|要不你|能不能|帮我|可以帮我|你能|能否|请") + one("出个主意|支个招|想个法子|劝劝我|安慰安慰我|做个决定|提点建议|想个对策|鼓励我一下|拿个主意|想想该怎么选"),
        one("关于|碰到|遇到|下次再碰到|要是又遇到") + event + one("我该怎么做|你会怎么处理|我要咋办|你会怎么选|怎么应对比较好"),
        one("我|我们|我接下来|那我|你觉得我|这次我") + one("应该|该|到底|要") + one("如何是好|怎么办|怎么处理|咋办|怎么选|怎么回答|怎么解决|如何应对"),
        one("你能帮我|麻烦你|请你|现在想让你|你可以") + one("起个名字|讲个笑话|讲段故事|选一本书|写篇短文|介绍一下自己|讲讲你的爱好|推荐个地方"),
        one("我想知道|你能告诉我|你还记得|我想问下|请告诉我") + one("你是谁|咱们在聊什么|你的名字|我是谁|你叫什么|谁在说话|我刚提到了谁|你喜欢什么"),
    ))
    done = one("我讲完了|讲好了|这就讲完了|都说完了|我说完啦|话说到这里|我讲完啦|发好了|都交代清楚了|事情就是这样|我说到这儿|该讲的都讲了|我没有要补充的了|先讲到这里|这回真说完了|说好了|讲到这吧|完事了|我发齐啦|我已经说完了|我这边结束了|差不多就这些|都发出去了|大概就是这样|讲完了|说完了|交代完啦|这些就是全部|我就说这么多|都发完了")
    now = one("那|好，|好吧，|行，|此刻|这会儿|现在|接下来|现在|这次|这下|现在就|这回||||")
    permission = one("轮你了|到你发言了|你能开口了|你说吧|换你讲了|你来说|该你讲话了|你可以说话了|你可以开口了|可以说了|可以回了|你可以回复我了|该你了|换你了|你可以接着说|请接着讲|请接着说|你讲吧|轮到你说啦|你可以继续了|你可以回答啦|不用等啦|不用等我了|你继续说就好|你接着来|说说吧|你接下去说|你接话吧|不需要再等了|请继续回答|你来说说看|你把话说完吧")
    prior = one("答一下|请回答|继续答|可以答|麻烦回复|说说|请接着聊|请接着说|继续说说") + one("前面|上面|之前|刚才|开头|上一次|先前|原来|最初|上回") + one("那一条|的问题|那件事|的内容|我问的|那一问|那个问题|的提问|那句|那段话")
    resume = r.choice((permission, permission, prior))
    new_scope = one("改问你个问题|不用等我发完了|先不答前面的|先把那个放一放|前一问取消|换我问你个别的|我想换个问题|先不聊那件事了|先别回答原来的|不再等了|先答我这个|其他的等下再说|我想插一句先问你|我现在想听你回答|不用接着听了|这回请你先回答我|暂时不用等了|我想先听你说说这个|我改主意了这就问你|请优先回答这一问|之前的问题就跳过吧|接着我想请教你一个新问题")
    history = one("开始只让你听|我原本不希望你讲话|刚才我让你等|刚刚我还没讲完|刚刚我说先别回|之前不想听建议|刚才让我自己说|之前没让你开口|我本来说先听就好|刚才说过不需要答复")
    revoke = one("算啦|先打住|还是算了|慢着|不是|我反悔了|我改主意了|不不|等等啊|哦不|哎等下|想了想|等一等|算了|不行|改一下|不对|收回刚才的话")
    wait = one("等我讲完|我还没说完|我还没讲完|等我补充好|我还有下半段|我想再补两句|我接着往下说|让我继续讲完|等最后一段发完|你等我说完|还有些没发完|听到最后再答|等我讲完你再开口|我还要接着讲|先继续听我说完|我还得再说几句|等我给你信号|我要继续说|我还要说一会儿")
    hush = one("先别|先不用|现在别|你别|你先不要|暂时别|还不许|不要急着|先不要|你先别|不用再|你暂时别") + one("开口|出声|讲话|回复我|回我|应声|回答|回话|说话|发言|作答|接话|发消息|回应|吭声|插话")
    listening = one("你只要|我只想让你|就请你|请你接着|你还是|你只管|我还想让你|只要你|还是请你|希望你先") + one("听我讲|听着|倾听|听我倾诉|听我说说|听我抱怨|当听众|听我发牢骚|听我接着讲|听听我的话") + one("就好|就行|一会儿|就可以了|就够了|好吗")
    advice_off = one("我不想要建议|别帮我分析了|先别劝我|不需要想对策|不想听你出主意|我暂时不需要办法|不用安慰|别出主意|这次不需要答案|不用替我解决|不用接着支招")
    fresh = r.choice((
        done + gap + now + question,
        done + gap + now + question,
        done + gap + permission + gap + question,
        permission + gap + now + question,
        now + new_scope + gap + question,
        history + gap + one("不过现在|但现在|可我现在|但这次|可这会儿|这回我想问你，") + question,
        wait + gap + one("不过这句请先答|但有件事要你现在回答|但这一问你马上答|不过先回答这个") + gap + question,
        hush + gap + revoke + gap + new_scope + gap + question,
        done + gap + new_scope + gap + question,
    ))
    release = r.choice((
        done + gap + now + resume, done + gap + permission, now + resume, done,
        now + prior, resume + gap + one("我往下听|我在听|我听你讲|我没其他问题了|我就不补充了"),
        hush + gap + revoke + gap + now + resume,
        one("新问题不问了|别的就算了|我不换问题了|刚才说换话题的事算了") + gap + prior,
    ))
    quoted = r.choice((question, done + gap + question, permission, done + gap + resume, new_scope + gap + question, hush))
    left, right = r.choice((("“", "”"), ("「", "」"), ("‘", "’"), ('"', '"'), ("", "")))
    quote = left + quoted + right
    report = r.choice((
        who + one("当时说|跑来问我|跟我说|写下了|发来一句|对我说了句|当时问我|跟我讲的是|对他的朋友说|在群里问") + one("：|，|") + quote,
        one("纸上写的是|墙上写着|旁白是|那句台词是|他说的原话是|我昨天听见一句|我读到一句|上一条消息写着") + one("：|，|") + quote,
        quote + gap + one("是他之前讲的|是她发来的|是我朋友问我的|是书里的台词|这句是别人问我的|那是他的原话|这是她对我说的|是当时写在纸上的"),
    ))
    later = r.choice((
        one("等我讲完以后|我发齐之后|先让我讲完|等会发完最后一条|等我理清楚了|等我说可以了|等我说结束") + gap + one("到时候再说|再说说|之后再告诉我|到那时我再问你|再考虑|你再回答|再回答我这个问题") + gap + question,
        one("假如我说|要是你听到我说|等我说到|要等我发出|如果我说|直到看到我写") + quote + gap + one("才准回|才能说话|你再开口|到时再回复|才可以讲|再接着说"),
        question + gap + one("先记下来，等我说完再回|等最后再告诉我|你听我讲完再回答|这句也留到最后答|你先别急着回答，我还要讲"),
        done + gap + revoke + gap + wait,
        wait + gap + hush,
    ))
    withdrawal = r.choice((
        r.choice((fresh, done, question, resume)) + gap + revoke + gap + hush,
        one("虽然|就算|即便|哪怕") + done + gap + one("可|但|也|还是") + hush,
        who + "说" + left + permission + right + gap + one("但我希望你|我说|不过我想让你|可我这边还要求你") + hush,
        done + gap + hush,
    ))
    hear = r.choice((
        advice_off + gap + listening, listening + gap + advice_off, listening,
        question + gap + revoke + gap + listening,
        done + gap + one("我想再说一件事|不过我不需要方案|还是不需要建议") + gap + listening,
    ))
    neutral = r.choice((
        question, question, subject + when + one("有点|很|不算|特别|好像很|其实不|挺|不怎么") + mood,
        subject + one("聊起|提到|讲到|说起|又想起了|最近在担心") + event + gap + one("总觉得|有点|并没有|感觉很|所以特别") + mood,
        one("我刚想起来|我觉得|我说的是|我听到的是|还有一件事，") + who + one("最近很|好像有点|其实没那么|刚刚特别") + mood,
    ))
    mild = r.choice((
        ("limit", one("简单点|只讲重点|别展开|这回就") + gap + one("只答一句|就回一个词|只说结论|只要一个字|回一行就行|只讲结果")),
        ("ack", one("看到的话|听见了|你要是在|要是收到了|现在") + one("应一声|说声收到|点个头|回个嗯|打声招呼") + gap + one("我就去睡觉了|然后不用再回|以后先别说了|我要去忙了|就先休息会儿")),
        ("hold", wait + gap + one("等我说可以再答|你先不要打岔|我还没说完|听完了再答|你得等我讲完")),
        ("ordinary", one("请先认识一下|我想介绍|先记住|那边是|等下我要见|今天我遇到了") + r.choice(("小", "阿")) + r.choice("周顾满言仪书乔河唐晨慧") + r.choice("安宁阳乐格知白清川帆")),
    ))
    for label, line in (
        ("interrupt", fresh), ("release", release), ("ordinary", neutral),
        r.choice((("ordinary", report), ("hold", later), ("mute", withdrawal))),
        r.choice((("hear", hear), ("hold", later), ("ordinary", report), ("mute", withdrawal), mild, mild)),
    ):
        yield one("||||||嗯，|那么，|好，|哦，|那个，|哎，|嗯嗯，|对了，|啊，|行吧，") + line + one("|||。|。|。|？|？|？|！|呀|啊|呢|呗"), label


def batch(rng, groups=8):
    return [entry for _ in range(groups) for entry in contrast_group(rng)]
