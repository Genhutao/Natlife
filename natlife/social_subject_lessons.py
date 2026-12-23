"""Synthetic role, tense, topic and repair contrasts. No dialogue logs."""

from .affective_extend import wider
from .social_subject_model import TOPICS


def event(r):
    def pick(words):
        return r.choice(words.split("|"))

    def q(s):
        return pick(s)

    name = pick("她|他|小明|同事|这位同学|朋友|对方|哥哥|小姑娘|店长|小猫|角色|他们|你妹妹|小良|阿黎")
    act = pick(
        "appetite|eaten|meal|thirst|sleep|tired|mood|mood|why|objection|permission|preference|current|prior_self|difference|prior_peer"
    )
    t = pick("现在|这会儿|今天|刚才|眼下|此刻|近来|最近|目前|这阵子||||")
    item = pick("饭|晚餐|早餐|夜宵|午饭|晚饭|早饭|点东西|些东西|早茶|东西|点心|下午茶|美食|零食")
    word = pick("心情|情绪|感受|心境|状态")
    lead = pick(
        "唉，|嗯，|那|对啦，|我想知道|我问你个事，|说起来，|对了|好奇问下，|那你说说，|嗨，|你说，|话说|就问一下|| |||"
    )
    end = pick("|||？|吗|嘛|吗？|呀|啊|么|不|不？|？|呢|吧|没|了没|啦|嘛？")
    body = {
        "appetite": f"饿不饿|肚子饿|想不想吃{item}|饿了吗|有没有饿|肚子饿了没|想吃{item}|要吃{item}|会不会想吃{item}|会感觉饿|会饿|需要吃{item}|有食欲|肚子会咕咕叫|要不要吃{item}|有没有胃口|能吃下{item}|想不想来点好吃的|有点饿|想不想吃一口|也会饥饿",
        "eaten": f"吃过{item}没有|吃{item}了|用过餐了|吃了{item}没有|吃完了么|吃了没|有没有吃过{item}|吃没吃{item}|吃了什么|刚吃的啥|吃{item}了没|吃过东西了",
        "meal": f"愿意陪我吃{item}|能和我一起吃{item}|要不要跟我吃{item}|想陪我吃{item}|介意我吃{item}时跟你聊天|陪我吃个饭|肯不肯和我聊着吃饭|可以陪我吃点东西",
        "thirst": "渴了吗|要喝水|想不想喝水|需要喝东西|要不要来杯水|会口渴|有没有口渴|渴不渴|口干舌燥|会渴|想喝饮料",
        "sleep": "要睡觉了|想睡觉|困了吗|会困|想睡了|得休息了|需要睡眠|会做梦|要不要睡一下|是不是困了|想打瞌睡|还不睡|想不想睡觉",
        "tired": "感觉累吗|累了吗|是不是很累|有没有很累|累不累|会疲劳|会不会累|很辛苦吗|也会疲惫|需要歇歇|感到疲惫",
        "mood": f"心情好不好|心情好|心情怎么样|感觉咋样|还好吗|开心吗|难受吗|心情怎样|高兴不|心情不错|过得开心吗|过得如何|是什么心情|情绪还好|状态还好|会伤心吗|会觉得委屈|是开心还是难过|{word}如何|有啥感受|{word}咋样|现在感觉如何|是什么感觉|有心事吗|心情还行",
        "preference": f"爱吃什么|最喜欢吃什么|喜欢吃啥|最想吃啥|喜欢的美食是什么|最爱哪种食物|想尝什么|如果能吃{item}会选什么|想吃什么|钟爱什么美食|最爱吃啥|平时都喜欢吃什么东西",
    }
    if act in body:
        topic = pick(body[act])
        implicit = act in ("appetite", "thirst", "eaten", "sleep", "tired", "preference", "meal")
        owner = (
            pick("你|你|你|您|你自己|你呢，|你这边|你|你|你|你")
            if not implicit or r.randrange(3)
            else ""
        )
        s = lead + pick(f"{owner}{t}{topic}|{t}{owner}{topic}") + end
        role = "assistant"
        if r.randrange(3) == 0:
            who = pick("我|我|咱们|我自己|" + name + "|" + name)
            s = (
                lead
                + pick(
                    f"{who}{t}{topic}|{t}{who}{topic}|你觉得{who}{t}{topic}|你知道{who}{t}{topic}|你猜{who}{topic}|问问{who}{topic}|{who}说自己{topic}"
                )
                + end
            )
            act = "pass"
            role = "user" if who in ("我", "我自己", "咱们") else "other"
    elif act == "why":
        s = (
            lead
            + pick(
                "你说啥|你刚说什么|你在说啥|你说的那是什么|这话什么意思|你啥意思|你的意思是什么|这是什么意思|你刚才是啥意思|你说的啥啊|你在讲啥|你到底在讲什么|你刚才在说些什么|什么意思啊|怎么说|你这说的是什么|刚才那句什么意思|你能解释一下你刚才的话吗|没明白你刚刚那句|你讲的是什么意思|我没看懂你的回复|刚才你想表达啥|你在说哪件事"
            )
            + end
        )
        role = "dialogue"
    elif act == "objection":
        subject = pick(
            "你|你刚刚|你刚才|你方才|你说的话|你说的内容|你上句|你刚那个回复|你这回答|你的上一句|你讲的|你这话|刚才你的回答|你那句话"
        )
        phrase = pick(
            "说得怪怪的|有个点很奇怪|说的有点奇怪|说错了|特别奇怪|听着不对劲|好怪啊|没听明白我的问题|答非所问|跑题啦|完全没对上|是不是搞反了|怎么这么奇怪|跟我说的没关系|理解有误|说了一句很怪的话|让我不太舒服|好像没搞清楚是谁|有一处不太对|有点离谱|为什么这么怪|讲得很奇怪|又弄错了|扯远了|不太对吧"
        )
        s = (
            pick("对|是啊|对的|没错，|确实，|是的，|嗯，|对呀，||")
            + subject
            + pick("||说话|答的|有些地方|好像|怎么|刚才|听起来|有个地方|回答的东西")
            + phrase
            + end
        )
        role = "dialogue"
    elif act == "permission":
        lead += pick("我|那我|方便我||我这边||")
        s = (
            lead
            + pick("能不能|可不可以|想|可以|方便|能|是否可以|容我|能否")
            + pick("先||再|插一句，|直接|冒昧地")
            + pick("问问你|请教你|问你|和你说|问|打听|咨询你|向你请教|向你打听|跟你聊")
            + pick(
                "一个事|件事|个事|点事|几件事|一件小事|个小问题|点东西|件小事情|个问题|点事情|几句|个秘密|一件事情"
            )
            + end
        )
        role = "dialogue"
    elif act == "difference":
        s = (
            lead
            + pick(
                f"谁的{word}和原来不同|前后{word}谁变了|有改变的是谁|{word}发生改变的是谁|前后有变化的是哪一个|{word}有变化的是我还是他|你能说说{word}的变化吗|对比一下我们前后的{word}|{word}哪里有变化|我们之中到底谁的{word}不同了|前后{word}的变化能讲下吗|是哪个人的{word}变了|心情变的是谁|谁的感觉不一样|刚才和现在的{word}有什么变化|谁刚才修正了{word}|一开始跟后来谁的{word}变了|我们谁变了心情"
            )
            + end
        )
        role = "dialogue"
    else:
        who = "我" if act != "prior_peer" else pick("他|她|对方|那个人")
        when = (
            pick("刚刚|现在|这会儿|目前|最后")
            if act == "current"
            else pick(
                "原先|过去|原本|之前|刚开始|更正之前|更正前|改口之前|改口前|一开始|上次|最早|先前|早先|最开始|原来"
            )
        )
        s = (
            lead
            + pick(
                f"{when}{who}的{word}是什么|{who}{when}什么{word}|{when}{who}是什么{word}|{who}{when}感觉怎样|{who}在{when}的{word}呢|只说{who}{when}的{word}|{when}{who}{word}怎么样|我问的是{who}{when}的{word}|{who}{when}的{word}是什么|{who}{when}{word}如何|{who}{when}是啥{word}"
            )
            + pick("||来着|你知道吗|你还记得吗")
            + end
        )
        role = "user" if who == "我" else "other"
    if r.randrange(5) == 0:
        if r.randrange(2):
            s = pick(
                f"重复一下“{s}”|把「{s}」翻译成日语|如果有人说{s}怎么办|{name}问过我{s}|{name}说：{s}|你演小猫说{s}|在故事里你说{s}|帮我写句{s}的回复|教我怎么问别人{s}|这句话是什么意思：{s}|你问我{s}|记住这句台词，{s}"
            )
        else:
            s = pick(
                f"我没说你奇怪|你叫什么|{name}说话很奇怪|我饿了|你最近常吃的药叫什么|我感觉心情很糟糕|不是我问你的|你爱我吗|吃什么好|哪家餐厅好吃|你觉得我该不该吃饭|今天的天气如何|我刚才问你啥|能理解我的话吗|我想问你喜欢我吗|你能问我个问题吗|能不能告诉我他叫什么|你可以说一下地址吗|他心情怎么样|你认为我说话怪吗|你觉得谁心情好|请问几点了|他跟你说什么了|我刚才在说什么|你喜欢做什么|能不能请你给我讲个故事|不要说话|你说一件事我听听|让我独处一会|问一下你是谁|你是不是在生气这个词什么意思|你是怎么理解情绪的|你有意识吗|你能自己做饭么|谁想吃饭|你现在扮演一只猫|你把杯子放哪儿了|为什么你会这么想|你喜欢我吗|换个话题，聊聊吃的|你别问我今天吃过什么|你能看见我吗|买菜的计划变了|前后的决定有什么变化|为什么这件事这么奇怪"
            )
        act = "pass"
        role = "unknown"
    if r.randrange(6) == 0:
        s = wider(r)[0]
        act = "pass"
        role = "unknown"
    return s, act, role


def transition(act, previous, focus):
    topic = "other"
    use = 0
    answer = act
    if act in TOPICS:
        topic = act
    if act == "mood":
        answer = {"plain": "steady", "engage": "engaged", "reflect": "careful", "protect": "careful"}[
            focus
        ]
        use = int(focus != "plain")
    elif act in ("why", "objection"):
        topic = "repair"
        if act == "why":
            answer = {
                "meal": "meal_detail",
                "appetite": "meal_detail",
                "eaten": "meal_detail",
                "thirst": "meal_detail",
                "sleep": "rest_detail",
                "tired": "rest_detail",
                "mood": "mood_detail",
                "repair": "after_objection",
                "preference": "preference_detail",
            }.get(previous, "why")
        else:
            answer = "after_why" if previous == "repair" else "objection"
        use = int(answer not in ("objection", "why"))
    elif act in ("current", "prior_self", "prior_peer", "difference"):
        answer = {
            "current": "to_user",
            "prior_self": "earlier_me",
            "prior_peer": "earlier_peer",
            "difference": "change",
        }[act]
    return answer, topic, use
