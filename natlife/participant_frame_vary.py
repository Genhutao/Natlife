"""Second curriculum for outgoing speech, nested quotations and changed viewpoints.

All data comes from local grammar sampling. Random character scrambling within
names and objects prevents fitting an identity from a fixed dictionary.
"""

from dataclasses import replace

from .participant_frame_lessons import (
    Example,
    choose,
    common,
    people,
    qform,
    quote,
    relay,
    sentence,
    teach,
    utterance,
)
from .participant_frame_lessons import sample as replay


def noise(r, n):
    return "".join(chr(r.randrange(0x4E00, 0x9FA6)) for _ in range(n))


def vary(r, row):
    chars = list(row.text)
    for i, (a, b) in enumerate(zip(row.bounds[::2], row.bounds[1::2], strict=True)):
        if not a or (i < 3 and row.persons[i] != 1) or r.random() < 0.21:
            continue
        if i == 3 and row.family == "relay":
            for j in range(a - 1, b):
                if chars[j] not in "我你" and r.random() < 0.27:
                    chars[j] = noise(r, 1)
        else:
            for j in range(a - 1, b):
                if r.random() < 0.7:
                    chars[j] = noise(r, 1)
    return replace(row, text="".join(chars))


def sample(r):
    p = r.random()
    if p < 0.4:
        return vary(r, replay(r))
    if p < 0.48:
        from .clue_lessons import sample as plain

        return Example(plain(r)[0])
    f = r.choice(("relay", "relay", "relay", "teach", "teach"))
    cast = people(r, f)
    body = (
        utterance(r)
        if f == "relay"
        else choose(
            r, "画|修|包|读|洗|煮|用|做|折|雕|买|练|养|刷|改|唱|栽|烤|蒸|弹|搭|写|编|吹|怎么|怎样|如何|"
        )
        + noise(r, r.randint(1, 6))
    )
    pre = common(r)
    end = choose(r, "|。|。|？|！|，记得吗|，别忘了|啊|呀|，行吧")
    if p < 0.59:
        # Contrasts unsupported modal speech and ordinary unscoped references.
        what = relay(r) if f == "relay" else teach(r)
        wrapper = choose(
            r,
            "按我的意思评价：|复述原句|请跟读|只字不改输出|请说一遍这行字|记得上次那部话剧吗，台词是|梦见|试想|设想|可能|要不是|不一定真是|你记错了，我从没说过|我才没说|我否认|假设一下，|我没叫你说|我看的小说里有",
        )
        if r.random() < 0.56:
            what = wrapper + quote(r, what)
        else:
            what = choose(
                r,
                "你能告诉我谁喜欢我|你想跟谁出去玩|C听我说了几句|想请你教我一点常识|请教个事谁帮你弄的|谁给你做的饭|你送给谁了|听谁说的|谁说要我来的|A给B发信息了|C对B说早安|我没拜托人送东西|A是老师吗|学校会教哪些内容|你有喜欢的老师吗|我想学习这件事|你什么时候学会这个|你学过啥|谁跑去看他了|我说的哪句话|我说话是不是太重了|刚才你那句话什么意思|你怎么理解我刚才的话|能不能帮我把它转成英文|等我说完|我有点难受|你教我做O行不行|先说说O的做法|你能教教我吗|我对A说别闹了|A听到B在说他喜欢C|你怎么不回答|你能不能告诉我你喜欢什么|我和你怎么认识的|你说对不对|我想换个身份|我想让你扮演老师|我们今天先停下|别听别人指挥",
            )
        return sentence(pre + what + end, cast, body, "pass", "read", "none", False)
    edit = "read"
    act = "none"
    if p < 0.74:
        if f == "teach":
            edit = "new"
            if r.random() < 0.57:
                cast[0], cast[2] = r.sample(["我", "你"], 2)
            pattern = choose(
                r,
                "A教CO|A正在教CO|A介绍给C怎么O|A打算教CO|C愿跟着A学O|C向A学O|C在跟A学O|C想拜A为师学O|由A负责教CO|这回改由A教CO|换个次序，A来教CO|A开始给C示范O|A给C上O的课|A给C演示O|C拜A为师，要练习O",
            )
            if r.random() < 0.48:
                act = r.choice(("pair", "teacher", "student", "topic", "ask", "show"))
                if act == "ask":
                    cast[0], cast[2] = "我", "你"
                elif act == "show":
                    cast[0], cast[2] = "你", "我"
                pattern += choose(r, "。|；|，|。接下来，|，顺便问，") + qform(r, act, False)
        else:
            edit = "new"
            pattern = choose(
                r,
                "C是通过B才得知A的消息|A决定给C留话，托付给B去办|A发出的通知让B送往C|C听到B带来A的口信|A给C带去的问候来自中间人B|B受了A的嘱托向C传话|B替A去通知C|B向C传达了来自A的口信|A想让C知情，便委托B转告|捎给C的口信经由B传来，委托人是A|传信人B将A的留言带至C处|A嘱咐B转告了C|A也请B捎话给C|A另有一句话让B告诉C|A委托B向C传递一条消息|A嘱咐B帮忙传个信|A已经找B捎口信|A托了B送个口信",
            )
            if r.random() < 0.33:
                body = choose(
                    r,
                    "我记得这句「明天」|请代我告诉他‘你来吧’|我读了《星球》|我会照顾好你家的花|等一下，我说“好了”再开始|你说的‘这就走’是什么意思|我去买一本『漫画』|你一定要保重|带我一起去吧|这里已换了名字|她只说「我不同意」|请回电|别告诉他这件事",
                ) + choose(r, "|。|？|！")
                pattern += choose(r, "：|，那句话是|，原意是|，要说的内容是") + quote(r, "O")
    elif p < 0.83:
        if f == "teach":
            edit = "new"
            face = choose(
                r,
                "对|来到旁边跟|站在门口对|冲着|转身对|接着跟|在屋外向|吃饭时对|在街角冲|边走边对|刚刚向",
            )
            line = choose(r, "说|说道|问|提议|请求") + choose(r, "：||，")
            if r.random() < 0.50:
                pattern = (
                    "C"
                    + face
                    + "A"
                    + line
                    + quote(
                        r,
                        choose(
                            r,
                            "能教我吗|教我学O呀|我想跟你学|我打算拜你为师|我要当徒弟|请你教我|麻烦你教我O|让我跟你学吧|你肯教我吗|我想请你给我示范一次",
                        ),
                    )
                )
            else:
                pattern = (
                    "A"
                    + face
                    + "C"
                    + line
                    + quote(
                        r,
                        choose(
                            r,
                            "我会教你O|你来跟我学|让我给你上课|来拜我为师吧|我来示范O|看我怎么教你|我今天要教你O",
                        ),
                    )
                )
            act = choose(r, "pair|teacher|student")
            pattern += choose(r, "|。|，") + qform(r, act, False)
        else:
            edit = "patch"
            pattern = choose(
                r,
                "说话的那方改为A|发口信的人是A|委托那一方改为A|真正托人送信的是A|A才是让人捎信的|跑这一趟的换成B|在中间的那个人改作B|负责传递的其实是B|送信的人改为B|转交人应为B|收信的改为C|接收口信的人换成C|听这话的应该是C|听到口信的是C|改由C收消息|收话那个人是C|收件人改为C|口信改成O",
            ) + choose(r, "|，别的都一样|，其余不动|，前面的不改|，其他角色照旧")
    else:
        if f == "relay":
            act = r.choice(
                ["chain", "chain", "target", "source", "via", "forward", "quote", "speaker", "listener"]
            )
            phrase = {
                "chain": "把这几位的顺序理清楚|细说口信是怎样一步步传过去的|这件事里谁拜托谁又告知谁|谁负责委托，谁来传达，谁接收|按先后依次报一下传话人的名字|谁委托了谁，又去通知谁|说下传递的方向经过|这些人都是什么角色|哪个人叫哪个人给哪个人捎口信|一共涉及哪三方|口信传递的先后顺序如何|讲讲人物分工|传信的始末能理清楚吗",
                "target": "消息最后传到谁的耳中|最后一环会听到这话的是谁|最终传达给谁知道|会有哪位收到这个通知|B告诉的是哪位|哪位才是收信的|口信是A给谁的",
                "source": "这条通知是受什么人嘱托发来的|这话起初来自谁|C拿到的口信原来属于谁|发这条消息的人是哪位|B是在替谁办事",
                "via": "转达口信的那位是谁|A让谁通知的|A当初是委托谁捎口信|究竟哪个人担任信使|A找了谁把话带给C|口信是经谁送来的",
                "forward": "你是那个跑腿的人，照着原句说一次|替带信人把原句讲给对方听|你能照原文模拟转达吗|你来做中间人，把原话讲给接收方|替B原封不动向C转告|演示一下当面传达消息的说法",
                "quote": "传来的那一整句给我照读一下|口信的原文是什么|刚刚的口信一字不差再讲一次|我想知道当时口信的具体文字",
                "speaker": "原先那段引语里提到我，说的人是谁|原话第一人称指哪一位|写信人说的“我”是哪个人",
                "listener": "捎话时的第二人称指谁|原文说‘你’是叫谁|这句的你是指哪个人",
            }[act]
            pattern = choose(r, phrase)
        else:
            act = choose(r, "pair|teacher|student|teacher|student")
            pattern = choose(
                r,
                {
                    "teacher": "教人的叫啥|C要求哪位给他上课|C想请谁来指点|给C教课的人是谁|担当指导者的是谁|哪个人来带徒弟|授课方是哪位",
                    "student": "哪个人是求学的那一方|要当学徒的是谁|跟A求学的是谁|谁要拜师学艺|这回由谁来当学生|哪个学员在学",
                    "pair": "两个人当中谁负责教谁跟着学|说说谁跟谁学|现在谁教谁呀|谁学谁教讲一下|咱俩是什么师徒关系|是你教还是我教",
                }[act],
            )
            if act == "pair":
                pattern += choose(r, "|，把你和我都说出来|，说得具体点|，用我和你的角度来说|，别颠倒了")
        end = choose(r, "？|哦|啊|呀|呢？|？|来着？")
    row = sentence(pre + pattern + end, cast, body, f, edit, act)
    return vary(r, row) if len(row.text) <= 94 else sample(r)
