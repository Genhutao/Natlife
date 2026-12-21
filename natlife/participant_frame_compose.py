"""Compositional training. Nuisance clauses vary independently from agent order."""

from .participant_frame_lessons import (
    Example,
    choose,
    common,
    people,
    qform,
    quote,
    sentence,
    utterance,
)
from .participant_frame_vary import noise, vary
from .participant_frame_vary import sample as replay


def sample(r):
    p = r.random()

    def c(t):
        return choose(r, t)

    if p < 0.37:
        return replay(r)
    if p < 0.40:
        from .verbatim_scope import example

        return Example(example(r)[0])
    if p < 0.45:
        from .felt_lessons import sample as feelings

        return Example(feelings(r).text)
    family = "relay" if p < 0.873 else "teach"
    cast = people(r, family)
    body = utterance(r)
    stem = common(r)
    edit, act = "read", "none"
    alarm = c("告诉|转给|带到|通报给|转告|转达给|传给|捎给|讲给|递给|带给|转交给")
    thing = c("留言|话|口信|这段话|回信|短信|消息|一段话|通知|信|信里那句话|这件事|那段留言")
    by = c("从|经|经由|通过|透过|靠")
    person = c("谁|谁呀|谁|哪一个|哪个人|哪位|哪一位|哪个人")
    role1 = c("委托人|开头的人|发起人|托人带话的|写信者|最先说话的人|最初开口的|请人传话的人")
    role2 = c("传递者|跑腿的|捎信人|传信的|中间那位|中间人|受托人|转告的人|送口信的|传话的人|中间那方")
    role3 = c("听者|听这句话的|接收方|听信人|听到的人|收件人|收口信那位|最后接到的人|收消息的人|接收者")
    verbal = c("传达|捎话|转告|传话|转信|捎信|发信|送信|传递消息|转述")
    tail = c("。|。|啊|！|。|，你记下吧|，没错|，明白了吧|。|")
    if p < 0.50:
        pattern = c(
            "A说B教得还不错|我在给A写教师节贺卡|A做我的老师干得如何|这本书说的是学校的老师|我喜欢跟你说话|听说A要给C买礼物|收到了A的礼物|我刚把东西传给你|我发的那段话什么意思|我的第一句话是什么|你刚才说的是哪句|我该怎么学会这个|我很欣赏老师们|A让B把钥匙递给我|我没有请别人告诉你|我很想上课|要是我跟你学就好了|这次我不跟A学了|谁听懂我说的|你想知道这段话的意思吗|向谁求助比较好|我没告诉你这句话|听说那个演员擅长教书|教室里是A和B|A问我要不要带东西|A把B给C的东西捡起来了|请教我一道题|你能教我做家务吗|谁想学习中文|昨天我们上课了吗|我们把座位交换一下|A交代B收拾书桌|你会帮我传达我的心意吗|我不认为你是故意的|写一篇介绍职业的文章|别再说刚才那句话了"
        )
        return sentence(stem + pattern + tail, cast, body, "pass", "read", "none", False)
    if p < 0.622:
        edit = "new"
        origin = c("受|受到了|受了|应|遵照|接受")
        helpme = c("的委托|的请求|所托|的意思|的安排|的嘱托|的托付")
        goal = c("传达|捎信|传话|带话|递话|送信|传信|转达|通知|捎口信")
        hand = c("嘱托|托付|请|让|叫|拜托|找|委托|请了|委托了")
        pattern = c(
            "C% B#获悉A的~|C%B#听到了A的~|C%B#得到了A发出的~|A要交代给C的~由B去传|给C&的是B，B@A$|向C&的是B，B@A$|向C&的人叫B，委托的人叫A|给C&的是B，发起的是A|C听见A的~，因为B代为转达|~来自A，经B!C|这次的~从A发出，再由B!C|A要传的~经B!C|A#*B把~!C|A#*B替他!C|B@A$给C&|B@A$!C|B@A$把~!C|B#将A的~!C|A*B告诉C一件事|发给C的~是B替A带的|A找B替人&|A把&的活交由B处理|&一事A拜托了B|A#*B帮忙&|&的事情由A交给B去办|A专门*B为自己&|A*B给别人&"
        )
        pattern = (
            pattern.replace(" ", "")
            .replace("~", thing)
            .replace("%", by)
            .replace("@", origin)
            .replace("$", helpme)
            .replace("!", alarm)
            .replace("*", hand)
            .replace("&", goal)
            .replace(
                "#",
                c("那儿|那里|手里|口中|这边|处|那里|")
                if "%" in pattern
                else c("特地|专门|今早|随后|现在|已经|又|"),
            )
        )
        if "C" in pattern and r.random() < 0.47:
            pattern += c("：|，原话为|，留言是|，原句是|，要说的是|，附言是|，说：") + quote(r, "O")
        if r.random() < 0.27:
            act = c("chain|target|source|via")
            pattern += c("。|；|，|。顺便说说，") + qform(r, act, False)
    elif p < 0.697:
        what = c("角色|先后|出发点与目的地|两个端点|顺序|起止|谁开口谁收听|两头|头尾|传信方向|传送方向")
        if r.random() < 0.35:
            edit = "invert"
            pattern = (
                c("咱们把|要不把|让|新的规则是|把|请将|")
                + what
                + c("颠倒过来|对换一下|互换一下|调换|交换|倒过来|倒转")
                + c("，但是|，就让|，不过|，只有|，")
                + role2
                + c("不动|一样|照常|照旧吧|保持原样|不变|跟刚才一样")
            )
        elif r.random() < 0.35:
            edit = "join"
            pattern = (
                "B" + c("得|需要|接下来|然后|还要|再|打算|计划|准备|") + c("将|把") + thing + alarm + "C"
            )
        else:
            edit = "patch"
            role, token = r.choice([(role1, "A"), (role2, "B"), (role3, "C")])
            pattern = (
                role
                + c(
                    "应该是|实际上是|换为了|改作|换作|换为了|是|改成了|改由|变为|变成|另换为|换成了|请换成|现在得是|改成"
                )
                + token
                + c(
                    "，别的角色先不动|，其余人不变|，剩下的按原样|，别的两个人先别换|，其他不变|，前面不作变动|，还是原来的安排|，注意改一下|||"
                )
            )
    elif p < 0.873:
        who = c("哪位|哪个人|哪一个人|谁|谁|谁|什么人")
        req = c("帮我|请|你来|能否|试着|能不能|你能不能|拜托|请你|可以|")
        act = c(
            "chain|chain|chain|chain|target|source|via|forward|forward|forward|speaker|listener|quote|quote"
        )
        if act == "chain":
            pattern = r.choice(
                [
                    c("依次报出|照顺序说出|顺次讲讲|请说说|说明一下|说下|")
                    + role1
                    + c("、|和|，")
                    + role2
                    + c("、|和|，")
                    + role3
                    + c("分别有哪些人|各是哪位|各是谁|叫什么|是什么人|按次序说下|都是啥人"),
                    req
                    + c("捋捋|说清|理清|理一理|梳理|整理下|概括|讲述|说说|列出")
                    + c("刚才|先前的|这次|刚才的|前面那个|原本的|这次的|")
                    + verbal
                    + c(
                        "过程|路径|先后|人物顺序|始末|起因和经过|涉及的三方是谁|的关系|的人物分工|经过哪些人|的人员名单"
                    )
                    + c("好不|行么|可以么|如何|能说说吗|给我听|怎么安排|"),
                    who
                    + c("让|拜托|嘱咐|委托|叫|托|求助于")
                    + who
                    + verbal
                    + c(
                        "，送到了|，最后通知|，再告诉|，又转给|，该给|，最终得交给|，是要讲给|，最后送给"
                    )
                    + who
                    + c("才行|听|来着|知道|"),
                ]
            )
        elif act in ("via", "source", "target"):
            role = {"via": role2, "source": role1, "target": role3}[act]
            pattern = r.choice(
                [
                    c("记得|现在|最终|原本|这个|当时|最早那个|")
                    + role
                    + c("叫|是|具体是|究竟是|叫什么来着，指的是|会是")
                    + who,
                    who
                    + c("算|才是|是|担任|充当|当了")
                    + c("这桩事的|本次的|那个|这里的|这里面的|")
                    + role,
                ]
            )
            if act == "target" and r.random() < 0.48:
                pattern = (
                    thing
                    + c("要讲给|最后说给|会传到|送到了|是让|交给了|会落到|最终让")
                    + who
                    + c("那里|听到|听呢|耳中|耳边|耳朵里头|手里|知道")
                )
            if act == "source" and r.random() < 0.50:
                pattern = (
                    "C"
                    + c("收到的|接的|听见的|拿到的|得到的|听到的")
                    + thing
                    + c("是经|是受|原来是|是接受|是谁请人传来的，指")
                    + who
                    + c("委托的|托付的|让人转送的|最早发出的|发的|递过来的|请人帮着带的")
                )
        elif act == "forward":
            pattern = r.choice(
                [
                    req
                    + c("作为|当|替|冒充|代替|换个身份当|扮演")
                    + c("B|B|" + role2)
                    + c("，|亲自|跑过去|去|站在那里|马上|到场，|，你要怎么")
                    + c("原样|原封不动地|一个字不变地|一字不改地|当面|照原句|按照原话|")
                    + c("转达给|说给|告诉|转告|传递给|捎给")
                    + c("C|C|" + role3 + "|对方")
                    + c("听|听呢|吧|好吗|呢|听听|"),
                    req
                    + c("演一次|代入一下|示范下|直接来一遍|模拟|演示|复现")
                    + role2
                    + c("面对|见到|碰到|找到|告诉")
                    + role3
                    + c("会说的话|的原句|如何说|时的表达|时讲的内容"),
                    c("按原意|按原文|照原样|照原句|按原话|照着原句")
                    + c("告诉|说给|转交给|转达给|传递给|捎给")
                    + role3,
                ]
            )
        elif act == "quote":
            pattern = (
                c("当时要传的|受托转达的|捎过来的|有人托他带来的|前面说起的那段|他帮忙转述的|刚才传的")
                + thing
                + c("原封不动|一个字也不换|不增不减|原样|照直|照原样")
                + c("给我说说|原样还给我|讲出来|说给我听听|念给我|告诉我|重复一下")
            )
        else:
            person = "我" if act == "speaker" else "你"
            pattern = (
                c("引语|留言|口信|原话|转达的那句|那段|原文")
                + quote(r, person + noise(r, r.randint(2, 6)))
                + c("里面的|提到的|里写的|里的|当中说的")
                + quote(r, person)
                + c("应该是|算成|指的究竟是|意味着|是哪位，具体是|对应|是说")
                + who
            )
        tail = c("？|呀？|呢|呀|啊？|，讲明白|？|。|")
    else:
        body = c("做|练|画|煮|折|写|领会|拆装|玩|编|讲|唱|切|搭建|操作|种植|") + noise(
            r, r.randint(1, 5)
        )
        if r.random() < 0.40:
            act = "pair"
            pattern = (
                c(
                    "请用第二人称和第一人称说清楚|我问你一句|你告诉我|你和我|咱们俩|咱俩|我想知道|你再告诉我，|"
                )
                + c(
                    "老师和学生分别是谁|授课和学习的关系如何|现在谁负责教谁来学|教学方向是什么|老师学生怎么分工|到底该谁带谁|师生怎么安排|谁是师父谁是徒弟|师徒关系变成什么样|谁教谁学来着"
                )
                + c(
                    "，讲清楚你我|，用你的角度说|，带上你我两个字|，说简单点|，重新说|，师徒怎样安排|？|"
                )
            )
        elif r.random() < 0.57:
            edit = "new"
            prefix = (
                c(
                    "在站台上|在车上|在路上|进屋后|打电话|刚在那儿|来到院子后|在店里|昨天|在边上|在门口|刚才|在旁人眼里|当场|突然|||"
                )
                + c("问|打电话给|对|向|冲|小声对|跟")
                + "A"
                + c("说|讲|问|请求|喊|说道")
                + c("：|，|")
            )
            pattern = (
                "C"
                + prefix
                + quote(
                    r,
                    c(
                        "我跟你学|你肯不肯教我|你能给我上课吗|请教教我吧|请你演示给我看|收我当学生吧|你来做我的老师|我想跟你学O|我想做你徒弟|你能来教我O吗|你来教会我|你可以教我一下吗"
                    ),
                )
            )
            act = c("teacher|student|pair|teacher")
            pattern += c("。|，|？|。想知道，|") + qform(r, act, False)
        else:
            edit = "new"
            cast[0], cast[2] = r.sample(["你", "我"], 2)
            act = "ask" if cast[2] == "你" else "show"
            pattern = (
                c(
                    "互换下角色，|要不咱们反过来，|现在调换位置，|咱俩换换，|以后啊，|这节课由|接下来|从今天起|"
                )
                + "A"
                + c("教|来教|指导|带着|要辅导")
                + "C"
                + "O"
                + c("。|，|，那么|。现在|，请")
                + qform(r, act, False)
            )
    row = sentence(stem + pattern + tail, cast, body, family, edit, act)
    return vary(r, row) if len(row.text) <= 94 else sample(r)
