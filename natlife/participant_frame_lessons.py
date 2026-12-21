"""Current-event language lessons for addressing participants in short-term memory.

Generate semantic events before rendering the sentence. No retained personal
history, held-out prompts or downstream answers enter the training data.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class Example:
    text: str
    family: str = "pass"
    edit: str = "read"
    act: str = "none"
    bounds: tuple = (0,) * 8
    persons: tuple = (0, 0, 0)
    presence: tuple = (0, 0)


def choose(r, items):
    return r.choice(items.split("|"))


def name(r):
    if r.random() < 0.2:
        pool = "杏枝蓉梨川清靖橙月练岚灵竹帆乔敏葛青岑照桂枫涵可笑洵明帛星意志恺禾松陵英虹鹿云勇武辉兰柳泽泉晖夏冉芬冬秀梅磊艺凡璃风"
        return "".join(r.choices(pool, k=r.choice([1, 2, 2, 3, 4])))
    return r.choice(
        "小小小阿阿老大孟何刘黄赵张孙陈罗周谢吴徐程方宋杨苏田王舒白高付陆安孔江季姜冯"
    ) + "".join(
        r.choices(
            "卓露意航波佩瑾香默沐然辰丹年聪军晴琦宇东扬依伟尧南佳鹏瑞梅喻蕊洁莉荷旭英涛音安云遥光森明沙旭书敏亮川辉志雪星妮帆真若季月萍立松颖言唯夏裕可兰薇余冬",
            k=r.choice([1, 1, 1, 2]),
        )
    )


def people(r, family):
    cast = [name(r) for _ in range(3)]
    if family == "teach" and r.random() < 0.4:
        cast[0], cast[2] = r.sample(["我", "你"], 2)
    elif r.random() < 0.47:
        cast[r.choice((0, 2) if family == "teach" else (0, 1, 2))] = r.choice("我你")
        if r.random() < 0.28:
            j = cast.index("我") if "我" in cast else cast.index("你")
            k = r.choice([i for i in ([0, 2] if family == "teach" else range(3)) if i != j])
            cast[k] = "我" if cast[j] == "你" else "你"
    return cast if len(set(cast)) == 3 else people(r, family)


def sentence(pattern, names, body, family, edit, act, mention=True):
    bounds = [0] * 8
    person = [0] * 3
    text = ""
    for c in pattern:
        if c not in "ABCO":
            text += c
            continue
        i = "ABCO".index(c)
        token = names[i] if i < 3 else body
        a = len(text) + 1
        text += token
        if not mention or bounds[2 * i]:
            continue
        bounds[2 * i : 2 * i + 2] = a, len(text)
        if i < 3:
            person[i] = {"我": 2, "你": 3}.get(token, 1)
    presence = (int("我" in body), int("你" in body)) if bounds[6] and family == "relay" else (0, 0)
    return Example(text, family, edit, act, tuple(bounds), tuple(person), presence)


def utterance(r):
    place = choose(
        r,
        "花园|旧车站|水塘边|石桥|河堤|楼下|南山|店里|渡口|门卫那儿|旅馆|楼梯间|面包房|大树旁边|客厅|南门",
    )
    item = choose(
        r, "工具|围巾|文件|课本|合同|快递|地图|公文包|笔记|伞|书|鞋|衣服|水壶|药箱|车钥匙|花束|相片"
    )
    intro = choose(
        r,
        "午饭后|回头|天亮了|待会儿|星期三|五点以后|到时候|到了再说，|麻烦|今天|周末|先|等一会儿|今晚|下周|||",
    )
    phrase = (
        choose(
            r,
            "我会在地等你|你要去地吗|别把物弄没了|麻烦替我照顾花猫|你帮我取一下物|址的物今天不要动|我马上出来|我已经走了|我的物在地|先把你的物放到地|你能来接我一下吗|记得把物带走|我得改时间了|等你回来，我再出发|你来地拿物|换个地方吧|明早见|等会给我回电话|我叫你来，你就来|到地给我发个消息|我读完《夜色》啦|今天我们在地见|你和我一起去地吧",
        )
        .replace("地的物", "址的物")
        .replace("在地", "在址")
        .replace("到地", "到址")
        .replace("来地", "来址")
        .replace("去地", "去址")
    )
    return (
        intro + phrase.replace("址", place).replace("物", item) + choose(r, "。|？|！|……|吧。|啊|哦||")
    )


def skill(r):
    return choose(
        r,
        "劈柴|怎么煮茶|拍月亮|怎么吹笛|下象棋|学绘画|织围巾|做饭|滑冰|做三明治|游泳|划船|折一只青蛙|搭建书架|打羽毛球|弹钢琴|煮红豆汤|画山水|剪纸|开车|捏泥人|拍视频|换灯泡|弹吉他|说法语|写毛笔字|攀岩|种西瓜|包饺子|读地图|雕小鸟|做纸船|吹口琴|滑板|用筷子|排练话剧|系鞋带|收帐篷|编程|辨认星星|装传动带|搭积木|用纸盒造房子|拍风景照|烤面包|林间定向",
    )


def quote(r, value):
    l, rh = r.choice(
        [("“", "”"), ("‘", "’"), ("「", "」"), ("『", "』"), ('"', '"'), ("《", "》"), ("", "")]
    )
    return l + value + rh


def common(r):
    return choose(
        r,
        "说起来，|刚才|现在|这次|这回|刚刚|上次说的|那|那么|我想知道，|之前|你想想，|问个问题，|再确认一下，|好，|等等，|我考考你，|对了，|顺便问一下，|认真想想，|我们聊的|换一下，|还记得吗，|我有个问题，|今天|后来|最后|之前说的那件事，||||||||||||||||",
    )


def qform(r, act, allow_names=True):
    who = choose(r, "谁|谁|谁|哪位|哪个人|哪一个人|什么人|哪一个|哪一位|哪位朋友|哪个小伙伴")
    topic = choose(
        r, "消息|口信|话|通知|留言|那句话|这个信息|那句口信|那段话|这句话|原话|这个消息|那段消息"
    )
    job = choose(r, "带话|传话|送信|传信|跑腿|传口信|送消息|转达|捎话|转告|传达|送口信|说这话")
    p = {
        "chain": "左右三个人都是谁|谁请谁去给谁带话|这几个人传话的关系怎样|这条消息怎么传的|把这笔传话经过说清楚|说说传递顺序|把传话的几个人按先后说说|这件事里谁是发起人中间人接收人|这个口信从哪儿到哪儿，经过了谁|按顺序点出三个相关的人|把这事里的角色整理一下|转达过程能讲清吗|理清三个人分别干嘛|口信怎么从一个人传到另一个人的|他们几个谁把话交给谁再到谁那儿|委托传递和接收分别是哪些人",
        "source": "让别人*的叫%|%发起的这件事|委托*的是%|%让别人*来着|%开口请人*|这~是谁请人传的|~原来是从%那儿来的|是受%委托|%才是委托人|~起初出自%|%是发话人|是%拜托别人去*|~的源头是%|一开始%要*|%要别人给自己捎话",
        "via": "%负责*|中间人是%|是%在帮忙*|受托人是%|传递者是%|%在中间|%是那个帮手|是让%去*|中间帮忙跑腿的叫%|受托去*的是%|%是传达者|~是由%转述的|帮忙捎~的是%|转达方是哪一个|请了%来*|要靠%去*|%替别人送的~",
        "target": "~传到了%那里|最后要告诉%|最终%会听见~|%是接收人|~要带给%|~要讲给%|%收到这~|~最后落到%手上|%是收话人|这~交给%听|要让%知道~|~是给%听的|要通知的是%|这~是发给%的|最后听见的人是%|收口信的人姓什么|哪位接到~",
        "speaker": "~里的“我”是%|引文中的我指代%|原句的我应该指谁|~中用我表示%|这里面「我」代指%|谁用了第一人称|那里的第一人称是哪位|被转达的这句话里面，我说的是%|引号里用我这个字指谁",
        "listener": "~里的“你”是%|引文中的你指代%|原句的你应该指谁|~中用你表示%|这里面「你」代指%|谁是第二人称|那里的第二人称是哪位|被转达的这句话里面，你说的是%|引号里的你指谁",
        "quote": "传的~原文说了啥|把~再念一次|~原来怎么说|那句~原封不动说说|把那句~复述出来|只要传的原文|捎来的~是什么内容|原来要传的话是什么|当时的~具体怎么说|逐字还原当时那句~|能再说一遍带的原话吗",
        "forward": "作为传话人你会怎么对收信人说|帮我把~直接转给听的人|替中间人转达~给对方|站在传信人的角度演示一次|你来替他当面传达一下|换你帮忙转告要怎么说|你来做传话的，对接收人怎么开口|请原样向该听的人转述|假设你当这个中间人，转述一下~|把这句话用转达者的口吻说出来",
        "pair": "谁教谁|咱们俩哪个当老师哪个学|师生分别是%|谁带着谁学习|把老师同学的顺序说出来|谁是师傅谁是徒弟|谁向谁学|教学关系怎么说|带人学和跟着学的各是%|到底是你教我还是我教你|带教方向怎么样|说说师徒关系|哪一个带哪一个|谁教课谁听课|谁给谁做示范|师徒顺序能说一下吗",
        "teacher": "老师是%|这次师傅是%|该由%教|要拜%为师|%负责教|谁来当老师|找哪一位学|领着学的是%|要跟%学|%担任教师|示范的人是%|%来教|师父是哪位|哪个是教学的人|教的那位是%|该看%示范|当教练的是哪位",
        "student": "要学的是%|%是徒弟|徒弟叫什么|学生是%|%来学|跟着学的是%|去拜师的是%|%在跟人学|%要学|被教的人是%|学徒是%|哪一个是学生|谁充当学员|谁是听课的|这次收哪个徒弟|由%跟着练习",
        "topic": "教的内容是什么|在教什么|%学的东西是什么|要学的到底是什么|教学的具体内容是啥|打算教什么|学哪样本领|教的是什么技能|说说学的项目|正在学什么",
        "ask": "请你先向我提个问题|先问问我从哪做起|现在该你向我请教了|向我请教开头怎么弄|问我下一步|你先来问个开头的问题|你现在问我怎么开始|你主动问我第一件事|来问我怎么做|你问我先怎么做|你先当学生来请教我|让你先提问",
        "show": "第一步先做啥|你来示范一下|要怎么开始学|示范一下第一步|我要先干吗|起手动作是什么|先教我开头那一步|开头该怎么做|第一步怎么办",
    }[act]
    addresses = {
        "source": "B是替%捎~|让B办这事的是%|C接收的~是%发起的|%请B告诉C",
        "via": "A是叫%帮忙*|A托%把~给C|A请%去*|%在给C*|A找%转达|C收到谁转来的~",
        "target": "A是转告%|B转达给%|A让B向%捎话|B那次把~捎给%",
        "chain": "A发起的传话是怎么安排的|以B为中间人的是怎么传的",
        "teacher": "C向%拜师|C要向%学|教学对象是C的是%|%教C|C想跟%学|C找哪位做老师",
        "student": "A准备教%|谁是A的学生|A教的是%|谁来跟A学|A是%师父|%拜A为师",
        "topic": "A要教什么|C准备学啥|C在跟A学习什么",
    }
    if allow_names and act in addresses and r.random() < 0.38:
        p = addresses[act]
    return choose(r, p).replace("%", who).replace("~", topic).replace("*", job)


def relay(r):
    lead = choose(
        r,
        "托|拜托|特意请|已经托|委托|嘱咐|找|叫|请|让|刚刚让|曾让|吩咐|要|安排|烦请|刚托付|特别交代|托付",
    )
    task = choose(
        r,
        "代为转告|通知|转达给|去告诉|转述给|转告|转告给|传给|给个通知给|捎话给|捎口信给|传个信给|带口信给|传条消息给|传话给|传信给|去告知|带一句话给|捎句口信给|传一句给|帮着转达给",
    )
    via = choose(
        r,
        "捎个信|捎一句话|传个话|转达一句|带个口信|送个信|传话|转达消息|带个话|传个通知|捎话|说句话|通知一声|递个信|传条口信|留句话|捎带个消息|转述一下",
    )
    body = choose(r, "话|口信|通知|留言|消息|一句话|这些话|这句话")
    how = choose(r, "给|向|去给|过去给|帮忙向|再给|帮着给|去向")
    pattern = choose(
        r,
        "A@B#C|A@B#C|A@B#C|A@B#C|A@B$C*|A@B$C*|A@B$C*|A@B把~#C|A@B把~#C|A@B代自己$C*|A@B帮忙#C|A@B去#C|B受A委托#C|B受A委托$C*|B代A#C|B帮A$C*|B替A#C|B替A$C*|B接到A的~要交给C|由B代A把~传到C那里|C会收到B从A那里捎来的~|~是A发给C的，中间由B*|A想$C*，找了B帮忙|A有个~给C，托B去传|A的~由B转交给C|给C的~来自A，B代为转达|B被A叫去$C*|A要托人带给C的~，交给B传|C听到的是B转述的A的~|A的~先到B那里，再给C|B派去向C转达了A的~",
    )
    return (
        pattern.replace("@", lead)
        .replace("#", task)
        .replace("*", via)
        .replace("$", how)
        .replace("~", body)
    )


def teach(r):
    intro = choose(
        r, "来|会|想|要|准备|打算|这回要|主动|开始|可以|接着|先|决定|将|这次来|负责|专门|想要|||"
    )
    verb = choose(r, "教|来教|教会|指导|教给|带着|辅导|教授|带|教|教")
    form = choose(
        r,
        "A@#CO|A@#CO|A@#CO|A@#CO|A@#C学O|A@#C怎么O|A@给C示范O|A是教CO的老师|由A@#CO|安排A#CO|A@#C|A做老师，C学O|A@做示范，C来学|A当师父，C做徒弟|C@跟A学O|C@跟着A学O|C@向A学O|C@拜A为师|C拜A为师学O|C@请A指导O|C@找A教自己O|C@跟A学习O|C@跟A学|这次C负责学，A负责教|C当学生，A当老师|A对C说：+|C对A说：-|A冲C说+|C跟A说-|A把O教给了C|C想学O，A来教",
    )
    positive = quote(
        r,
        choose(
            r,
            "我教你O。|让我教你吧|我来教你|我会教你O|我当老师，你来学行吗？|我给你示范O。|我带你学吧！|我来给你上课。",
        ),
    )
    negative = quote(
        r,
        choose(
            r,
            "你能不能教我O呀？|你来教我吧。|你教我O。|我能跟你学吗|教我一下吧|我拜你为师。|我来当学生|当我的老师好吗|请教教我O。",
        ),
    )
    return form.replace("@", intro).replace("#", verb).replace("+", positive).replace("-", negative)


def sample(r):
    family = "relay" if r.random() < 0.62 else "teach"
    names = people(r, family)
    body = utterance(r) if family == "relay" else skill(r)
    act = "none"
    edit = "read"
    stem = common(r)
    roll = r.random()
    asks = (
        (
            "chain",
            "source",
            "target",
            "via",
            "chain",
            "source",
            "target",
            "via",
            "speaker",
            "listener",
            "quote",
            "forward",
        )
        if family == "relay"
        else ("teacher", "student", "pair", "topic", "pair", "student", "teacher", "ask", "show")
    )
    if roll < 0.24:
        d = choose(
            r,
            "A今天转交一份材料给C|B给A买过一件衣服|A教得怎么样|A是我最敬佩的人|A把钥匙给了B|A问B要不要去游泳|A对B说|分手以后C转学了|老师表扬了A|老师是不是很辛苦|我今天好无聊|人为什么会难过|你喜欢做啥|再说一遍|给我换个说法|我想学怎么做饭|别听A胡说|能做我对象吗|把O发给我|你能不能教我怎样O|你听我说呀|谁跟我说话|我把苹果给你了|你喜不喜欢我|我来帮你整理资料|没有人请你传话|话是谁说的|演一个会说人话的小狗|我说的你理解吗|我不确定|先别教我|别给别人带话|不准给人说|什么叫做老师|我不想当老师|谁在吃饭|你会说中文吗|你知道我昨天去哪吗|你现在为什么要这样说|教我一下怎么跟人交流|给我讲讲O|我只是想教你一个道理|老师A去上课了|你会学会什么呢|A说，B以后想当老师|给B的礼物是A买的|我还没有告诉他|给我打个电话|我在学习|C找A过来玩|C问A怎么了|B听A说C还没到|你说我是不是该去找A|A说他挺伤心|C向A道谢|我在教室里|我听不懂|我没有让人去传任何口信|教你这件事情我做不到|再问你一次|你对刚才的事情怎么看|我在说我自己|要不要复述一下|你最爱吃什么|为什么喜欢我|问下我的第一个问题是什么|什么是教学方法",
        )
        if r.random() < 0.4:
            d = choose(
                r,
                "假如|如果|我可没说|你不能说|我没有说过|只是举个例子，|也许|不确定是不是|不要复述|照着念|复读这句话|逐字重复|请你复述|把这句翻译成英文：|重复：|原样写出|如果真的",
            ) + quote(r, relay(r) if family == "relay" else teach(r))
        return sentence(stem + d + choose(r, "|||？|。|呢"), names, body, "pass", "read", "none", False)
    if roll < 0.51:
        act = r.choice(asks)
        pattern = qform(r, act)
        if act in ("ask", "show") and r.random() < 0.40:
            return Example(stem + pattern)
        if r.random() < 0.18:
            stem = (
                choose(r, "你提过|刚才说的|你回复|你刚回答|之前你说|你说的是|你说了")
                + quote(
                    r,
                    choose(
                        r,
                        "嗯|记住了|那之后呢|我知道了|这样啊|我在想|你来教|这些人|有谁|我来学|好的|他们都在|下一步|让我想想",
                    ),
                )
                + choose(r, "，|。|？|，那么")
                + stem
            )
    elif roll < 0.65:
        edit = "patch"
        if r.random() < 0.26:
            edit = "invert"
            pattern = (
                choose(
                    r,
                    "把委托人和收话人调换|反过来传，中间那个人不换|角色对调，还是原来的传话人|送信的方向整个反过来|原来听的人变成发起人，传话人照旧|消息传递的两端换一下|把口信的起点和终点互换",
                )
                if family == "relay"
                else choose(
                    r,
                    "咱们俩教学身份对调|教和学的人掉个个儿|师徒互换|师父跟徒弟调换|学的人来教，教的人来学|师生身份反过来|交换师生角色|教的人和学的人互换一下",
                )
            )
        elif family == "relay":
            if r.random() < 0.25:
                edit = "join"
                pattern = choose(
                    r,
                    "B负责转告C|B还要把话传给C|B把口信捎给C|B帮忙去告诉C|B要把消息递到C手里|A的话要转告C|B继续给C捎口信",
                )
            else:
                pattern = choose(
                    r,
                    "实际上是A让人捎的信|托人捎话的是A|发起人改成A|源头是A|委托人换成A|想说话的是A|中间人换成B|由B负责转达|传话的叫B|帮着带话的其实是B|帮手改成B|口信实际转给C|消息要给C|最后听的是C|收话人是C|接收的人改成C|收信人换成C|听消息那位是C|要带的话是O|传的原话是O|口信的内容改为O|那句留言是O|原文是O",
                )
                if "O" in pattern:
                    pattern = pattern.replace("O", quote(r, "O"))
        else:
            pattern = choose(
                r,
                "这次教的人换成A|老师改成A|由A来教|师父是A|学生由C来当|学习的人是C|新徒弟是C|让C来学|学的内容是O|要教的是O",
            )
        stem += choose(
            r,
            "不对，|改一下，|刚才记错了，|纠正一下，|对了，|我的意思是，|以后|哦，|顺序弄反了，|其实|这回|||",
        )
    else:
        edit = "new"
        if r.random() < 0.27:
            stem += choose(
                r,
                "是|应该是|正确的是|改成|刚才说反了，|我说错了，|我想改一下，|重新来，|原来搞错了，|改一下，|换成|又换人了，现在|改了主意，这次请|重新说一下：|还是请",
            )
        if family == "relay":
            pattern = relay(r)
            if r.random() < 0.46:
                pattern += choose(
                    r, "：|，原文是|，内容为|，说|，带的话是|，原话是|，说的是|，要传的是|，留言："
                ) + quote(r, "O")
            elif r.random() < 0.26:
                pattern = choose(
                    r,
                    "A托B传个话|A叫B帮忙捎口信|A把带话的事情交给B|A拜托B传个信|A的消息让B替他送|A说有个消息要告诉C|A想捎个信给C|A找人向C传话|A要给C带话",
                )
        else:
            pattern = teach(r)
        if r.random() < 0.29:
            act = r.choice(asks)
            if act == "ask":
                names[0], names[2] = "我", "你"
            elif act == "show":
                names[0], names[2] = "你", "我"
            pattern += choose(r, "？|。|！|，|，那么|。你说，|。再问问你，") + qform(r, act, False)
    end = (
        choose(r, "？|啊？|呀|呢？|吗|来着|，用一句话说|，别弄混了|？|？||")
        if act != "none"
        else choose(r, "。|哦|呀|，记一下||。|。|啊|来着|。你记得吧|呢|")
    )
    row = sentence(stem + pattern + end, names, body, family, edit, act)
    return sample(r) if len(row.text) > 94 else row
