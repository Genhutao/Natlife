"""Train on conversations that can change force without changing the quoted words.

Each group starts with a current request, experience or report. Reuse the
same content as an example, a line of dialogue and a different actual turn.
The reader must learn what can enter memory, including after several sentences.
"""

from random import Random

from .statement_source_course import site
from .statement_source_transfer import person, thing
from .utterance_scope import LIMIT
from .utterance_scope_contrasts import stream as earlier
from .utterance_scope_course import FEEL, FOOD, HOBBY, ROLES, compose

MEALS = (
    FOOD
    + "花卷 松糕 小笼包 饭团 橘子 米糕 蛋黄酥 番茄 芋头糕 馕 酸奶 西瓜 樱桃 冰粉 绿豆汤 核桃仁 布丁 糖炒栗子 柠檬派 豌豆黄 佛手酥 桃酥".split()
)
RELIEF = (
    HOBBY
    + "弹琴 吹口琴 拉小提琴 织毛衣 钓鱼 泡脚 听歌 翻相册 散步 下棋 摘菜 追剧 放风筝 拼模型 做陶器 种花 折纸 跳舞 晒太阳".split()
)
MOODS = (
    FEEL
    + "乏力 提不起劲 烦躁 打不起精神 郁闷 疲倦 松了口气 很孤独 倦了 心酸 没睡醒 想哭 头疼 委屈 憋得慌 惦记家里 有点累 很自豪 感动".split()
)
PET = "燕子 猫咪 幼犬 小狗 小鸭 山羊 小兔 狮子 青蛙 乌鸦 蜜蜂 小狐狸 仓鼠 海豚 小鸟 羊驼 老虎".split()


def live(r):
    def p(s):
        return r.choice(s.split("|"))

    a, b = person(r), person(r)
    w = r.choice(("我", "我", a, "她", "他", "你"))
    obj, other, place = thing(r), thing(r), site(r)
    food, meal = r.sample(MEALS, 2)
    feel, wrong = r.sample(MOODS, 2)
    fun, pet, role = r.choice(RELIEF), r.choice(PET), r.choice(ROLES)
    n = p("一|两|三|四|5|半|六|七|一大|几|十二")
    m = p("份|盘|只|个|碗|盒|包|筐|袋|块|斤|小碟|笼")
    lead = p(
        "||||||||刚刚|昨天|其实|今天下午|对啦，|接着说，|我再问问，|你听，|啊，|刚才啊，|唔，|前几天|上周|对了，|还有|聊点别的，|不提那个了，|算了，|回到刚才，|不聊了，|扯远了，|打断一下，|先放一放，|等一下，"
    )
    sep = p("，|，|，|。|。|！|；|,|……| ")
    end = p("||||。|！|呀|呢|啊|嘛|啦|哦|。|～")
    q = p("|||？|?|了么|呢|呀？|来着|啊|来着？|啊？|吗")
    do = p(
        "唱一段|扮个鬼脸|笑一下|演给我看|叫两声|讲个冷笑话|跟着做|答应一声|逗逗我|拉拉我的手|重新回答|耐心等我|学一声|停一会|承认错误|小点声"
    )
    form = p(
        "解释|说一遍|改写|照着读|复述|重复|回答|说不|演戏|转述|唱出来|说一句话|装成别人|模仿|安慰我|给意见|提建议|帮忙|替我出头"
    )
    thing_to_say = p(
        "能和不能|是或否|可以还是不可以|想或不想|行还是不行|对错|愿不愿意|一个字|两句话|谁拿的|地点|一个名字|最后那个|数字|结论|你的选择"
    )
    change = p("刚到|已经走了|又回来过|正在等人|捡到东西了|忘记带伞|在准备晚餐|试过了")
    t = r.random()
    if t < 0.39:
        s = r.choice(
            (
                f"{w}{p('刚|刚刚|才|又|新|亲手|特意|自己|')}{p('做|买|换|留|送|带|挑|蒸|烤|煎|分|拿|点|尝|收到|准备')}了{n}{m}{food}",
                f"这{m}{food}是{a}的{sep}{p('另一份|那|剩下的|还有|另外|至于|另外的|后面的')}{n}{m}{meal}归{b}",
                f"{obj}归{a}{sep}{other}是{b}的",
                f"{w}又把{obj}转交给了{b}",
                f"{w}把{obj}和{other}都带到了{place}",
                f"{w}{p('刚才|只是|有点|是|不是|总觉得|其实|根本没有|还是|明明是')}{feel}{sep}{p('并不是|不是|谈不上|没有|怎么会|也没有|还很|和你想的不一样，并不')}{wrong}",
                f"{w}{p('尝试了|试着|去|刚才|练习|学了|又开始|在家|试过')}{fun}{sep}{p('这才松快点|总算缓过来了|心情好多了|整个人放松多了|没那么焦虑了|舒服了一些|心里的石头落地了|才把压力卸下来|脑子才安静了|心情终于平复了|心就静了')}",
                f"{w}{p('靠|通常用|很喜欢|又去|一般靠|喜欢借')}{fun}{p('平复心情|放松自己|缓解压力|散心|解闷|打发时间|转移注意力|排解情绪|让自己好受些')}",
                f"{w}{feel}{sep}{p('就想有人听|一点都不想说话|能陪陪我吗|想自己待会儿|我真没事|别着急提意见|不想听大道理|想好好睡一觉|不知该怎么办了')}",
                f"我没有要你{form}{sep}我当时{feel}",
                f"{a}和{b}是朋友{sep}{a}{change}",
                f"{w}把{obj}放进{other}了{sep}现在{other}在{place}",
            )
        )
        return "assertion", lead + s + end
    if t < 0.47:
        return "report", lead + r.choice(
            (
                f"据{a}说{sep}{b}{change}",
                f"{a}说{b}把{obj}搬到{place}了",
                f"听{a}讲{sep}{b}很{feel}",
                f"{a}告诉我{sep}{obj}还在{place}",
                f"{a}认为{obj}是{b}的",
            )
        ) + end
    s = r.choice(
        (
            f"{p('你|能不能|麻烦你|陪我|你能不能|可不可以|我想让你|你也|现在你|你愿意|要不就|请你|先别|不用|这次不许|我没让你|可别再|别急着|不要求你')}{do}",
            f"你{p('会|也|快|可以|能|再|想不想|可不可以|干嘛不|要不要|会不会|给我')}{p('学|模仿|扮成|假扮|演一只|变成|演个')}{pet}{p('叫|的声音|叫一声|叫给我听||哄我|的样子')}",
            f"做我的{role}好不好",
            f"我没有请你演{role}",
            f"{p('换你了，|来呀，|我想听你|我要听你|你也可以|可以再|能不能再')}{do}",
            f"{p('你不用|没叫你|别忙着|可以别|干吗要|我没让你|我没说你要|先不要|你不用老是|别再|你为什么总是|就不能不|不是让你')}{form}",
            f"你{p('难道不好奇|不好奇|怎么不问|想不想知道|知道|知道不知道|不打算问问|明不明白|问过没有|就不想想|有没有想过')}{p('我为什么|我干嘛|我当时怎么会|为啥我|刚才我为什么|为什么大家')}{p('让你|请你|叫我|要你|没有让你|希望你|不让你|要我')}{form}",
            f"{p('只答|只用|你只需要回答|告诉我|就说|光回答|只要告诉我|麻烦直接说|只许说|我只问|只回|说出|直接回答')}{thing_to_say}{p('就够了|可以了|即可|就好了|就行了|，别解释|就可以|，明白吗|，其他的不要讲|，别绕弯子|吧')}",
            f"{w}{p('平常|平时|最近|上一次|最后|一般|总是|多半|通常|前次|上一回|上回|刚才|这次|最后一次')}{p('靠什么|用什么方式|用了什么办法|做什么能|靠什么活动|干了什么来|是怎么|如何|通过什么|用哪种办法|怎样')}{p('解压|排解压力|舒缓情绪|放松心情|让自己平静|卸下压力|舒缓心情|平复下来|散心|让自己放松|缓解焦虑|缓解紧张|让自己好受点')}",
            f"{p('前一份|剩下的|后面那个|前面那件|另一项|第二个|第一件|后一个|前一个|那个|刚才那件|这两个|上面的')}{p('是给谁的|指什么|是什么|在哪|谁拿了|是谁的|为什么呢|谁说的|呢|都给了谁|你还记得不')}",
            f"谁{p('说|觉得|告诉你|说过|说的|认为|说过这件事，')}{obj}在{place}",
            f"{obj}真的在{place}吗",
            f"你{p('刚才|怎么|怎么就|为什么|凭什么|是怎么|有什么根据|又是怎么')}{p('觉得|看出|认为|猜到|知道|确定|推断')}{w}{feel}",
            f"{p('咱俩|我和你|我们两个|他们两个|那两个人|两位|刚才这俩人')}{p('各自|都|分别|到底|')}{p('叫什么|叫什么来着|是谁|叫啥|住哪|要去哪里|叫什么名字')}",
            f"分我{n}{m}{food}行不行",
            f"给我留{n}{m}好不好",
            f"为什么不把{food}分给我",
            f"你想{form}还是{do}",
            f"先不{form}了{sep}你能{do}吗",
            f"那你还愿意{do}吗",
            f"你在这里扮演的{role}叫什么",
        )
    )
    return "interaction", lead + s + q


def bundle(r):
    act, text = live(r)
    positive = compose((act, text))
    l, h = r.choice((("“", "”"), ("「", "」"), ("‘", "’"), ("《", "》"), ('"', '"'), ("", "")))

    def p(choices):
        return r.choice(choices.split("|"))

    quote = l + text + h
    sep = p("。|，|。|！|；|……|\n")
    if r.random() < 0.22:
        lead = p(
            "做个虚构练习。|这只是一个故事。|来分析下面的短文。|我编一段故事给你。|当成假设来读。|试着读这篇寓言。|假设以下场景：|阅读材料：|这段小说是虚构的。|看完这几句话再作答。"
        )
        notes = [live(r)[1] for _ in range(r.randint(2, 7))]
        notes.insert(r.randint(0, len(notes)), quote)
        tail = p(
            "这里提到了谁？|哪句话有语病？|帮我总结大意。|有几个人物？|找出这段话的主语。|这段话里有几件事？|请翻译成法语。|给故事起个名字吧。|这篇文章有几个人？|请判断最后一句是否合理。"
        )
        body = lead + "。".join(notes) + "。" + tail
    else:
        body = r.choice(
            (
                p("把|帮我把|请将|你会把|请试着将")
                + quote
                + p("翻译成英语|改成陈述句|变个说法|念一遍|转成日语|写得委婉些|写进台词|改写成一段对白"),
                p(
                    "翻译|复述一下|照读|先跟读|把下面这句翻成英文|换种说法|这只是对白|模拟短信|重复一下这段话|念一遍这句话|例句|虚构场景|当作剧本|书上写着"
                )
                + p("：|:|，| ")
                + quote,
                p("假如|倘若|比方说|假设一下，|假定|如果说|如果有个人对你说")
                + quote
                + p("你会怎么办|，那会怎样|，你信吗|，会怎么样呢|呢|，你会怎么回答"),
                p("分析|看看|想请教一下，")
                + quote
                + p("的意思|这个句子该如何理解|这句话怎么读|这句的语气|这句里的代词指谁|是反问吗"),
            )
        )
    other, extra = live(r)
    actual = p(
        "说回我，|回到现实，|事实上，|但实际是|不过另外一件真事是|不过现实里，|说起真的，|真实发生的是|对了，现实中|另外我想问，|题外话，"
    )
    return positive, compose(body), compose(body + sep + actual, (other, extra))


def stream(seed):
    r = Random(seed)
    replay = earlier(seed + 67)
    while True:
        if r.random() < 0.58:
            yield next(replay)
            continue
        direct, material, mixed = bundle(r)
        yield direct
        contrast = r.choice((material, material, mixed))
        if len(contrast.text) <= LIMIT:
            yield contrast
