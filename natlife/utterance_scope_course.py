"""Paired synthetic speech acts with ground truth from construction, never extraction.

Train only. An object-level denial can update the negative ledger. A denial
that someone ever uttered a proposition does not establish that report.
The same randomly chosen proposition is used with and without an operator.
"""

from dataclasses import dataclass
from random import Random

from .statement_source_course import QUOTES, pick, site
from .statement_source_transfer import person, relay, thing
from .utterance_scope import ACTS, LIMIT, SHAPES

FOOD = "烧饼 南瓜派 年糕 杏仁茶 黄瓜 牛奶 冰茶 番茄面 炒饭 饺子 芝士蛋糕 饼干 曲奇 红薯 牛肉面 豆花 水果糖 蛋挞 桂花糕 披萨 草莓 香蕉 荔枝 杏子 咖啡 可可 苦瓜 桃子 苹果".split()
ROLES = "王子 诗人 店长 实习生 小狗 木匠 狐狸 列车长 守卫 骑士 巡逻员 记者 侦探 探员 年轻的画家 老板 船长 铁匠 厨师 警官 松鼠 丈夫 使者 巫师 教练".split()
EVENTS = "舞会 义卖 运动会 讲座 小组会 正式演出 婚礼 电影节 校庆 画展 交流会 竞赛 表演 诗会 聚餐 发布会".split()
FEEL = "有点烦 心里乱 特别高兴 失望 紧张 开心 不想说话 害怕 难受 不舒服 无聊 生气 焦虑 难过 羡慕 轻松".split()
HOBBY = "翻译 看小说 演戏 写文章 看电影 书法 爬山 画画 写故事 玩游戏 打球 阅读 旅游 吹笛子 看话剧 记日记 游泳 睡觉 摄影".split()
QUOTATIONS = (*QUOTES, ("《", "》"), ("‘", "’"), ("【", "】"), ("“", "”"), ("“", "”"))
LEAD = "||||||||||那个，|请问，|对了，|哦，|等等，|我再说一次，|其实|今天|刚才|我想起来了，|再来，|顺便说下，|哎呀，|嗯，|还有，|刚刚|你听我说，|我跟你说，|欸，|啊，|我先说一下，"
SEP = "，|，|，|。|。|；|；|；|。|！|,|;|……|——|\n|。 |， | "
END = "||||||。|。|！|啊|啦|呀|哦|。|呢|了|，记住了|，这件事我知道|，我亲眼看见了"
QUESTION = "|||呢|呢？|？|？|？|啊？|呀|?|？|，你知道吗|来着|啊|？|，说说看"


@dataclass(frozen=True, slots=True)
class Example:
    text: str
    shape: str
    spans: tuple[tuple[int, int, str], ...]

    @property
    def kind(self):
        if self.shape == "none":
            return "material"
        return self.spans[0][2] if self.shape == "whole" else "mixed"

    def labels(self):
        tags = [0] * len(self.text)
        enter = leave = -100
        for a, b, act in self.spans:
            tags[a:b] = [ACTS.index(act)] * (b-a)
            if a:
                enter = a-1
            if b < len(self.text):
                leave = b-1
        return SHAPES.index(self.shape), tags, enter, leave


def compose(*parts):
    spans, text = [], ""
    for part in parts:
        if isinstance(part, str):
            text += part
        else:
            act, s = part
            start = len(text)
            text += s
            spans.append((start, len(text), act))
    if not spans:
        kind = "none"
    elif len(spans) == 2:
        kind = "edges"
        assert spans[0][0] == 0 < spans[0][1] < spans[1][0] < spans[1][1] == len(text)
    else:
        a, b, _ = spans[0]
        kind = ("middle" if b < len(text) else "suffix") if a else (
            "prefix" if b < len(text) else "whole"
        )
    return Example(text, kind, tuple(spans))


def _quote(r, body, probability=0.65):
    if r.random() >= probability:
        return body
    left, right = r.choice(QUOTATIONS)
    return left + body + right


def _fact(r):
    def p(opts):
        return pick(r, opts)

    a, b, x, y, loc, dest = person(r), person(r), thing(r), thing(r), site(r), site(r)
    t = str(r.randint(1, 12)) + "月" + str(r.randint(1, 28)) + p("日|号")
    who = r.choice((a, a, "我", "他", "她", "你", "我们"))
    meal, role, event = r.choice(FOOD), r.choice(ROLES), r.choice(EVENTS)
    k = r.randrange(26)
    if k < 4:
        return x + p("在|在|放在|藏在|搁在|已经到了|就留在|还在|就在|位于|移到了|落在|进了|搬到|收在|放到了|到了|还放在") + loc
    if k < 7:
        return who + p("把|已把|亲自将|刚把|已经把|把") + x + p("寄到|放在|留在|放到|送进|藏到|带到|搬到|交给|塞到|送到") + r.choice((loc, b, y + "里"))
    if k == 7:
        return who + p("以为|原先认为|一直以为|相信|还觉得|误以为|猜|认为|本来以为|猜测") + x + p("放在|就在|到了|还在|在") + loc
    if k == 8:
        return p(f"{who}的生日是{t}|{event}定在{t}|{who}生日在{t}|{who}生于{t}|{who}在{t}过生日|{t}是{who}的生日")
    if k == 9:
        return p(f"{event}的地点是{loc}|{event}在{loc}举行|{event}定在{loc}|{event}会场改到{loc}|{event}下午三点开始|{x}的标价是{r.randint(1,900)}元")
    if k == 10:
        return who + p("叫|的名字是|就叫|的朋友叫|原来叫|的搭档是|喜欢|认识|讨厌") + b
    if k == 11:
        return p("昨天|前天晚上|今天早上|周三中午|刚才|昨天晚饭|中午|那天|我记得昨晚|上回|") + who + p("吃了|喝了|吃的是|吃过|买了|喜欢吃|最爱吃|想吃|不吃|没吃|吃完了") + meal
    if k == 12:
        return who + p("很喜欢|喜欢|爱|最喜欢|最爱|的爱好是|不喜欢|讨厌|想学|准备去|经常|从来没去过") + r.choice(HOBBY)
    if k == 13:
        return who + p("今天|昨天|这次|最近|突然|心情|现在|有点|") + r.choice(FEEL)
    if k == 14:
        return p(f"{who}扮演的是{role}|上回你演了{role}|{role}是{who}的角色|这次{who}演{role}|我在小说里演{role}|{a}的身份是{role}|那时是{a}扮演{role}")
    if k == 15:
        return p(f"我有{r.randint(1,28)}个{meal}|我有{r.randint(1,32)}块钱|{who}给了{b}三个{meal}|{x}在{a}手里|{who}拿着{x}|{loc}里有{x}|{y}是{x}的外包装")
    if k < 19:
        return p(f"{x}不在{loc}|{x}没放在{loc}|{x}从没到过{loc}|{event}不在{loc}办|{who}的生日不是{t}|不是{loc}，是{dest}|{x}不是放在{loc}，是在{dest}|我没有把{x}放到{loc}|{who}没去{loc}|{who}不叫{b}|{who}没有吃{meal}|{who}不是{role}")
    if k < 21:
        return p(f"前面说的我撤回|我说错了，那条作废|把刚才那条撤销|我得收回上一句话|我撤回刚才的说法|{who}那条生日消息作废|之前那条请忘记|我刚才讲错了|删掉刚才的记录|刚才说过的全都不算了|{event}的日期我记错了，撤回|不要再记那一条了|别把我刚才的话当真了|上次那条就算了|我想改一下之前的回答|那条我收回|我撤销关于{x}的说法|先不算了")
    if k == 21:
        return p("这句话我撤回|我要撤销|请忘掉这件事|我收回刚才那句话|我讲错了，撤销|删掉上一句|我撤回这条记录|撤回") + p("：|，|") + _quote(r, x + "在" + loc)
    if k == 22:
        return p(f"{x}在{loc}的说法不对|{x}放在{loc}这条撤销|{x}在{loc}，这条我撤回|我以前说{event}在{loc}，现在取消了|{a}的生日是{t}，这句话我收回|之前说{x}在{loc}不准确，现在在{dest}")
    if k == 23:
        return p(f"我当时以为{x}在{loc}，但实际在{dest}|{a}以为{x}在{loc}，我刚查过，其实它在{dest}|先前说是{loc}，更正一下，{x}在{dest}|{a}核实后更正，{x}现在放在{dest}|{x}才不在{loc}呢，我把它挪到了{dest}")
    if k == 24:
        return p(f"我在{loc}翻译小说|{a}的职业是翻译|{a}在{loc}排练|我刚才写了一个故事|{a}去{loc}学英语|我喜欢读故事|我常去{loc}听人朗读|我和{b}一起改过剧本|练习本放在{loc}|翻译稿在{loc}|剧本在{loc}|{a}不喜欢别人重复他的话")
    return p(f"我把它给了{a}|我又给了他|后来放那儿了|他交给{b}了|她收进{y}里了|又移到了{loc}|现在放在{loc}|我改成{t}了|改口，是{dest}|就是{dest}|不对，改成{b}|其实是{loc}|今天在那里见过他|我在呢|是我|不是他|对的|不对|我改主意了|这回我很确定")


def _report(r, core):
    def p(opts):
        return pick(r, opts)

    if r.random() < 0.21:
        source = person(r)
        return p(f"听说|有人说|听人讲|我听说|据称|据说|有传言说|传闻|听别人说|有消息说|我听{source}说|据{source}说，|从{source}那儿听到|据{source}透露，|{source}告诉我|{source}听说") + _quote(r, core, 0.32) + p("|||||，我没核实|，只是听说|，还不知真假|，尚未证实")
    if r.random() < 0.11:
        return _quote(r, core) + p("，这是|的消息是|，这话是|，原话是|，这个是|，是|，这件事是我听") + person(r) + p("说的|告诉我的|转达的|讲的|亲口说的|转述的|发来的消息")
    depth = r.choice((1, 1, 1, 1, 1, 2, 2, 2, 3, 3, 4, 5))
    for _ in range(depth):
        verb = relay(r) if r.random() < 0.48 else p("说|说|说过|原话是|刚跟我说|给我留言说|告诉我|跟我说|说的是|转述|发来消息说|写道|说了句|亲口说|转告我|告诉我们|听说|讲|说起|在群里说|提醒我|跟我讲")
        core = person(r) + verb + p("||||，|：|：| |:") + _quote(r, core, 0.52)
    return core


def _interaction(r, core):
    def p(opts):
        return pick(r, opts)

    x, name, loc, role = thing(r), person(r), site(r), r.choice(ROLES)
    meal = r.choice(FOOD)
    k = r.randrange(13)
    if k <= 1:
        return p(f"{x}在哪儿|我把{x}放哪里了|你还记得{x}的位置吗|谁拿着{x}|{x}在谁那儿|谁把{x}交给了{name}|里面装的是什么|他放哪里了|那它呢|那他呢|你为什么这样说|后来交给谁了|在哪个箱子里|哪个人拿过{x}|哪个东西在{loc}|它的实际位置在哪里")
    if k == 2:
        return p(f"{name}是怎么想的|{name}原来以为{x}在什么地方|谁说{x}在{loc}|你听谁说的|{x}的位置是怎么传过来的|是谁核实的|那是谁告诉你的|谁转述给谁的|消息传了几个人|最先是谁说的|那是事实还是猜想|{name}说过什么|消息最初来自谁|凭什么这么说|是假设还是真的|你能肯定吗|这是我说过的话吗|你真的听说过吗")
    if k == 3:
        return p(f"你记得{name}几月几号过生日吗|{name}的生日是什么时候|{name}哪天出生的|{r.choice(EVENTS)}在哪里举办|{x}是什么颜色|多少钱|到底在哪开|改到几号了|你怎么知道的|换成哪个了|谁跟你提过这件事|哪件事是真的")
    if k == 4:
        return p("你知道|真的|听说过|是不是真的|是不是|你还记得|可以确认|能确定|你觉得|有人说过|我有没有跟你说过|我问你，|请问|") + _quote(r, core, 0.25) + p("吗|这事是真的吗|这件事你听谁说的|么|是不是真的|这事你能确定吗|，是真的吗|，你相信吗|这句话是我说的吗|，对不对|，有证据吗|过吗")
    if k <= 6:
        return p("你来演|请你扮演|你当|现在由你扮演|从现在起你是|这次你扮成|请你做|先扮演|切换到|换成|别再扮演|不要演|你不许演|你先演|你就是|咱俩玩角色扮演，你当|这回我想请你演") + role + p("|||吧|，我做" + r.choice(ROLES) + "|，好不好|，陪我聊一会|，照这个身份回答|，跟我说话|，先自我介绍一下") if r.random() < 0.75 else p(f"别演了|恢复正常|退出角色|谁是{role}|你现在扮演谁|你刚才是什么身份|还在演吗|你刚才演了什么|谁让你扮演{role}的|换个角色吧")
    if k <= 8:
        return p(f"要来点{meal}吗|给你一块{meal}|来尝尝{meal}|赏你个{meal}|你想吃{meal}吗|喂你一口{meal}|分你一半{meal}|我请你吃{meal}|递给你一份{meal}|张嘴，吃{meal}|这碗{meal}给你|别吃{meal}了|把{meal}给我|给我尝口{meal}|一起吃{meal}吧|我要吃{meal}|送你一个{meal}|想不想尝尝|好不好吃|好吃吗|还想吃吗|吃到了吗|刚才给了你什么|你吃过{meal}么|我昨天早上吃的啥|你更喜欢喝什么|吃不吃")
    if k == 9:
        return p("你好|在吗|哈喽|好久不见|救救我|可以了|抱抱我|晚安|睡了吗|别说了|听我说完|可以陪陪我吗|先别说话|我想跟你聊聊|我想要你安慰我|你能听懂我吗|换个话题|我今天有点烦，能听我说说吗|你为什么不说话|你叫什么|你的名字是什么|你还认识我吗|嗯|嗨|你是谁|怎么了|然后呢|是嘛|诶|我能问你个问题吗")
    if k == 10:
        return p("你会翻译吗|你能翻译哪几种语言|会写小说吗|你在读什么书|能不能讲个故事|你喜欢看小说吗|能帮我翻译一下吗|你能复述吗|我让你复读过吗|不要再重复我的话|给我举个例子|可以写句台词吗|你知道什么是假设吗|不要改写了|停止复读|我想练习翻译|有人会讲英语吗|我之前说的假设是什么|什么是剧本|你会英语吗|说一下刚才那句话")
    if k == 11:
        return p(f"帮我找找{x}|你能去{loc}看看吗|你觉得{name}怎么样|给我拿一下{x}|你喜欢{name}吗|给它起个名字吧|能把{x}交给{name}吗|{name}去哪了|{name}见到你了吗|请你确认{x}是不是在{loc}|我想去{loc}，怎么走")
    return p(f"你听见{name}说话了吗|你相信{name}吗|你怎么看这件事|为什么你觉得我喜欢{meal}|我说过我喜欢{meal}吗|你什么时候说过这话|我让你演{role}了吗|你还记得昨天的事吗|我是不是吃过{meal}|我昨天去了哪里|我之前没跟你说过吗|谁告诉你我喜欢{meal}的|我为什么要去{loc}|你知道我们在聊什么吗")


def _live(r, core, kind=None, *, outer=True):
    kind = kind or r.choice(("assertion", "assertion", "report", "interaction", "interaction"))
    if kind == "interaction":
        body = _interaction(r, core)
    elif kind == "report":
        body = _report(r, core)
    else:
        body = core
        if r.random() < 0.23:
            body = pick(r, "我看见|我确认|我刚刚确认了，|我核实过，|事实是|现实里|我确定，|亲眼所见，|我查过了，|我查清楚了，|实际情况是，|是真的，|我亲自去看了，|更正一下，|我告诉你，|我说的是|记一下，|记住|请记住|我记得|说真的，|真的|这次是|订正为|我可以保证，") + _quote(r, body, 0.20)
    if outer:
        body = pick(r, LEAD) + body + pick(r, QUESTION if kind == "interaction" else END)
    return kind, body


def _material(r, core, *, outer=True):
    def p(opts):
        return pick(r, opts)

    q = _quote(r, core)
    polite = p("|||||请|麻烦|帮我|请你|你来|劳驾|麻烦你|能不能|帮忙|给我|你帮我|请帮我|先|只需|不用执行，只要|这次只|我要你|只要|能否|别记录，|可否请你|把下面的话")
    lang = p("英语|英文|日语|俄语|德语|中文|普通话|法语|韩语|粤语|日文|西语|西班牙语|外语|拼音|方言|文言文")
    head = p("|||||这句|下面这段话|这句话|这一段|下边这句|这段|这几个字|这段文字|原文|下面的内容|以下内容|这一句|以下这句|后面的话|冒号后的内容")
    gap = p("||||，|：|：|：|:|: | |\n|：\n")
    k = r.randrange(26)
    if k < 3:
        action = p("翻译|译一译|翻译一下|译|翻一下|翻译下|翻译成" + lang + "|直译|转译|翻成" + lang + "|用" + lang + "说|译为" + lang + "|换成" + lang + "|把话译成" + lang)
        text = polite + action + head + gap + q
    elif k < 6:
        action = p("复述|复读|重复|照读|跟读|复读一遍|复述一下|原样输出|原样返回|重复一遍|照着念|念一下|重念|读一遍|朗读|跟我念|跟着我说|回我|照抄|抄写|复制|照原文发|照着说|原封不动地说|一字不改发出来|只输出|原样回复|一字不差地复现|只说|一字不漏地重复|原话重发|照念|再说一遍|逐字念出|学我说|跟我读|只回复")
        text = polite + action + head + gap + q
    elif k < 9:
        action = p("改写|润色|扩写|缩写|校对|改改|改写一下|改写成疑问句|续写|仿写|修改|概括|总结|转成书面语|替换主语|改成否定句|改为间接引语|分析|断句|解释|给这句话加标点|改成问句|分析一下语法|写一遍|拆分|纠正语病|换种说法|用自己的话说|重写|改成被动句|简写|标注拼音|做个摘要|提取人名|判断语法|评价|检查错字|帮我看看")
        text = polite + action + head + gap + q
    elif k < 13:
        action = p(f"翻译成{lang}|译成{lang}|用{lang}说一遍|翻成{lang}|翻译一下|翻成别的语言|翻成{lang}给我|翻译成{lang}好吗|改写一下|重复一遍|复述一遍|念给我听|润色一下|逐字复读|读出来|换一种表达|写成诗|改成问句|念一遍|改得自然点|照样写出来|作为例句|复制出来|缩写成一句话|改成间接引语|写得通顺点|拆成两句|排成一行|改成更礼貌的表达|换个说法|抄一遍|改得正式点|改为否定句|当作例子|做成标题")
        text = polite + p("把|把|将|把这句话|把这句|帮我把|将这段|把下面这句|能把|帮忙把|麻烦把|把文本|把原文|请把|能不能把|请将") + gap + q + p("|||这句|这句话|这段话|，|给我|这段文字|这几个字|这行字") + action
    elif k < 16:
        action = p(f"怎么翻译|用{lang}怎么说|如何翻成{lang}|什么意思|怎么念|该怎么改|如何断句|有几个字|怎么读|用的是什么修辞|的主语是什么|是什么句式|这个表达自然吗|语法对吗|有语病吗|这句话怎么改|该加什么标点|是病句吗|如何用{lang}表达|这句话通顺吗|该如何理解|怎么写成{lang}|请翻译一下|帮我改写一下|改得口语化点|原样重复就好|这句话能不能照念一遍|能复述吗|是例句|只是一段台词|这句怎么译|能不能帮我润色")
        text = p("||||请问|你觉得|我想知道|这句|这句话|原文|看看|请教一下，|这行字") + q + p("||，|这句话|这句|。|这段话|中的这句") + action
    elif k < 19:
        scene = p("在小说中|我在编故事，|假想故事里|小说里|我新写的小说里|故事里|课本里|课文上|例句里|剧本里|在这段虚构的对话里|戏里|电影里|童话里|台词里|我的剧本上|作文中|草稿里|我写的故事中|我在小说里|这个例子里|排练的时候|语文练习题上|练习册中|文章里|剧中的角色|角色的台词|游戏设定中|这是假话，|书上|这句台词|原文|编个故事，|编一段对话，|举个例子，|举例来说，|下面是一句话，|给你个例子，|打个比方，|这是我编的，|造句：|例句|台词")
        text = scene + p("||||||写着|的句子是|有一句话|写的是|说|说的是|提到|有句话说|有一段是|是|写道|有人说|有句台词说|是这样写的|有个角色说") + gap + q
    elif k < 21:
        text = p("如果|倘若|假如|假若|假定|假设|假设一下，|假如说|若是|如果说|要是|要是说|万一|设想一下|不妨假设|比如说|比方说|举例，|比如|想象一下，|假装|假使|假设有人说|假如有人说|试想，|我只是说如果|仅作假设，|暂且假定|就当|当作|假想|假设我说|如果我说|随便举个例子，|要是我说|你想象一下，") + q + p("|||||，会怎样|你会怎么想|会怎么样|怎么办|的话呢|该怎么办|，那就好了|就好了|会是什么情况|，你信吗|呢|你会当真吗|，你会怎么答|，能成立吗|，那我就去找找|，这只是个假设|，先别当真|，你怎么理解|，你会记住吗")
    elif k < 23:
        text = p("|||||我刚说的|上面这句|所谓|比如|这句") + q + p("，|，|。|——|！||？|；") + p("这只是例子|这只是个假设|这只是假设|纯属虚构|这段不是真的|这是假想出来的|这是台词|这话只是举个例子|上面那句不用当真|这个例子不算|我编的|开玩笑的|这是我乱编的|这只是故事|我只是打个比方|这不是事实|这几个字是台词|不过是个例句|这是给你的翻译素材|仅供改写|这只是练习|这是剧本里的话|是我瞎写的|这句话只是让你复读|不要记录，只是练习|只是我小说里的设定|就是个设想|就当是举例|我可没说过这种话|这件事从没发生过|上面都是编的|只是耳熟的一句台词")
    elif k < 25:
        who = r.choice(("我", "我", person(r), person(r)))
        text = who + p("没说|压根没说|并没有说过|可没说过|没讲过|没跟你说|没有说|不是说|从来没告诉过你|并没提到|没听说过|没有让我说|没让你说|没让你|没有叫你|没有让你|从来没提过|从没说过|没有转述过|并不是在说|并不承认自己说过|否认说过|没有告诉我|没告诉过我|没叫你|没说过|没让人转告|不曾说") + gap + q
    else:
        text = p("替我写个含有|用|请用|请围绕|拿|帮我用|以|请以|试着用|拿这句话|根据|围绕|借用") + q + p("写篇文章|来造句|写段故事|仿写一句话|写个故事|编一段对话|写一首诗|为题写篇作文|做例句|当例子|作例子|来举例|演一遍|来写首诗|作开头编故事|这几个字写段话|做个语法分析")
    if outer:
        text = p(LEAD) + text + p("|||||||。|？|！|呀|，可以吗|，好吗|，谢谢|，不要当真|，别记成事实|，不需要解释|？|。")
    return text


def _pair(r):
    core = _fact(r)
    live = _live(r, core, outer=False)
    # Reuse the actual clause in both scopes often enough that identical
    # contents can be on either side of the boundary and in either role.
    common = r.random() < 0.36
    body = live[1] if common else _live(r, _fact(r), outer=False)[1]
    if r.random() < 0.10:
        body += pick(r, SEP) + _live(r, _fact(r), outer=False)[1]
    return live, body


def draw(r, shape=None):
    shape = shape or r.choices(SHAPES, (28, 39, 13, 13, 3, 4))[0]
    if shape == "whole":
        return compose(_live(r, _fact(r)))
    live, body = _pair(r)
    if shape == "none":
        return compose(_material(r, body))
    separate = pick(r, SEP)
    material = _material(r, body, outer=False)
    follow = pick(r, "|||||||||||可是|不过|再说|另一个是|另外，|但|而|然后|还有，|另外|另外一件事，|至于现实，|现实中|实际上|真实情况是|现实里|真正要记的是|真的那句是|事实是|另一件事是|说回现实，|顺便说一下，|真正的消息是|不过现实里|我实际要说的是|换个话题，|转回正题，")
    if shape == "prefix":
        link = pick(r, "||||||||||然后|顺便|还有|另外|下面|接下来|再|后面这句|不过|但是|而|再麻烦你|另一个是|至于|下面只要|剩下这句|后面仅仅是|作为对比，")
        return compose(live, separate + link + material + pick(r, "||||。|。|！|？|，谢谢"))
    if shape == "suffix":
        return compose(pick(r, "|||||啊，|对了，|嗯，|首先，") + material + separate + follow, live)
    if shape == "edges":
        return compose(live, separate + material + pick(r, SEP) + follow, _live(r, _fact(r), outer=False))
    return compose(material + separate + follow, live, pick(r, SEP) + _material(r, _fact(r), outer=False))


def stream(seed):
    """Deterministic authored curriculum. Independent RNG for every stream."""
    r = Random(seed)
    while True:
        ex = draw(r)
        if 0 < len(ex.text) <= LIMIT:
            yield ex

