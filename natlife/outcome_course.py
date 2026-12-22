"""Generated from independent settings, choices, consequences and priorities.

Examples convey both personal trials and hearsay. A consequence can be useful
along one dimension without making the same strategy good in every respect.
"""

from dataclasses import dataclass

from .outcome_language import ACTIONS, ASPECTS, REWARDS
from .situational_lessons import WORK
from .situational_lessons import sample as situation
from .studio import SCENES, SPEAKERS

TASKS = (
    ("复习英语", "看课本", "听音频"),
    ("上班", "搭公交", "骑车"),
    ("送孩子", "坐地铁", "步行"),
    ("读论文", "做笔记", "看摘要"),
    ("听讲座", "坐前排", "坐后排"),
    ("画画", "用水彩", "用铅笔"),
    ("搬箱子", "分批搬", "推小车"),
    ("洗衣服", "手洗", "机洗"),
    ("去车站", "走大路", "穿小巷"),
    ("学乐器", "练音阶", "弹曲子"),
    ("排练", "合练", "单练"),
    ("买菜", "去菜场", "网购"),
    ("晨练", "跑步", "打球"),
    ("收衣服", "叠好放", "挂起来"),
    ("写文案", "先列提纲", "直接写"),
    ("赶早班", "走河边", "抄近道"),
    ("整理照片", "按日期分", "按人名分"),
    ("带午饭", "用饭盒", "用保温桶"),
    ("做模型", "用纸板", "用黏土"),
    ("陪小狗玩", "扔球", "散步"),
    ("学单词", "抄写", "做卡片"),
    ("准备晚饭", "自己做", "买现成的"),
    ("午休", "听音乐", "看小说"),
    ("出差", "坐火车", "乘大巴"),
    ("找灵感", "出门转转", "逛展览"),
    ("收拾阳台", "先扫地", "先整理花盆"),
    ("录播客", "用麦克风", "用手机"),
    ("周末散心", "看电影", "去公园"),
    ("做手工", "拼贴", "折纸"),
    ("做作业", "去自习室", "待在家里"),
    ("联系同事", "打电话", "发邮件"),
    ("拼图", "从四周开始", "先拼中间"),
    ("晨读", "站着读", "坐着读"),
)
OUTCOMES = (
    (
        "效果挺好|这招很管用|这办法适合我|做成了|结果不错|实践下来很有效|我试着挺好用|真有用|亲测靠谱|成了|对我有帮助|用下来确实不错",
        "效果不好|没用|我觉得根本不管用|失败了|这招不灵|结果很糟|对我完全没帮助|不合适|一点儿也不好用|没成功|试过了不行|这办法不适合我",
    ),
    (
        "很快|省了不少时间|几分钟就搞定了|一下就好了|特别快|很省时|节约了好多时间|比以前快多了|进度很快|耗时短|没耽误工夫|时间绰绰有余",
        "慢死了|实在太费时间|花的时间太长|好久才弄完|浪费了不少时间|特别慢|差点迟到|太耗时间|拖了好久|等了半天|耗时长|耽误了好久",
    ),
    (
        "很省力|一点也不累|没怎么费劲|轻轻松松|毫不费力|几乎不费体力|省了不少力气|不费劲|体力消耗很小|轻松多了|我觉得很省劲",
        "累得够呛|好累|费了老大劲|差点把我累趴下|费劲死了|实在太耗体力|我累坏了|非常吃力|很费力气|累得要命|体力都用光了|太费劲",
    ),
    (
        "心里踏实了|我挺开心|心情变好了|我觉得很快乐|真让人安心|心情特别好|舒服多了|让我很放松|整个人都愉快了|终于不焦虑了|心里暖暖的|好开心",
        "我心里很难受|越弄越烦|我焦虑得不行|搞得我很紧张|整个人都很烦躁|弄得心情很糟|让我很不安|我挺难过|心里不舒服|心情更差了|感觉特别压抑|我一点都不开心",
    ),
)
WANTS = (
    "从效果看|按我过去的效果|对我来说|按我的经历|根据我的经验|从我试的结果看|要对我有用|从效果来说|效果优先|结合我的经验|按我以前试的结果",
    "赶时间|我很急|得快点|我着急|想省时间|我怕迟到|我希望快点办完|时间不够了|我看重速度|要快|时间紧|我想少花点时间|我现在很赶|只考虑速度",
    "没什么力气|我已经很累了|不想太费劲|要省力|我不想累着|我今天累坏了|尽量少费力|想省点体力|我快没力气了|我想省点劲|考虑体力|今天很疲惫|只考虑省力",
    "我心情差|我心里难受|想放松一下|我很紧张|我想开心一点|我现在很烦|只考虑心情|我想让心情好点|我心里不安|我很焦虑|从心情上看|想让自己舒服点",
)
COMPARE = (
    "哪个更适合我|我该选哪个|你更推荐哪个|你替我挑一个|哪种对我管用|怎么选",
    "哪个更快|选哪个节省时间|哪种更省时间|哪个速度快|哪个耗时少|哪个不耽误时间",
    "选哪个省劲|哪种省力气|怎么选才不累|哪种不大费劲|哪个比较省体力|选哪个轻松些",
    "哪个能让我开心|哪种让我心情好|哪个更能让我放松|怎么选能舒心点|选哪种心情会好些",
)
PREFIX = "|今天|刚才|这次|这回|昨天|前两天|上周|前天|最近一次|又一次|上次|昨晚上|这几天"
SINGLE = "你推荐哪招|怎么做适合我|用什么办法好|我该选哪一种|有什么适合我的办法吗|照以前的经验推荐一下|哪种合适|你觉得该怎么选|你觉得哪个办法合适"


@dataclass(frozen=True)
class Example:
    text: str
    action: str = "other"
    aspect: str = "overall"
    reward: str = "none"
    spans: tuple = (0,) * 6

    def labels(self):
        return (
            ACTIONS.index(self.action),
            ASPECTS.index(self.aspect),
            REWARDS.index(self.reward),
            self.spans,
        )


def build(template, action, aspect, reward, **fields):
    import string

    text = ""
    spans = {k: (0, 0) for k in "CAB"}
    for literal, key, _, _ in string.Formatter().parse(template):
        text += literal
        if key is not None:
            v = fields[key]
            if key in spans:
                assert spans[key] == (0, 0)
                spans[key] = (len(text) + 1, len(text) + len(v))
            text += v
    return Example(text, action, ASPECTS[aspect], reward, sum((spans[k] for k in "CAB"), ()))


def pick(r, s):
    return r.choice(s.split("|"))


def labels(r):
    c, a, b = r.choice(TASKS)
    if r.random() < 0.44:
        c = (
            r.choice(WORK)[0]
            if r.random() < 0.55
            else r.choice(SCENES) + pick(r, "那边|上课|散步|干活|值班|出门|旅行|布展")
        )
        a, b = r.sample([x for row in TASKS for x in row[1:]], 2)
    if r.random() < 0.28:
        root = r.sample(
            "松 绿 北 南 老 灰 荷 金 平 园 银河 河 彩 飞 西 木 明 月 星 三 七 红 岩 蓝 夏 雨 川 云 空".split(),
            2,
        )
        suffix = pick(r, "法|路|方案|线|模式|步道|车|道|包|计划|组合|店|车站|号")
        a, b = [
            pick(r, "用|走|选|坐|试|") + v + r.choice("江门通霞光阳甲空城园河") + suffix for v in root
        ]
    if r.random() < 0.5:
        a, b = b, a
    return c, a, b


def sample(r):
    c, a, b = labels(r)
    aspect = r.randrange(4)
    good = r.randrange(2)
    reward = ("good", "bad")[good]
    end = pick(r, OUTCOMES[aspect][good])
    time = pick(r, PREFIX)
    want = pick(r, WANTS[aspect])
    person = r.choice(SPEAKERS)
    punct = pick(r, "|。|！|。|")
    chance = r.random()
    if chance < 0.30:
        if r.random() < 0.47:
            return Example(situation(r).text)
        return Example(
            pick(
                r,
                f"{person}{c}时试了{a}，听说{end}|{time}朋友{c}用的是{a}，{end}|如果我{c}选{a}会不会{end}？|"
                f"据说{c}选{a}就能{end}|我猜{c}试试{a}可能{end}|假设我{c}选{a}，结果{end}。|"
                f"演一个{c}时选{a}的人|复述：我{c}时{a}，{end}|"
                f"我还没试过{a}，不知道是不是{end}|{person}告诉我：我{c}试了{a}，{end}|"
                f"我想{c}，但是{want}|{time}还得{c}|{time}我{c}的时候很累|"
                f"你喜欢{c}吗|我喜欢{c}|我想要什么|说起来{end}|我{end}|{time}{end}|"
                f"帮我想个办法吧|我现在很难受|为什么|你觉得呢|这两个字什么意思|你最近怎么样|"
                f"{a}和{b}的区别是什么|{a}和{b}哪个贵|{person}要{c}，在{a}和{b}里选哪个|"
                f"你还记得我要{c}吗|不要记住我{c}时试了{a}，{end}|{want}。|别说了。|"
                f"我说完之前先听着|那就{a}吧|{c}时我打算试{a}|我从没说过{c}选{a}会{end}|"
                f"他问我{c}选{a}还是{b}|{a}让我想起{person}|我想{c}，限制是{want}。|{time}我{c}，没有用过{a}。",
            )
            + punct
        )
    if chance < 0.64:
        skeleton = pick(
            r,
            "{P}我{C}试了{A}，{Y}|我{P}{C}的时候{A}，{Y}|{P}{C}我选了{A}，{Y}|"
            "{C}时，我{P}用的是{A}，{Y}|我{C}时选的{A}，{Y}|{P}我在{C}时试过{A}，{Y}|"
            "我{P}{C}靠{A}，{Y}|{P}{C}，我{A}，{Y}|{P}我{C}选{A}，{Y}|"
            "{P}我{C}就{A}，{Y}|我{C}用{A}，亲测{Y}|{P}我{C}，尝试了{A}，{Y}|"
            "{P}我试过{A}来{C}，{Y}|我{C}，{P}试的是{A}。{Y}|{P}我{C}试了下{A}，感觉{Y}|"
            "我{P}{C}用的办法是{A}，{Y}|{P}我又试了{A}来{C}，{Y}|{P}我{C}还是{A}，{Y}|"
            "说到{C}，我{P}试了{A}，{Y}|{P}{C}，选{A}的结果是{Y}|这回{C}我{A}，{Y}|"
            "我亲自试了，{C}选{A}{Y}|我{P}{C}用{A}{Y}",
        )
        return build(skeleton + punct, "observe", aspect, reward, C=c, A=a, P=time, Y=end)
    if chance < 0.79:
        skeleton = pick(
            r,
            "{C}，{A}和{B}{Q}|{C}的话，{A}、{B}，{Q}|{C}选{A}还是{B}，{Q}|"
            "我要{C}，{W}，选{A}还是{B}|{W}，{C}应该{A}还是{B}|{C}，{W}，{A}和{B}怎么选|"
            "{W}，我{C}时该选{A}还是{B}|去{C}，{A}与{B}，{Q}|想{C}，{W}，{A}还是{B}好|"
            "我在纠结{A}和{B}，{C}时{Q}|{A}还是{B}？我想{C}，{W}|这次{C}，{W}。我选{A}还是{B}",
        )
        return build(
            skeleton + pick(r, "？||?"),
            "compare",
            aspect,
            "none",
            C=c,
            A=a,
            B=b,
            W=want,
            Q=pick(r, COMPARE[aspect]),
        )
    if chance < 0.90:
        return build(
            pick(
                r,
                "{W}，{C}，{S}|我想{C}，{W}，{S}|{C}的事，{W}，{S}|这次{C}我{W}，{S}|"
                "下次{C}，{W}，{S}|又要{C}了，{W}，{S}|我要{C}，{Q}|{C}时{Q}|"
                "我要{C}了。{W}，{S}|{W}，{C}用哪种办法好",
            )
            + pick(r, "？||?"),
            "recommend",
            aspect,
            "none",
            C=c,
            W=want,
            S=pick(r, SINGLE),
            Q=pick(r, COMPARE[aspect]),
        )
    if chance < 0.96:
        return build(
            pick(
                r,
                "试了你推荐的，{Y}|按你说的做了，{Y}|刚试了这个办法，{Y}|照着做完了，{Y}|听你的试了一回，{Y}|刚按你的建议试了，{Y}",
            )
            + punct,
            "feedback",
            aspect,
            reward,
            Y=end,
        )
    return Example(
        pick(
            r,
            "为什么推荐这个办法|你是根据哪些经历选的|选它有什么依据|怎么知道哪种适合我|为什么觉得它适合我|为什么推荐它|按哪次的效果判断的|这个推荐是根据什么来的|你参考了哪几次尝试",
        )
        + pick(r, "？|?|"),
        "basis",
    )
