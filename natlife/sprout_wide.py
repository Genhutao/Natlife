"""Training-only contextual variants for the same one-observation N1 reader.

The reader copies pronouns and relative descriptions unchanged. Resolving
them and disambiguating elliptical follow-ups requires the separate focus state.
"""

from .dialogue_examples import EXAMPLES
from .growth_language import EDGES, QUESTIONS
from .growth_lessons import FORMS
from .sprout_lessons import (
    ADDITIONS,
    ASKS,
    END,
    IMP,
    LEADS,
    WORDS,
    choose,
    target,
    word,
)
from .sprout_lessons import sample as previous
from .sprout_reference import ANAPHORA, ELLIPSIS, FOLLOW_ON, RELATIVE

DIALOGUE = tuple(s for rows in EXAMPLES.values() for s in rows)
SPECIES = "树 植物 盆栽 花 草 水草 乔木 花草 灌木 树木 树苗 叶菜 生物 昆虫 鸟 鱼 鱼类 动物 小动物 药草 花卉 岩石 石头 矿物 工具 器材 机械 仪器 设备 装置 乐器 凡品 蘑菇 真菌 菌类 蕨类 种子 水果 果树 香辛料 颜料 食材 芯片 波纹石 客运车 宠物 短毛猫 猫咪 茶叶".split()
PARTS = "茎 叶 叶子 枝条 叶片 根部 种子 叶柄 颜色 脚爪 表面 脂肪 尾羽 皮毛 花瓣 外壳 果皮".split()
PROPERTIES = (
    WORDS["trait"].split()
    + """会吸水 很怕热 很耐冻 能在暗处发光 叶脉清晰 颜色很深 遇水发亮 爱吃虫子 喜爱阳光 叶脉发红
适应寒冷 较耐干旱 偏爱潮湿 适合阴凉处 会飞 不会飞 耐干旱 适合室内种植 有斑纹 喜欢晒太阳 习惯夜行 不怕热 喜欢寒冷
晚上开花 会发出绿光 喜阳 喜阴 不耐高温 怕强光 耐阴 怕晒 容易开裂 性格活泼 性情温和 需要充足日照 夜间发光 怕风 比较耐寒 亲人 怕黑
冬天休眠 开黄花 长得特别快 叶子很小 善于攀爬 喜欢吃鱼 喜欢温暖的地方 容易吸水 能漂浮 能保温 特别怕冷 需要阳光 表皮坚硬
遇热变色 到了晚上会发光 叶子卷曲 喜爱温暖 容易打碎 多刺 发绿 弹性好 叶缘呈锯齿状 有细毛 叶子很宽 不爱水 喜欢干旱""".split()
)
LOOSE = "怕|喜欢|特别喜欢|很喜欢|喜|比较喜欢|喜爱|偏爱|不喜欢|适应|适合|耐|不耐|害怕|不怕|需要|通常会|会发出|容易|很|经常会"
QUALITY = "冷 热 水 潮湿 环境 阴凉 阳光 干旱 风 霜冻 高温 低温 强光 弱光 盐分 沙地 酸性土 靠水 雨天 山地 冰雪 低湿 红光 亮蓝色 荧光 发热 凝结 散热 退色 腐烂 开花 结籽".split()
SPATIAL = WORDS["located"].split() + [
    "阅览厅",
    "路口",
    "台阶",
    "储藏间",
    "侧门",
    "大厅入口",
    "三号楼",
    "西岸",
    "松林",
    "楼梯拐角",
    "四楼",
    "木屋",
    "隔间",
    "屋檐下",
    "阳台",
    "大厅东侧",
    "操场边",
    "沙发下面",
    "百货店",
    "地铁站",
    "房间角落",
    "岗亭",
    "湖边",
    "保安室",
    "屋顶",
    "阁楼",
    "宿舍楼",
    "桥头",
    "17号展厅",
]
TITLES = "老 便携 小 新式 大 多功能 木制 野生 常绿 新型 微型 大型 一次性 合成 水生 粉色 淡蓝 亚热带 陆生 霜叶 棕色 观赏 运输 一年生 双层 三角形 南方 北方 本地 矮生 高温 针叶 可食用 宠物 肉食性 原生 电子 未分类".split()
FORWARD = "原先|此前|当初|过去|之前|一开始|最早|原本|上周|早先|之前的时候"
NOW = "如今|现在|这会儿|这时|目前|后来|今天|眼下|最后|此刻|现下|此时|现在又|这回|这次|到头来|刚才|接下来"
LEAD = "更正一下，|前面说得不准，|说反了，|等一等，|我刚问清楚了，|不是之前那样，|我刚看了一眼，|新发现，|再说件事，|补充一下，|我顺便说一句，|我最近发现|你先记着，|我想起来了，|你还不知道吧，|按我刚才的观察，|我发现|我观察到|后来确认了，|先告诉你一件事，|然后，|还有，|另外，|结果，|我看见|你记一下啊，|我去确认了一下，|这次换一下，|跟之前不同，|注意一下，|我看了一下，|据我观察，"
ASK = "麻烦告诉我，|顺着上文想想，|听了这么多，|照你看，|能回忆起|回忆一下，|这样看来，|快告诉我|我很好奇，|你能不能猜一下|结合你的经验|先回忆回忆|那么请问，|利用这些线索，|按以前的情况，|你猜一下，|换句话说，|依照之前的记录，|我想确认下|那你想想看，|根据观察，|你想想|你得告诉我|你回想一下|说到这里，|我就想知道，|能不能给我讲讲|给我说说|根据你过去的观察，|请回想|你能推测出|我考你一下，|我再问你一次，|告诉我|估计一下，"
QTAIL = "呢|呢？|呀？|呀|啊|啊？|吗？|吗|，还有印象吗|，你能想起来吗|，你还记不记得|才对|来着|来着？|，告诉我吧|，想好了再说|嗷|呀喂|？|？|||||"
PREFIXES = "这张|这一张|那张|我之前提过的|新买的|新来的|同类的|另外一株|刚才提到的|那只|那一个|那颗|那个|那一只|原来的|这一枚|这个叫|那枚|另一种|另一株|还有一只|咱们的|新认识的|新的|一朵|这条|我那件|我的|这本|一座|又一只|我刚说的|这个|那一套|这只|这支|你提到的|我家的|朋友送的|这样的|一株|一种叫|一枚|一个|一只|这盏|咱家的|那棵|这盆|刚认识的|我新买的|我的那本"
PATTERNS = {
    "introduce": "你看，这个叫x|今天带你认识一个东西，叫x|有件物品，叫x|我给你看个东西，名字是x|来认识一下x吧|有一种新玩意叫x|发现了一个叫x的东西|这个新东西就叫x|这是我刚发现的，叫作x|我们今天先来认识x|我今天见了一种东西，名叫x|记一下这个新概念，x|我遇到了一种叫x的东西|我想教你认识一种新的东西，叫x|第一次知道有个东西叫x|有个新名字叫x|认识下x|来看看这个，它叫x|这个玩意我叫它x|我想先告诉你一个新词，x|新物件的名字是x|这儿有种东西叫x",
    "container": "x现在改放在y里面了|x没在z里，我装在y里了|x不在z里而在y里|x之前放在z里，后来装进了y|先把x放进了z，又拿出来放到y里了|x换到y里了|x刚刚塞到y里了|x给我搁y里了|x其实就在y里|我把x转到y里了|x仍然收在y里|x早就装进y里了|x在y当中|你要的x就放在y里|x已被放进了y|y里面装了x|x一直都装在y里|x进了y里|x存进了y|x由我收到y里|x被锁进了y|x被我塞进了y里|x封进了y|x封在y里头|x被收在y中|我刚才往y里装了x|y里藏的是x|y里面收着x|y里存放着x|我已经将x装进了y|x给放在y里了",
    "located": "x当时在z，这会儿已经到y了|x从z搬到了y|我把x从z挪到了y|x原来在z，后来搬到y了|x之前在z，现在已经在y了|x不在z，在y|x不在z而在y|x是在y，不是在z|x不在原来的地方了，搬到了y|x.r在y|x.r其实在y|x.r去了y|x.r搁在y|x.r搬到y了|x.r已经被搬去y了|x.r放在y|x.r改放到了y|x.r位置是y|x搬到了y去|x转到了y|x搬往y了|x被运到了y|x拿到y了|我把x搬去了y|x放到y去了|x送到了y|x移去y了|x不小心落在了y|x其实放在y|x没动，还在y|x我放在y了|x给搬到y了|x又被搬到y了|x现在的位置改成了y|x换了个地方，搬去了y|x被带到了y|x的位置改到了y|x已经被移到了y|x又搬家了，去了y|x现在被放在y|x改放到y了|x换地方了，现在在y",
    "carrier": "x.r在y手里|x.r在y那儿|x.r在y手上|x.r由y拿着|x.r归y管|x.r被y保管|x.r归y保管|x.r交给y了|x.r让y拿去了|x.r是y带着的|x的保管人改成了y|x的保管人换成y了|x换人保管了，交给y了|x从z转给了y保管|x不是z保管，是y保管|x不在z那儿，在y手里|x之前由z保管，后来换成了y|x现在换y拿了|x给y保管了|x.r还是在y手里|x一直在y那|x是交给y的|负责拿着x的是y|y收着x呢|x暂时给y拿着|x已经交给y了|x之前由z拿着，现在由y拿着|我将x交给y保管|y负责拿着x|y替我管着x|y帮我保管x|x在y那里保管|x是y拿走的|x改交给y负责",
    "type": "x属于y的一种|x归到y里|x也归为y|x属于y中的一种|x被归在y里|x被归为y|x属于y这一类别|x是一种叫y的东西|x其实是种y|x其实是只y|x原来是一种y|x原来是y|x同样属于y|x同样是一种y|x也算是y|x是另一种y|x就是一只y|x和z都是y|x跟z一样，都是y|x也是y的一种|x也是一株y|x也是一只y|x都属于y|x并非z，而是y|x根本不是z，它属于y|x并不是z，而是y|x不是z那类，其实是y|x属于y而不属于z|x是y，不是z|x为y的一种|x也在y这个类别里|x属于y这一种|x是一种新的y|x被划分为y|x是一种常见的y|x是个新发现的y|x这东西属于y|x和前面一样属于y",
    "use": "x常被用来y|x也能用来y|x.r改用来y了|x的用途改成了y|x经常用来y|x能帮人y|x可以拿来y|x常用于y|x也用于y|x的作用主要是y|x通常是用来y的|x一般可以拿来y|x能起到y的作用|x用起来可以y|x帮助我们y|x适合用来y|x主要作用是y|x专门用来y|x还能够y|x一般用作y|x不是用来z而是用来y的|x的用途是y，不是z|x可以辅助y|x的功能在于y|x的用途也是y|x也是用来y的|x是用来帮忙y的|x一般拿来y|x一般用于y|我们平时用x来y",
    "trait": "xy|x也y|x同样y|x的特性也是y|x的特点也是y|x.r表现出的特点是y|x天生y|我观察过x，发现y|x和同类一样y|x的共同特点是y|x无一例外都y|x最明显的特征就是y|x最大的特点是y|x有个独特之处，y|x和z一样，y|x与z一样y|x也是y的|x的主要特征是y|x有这样一个特点，y|x的典型特征是y|x主要的特点是y|x明显的特征是y|x有点特别，y|x共同的特征是y|x的特点是y，和z一样|x和之前观察到的一样y|x特别的地方在于y|x有个共同点，y|x的特点并不是z，是y|x其实y|x确定有个特性，y|x的性状是y",
    "where": "x.r在哪|x.r在哪儿|x.r在哪里|x.r的位置在哪|x.r会在哪|x.r去哪里了|x到底放在哪了|x.r可能在哪里|x放在什么地方了|想拿回x该去哪里|在哪可以找到x|要取x该去哪儿拿|x是在哪一处|我能去哪里找x|x具体在哪|x究竟去了哪里|上哪儿去找x|找x要去什么地方|x应该在哪里|x现在是在哪儿呢|x的最新位置|x现在的位置是哪里|x被搬到什么地方去了|x所在的位置是哪里|x被移到哪了|x我上哪儿找|x最后在什么地方|x.r的具体位置|x.r放哪里了|x，在哪能找着",
    "original": "x.t在哪|x.t在哪里|x.t放哪儿|x.t在哪个位置|x.t放在哪个地方|x.t的位置|x没挪之前在哪|那之前x是在哪儿|x没换位置前在哪儿|搬动前的x放哪里了|x最初的位置是哪里|x出发前在哪里|x换地方以前在哪里|x刚开始在什么地方",
    "keeper": "x.r由谁管着|x.r由谁拿着|x.r在谁手上|x.r给谁保管了|x.r谁保管|x.r交给谁拿着|x.r交给了谁|x的保管人是谁呀|x的保管人呢|x的保管者是谁|谁拿着我的x|x是在谁那儿|谁替我拿的x|x要找谁要|应该找谁取x|把x交给谁了|x是由谁保管的|x谁在管|谁带走了x",
    "kind": "x要怎么归类|x能划分到哪个类别|x应该是哪一类|x是属于哪一类的|x该归为哪种|x算是啥|x归到什么类别|x能被划分成哪种|x被分在什么类型里|x的类别是啥|x归到哪里一类|x是哪一类的东西|x究竟算哪一种|x属于哪一类东西|x算是哪种类型",
    "purpose": "x.r是用来做什么的|x一般能干嘛|x能用来干什么|x拿来有什么用|x通常拿来干什么|x起什么作用|x拿来干什么|x能帮什么忙|x通常是做什么用的|用x能够做些什么|x的用处有哪些|x一般有什么功能|x可能用来干什么|x能派上哪些用场|x可以做些什么|x有何用处|x有什么用呢|x有些什么用途|x可以帮助我什么",
    "property": "x的特点是啥来着|x都有哪些特点|x也会有什么特点|x通常有什么特性|x可能有什么特点|x的显著特征有哪些|x能有什么特征|x的共性是什么|x都有什么共同点|x还会有什么特点|x的特性是什么|x有啥不一样|x有什么显著特点|x的主要特征是什么|x有何特点|x会有哪些特性|关于x的特点你还记得什么|x一般有什么特点|x最大的特点是什么|x又会有哪些特点|x有些什么特征|x有哪些共同特征|x有什么共性|x的外观特征是什么|x的特征你还记得吗",
    "direct": "装着x的是什么东西|用来装x的是什么|x装进哪个盒子了|这个x收在哪个容器里|x在什么袋子里|把x塞进了什么|哪个容器装着x|x放进了什么里面|x收在哪个盒子里面|x在什么东西里面|x是装在哪个包里的|x在哪个箱子里|我把x放进什么里面",
}
EXTRA = "我真没讲过|听说|我原来觉得|有人猜测|只是猜想，|假如说|万一|怀疑|别人问我|我以为|要是说|为什么说|朋友问|她怀疑|好像是|我估计|会不会是|假设说|他猜|很可能|谁说|我担心|你说是不是|如果说|假如真是|有没有可能|假设一下，|我猜|我没见过|我不确定是不是|别人觉得|并不能确定|不清楚是否|我也搞不清楚是不是|我的推测是|如果真的是|听说好像|换个假设，|我并不知道|书里说|故事中|小说里|他编的故事里|在梦里|打个比方，|我做梦梦到|他说了一句|有人说|他只是在想|我从没说|我没讲过|我刚才说过"
NTAIL = "对吧|嘛|是吗|真的么|是真的吗|对不对|是不是呀|这事靠谱吗|这是真的吗|这个判断对吗|可能吗|这话能信吗|有问题吗|能确定吗|这个说法对吗|是你猜的吧|没错吧|这种说法有凭据吗|会不会记错了|我可没这么说|，不过这是个假设|，我乱猜的|，我也没把握|，我没法确认|，我也不知道对不对|，这只是我猜的|，这并不是真的|，这是别人猜测的|，你信吗|，是这样吗|，还是我记错了|，是吗|，那是假设|，别当真"
OTHER = "x在不在y|x到底是不是y|x是不是y的一种|x是不是在y里|x属不属于y|x在y还是在z|x跟y有啥区别|x的颜色是什么|x听起来怎么样|你在哪儿|你.r在哪里|你刚才去哪里了|你.t在干嘛|你.r做什么|你是做什么的|我.t去哪里了|我在哪儿来着|我.r到了y|我是第一个发现x的人|你家在y吗|x是什么时候发生的|我给你取名叫x吧|我之前说了x吗|x不是我说的|为什么是x|x有多少|x是什么时候的|x的价格是多少|想买个x|你愿意做x吗|我是不是x|你不是x|你是一只x|你可以做x|你是个x|我管你叫x|我名字是x|我的名字叫x|我叫作x|我叫x就好了|给你起个名字，就叫x|别叫我x|小名是x|说说x这个词|帮我用x写个小故事|人家说x是你朋友|x有几种|x你还记得吗|x不是y而是我的一个朋友|我刚从y回来|你去哪里了|不知道x在哪儿|我不清楚x在什么地方|不记得x在哪里|不记得谁拿着x|忘了x有什么用|我在想x在哪儿|我想不起x在哪了|x怎么了|x是不是y|x能不能用来y|x真的y吗|我打算把x放进y|千万不要把x给y|把x移到y好吗|我准备把x送给y|x可能会去y|我正要把x搬去y|x想去y|让x去y|我想把x放在y|谁说x在y|x打算去y|x怎么会在y|想去y找x|x可能是一种y|x明天要去y|如果把x放到y呢|x会不会y|我和x一起在y|x的特点是y吗|x不能y|我昨天去了y|你可以去y|我去了y|你也去y么|你是谁的x|x这个名字好听吗|x刚被送给我|我也不知道x是什么|你送给我一份x|我不想再提x|别用x来y|x并没交给y|没把x放在y里|x再也不在y了|x没有被转交给y|x不在y了吗|x不可能在y|x也不属于y|我没给y保管x|不要把x收进y里|别拿x去y|我计划把x藏在y里|我想请你回答x|能把x这两个字重复一下吗|x的地方是什么颜色|你在家干什么|你看上去很像x|x是我的名字|我不是x，我叫y|x给了我一个y|x被我送给y了|你叫什么来着|我指的是什么|现在是什么地方|你这个角色叫什么|x多大了|我不敢说x就是y|别把x放到y|我跟你讲个故事，x在y"
PLAIN = "发生了什么来着|怎么就成这样了|你是谁呀喵|你到底在想些什么|你到底是什么|你能懂我吗|我到底是谁啊|我想起来了|你愿意理解我吗|怎么就这样了|为什么会这么讲呀|你想表达啥意思|该怎么回答|我还能怎么办呢|有你真好|说起来有点不好意思|可我没有这么说|还能接着刚才的话题吗|你没听明白我说的|我没有下结论|我有点怀疑你是在敷衍我|不管了我去睡了|现在就我自己在家|我还在路上|我住在这里|我正在上班|我在努力呢|这话为什么这么说|你为什么老重复呀|你现在做什么呢|你到底站在哪一边|这到底是什么意思|我啥时候说过啦|我怀疑你在偷笑|懂我意思不|明天又得上班啦|我还没有说完呢|这件事情我不想再提起了|为什么又变成这样了|你觉得是谁的问题|怎么还不来呢|什么事情呀|我最喜欢做什么了|对了，接下来怎么做|下次是什么时候见面呀|这儿是哪里|我该去哪里|我们在哪儿见面|现在几点啦|能不能提点意见|我说不准你是不是故意的|你怎么会这样子想|你觉得我刚刚是怎么想的|你今天又想到了什么|你觉得我今天怎么样|你在不在呀|你也太可爱了吧|好嘛你说什么就是什么|想知道你的想法|你今天有什么有趣的经历|给我讲个笑话好吗|你刚才讲了什么|是什么让你有这种想法|你在说谁呢"


def substitute(text, rng, x, y, z):
    return (
        text.replace(".r", choose(rng, NOW))
        .replace(".t", choose(rng, FORWARD))
        .replace("x", x)
        .replace("y", y)
        .replace("z", z)
    )


def novel(rng):
    p = rng.random()
    if p < 0.18:
        return rng.choice(TITLES) + rng.choice(SPECIES)
    if p < 0.30:
        return rng.choice(
            (
                "[A]",
                "[B]",
                "A-",
                "C-",
                "X",
                "P",
                "C",
                "第",
                "白",
                "绿",
                "Z",
                "ZQ",
                "植株",
                "样品",
                "标本",
                "藏品",
                "对象",
                "观察组",
            )
        ) + str(rng.randint(1, 399))
    return word(rng)


def negatives(rng):
    p = rng.random()
    if p < 0.16:
        return rng.choice(DIALOGUE)
    if p < 0.32:
        return rng.choice(ELLIPSIS + FOLLOW_ON) + choose(rng, QTAIL)
    if p < 0.41:
        return choose(rng, PLAIN) + choose(rng, QTAIL)
    k = rng.choice(EDGES)
    x = rng.choice(ANAPHORA + RELATIVE) if rng.random() < 0.20 else novel(rng)
    y = target(rng, k)
    z = novel(rng)
    if p < 0.68:
        form = choose(rng, OTHER)
    else:
        form = choose(rng, ADDITIONS[k] if rng.random() < 0.48 else FORMS[k])
        if rng.random() < 0.50:
            form = choose(rng, EXTRA) + form
        else:
            form += choose(rng, NTAIL)
    return substitute(form, rng, x, y, z) + choose(rng, "|。|？|呀|啊|呢|啦|吧||||||")


def sample(rng):
    p = rng.random()
    if p < 0.42:
        return previous(rng)
    if p < 0.56:
        return negatives(rng), "plain", [(), ()], False
    act = rng.choice(EDGES) if p < 0.78 else rng.choice(QUESTIONS) if p < 0.975 else "introduce"
    question = act in QUESTIONS
    important = act in EDGES and rng.random() < 0.17
    ref = act != "introduce" and rng.random() < (0.28 if question else 0.24)
    if ref:
        x = (
            choose(rng, "它|它|它|它|这一株|这东西|它们")
            if rng.random() < 0.36
            else rng.choice(ANAPHORA + RELATIVE)
        )
    else:
        x = novel(rng)
    k = act if act in EDGES else None
    y = target(rng, k) if k else ""
    if act == "type" and rng.random() < 0.73:
        y = rng.choice(SPECIES) if rng.random() < 0.64 else rng.choice(TITLES) + rng.choice(SPECIES)
    elif act == "located" and rng.random() < 0.63:
        y = rng.choice(SPATIAL)
    elif act == "carrier" and rng.random() < 0.44:
        y = choose(
            rng, "杨|张|徐|王|林|尚|卫|周|郑|刘|唐|夏|江|卓|吴|陆|孙|冯|史|毛|风|闵|董|武"
        ) + choose(
            rng, "师傅|老师|大姐|伯伯|爷爷|奶奶|叔叔|阿姨|先生|小姐|主任|医生|大夫|师姐|队长|大哥"
        )
    z = target(rng, k) if k else ""
    form = choose(
        rng, PATTERNS[act] if rng.random() < 0.57 else rng.choice((ADDITIONS[act], FORMS[act]))
    )
    if act == "trait":
        if rng.random() < 0.7:
            y = (
                rng.choice(PROPERTIES)
                if rng.random() < 0.75
                else choose(rng, LOOSE) + rng.choice(QUALITY)
            )
            form = choose(
                rng,
                "xy|xy|xy|x也y|x这种sy|x这种sy|x有一样特点，y|x这个sy|x一向y|x挺y|x很y|x一直都y|x普遍y|x全部都y|x大多y|x跟上次的一样y|xy，跟上次一样|xy，和z一样|x也有这个特征，y|x和同类一样，y|我看见xy|x就是y|x在这里表现出y的特点|x本来就y|观察下来，xy|x不同于其他的，y|x大都会y|x和z一样y|x这种东西一般y|x属于那种y的",
            )
            form = form.replace("s", rng.choice(SPECIES))
        elif rng.random() < 0.44:
            y = rng.choice(
                (
                    "特别薄",
                    "很细",
                    "发黄",
                    "很粗糙",
                    "有条纹",
                    "有光泽",
                    "很硬",
                    "有一点弯",
                    "很软",
                    "有白点",
                    "很厚",
                    "带刺",
                    "暗红色",
                )
            )
            form = "x的" + rng.choice(PARTS) + "y"
    if y and (x == y or ("z" in form and z in (x, y))) or max(len(x), len(y)) > 8:
        return sample(rng)
    if "z" in form and act == "trait" and rng.random() < 0.55:
        z = novel(rng)
    if not ref and rng.random() < 0.25:
        form = form.replace("x", choose(rng, PREFIXES) + "x")
    if rng.random() < 0.11:
        left, right = rng.choice((("‘", "’"), ("“", "”"), ("《", "》"), ("「", "」"), (" ", " ")))
        form = form.replace("x", left + "x" + right)
        if rng.random() < 0.72:
            form = form.replace("y", left + "y" + right)
    form = form.replace(".r", choose(rng, NOW)).replace(".t", choose(rng, FORWARD))
    lead = rng.choice((ASK, ASKS)) if question else rng.choice((LEAD, LEADS))
    text = choose(rng, lead) if rng.random() < 0.50 else ""
    if important:
        text = choose(rng, IMP) + text
    bounds = [(), ()]
    for c in form:
        if c in ("x", "y"):
            value = x if c == "x" else y
            bounds[int(c == "y")] = (len(text), len(text) + len(value))
            text += value
        else:
            text += z if c == "z" else c
    text += choose(rng, QTAIL if question else END)
    return text, act, bounds, important


if __name__ == "__main__":
    from . import sprout_wide
    from .sprout_train import train

    train(
        name="n1_sprout_wide", base="n1_sprout", seed=984331, steps=9200, rate=0.00036, data=sprout_wide
    )
