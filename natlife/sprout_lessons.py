"""Original short Mandarin observations and hard non-observations for the N1 lexical reader.

All brackets, placeholders and labels are training-only. Old, speculative and
rejected mentions are left in the sentence but are not positive span labels.
"""

from .growth_language import EDGES, QUESTIONS
from .growth_lessons import FORMS, IMPORTANT, LEAD, NAMES, PREFIX, TARGETS, draw_name
from .growth_lessons import sample as replay
from .stance_training import choose, social

OBJECTS = """笔筒 烧杯 钢珠 弹弓 小钥匙 手表 水杯 红伞 旧相册 手链 小圆镜 止水夹 胶带 胶水 灯泡 铅笔 橡皮
门禁卡 证件 雨衣 小猫 黑猫 小狗 兔子 狐狸 石榴 冬葵 紫薇 小芽 藏红花 一叶兰 迎春花 老榆树 斑鸠 蚂蚁
背包 相机 密码本 毛衣 短袖 工具箱 卡包 手机 胸针 工作牌 读卡器 风筝 吉他 小提琴 黑色雨伞 绿帽子 纸袋
地铁卡 蓝牙耳机 玻璃球 小方盒 纽扣 新买的水壶 纸船 存储卡 窗帘 花盆 零钱 红色文件袋 黑色充电宝""".split()
COLORS = "红 旧 青 绿 白 黄色 橙色 陶瓷 大 小 玻璃 紫铜 不锈钢 方 蓝色 银色 金边 透明 铁 铁皮 黑 圆 木 灰 深蓝色".split()
AUX_NAMES = "叶藤璃锦枚凌溪枝华灵叶夜晓霜竹竹玉云知玄然钰祺诚彬陈王黄赵张林苏李魏周姜刘郑杨吴松蓝小白太妙鬼雁黑橙喵橘兰白影子瓶罐鹿大石苇枝新圆荧碧扬秋落竹夏川绿港鹏芽鹿鹭杨江阁堂袋厅橱室院门提森坑彩"
WORDS = {
    "container": "纸箱 袋子 罐子 橱柜 铁盒 鞋盒 整理箱 盒子 信封 包 纸盒 书包 箱子 筐子 背包 衣柜 包裹 瓶子 木箱 钱包 口袋 抽屉 篮子 冰箱 公文包 药箱 柜子 玻璃罐 文件袋 塑料袋 笔袋 工具箱 收纳盒 书桌抽屉 茶叶罐 密封盒",
    "located": "客厅 卧室 地下室 走廊 床头柜 衣帽间 北边阳台 宿舍 学校 办公室 实验楼 展厅 超市 大学 图书馆 一楼 门口 玄关 楼下 库房 码头 院子 二楼 楼顶 前台 体育馆 外婆家 浴室 游乐园 东区 机场 餐厅 火车站 药房 小区门口 隔壁 房间 西厢房 会议室 海边 花园 山上 岛上 公园 柜顶 冰箱旁边 桌上 门外 窗边 茶几下面 抽屉旁边 沙发上 书桌上 床底下 银行",
    "carrier": "陈爹 明明 老王 他们 小猫 朋友 爸爸 妈妈 姑姑 姐姐 小伙伴 妹妹 小吴 奶奶 班长 班主任 小同学 管理员 门卫 王医生 张老师 老师 李姐 哥哥 赵叔 小燕 我 你 他 她 同桌 快递员 邻居",
    "type": "兰科植物 草本植物 木本植物 藤本植物 多肉植物 草药 动物 爬行动物 两栖动物 海鸟 短毛猫 昆虫 矿石 宝石 水生植物 树 植物 花 鱼 海鱼 观赏鱼 兔子 长毛兔 猫 狗 食物 花卉 哺乳动物 水果 乐器 猛禽 鸟 香草 工具 探测器 测量工具 药材 水生动物 针叶树 小型机械 陶器",
    "use": "分析土壤 吸水 除锈 检测水温 测风向 指明方向 测量风速 防雨 固定螺丝 开门 切割 绘画 过滤水 消毒 充电 停车 隔热 计时 测量温度 阻挡灰尘 除虫 煮咖啡 记录声音 传声 指路 划船 除草 防水 寻找水源 测量湿度 远程通讯",
    "trait": "怕冷 怕热 耐旱 耐寒 怕水 喜阴 喜光 很硬 很柔软 爱晒太阳 爱喝水 通体透明 叶片很薄 花瓣粉红 喜欢晒太阳 喜欢阳光 喜欢潮湿 容易掉色 喜欢阴凉 表面光滑 四季常青 不怕冷 长满尖刺 发光 夜里发光 喜欢温暖 喜欢晒太阳 叶片宽大 不耐寒 喜湿 很香 怕冻 无毒 喜热 喜欢干燥 开白花 耐高温 秋天结果 会变色 容易碎 雪白 胆小 性格温顺 会发亮",
}
TARGET = {k: v.split() + TARGETS[k] for k, v in WORDS.items()}

ADDITIONS = {
    "introduce": "第一次见到这种东西，它叫x|我管这个叫x|先记个名字，叫x|今天来认识x|咱们认识一下x|今天的新名词是x|我先教你一个新词，x|刚收到一个东西，名叫x|我要告诉你一个新概念，x|我发现了一样叫x的东西|我捡到的这个东西叫x|我来介绍一下x|这个东西的名字叫x|第一次听到x这个词吧|咱暂时把它叫作x|先认识一个新东西叫x",
    "container": "x在y里|x在y里边|x放进了y|x塞在y里|x装进了y里|x收到了y里|x搁在y里头|x被放进了y|x锁在y里|我把x装进y了|我把x放进y里面了|x躺在y里|y里装着x|y里放的是x|我往y里放了x|我把x藏进y|x已经放入y|x放入了y|x放到y里了|x被放在y里|把x放到了y里|x搁进y里了|x被装在y里|我拿y装x|x藏进y了|x装在y中|x藏在y里面|x放在y内|x被收进了y|x收在y里|x就在y里|我把x装在了y里|我将x装入y|x放在y里面|x放在了y里|x塞进y里了|我已经把x放进y了|我把x收进了y|x被我藏到了y里|x刚刚被装进y里|x存在y里",
    "located": "x已经搬去y了|x搬去y了|x挪到y了|x挪去了y|x现在放在y|x刚搬到y|x已经到了y|x从原处搬去了y|x移到y了|x摆在y|x刚被送去y|我把x拿到y去了|我把x带去了y|x被我搬到了y|x拿去y了|x搁在y|x在y附近|x被拿到y去了|x放到了y|x到了y|x转移到y了|x挪到了y去|x被搬到y|x已经搬到y|x刚到y|x被挪到y了|x已经放在y|x被我放在y|x暂时在y|x移到了y|x被转移到了y|x在y那边放着|我把x从z搬到y了|x从z搬去了y|x从z移到y了|x之前在z，现在在y|x先在z，后来去了y|先前x在z，后来搬去了y|x不在z了，改放到y|x没去z，在y|x已经不在z了，现在去了y|x已经换到y了|原来放在z的x搬到了y|x的新位置是y|x已经改放在y",
    "carrier": "x由y拿着|y手上拿着x|x交给y保管|我把x交给了y|x转交给了y|x在y那里|x现在在y手上|x由y暂时保管|x一直是y保管的|x给y拿着|y负责保管x|管着x的人是y|x归y拿着|y手里有x|x被y拿走了|我让y保管x|我把x交给y保管了|x被交给y了|x暂时交给y|x正由y看管|x交给y看着了|y正拿着x|y拿走了x|x目前由y保管|我把x托付给了y|x的保管人是y|x落在y手里|x换成y保管|x改由y保管|x原先由z保管，现在是y|x从z手里转交给了y|x不在z手上，现在在y手里|x交给了y保管|x被y带走了",
    "type": "x是只y|x是一只y|x是条y|x是棵y|x是一棵y|x是株y|x是一株y|x是一块y|x是一条y|x是一台y|x是一把y|x是一枚y|x属y|x归属y|x属于y这一类|x属于y类|x也是y|x是y中的一种|x是某种y|x是种y|x本身就是一种y|x和z都属于y|x和z一样属于y|x不是z，是y|x不是z而是y|x不属于z，属于y|x其实属于y|我们把x分为y|x归类为y|把x划分为y|x属于y家族|x在生物学上属于y|x也算y|x应归在y一类|x是我发现的另一种y",
    "use": "x拿来y|x用处是y|x用作y|x是专门用来y的|x通常用来y|x的作用就是y|有了x就能y|用x可以y|x是拿来y的|x的主要作用是y|x可以帮助y|x一般用来y|我用x来y|x常用来y|x的用处是y|x能用于y|x的主要用途是y|x的功能就是y|x不是用来z的，是用来y的|x的用途不是z，而是y",
    "trait": "x的一个特点是y|x的特点在于y|x的特征就是y|x表现出y的特征|x有一个特征是y|x共有的特点是y|x有个特点是y|x的特殊之处是y|x这种东西y|x跟z一样y|我观察到x的特点是y|x的特点不是z，而是y|x的特性就是y|x最明显的特点是y|x的习性是y|x最突出的特征是y",
    "where": "x在哪|x在哪里|x在哪儿呢|x的位置是哪里|x现在在哪里|x放哪了|x现在放在哪儿|x被放在哪里了|去哪里能找到x|去哪里找x|去哪找x|哪里有x|我去哪里可以找到x|想找到x应该去哪|我要找x，该去哪|我得上哪儿找x|x搬去哪里了|x去了哪里|x挪到哪儿了|x究竟在什么地方|最后x在哪里|带我去找x应该去哪|x放哪儿了|x被搬到了哪里|x在哪个位置|x在哪里可以找到|x现在在哪个地方|能告诉我x在哪里吗|记不记得x放哪儿了",
    "original": "x原来放哪了|x原来在哪里|原先x在哪儿|x最初在哪|x起初在什么地方|x以前放哪|原来的x在哪里|x最早在哪里|x以前在哪儿|最初x在什么地方|x之前在哪儿|x搬动前在哪里|移动之前x在哪|x更早的时候在哪儿|x刚开始在哪儿|你记得x最初在哪吗",
    "keeper": "谁在保管x|谁手上有x|x在谁那儿|x现在由谁负责|x由谁拿着|x现在由谁保管|x的保管人是谁|谁负责保管x|x是谁在管|谁手里有x|谁拿走了x|x给谁了|x现在在谁手上|我找谁拿x|x交到了谁手上|现在谁拿着x|x现在在谁那里",
    "kind": "x是啥|x到底算什么|x是个什么|x属于什么类别|x是哪一类|x是什么东西|x算什么类型的|x属于哪一种|x是哪种|x属于什么类型|x到底是什么|x怎么分类|x归哪一类|x是什么种类|你知道x是什么吗|什么是x",
    "purpose": "x是干嘛用的|x用来干嘛|x具体是做什么的|用x能做什么|我能拿x干什么|x的功能是什么|x用来做什么|x的用途是什么|x拿来干啥用|x能干啥|x有啥用|x拿来做什么用|x主要有什么作用|x有什么作用|x能派什么用场|x是拿来做什么的|x有什么用途",
    "property": "x有什么特别的|x有哪些特点|x有什么特别之处|x有何特征|x的特征是什么|x具有什么特点|描述一下x的特征|x的特点是啥|x有什么特质|x有哪些特性|x有什么习性|x有什么不同|x的特点有哪些|x最明显的特点是什么|x有哪些特征|x会有什么特点|你知道x有哪些特点吗|x有啥特点|x有怎样的特性",
    "direct": "x装在哪个盒子里|x装在什么里面|x放在什么东西里|x装在哪儿|x装进了什么|什么容器里装着x|装着x的是哪个|x被放进了什么|x放在什么里面|x被装进了什么容器|x是装进哪个箱子的|x在什么盒子里|我是用什么装x的|哪个容器里有x",
}

PLAIN = """
你叫什么 你叫啥呀 你是谁啊 你是谁呢 我是谁 我说过我叫什么吗 我给你起个名字 你来扮演一个反派
有人吗 在哪 你在哪儿 你在哪里 我在哪儿 我现在在哪 你现在在哪里 我在哪个房间 你现在在干嘛 你在做什么
你今天干了什么 你在干什么呢 你会做些什么 你能干嘛 你能干啥 你有什么用 你有什么特点 你能理解我吗 能不能听我说完
我想跟你说句话 能跟我聊会儿吗 你怎么想的 我不是这个意思 我也不太确定 我是不是说错了 为什么你这么说 为啥这么说
为什么这么想 为什么要这么说 为什么啊 为什么 为什么呢 你是怎么知道的 怎么回事 你刚刚说了啥 什么情况 什么意思
你说啥 我该怎么办 怎么了 为什么会这样 你怎么了 你怎么会这么想 你为什么这么觉得 怎么又这样了
凭什么 我可没说 你到底想说啥 什么 为什么不呢 然后呢 我还没说完呢 你有自己的想法吗 你是不是生气了 你喜欢我吗
爱我么 别再重复了 再说一次 给我一个理由 回答我呀 请告诉我 你在看什么 能陪陪我吗 我今天好累 我饿了
我在等你 我在听呢 能不能告诉我 你好 你好呀 嗨 喂 早上好 哈喽 晚安 好的 哈哈哈 嗯嗯 谢了
我来了 我回来了 它在哪儿 他在哪儿 这是啥 这是什么意思 我想问一下 这个是什么 这有啥用 那有什么特点
这个有什么用 它有什么用 我要说什么 不对 你误会了 真的假的 做什么好 为什么是这样 没有呀 不要改 我的在哪里
你是认真的吗 你到底想干什么 没问题 这是什么情况 你记得之前说过什么吗 这不对 不用回复 不用了 你想得起来吗
说个笑话 你说的是谁 这么做的目的是什么 心情不好怎么办 不应该吧 没意思 你会吗 太好了 你好嘛 今天是什么日子
昨天发生了什么 昨天我做了啥 我昨晚吃过什么 我在想事情 我想起来了 谁说的 你有何感想 猜猜我是谁
"""
PLAIN = PLAIN.split()
NONFACT = """x好好听|我是x|我在y|我也在y|我现在就在y|我刚到y|今天我在y|我还在y呢|我在y里等你|我在y玩呢|你在y|你在y吗|我在y没走|你是x|你是我的x|我是一个x|你能当我的x吗|请你当x|可以扮演x吗|我想把你叫做x|我有一个x|你要装成x|我喜欢x|x不在y|x不在y里|x没有放在y|我没把x放进y|x不是y|x不属于y|x不能用来y|x没交给y|x没去y|x并不是一种y|x不归y管|x没有y这个特点|我打算把x拿到y|别把x放到y|我不记得x了|别再提x|想起来x就心烦|我送你x|我买了一件x|你记得x吗|如果x在y怎么办|要是x是一种y就好了|让x去y吧|请你拿起x|我跟x去过y|x是我最好的朋友|x是你吗|x是什么时候的事|x是什么颜色|x有多少个|x是什么时候来的|x为什么不见了|x到底怎么了|你在找x吗|我想要x|你觉得x怎么样|关于x我没说过|我在看x|我在给x打电话|我猜x可能在y|我原以为x在y|假设x由y保管|我是不是把x交给y了|x会不会在y|我没有说x属于y|x是不是放在y里了|x是y吗|x应该是y吧|x还在y吗|x在y对吗|我很想去y|给我讲讲x的故事|给x起个名字|我喜欢你x|你现在是x|我把x的事记错了|我今天在y吃饭|在y吃饭吧|等我回y|我是x的朋友|你扮演的是x|x是个好人|你叫x好吗"""
PASSIVE = "可能|假如|我不确定|我都不知道是不是|我没说过|别以为|要是|如果|听别人猜|我想象着|我没有说|并不是说|不一定是|也许|梦里|我怀疑|我本来以为|是不是|假设|我觉得可能|我在想会不会是"
TAIL = "吗|么|吗？|对吗|吧？|是真的吗|是真的吗？|对不对|是不是|没错吧|是真是假|这句话对吗|这是真的吗|这种假设合理吗"
LEADS = "不对，|说错了，|等等，|你听我讲，|更正一下，|我记错了，|我刚说反了，|纠正一下，|我刚刚发现|其实，|上次讲错了，|刚知道|还有一件事，|我看到|后来我发现|我再补充一句，|再给你一条线索，|这次|最初|当时|原先|先前|刚才我发现|现在，|昨晚|以前|就在刚才，"
ASKS = "我想知道|那现在|想一想，|回想一下，|能想起|那么，|如果是这样，|照这么说，|能不能说说|能告诉我|你能想起|你还记得|你再想想，|根据这些信息，|按你的经验，|根据经验猜猜|根据你的经验，|如果要你猜，|我来考考你，|接着刚才的，|你猜|你能推断出|照你的理解，"
IMP = "请记好，|务必记着，|这次很重要，|这条请牢牢记住，|这件事一定要记牢，|这个很关键，|千万不要忘了，|请重点记住，"
COUNT_WORDS = "这个|那个|这只|这枚|一枚|这棵|这条|一台|一只|一株|这株|我的|我那件|那支|那个新来的|我的那把|这把|那一盒|一件|这份|这个叫"
END = "了|啊|呢|呀|哦|哟|哈|啦|嘛|哦。|。|。|！|~|||||||||"


def word(rng):
    p = rng.random()
    if p < 0.36:
        return rng.choice(OBJECTS)
    if p < 0.51:
        return draw_name(rng)
    if p < 0.62:
        return rng.choice(COLORS) + rng.choice(
            [
                "罐",
                "钥匙",
                "灯",
                "船",
                "花",
                "猫",
                "伞",
                "外套",
                "文件",
                "指南针",
                "笔记本",
                "球",
                "松鼠",
                "蝴蝶",
            ]
        )
    if p < 0.70:
        return rng.choice(
            ["Q", "北", "K", "T", "F", "感应器", "标本", "西", "B", "样本", "零件", "编号", "设备"]
        ) + str(rng.randrange(1, 999))
    return "".join(rng.choices(AUX_NAMES + NAMES, k=rng.choice((1, 2, 2, 2, 3, 3, 4, 4, 5, 6, 7))))


def target(rng, k):
    if rng.random() < 0.26:
        return word(rng)
    if k == "container" and rng.random() < 0.33:
        return rng.choice(COLORS) + rng.choice(TARGET[k])
    return rng.choice(TARGET[k])


def negative(rng):
    p = rng.random()
    if p < 0.20:
        return social(rng).text
    if p < 0.50:
        text = rng.choice(PLAIN)
    else:
        k = rng.choice(EDGES)
        x = word(rng)
        y = (
            rng.choice(
                [
                    "家",
                    "这里",
                    "现场",
                    "家里",
                    "学校",
                    "宿舍",
                    "路上",
                    "外面",
                    "车上",
                    "公司",
                    "医院",
                    "门外",
                    "屋里",
                    "城里",
                ]
            )
            if rng.random() < 0.25
            else target(rng, k)
        )
        if p < 0.81:
            form = choose(rng, NONFACT)
        else:
            form = choose(rng, FORMS[k])
            if p < 0.91:
                form = choose(rng, PASSIVE) + form
            else:
                form += choose(rng, TAIL)
        text = form.replace("x", x).replace("y", y)
    return (
        choose(rng, "那个，|喂，|话说，|我想问一下，|其实|不过|你看|那么|对了，||||||||||||")
        + text
        + choose(rng, "？|？|呢|啊|呀|嘛|！|。|QAQ|喵|？！？||||||||||")
    )


def sample(rng):
    p = rng.random()
    if p < 0.26:
        return replay(rng)
    if p < 0.47:
        return negative(rng), "plain", [(), ()], False
    act = rng.choice(EDGES) if p < 0.77 else rng.choice(QUESTIONS) if p < 0.98 else "introduce"
    question = act in QUESTIONS
    important = act in EDGES and rng.random() < 0.18
    x = word(rng)
    y = target(rng, act) if act in EDGES else ""
    form = choose(rng, ADDITIONS[act] if rng.random() < 0.63 else FORMS[act])
    if act == "trait" and rng.random() < 0.27:
        form = choose(rng, "xy|x也y|x很y|x同样y|我发现xy|x都y|x的特征是y|x往往y|x总是y")
        y = rng.choice(WORDS["trait"].split())
    if act == "located" and rng.random() < 0.18:
        form = choose(rng, "x在y里|x在y里面|x放在y里|x就在y里|x改放在y里|x被我放到了y里|我把x放在y里面")
        y = rng.choice(
            "房间 仓库 屋子 卧室 书房 院子 教室 地下室 展馆 车库 宿舍 图书馆 厨房 大厅 办公室 餐厅 客厅 画室".split()
        )
    if act == "container" and rng.random() < 0.17:
        form = choose(rng, "x在y|x放在y|x改放在y里|x放到y里|x改放进了y|x被放在了y里面")
        y = rng.choice(WORDS["container"].split())
    if x == y:
        return sample(rng)
    z = target(rng, act) if "z" in form else ""
    if z and z in (x, y):
        return sample(rng)
    prefix = (
        choose(
            rng, (ASKS if question else LEADS) if rng.random() < 0.34 else (PREFIX if question else LEAD)
        )
        if rng.random() < 0.57
        else ""
    )
    if important:
        prefix = choose(rng, IMPORTANT if rng.random() < 0.58 else IMP) + prefix
    if rng.random() < 0.12 and act not in ("trait", "introduce"):
        form = form.replace("x", choose(rng, COUNT_WORDS) + "x")
    if rng.random() < 0.13:
        begin, end = rng.choice((("“", "”"), ("「", "」"), ("《", "》"), (" ", " ")))
        form = form.replace("x", begin + "x" + end)
        if rng.random() < 0.50:
            form = form.replace("y", begin + "y" + end)
    text = prefix
    spans = [(), ()]
    for token in form:
        if token in "xy":
            v = x if token == "x" else y
            spans[int(token == "y")] = (len(text), len(text) + len(v))
            text += v
        else:
            text += z if token == "z" else token
    tail = (
        choose(rng, "？|呢？|呢|啊|呀|呀？|来着|来着？|呢，能告诉我吗|请告诉我|你记得吗|你知道吗|||||")
        if question
        else choose(rng, END)
    )
    return text + tail, act, spans, important
