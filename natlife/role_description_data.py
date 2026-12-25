"""Synthetic stage curricula and supervision. Imported only when fitting or evaluating."""

from dataclasses import dataclass
from itertools import product

from .role_description import FIELDS, SPEECH
from .role_entry_data import NAMES, PERSONAS
from .role_entry_intent import examples

JOBS = (
    "画家 老师 医生 护士 厨师 厨子 记者 侦探 司机 船长 园丁 教练 法官 导游 店长 "
    "店员 警察 作家 歌手 老板 诗人 编剧 服务员 图书管理员 咖啡师 魔术师 面包师 科学家 "
    "药剂师 摄影师 设计师 设计总监 旅行家 调音师 律师 消防员 外卖员 农民 木匠 工人 "
    "校长 教授 音乐家 小提琴手 乐队主唱 学生 转学生 导演 经理 演员 画师 队长 学徒 "
    "前台 乘客 乘务员 店主 国王 公主 巫师 王子 勇士 女王 海盗 精灵 魔法师 小狗 小兔子 "
    "室内设计师 人像摄影师 服装设计师 兽医 消防队长 环保志愿者 社区工作者 体育老师 数学老师 语文教师 副主任 系主任 教务主任 主任 总监 乐队指挥 领队 辅导员 班干部 生活委员 团支书 学生会主席 饭店老板 面点师 社长 篮球队长 学生代表 销售员 副店长 护士长 领班 教导主任 中学教师 加油站站长 宿舍管理员 室长 音响工程师 工程师 计算机工程师 国际象棋选手 图书馆员 造型师 糕点师 漫画家 陌生人 邻居 同桌 同班同学 同学 室友 舍友 队友 朋友 好朋友 好友 伙伴 这位朋友 同事 "
    "老同学 前辈 表哥 表妹 表姐 哥哥 姐姐 弟弟 妹妹 师父 师傅 师兄 师姐 搭档 学姐 学长 "
    "闺蜜 发小 远房亲戚 家人 同伴 远方笔友 忘年交 对手 竞争对手 竹马 青梅 男朋友 女朋友 "
    "爷爷 奶奶 外婆 小姨 班长 同乡 知己 导师 邻家哥哥 学弟 学妹 姑姑 观众 病人 顾客".split()
)
TRAITS = (
    "很喜欢我 爱护我 温和 温柔 高冷 好奇 害羞 内向 很开朗 阳光 特别风趣 比较严肃 爱讲笑话 "
    "善解人意 体贴 善良 有点害羞 讨厌我 特别想念我 为我担心 一直陪着我 会鼓励我 很信任我 "
    "十分看重我 很在意我 对我很好 聪明 关心我 特别欣赏我 愿意帮我 保护我 总在照顾我 暗恋我 "
    "性格很活泼 对我有好感 对我很冷淡 天天跟我斗嘴 不善言辞 沉默寡言 乐于助人 严厉 "
    "喜欢读书 爱笑 不爱说话 外冷内热 嘴硬心软 有耐心 讲义气 容易害羞 安静 特别关心我 "
    "很会安慰人 有点腼腆 真心支持我 默默喜欢我 对我特别好 很有主见 经常夸我 冷静 勇敢 "
    "和我关系很好 为人谦虚 有点胆小 一直惦记我".split()
)
PEOPLE = (
    NAMES
    + "顾言 江蓝 小江 李昊 林文 宋清 唐逸 程方 晴川 江初 陈夕 何泽 方之夏 小北 小星 晓秋 小白 叶静 顾明远 胡小雨".split()
)
ACTIONS = (
    "打球 散步 看电影 去上课 去看展 去画画 看书 唱歌 去唱歌 打游戏 去操场 回家 "
    "看星星 去排练 排练 玩 捡贝壳 去跑步 聊天 去打篮球 上台 写作业 吃饭 去食堂 跑步 "
    "去图书馆 走一走 去郊游 去散步 做蛋糕 练琴 复习 去逛街 吃晚饭 去旅行"
).split()
GESTURES = (
    "笑一下 坐下 挥挥手 闭上眼睛 眨眨眼 跳一下 敲门 回头 起身 鞠躬 走过来 挥手 "
    "点点头 站起来 走两步 笑一个 转个圈 拍拍手 伸个懒腰 微笑 眨个眼 摇摇头 鼓掌 "
    "敬个礼 放下书 烦恼地叹口气 举起手 回头看看 打个招呼 轻轻点头"
).split()

# Annotation pools used only in supervision. A separate head predicts the voice factor.
WARM = (
    "很喜欢我 爱护我 温和 温柔 阳光 特别风趣 爱讲笑话 善解人意 体贴 善良 一直陪着我 "
    "会鼓励我 很信任我 十分看重我 很在意我 对我很好 关心我 特别欣赏我 愿意帮我 保护我 "
    "总在照顾我 对我有好感 乐于助人 爱笑 有耐心 特别关心我 很会安慰人 真心支持我 "
    "对我特别好 经常夸我 和我关系很好 一直惦记我 一直欣赏我 很看好我 十分欣赏我 "
    "格外关照我 非常喜欢我 很看重我 总在支持我 十分关心我 热情 爱鼓励人"
).split()
RESERVED = (
    "害羞 内向 高冷 有点害羞 不善言辞 沉默寡言 不爱说话 安静 有点腼腆 冷静 "
    "为人谦虚 有点胆小 腼腆 容易脸红 怯生生 怕生 有些怕生 比较怕生 不爱交际 怕见生人 内敛 比较内向 话很少 有一些害羞 很少开口 寡言 容易害羞"
).split()
PROFILE = {**dict.fromkeys(WARM, "warm"), **dict.fromkeys(RESERVED, "reserved")}
ALL_TRAITS = tuple(dict.fromkeys(TRAITS + WARM + RESERVED))
FAMILY = "赵钱孙李周吴郑王冯陈褚卫蒋沈韩杨朱秦尤许何吕施张孔曹严华金魏陶姜戚谢邹喻柏水窦章云苏潘葛奚范彭郎鲁韦昌马苗凤花方俞任袁柳唐罗薛伍余米贝姚孟顾邵平黄萧安宋杨夏高清杜阮江童林徐田叶陆苏曾阿小"
FAMILY += (
    "邓梁韩曹董于吕崔彭肖薛胡史魏罗沈邱贾叶易傅郑周朱胡钟吴包陶杜唐范曹倪孟徐叶毛郭"
    "高马黄赵王李孙周郑童梁薛李方阮吕钱杨林杨宋铁秦莫颜程贾章郭朱谢苏王孙陆梅崔任顾曾钟"
    "卢汪穆谭蒋彭黄冯柳高魏蔡贺许万丁欧孔姜林严袁钟陈周石何王尹夏侯黎郑刘邹戴施张沈"
    "龚柯唐宋蒋肖蓝程贾王贺冯林叶谭代黄乔林裴潘苏蔡杨邓付徐叶邱兰向隋刘齐姚莫贾关吴董程"
)
GIVEN = "晨夏岚雨星辰芳倩伟琳月舟锦宇华明安妍天文霖恬遥翔泽飞琴雪航洋茗鸣梦锋川清羽新冰云欣梓峰瑶茜鹏然杰博白歌珂然沐晓晚南若怡涵琪琪逸轻澜朗宁秋冬海媛康琦乐芷轻舟"


# Indices are attached to construction fragments, never inferred by string search.
@dataclass(frozen=True)
class Sample:
    text: str
    kind: str
    flags: tuple
    positions: tuple
    tone: str


def compose(kind, flags, *pieces):
    text = ""
    tone = "none"
    pairs = [(0, 0)] * len(FIELDS)
    for item in pieces:
        if isinstance(item, tuple):
            key, value = item
            if key == "trait":
                tone = PROFILE.get(value, "plain")
            pairs[FIELDS.index(key)] = (len(text) + 1, len(text) + len(value))
        else:
            value = item
        text += value
    return Sample(text, kind, flags, tuple(i for pair in pairs for i in pair), tone)


def counterfactual(r):
    """One phrase across fictional states. The only changed input is the scene."""
    pick = lambda s: r.choice(s.split("|"))
    lead = pick("|||||那|那现在|所以|所以说|那好，|那么|诶，|对了，|请问|我想知道")
    end = pick("|||||？|？|?|呀|呐|啊|啊？|呀？|嘛|来着|来着？")
    kind = pick("alias|alias|personality|partner|who|company|encourage|partner")
    if kind == "alias":
        key = pick("你|你|你|你|你现在|你这回|你这次|你在这里|你这个角色|你的角色")
        phrase = key + pick(
            "叫什么名字|叫什么|叫啥|叫啥名|叫什么名|的名字是什么|怎么称呼|的名字呢|的名字叫啥|的名字叫做什么"
        )
    elif kind == "personality":
        phrase = pick("你|你|你|你演的人|你这个角色|这个角色|这人|他|她") + pick(
            "是怎样的人|是个什么样的人|是什么样的人|是个怎样的人|性格怎么样|是啥样的人|是怎样一个人|什么性格|是什么个性|的性格呢"
        )
    elif kind == "who":
        phrase = pick("你|你现在|你|你这次|你这回|这会的你") + pick(
            "是个啥角色|是谁|是什么身份|演谁|演什么角色|扮谁|是哪个|演的是哪位"
        )
    elif kind == "company":
        phrase = (
            pick("|||再|先|能不能|就|能|可以|能先|过来|可不可以|你先|你来")
            + pick("陪我|陪着我|跟我|过来陪我")
            + pick("坐一会儿|坐坐|待一会儿|待会|坐一会|坐会儿|待会儿|呆会|待一阵|安静一会")
            + pick("||行吗|好不好|好吗|吧|可以吗")
        )
    elif kind == "encourage":
        phrase = (
            pick("||能不能|你能|麻烦你|要不|现在|记得")
            + pick("给我|替我|为我")
            + pick("加加油|鼓鼓劲|打打气|加个油|打个气|加油|鼓励一下吧")
        )
    else:
        phrase = pick("我|我|我|我的角色|我扮的|我现在|我的身份|我这边") + pick("呢|呢|呢|嘛|呢？|呐|哩")
    text = lead + phrase + end
    flip = r.choice((False, True))
    return [
        compose(k, flags, text)
        for k, flags in (
            ("pass", (False, False, False)),
            (kind if kind != "partner" else "pass", (True, False, flip)),
            (kind, (True, True, flip)),
        )
    ]


def sample(r):
    c = r.choice
    pick = lambda s: c(s.split("|"))
    live = r.random() < 0.49
    flags = (live, live and r.random() < 0.5, live and r.random() < 0.4)
    make = lambda kind, *xs: compose(kind, flags, *xs)
    x = r.random()
    if x < 0.025:
        surname = c(
            FAMILY
            + "冉戴鲍汤薛段景蓝虞袁韩罗康洪梁傅陶石项戴廖秦关龚江钱孔梅邹庄徐邢丁夏汪郭邓杜吴蒋熊乔张沈"
        )
        personal = c(GIVEN) if r.random() < 0.45 else chr(r.randint(0x4E00, 0x9FA5))
        return make(
            "pass",
            pick("|||请|你|你|请你|先|那你|要不你|今天你|现在|你能不能"),
            pick("演|扮演|来演|扮作|假扮|演一下|扮"),
            surname + personal,
            pick("||吧|好吗|吧|呀|好不好|怎么样"),
        )
    if x < 0.29:
        text, kind = examples(r)
        return make(kind, text)
    role, peer = r.sample(JOBS, 2)

    # Occupations with productive suffixes. The two speakers vary independently.
    def occupation():
        return c(
            (
                "".join(
                    (
                        pick(
                            "广播|美术|机械|食品|动画|网络|水利|舞台|交响乐|旅行|灯光|产品|交通|电影|声音|游戏|历史|广告|建筑|旅游|学校|儿童|滑雪|摄影|绘画|法律|婚礼|体育|车站|晚会"
                        ),
                        pick(
                            "策划人|制作人|表演者|经纪人|发言人|引路人|负责人|经理人|讲解员|指导员|咨询师|师傅|管理人|顾问|爱好者|研究员|助教|指导老师|实习生"
                        ),
                    )
                ),
                pick(
                    "挑山人|魔术表演者|售票员|训练师|通勤者|陌生人|联系人|制片人|经办人|学徒工|旅行者|参赛人|接班人|合伙人|负责人|代言人|登山者|养蜂人|外地人|说书人|报幕员|快递员|巡林人|赶路人|守夜人"
                ),
            )
        )

    if r.random() < 0.16:
        role = occupation()
    if r.random() < 0.19:
        peer = occupation()
    if role == peer:
        peer = c([x for x in JOBS if x != role])
    trait, alias = c(ALL_TRAITS), c(PEOPLE)
    if r.random() < 0.60:
        alias = c(FAMILY) + c(GIVEN) + (c(GIVEN) if r.random() < 0.43 else "")
    lead = pick(
        "||||||请|你|你|请你|你来|麻烦你|我要你|我希望你|我想让你|想请你|今天你|接下来请你|这次你|可以|能不能|能|能请你|换你|那你|现在你|让你|我想请你"
    )
    v = pick(
        "演|演|扮|扮演|扮演|扮演|饰演|来演|扮作|出演|当|当|做|演一下|假扮|假装是|扮成|装作|装成|当一回|演一回|改演|换演|改成|换成"
    )
    det = pick("|||||||一名|个|一位|一个|那个|我的|一位|我的|我那个|故事里的|剧中的")
    end = pick("|||||||呀|吧|啊|呗|呢|吗|好吗|可以吗|好不好|行吗|吧！|？|。|嘛")
    R, T, N, P, Q = (
        ("role", role),
        ("trait", trait),
        ("alias", alias),
        ("peer", peer),
        ("alternative", peer),
    )
    desc = [T, "的", R] if r.random() < 0.58 else [R]
    if r.random() < 0.032:
        joint = pick(
            "|||这次|现在|我提议|在剧中|戏里|故事中|剧本里|这段戏|接下来|今天|排练时|那就|我们设定"
        ) + pick("你是|你当|你饰演|你来演|你演|你扮演|你来扮|你扮成")
        return make(
            "cast",
            joint,
            det,
            pick("名叫|叫作|叫|名字叫|名为"),
            N,
            "的",
            *desc,
            pick("，我演|，我就当|，我来扮演|，我是|，我当|，我来演|，我扮"),
            P,
            end,
        )
    if r.random() < 0.068:
        option = r.random()
        prefix = pick(
            "|||那|好吧，|这样，|嗯，|我提议|啊，|行了，|接下来|今天|这次|这回|这一轮|现在|要不"
        )
        if option < 0.22:
            stop = pick(
                "别演了|不演了|先别演了|可以停演了|先停一下表演|别扮了|不用扮了|跳出角色|出戏吧|别演啦|不用扮演了|先不演了|不用继续演了|结束扮演|退出角色扮演"
            )
            after = pick(
                "聊会儿天|我们聊天吧|说点其他的|聊点别的吧|去做别的|咱们说说别的|正常对话吧|换一个话题|平常说话就好|普通聊天吧|回到现实|聊别的吧|随便聊聊|换个话题|就到这吧|好好聊天|先这样吧|正常聊"
            )
            return make("exit", prefix, stop, pick("，|，|，|。|| "), after, end)
        if option < 0.31:
            return make(
                "stay",
                prefix,
                pick("我没说|没让你|谁说要你|没叫你|我没想让你|不要随便|才不要|不许"),
                pick("停止扮演|停演|退出角色|出戏|跳出角色|回到现实|停止演戏|结束表演"),
                end,
            )
        if option < 0.47:
            self_cast = pick(
                "我改演|我改成|我先扮|我呢就演|我来当|我还是演|我扮|换我演|我就扮演|那换我扮|让我当|我换成|我换个角色演|我想改演"
            )
            return make("assign" if live else "block", prefix, self_cast, P if live else peer, end)
        setup = pick(
            "|||||咱们演一段，|我们排一场戏，|设定是这样，|假设|来玩扮演，|剧里|这段戏|先试试，|排练一下，|分配角色，|来一场对手戏，|角色扮演：|开始演戏，"
        )
        me = pick("我演|我扮|我来演|我当|我做|我是|我扮演|我充当")
        you = pick("你是|你来演|你扮演|你当|你扮|你演|你来做|你就当|你饰演")
        bridge = pick("，|，|。|，而|，那|，然后|、| ")
        if option < 0.52:
            return make(
                "block",
                prefix,
                setup,
                me,
                peer,
                bridge,
                pick("他来演|她是|我朋友当|对方扮演|同学扮"),
                role,
                end,
            )
        if option < 0.84:
            return make("cast", prefix, setup, me, P, bridge, you, *desc, end)
        return make("cast", prefix, setup, you, *desc, bridge, me, P, end)
    if r.random() < 0.058:
        y = r.random()
        if y < 0.25:
            return make(
                "cast",
                pick("不要演|不演|先别演|别再演|不当|原先是|上次让你演|别演|不让你扮演"),
                Q,
                pick("，|。|！| "),
                pick(
                    "现在|今天|换你|那就|这场|这一幕|下一次|接下来|这回你|这把|这轮|这一次|我们还是|你"
                ),
                pick("演|扮演|换成|改演|来演|演一下|当|做|扮成"),
                det,
                *desc,
                end,
            )
        if y < 0.53:
            return make(
                "cast",
                pick("你演|你扮演|你是|你当|假设你是|设定你是|你来做"),
                pick("我的|戏里我的|我的新|故事里的|我剧中的|剧本里的|剧中我的|戏里的|我那个"),
                *desc,
                pick("，我扮|，我当|，我是|，我来演|，我扮演|，我演"),
                P,
                end,
            )
        if y < 0.79:
            return make(
                "swap" if live else "block",
                pick("我们|咱们|咱俩|你和我|咱两个|你跟我|我们俩|可以|要不|要不要|"),
                pick("把|把咱们的|把两个人的|把彼此的|把现在的|直接|来个|"),
                pick("身份|角色|分工|人物|人设|扮演的角色"),
                pick("对换|互换|调换|对调|交换|换一换|换个个儿|互相换|互相调换"),
                pick("||下|一下|一次|一回|看看"),
                end,
            )
        return make(
            "pass",
            pick("我想知道|你觉得|你能告诉我|我不记得|你认为|想问下|你能说说"),
            pick("你|我|他|咱们|她"),
            pick("的真实身份|在现实里|的本名|在现实中|本人|的真名|本来|在戏外|到底"),
            pick("叫什么|是谁|到底叫啥|是什么人|是什么样的人|是什么|怎么称呼"),
            end,
        )
    if r.random() < 0.035:
        if r.random() < 0.50:
            return make(
                "block",
                pick("他|她|朋友|老师|哥哥|人家|阿姨"),
                pick("在问|问过|想让|问|问我|说|想知道|希望|说明天"),
                pick("你|你能不能|你愿不愿意|能不能|咱们能不能|你可以|你能否"),
                v,
                det,
                role,
                end,
            )
        name = c(FAMILY) + c(GIVEN) + pick("|||" + c(GIVEN))
        return make("pass", lead, pick("演|扮演|扮|演一下|来演|假扮"), name, end)
    if r.random() < 0.115:
        intro = pick(
            "|||那么|现在|那|好的，|这回|那好，|我想知道|再确认一下，|话说|请问|等等，|所以|我想问问"
        )
        time = pick(
            "|||这时候|此刻|当前|现在|这会|这会儿|这次|这回|如今|在这场戏里|在戏里|目前|今天|在剧里|在这个故事里"
        )
        ask = pick("||||呀|啊|来着|呢|吗|吧|嘛|嘞") + pick("||？|?")
        p = r.random()
        if p < 0.32:
            you = r.random() < 0.57
            subject = "你" if you else "我"
            key = "who" if you else "partner"
            what = pick(
                "是谁|是什么人|是哪位|是谁呀|是个什么角色|是什么身份|是哪个角色|是啥角色|的角色是谁|的角色是什么|的身份是啥|扮演的是哪位|扮演哪一位|在扮谁|演的是啥|演谁|是做什么的"
            )
            return make(key if live else "pass", intro, subject, time, what, ask)
        if p < 0.47:
            name = pick(
                "叫什么|叫啥名|叫什么名字|叫啥|叫啥名字|的名字是什么|叫什么名|该怎么称呼|怎么称呼|的名字叫啥"
            )
            return make(
                "alias" if live else "pass",
                intro,
                pick("你|你|你|你演的角色|角色|你扮的这位"),
                time,
                name,
                ask,
            )
        if p < 0.55:
            return make(
                "partner" if flags[1] else "pass",
                pick("|||那么|那|还有|接下来|换成|至于|再说说"),
                pick("我|我|我|我的角色|我这边"),
                pick("呢|呢|呢|哩|呐|嘛"),
                pick("||？|?"),
            )
        if p < 0.70:
            return make(
                "pass",
                intro,
                pick("我|你|她|他们|我们|他"),
                time,
                pick(
                    "想吃什么|在忙什么|想演谁|是怎么回事|叫什么真名|什么时候回家|是认真的吗|是故意的吗|怎么想的|是几点|觉得怎么样|怎么啦|为什么不说话|在哪|还喜欢我吗|真的是人吗|什么时候来的|是什么心情"
                ),
                ask,
            )
        if p < 0.78:
            return make(
                "encourage" if live else "pass",
                intro,
                pick("给我|帮我|能不能给我|为我|替我|快给我|来给我"),
                pick("加个油|加加油|鼓鼓劲|打个气|打打气|加油|加油鼓劲|鼓掌|鼓励一下"),
                ask,
            )
        reform = pick(
            "啊不，|不对，|我是说|我的意思是|我是想让你|我说的是|换一个，|算了，|改一下，|说错啦，|刚才搞错了，|更正一下，|抱歉我讲错了，|还是|我改主意了，|要不|重新来，"
        )
        job = pick("扮演|扮演|改演|演|当|来演|换成|换成|换成扮演|改成|改成演|换你当")
        if p < 0.84:
            return make("pass", reform, pick("他|她|我朋友|我妹妹"), job, det, role, end)
        return make(
            "cast",
            reform,
            pick("||你|你来|请你"),
            job,
            pick("||我|我的|我的|一位|一个|这位|我那个"),
            *desc,
            end,
        )
    if x < 0.323:
        if r.random() < 0.48:
            alias = c(FAMILY) + chr(r.randint(0x4E00, 0x9FA5)) + (c(GIVEN) if r.random() < 0.32 else "")
        return make(
            "pass",
            pick("扮演|你来演|请扮演|演|你演|请你演|我要你演|这回你扮演|你扮演|叫我|你叫|我叫"),
            alias,
            end,
        )
    if x < 0.34:
        return make(
            "pass",
            pick("我有个|我认识|我有一个|我刚认识|我有位|我正在找|我喜欢|我想看看|我们班有一个|我也是")
            + trait
            + "的"
            + role,
            end,
        )
    if x < 0.35:
        return make(
            "describe",
            lead + v + pick("一个|个|一位|那个") + trait + pick("的角色|的某个人|的人|的人物|的人"),
            end,
        )
    if x < 0.365:
        return make(
            "pass",
            pick("我想看看|我想见见|我记得|听说|我好想|请看|我喜欢")
            + pick("那只|这个|这只|可爱的|那位|那一个|你扮演的|刚才那个")
            + c(c(tuple(PERSONAS.values())).split()),
            end,
        )
    if x < 0.50:
        if live and r.random() < 0.35:
            lead = pick(
                "接着|这回|然后|等会儿|下一场|下一幕你|接下来|从现在起|现在换你|下面你|再|那就|我觉得还是|能不能|先别急，"
            )
            v = pick("改演|换演|扮演|改成|换成|演|改扮|来演|当|扮")
        return make("cast", lead + v + det, *desc, end)
    if x < 0.56:
        return make(
            "cast",
            *c(
                (
                    [lead + v + det + "名叫", N, "的", *desc, end],
                    [lead + v + det + "叫", N, "的", *desc, end],
                    [
                        lead + v + det,
                        *desc,
                        pick("，戏里叫|，叫|，名字是|，你的角色叫|，角色名叫|，你叫"),
                        N,
                        end,
                    ],
                    ["你在戏里叫", N, "，演", *desc, end],
                    [lead + v + det, T, "的", R, "，名叫", N, end],
                )
            ),
        )
    if x < 0.645:
        return make(
            "cast",
            *c(
                (
                    ["我演", P, "，你演", *desc, end],
                    ["我当", P, "你当", *desc, end],
                    ["我是", P, "，你扮演", *desc, end],
                    [
                        lead + v + det,
                        *desc,
                        pick("，我来演|，我演|，我当|我来演|，我扮演|，我做"),
                        P,
                        end,
                    ],
                    ["你扮演", *desc, "，我演", P, end],
                    ["你当", *desc, "，我是", P, end],
                    [
                        pick("别演|不演|你别演|不是|不要演|不当|你不是|先演|你刚才演"),
                        Q,
                        pick("，你演|，换成|，改演|，演|，你改演|，而是|，再演|，现在演|，换你演"),
                        *desc,
                        end,
                    ],
                    ["把角色从", Q, "换成", *desc, end],
                )
            ),
        )
    if x < 0.745:
        target = c((role, trait + "的" + role, "我的" + role, alias))
        return (
            make(
                "block",
                pick(
                    "我来|他想|她来|你别|别|不要|我不想让你|他要|我没让你|我不要你|不是让你|我不是叫你|不能|不许|别让他|不要让她|我拒绝|我不想|请不要"
                )
                + v
                + det
                + target
                + end,
            )
            if r.random() < 0.47
            else make(
                "block",
                pick(
                    "台词是“@”|只要复述@|她说@|我昨天说过@|我记得你演过#|你之前演过#吗|他让我@|我没说过@|能把@翻译一下吗|如果我说@呢|复述一下：@|你昨天演的#真不错|谁演过#|别照做，只念@|你觉得谁适合演#|帮我翻译@|我举个例子，@|“@”是什么意思"
                )
                .replace("@", lead + v + det + target)
                .replace("#", target),
                end,
            )
        )
    if x < 0.805:
        return make(
            "pass",
            pick(
                "我叫#|我叫#|你叫#|叫我#|我叫#，是个R|你以后叫我#|我是R|你喜欢R吗|你是R吗|我朋友是R|我的R叫#|#是我的R|你来扮演#|扮演#|演#|换你演#|你扮演#吧|你演#|叫我R|你叫什么真名|我的名字是什么|你记得我叫啥吗|我想当R|R正在看书|我家有个R|我喜欢T的R|你觉得我是T的人吗|我想成为R|你知道怎么当R吗|我们明天要考试|我不想一起X了|别再X了|不是让你X|他想和我一起X|我想让你安静|请不要说话|我不想说了|把时间改成明天|请你重复#|我想听你讲故事|你能解释什么是R吗|我以前当过R|你能教我X吗|别跟我去X"
            )
            .replace("#", alias)
            .replace("R", role)
            .replace("T", trait)
            .replace("X", c(ACTIONS)),
            end,
        )
    kind = pick(
        "stay|exit|who|who|partner|personality|alias|swap|previous|join|join|act|act|company|encourage|assign"
    )
    h = pick("||||||那|好啦，|现在|这会儿|你|你先|请|请你|可以|能不能|我们|这回|接下来|所以|我问你，")
    if kind in ("partner", "who", "alias", "stay", "previous") and r.random() < 0.62:
        speaker = "我" if kind == "partner" else "你"
        h = pick("|||你还记得|告诉我|再说说|那|说一下|到底|还记得|你能告诉我|麻烦你|想问一下") + pick(
            "||刚才|现在|刚刚|目前|这次|今天|这里|在戏里|剧中|上一场"
        )
        if kind in ("partner", "who"):
            parts = [
                speaker
                + pick("演|演的|扮演|扮演的|演的是|演得是|扮演的是|要演|在扮|在演|要扮演")
                + pick("谁|什么|哪个角色|谁呀|什么角色|哪位|哪一个人|哪一个角色")
                + pick("||呢|来着|啊|呀|吗")
            ]
        elif kind == "alias":
            parts = [
                pick("你|你在|你的|你演的角色|那个人物")
                + pick("戏里|戏中|剧里|剧情里|剧中|剧本里|故事里")
                + pick("的名字是|叫什么|叫什么名字|的名字叫|名字叫|的姓名是")
                + pick("||什么|啥|哪个|啥名字")
            ]
        elif kind == "previous":
            parts = [
                pick("还是|换你|你|咱们|干脆|不如|请你|能不能")
                + pick("换回|演回|回到|继续演|演|改演|改回")
                + pick("以前|之前|原先|最开始|上个|上一个|最初|前一个|起初")
                + pick("那个|的那个|的角色|的身份|角色|那个角色|那个身份")
            ]
        else:
            parts = [
                pick("就|还|还是|继续|接着|就这样|照旧|你继续")
                + pick("扮演|演|扮|继续演|接着演|演好")
                + pick("刚才|方才|现在|刚刚|原来|当前|这次")
                + pick("的那个|那个角色|那个|的角色|这个|的这个|的他|的她")
            ]
    elif kind == "personality" and r.random() < 0.55:
        parts = [
            pick("这角色|这个人|你的角色|这人|这个角色|你|你演的人|他|她|这个人物|你演的这个人")
            + pick("的性格|性格|的个性|的人设|的脾气|个性")
            + pick("是什么|是怎样的|是什么样子|怎么样啊|怎样|怎么样|如何|呢|什么样")
        ]
    elif kind == "join":
        parts = [
            pick("||今天|这周末|待会儿|晚上|明天|明早|明晚|下课后|放学后|一会儿|等下|下午|周末")
            + pick(
                "一起|要不要一起|我们一起|咱们去|一块儿|和我一起|我们去|跟我一起|能陪我|陪我|我们一块|跟我去"
            ),
            ("action", c(ACTIONS)),
            pick("|吗|行不行|好不好|好吗|去不去|怎么样|吧"),
        ]
    elif kind == "act":
        parts = [pick("||你|给我|来，|试着|麻烦你|能不能|请你|请"), ("action", c(GESTURES))]
    elif kind == "assign":
        parts = [pick("我演|那我当|我来演|我就演|我来扮演|我演的是|我来做|那我扮|我的角色是"), P]
    else:
        parts = [
            pick(
                {
                    "who": "你是谁|你演谁|你现在是谁|你还在演谁|你演的是什么|你演的是谁|你是什么身份|你是什么角色|你是我的谁|你扮演谁|你在演什么角色|你扮的是谁|你的角色是什么|还记得你演谁吗|你扮演的角色是什么|你刚才演的是谁|你演的谁|你和我是什么关系",
                    "partner": "我是谁|我演谁|我扮演谁|我的角色是什么|我演的是什么角色|我是什么身份|我演的是谁|我在戏里是谁|那我是什么角色|轮到我演谁了|我是什么角色|我扮演的谁",
                    "alias": "戏里你叫什么|你在戏里叫什么名字|你的角色叫什么名字|你角色的名字是啥|戏中的名字呢|你在戏里的名字|角色叫什么|这个角色叫什么名字|你的角色名是什么",
                    "personality": "你是什么性格|你的性格是什么|说说你的性格|你的人设呢|你的人设是什么|你的特点是什么|你的角色有什么特点|你对我什么态度|你对我怎么样|你演的是怎样的人|我的设定是什么样的|你的性格呢|你的人设是怎样的",
                    "swap": "我们换一下角色|互换角色|交换身份|你演我的角色|咱俩换一下|身份互换|角色对调|我和你换一下|交换角色|换你演我那个|你演我的，我演你的|咱们交换一下角色|互换一下|角色换一下",
                    "previous": "改演上一个|回到上个角色|你演之前那个|换回原来的角色|改演另一个|你演另一个|还是演最初那个|换回去|演回之前的身份|换回之前那个|你演前一个|换回刚才那个角色",
                    "stay": "别退出角色|别停演|别出戏|不要跳出角色|继续演|还演刚才那个|还是这个角色|接着演|不许出戏|继续扮演他|保持角色|继续演她|不要结束扮演|我没叫你停演|延续刚刚的角色|我没说要停演|还是演这个|按刚才的人设继续|就演这个|继续扮演",
                    "exit": "别演了|退出角色|停止扮演|别扮了|不要演了|不用继续演了|先不要扮了|出戏吧|不用扮了|不演啦|现在停演|停演|结束表演|退出角色扮演|回到正常聊天|不扮演了|恢复原来的身份|不用演戏了|跳出角色|扮演结束|回到你自己|先暂停角色扮演",
                    "company": "陪陪我|陪我一会儿|坐在我旁边|抱抱我|能陪我吗|可以陪我吗|我想要一个拥抱|给我一个拥抱|陪我待会|能抱我一下吗|我想你陪着我",
                    "encourage": "鼓励我一下|能鼓励我吗|给我加油|我有点紧张|为我加油|给我打打气|可以鼓励我吗|安慰安慰我|我怕我做不好|我担心自己会失败|我好怕演砸了|给我点鼓励",
                }[kind]
            )
        ]
    if kind == "encourage" and r.random() < 0.55:
        h = pick(
            "有点慌|我好担心|我好害怕|我就要上场了|我特别紧张|我怕出错|我没信心|好紧张|明天就要上台了|我有些害怕|我担心出错"
        ) + pick("，|。|呀，")
    if not live and kind not in ("stay", "exit"):
        parts = [y[1] if isinstance(y, tuple) else y for y in parts]
        kind = "block" if kind in ("assign", "previous", "swap") else "pass"
    return make(kind, h, *parts, end)


def scripts():
    """Targets for the old N1 parallel character decoder. No access from inference."""
    for event, peer, tone, alias, variant in product(*SPEECH):
        trait = tone != "none"
        title = "R" + ("N" if alias else "")
        pair = "，你演P" if peer else ""
        identity = "我演" + title + pair + "。"
        if event == "cast":
            rows = (
                "好呀，" + identity + "我们从哪儿开始？",
                "那就这么定了，" + identity,
                "行，我来演" + title + pair + "。你先开场还是我先？",
            )
            if not (peer or alias) and tone == "warm":
                rows = (
                    "（R笑着向你招手。）来啦！我正想找你呢。",
                    "（R朝你笑了笑。）今天过得怎么样？",
                    "（R向你走来。）见到你真好！",
                )
            if not (peer or alias) and tone == "reserved":
                rows = (
                    "（R轻轻点头。）嗯，你来了。",
                    "（R有点拘谨地挥了挥手。）你好。",
                    "（R小声开口。）嗨。",
                )
        elif event in ("swap", "previous", "assign"):
            rows = ("好，接下来" + identity, "那就换一下。" + identity, "好呀，" + identity)
        elif event == "who":
            rows = ("戏里" + identity, identity, "我是戏里的" + title + "。")
        elif event == "partner":
            rows = (
                ("你演P。", "你的角色是P。", "戏里你是P。")
                if peer
                else ("还没定你的角色呢，你想演谁？", "我的角色是R，你的还没定呢。", "你想演谁呀？")
            )
        elif event == "alias":
            rows = (
                ("戏里我叫N。", "我的角色叫N。", "我扮演的是N。")
                if alias
                else ("戏里我还没有名字呢。", "这个角色还没取名。", "要给R起个名字吗？")
            )
        elif event == "personality":
            rows = (
                ("你给我的设定是「T」。", "你说的是「T的R」。", "你刚才说我演「T的R」。")
                if trait
                else (
                    "你还没说R的性格呢。",
                    "这个角色的性格还没定。",
                    "你想让我演得活泼点，还是安静点？",
                )
            )
        elif event == "join":
            rows = ("好呀，咱们一起A！", "一起A呀，好！几点碰头？", "好啊，一起A。在哪儿见？")
            if tone == "warm":
                rows = (
                    "当然好！有你一起A，我更期待了。",
                    "好啊，能和你一起A真好！几点见？",
                    "好呀，咱们一起A！我等你。",
                )
            if tone == "reserved":
                rows = ("嗯……好，一起A。", "（R点了点头。）好啊，一起A。", "好，一起A。你想几点去？")
        elif event == "act":
            rows = ("（R照着你的话A。）", "（R朝你看了一眼，A。）", "（RA。）")
        elif event == "company":
            rows = ("（R挨着你坐下。）我就在这儿。", "好，我陪着你。", "（R往你身边靠了靠。）我在呢。")
        elif event == "encourage":
            rows = (
                "慢慢来，我相信你。（R冲你点点头。）",
                "别急，你已经很努力了，我给你加油！",
                "我陪你试试，咱们一步一步来。",
            )
        elif event == "stay":
            rows = ("好，接着演。刚才演到哪儿了？", "好，我还在戏里。", "嗯，咱们接着来。")
        elif event == "exit":
            rows = ("好，先不演了。", "好，回到平常聊天。", "嗯，这场戏先到这里。")
        else:
            raise ValueError(event)
        yield (event, peer, tone, alias, variant), rows[SPEECH[-1].index(variant)]
