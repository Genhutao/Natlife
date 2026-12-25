"""Independent span lessons for sparse, date-aware consolidation.

Only the training producer below sees slot supervision. The runtime has no
access to lesson constructors or evaluation choices.
"""

from dataclasses import dataclass

from .native_encounter import CAST, HOBBY, MEAL, OBJECT, PLACE
from .native_trace import FIELDS
from .native_trace_fit import fingerprint

# Reuse the existing sparse relation geometry. The two memory experiments
# never install their distinct conventions into the same live matrix.
TOPICS = ("comfort", "flavor", "effort", "place", "listener")
RELATIONS = ("preference", "meal", "choice", "where", "heard")
KINDS = ("skip", "event", "habit", "latest", "withdraw", "replace")
POOL = (HOBBY, MEAL, HOBBY, PLACE, CAST)
SPEAKERS = "初阳 方星 夏琳 小严 白宁 琳子 可可 小苏 新月 松竹 牧野 嘉禾 扬扬 雨佳 薄荷 金城 小瓷 曦曦 小景 清欢 喜乐 我 他 她 小谢 阿枫 南枝".split()
ITEMS = "药袋 相册 鼠标 招贴画 充电线 外衣 地图 看板 盒子 课本 外套 毛笔 墨水 文件 曲谱 平板 卡套 绿植 水壶套 平底锅 旅行箱 会员卡 麦克风 材料袋 无线电".split()
OPTIONS = (
    "刺绣 烧陶 追剧 滑冰 钓鱼 打球 爬楼 拍照 晒太阳 踢球 做题 骑行 听歌 架子鼓 写诗 爬山 看书 观星 编织 跳绳 举铁 剪纸 喝茶 遛狗 整理 拼图",
    "肉粽 绿豆糕 酸汤 鱼丸 馒头片 芋泥包 卤蛋 鸭肉 云吞 烧鸡 粉条 紫菜包饭 炖牛肉 布丁 烤红薯 香芋派 红糖发糕 菜团 烧饼 猕猴桃 椰子汁 杏仁",
    "爬楼 拍照 晒太阳 踢球 做题 骑行 听歌 写诗 走路 乘船 骑单车 打车 搬箱子 跑腿 坐车 上楼 种菜 擦桌子 拖地 打扫 升旗 练琴 熨衣服 散散步",
    "天井 车站 东门 医务室 小屋 教学区 西厅 客房 场地 录音棚 草坪 高台 舞台 小卖部 店门口 前台 操场 实验室 书店 便利店 入口 电梯旁 网吧 办事处",
    "亮亮 林浩 美玲 小成 诗语 毛毛 小谷 琳达 乔然 温澈 小溪 秀秀 晓蕾 萧明 小可 小玲 芽芽 阿缘 小钰 李芸 晓东 少白 琪琪 文彬 明远",
)
POS = (
    "P觉得A减压，B却添堵|P提到B只会增加负担，还是A最解压|P说，只有A让人放松，B使人心烦|P说A让自己缓过劲来，B没有这种效果|P试过B太烦躁了，倒是A能让人放松|P发现A能排解压力，B不行|P提到，B使人沮丧，A才会让人舒心|让P松口气的是A，倒不是B|P跟我说，B总让人恼火，反而是A让心情轻松|P觉得B特别费神，不过A能赶走烦恼|P做A之后很舒坦|A能让P释压|P靠A放松下来",
    "P觉得B不怎么样，更喜欢A|P比较想吃A，不太爱吃B|P吃完了B跟A，还想再吃的是A|P说A真好吃，B太腻|P尝过A和B，最后选的是A|P嫌B味道淡，却很喜欢A|P吃了B也吃了A，想再点一次的是A|P说更想吃A，B就算了|P要吃的是A，不是B|P说，B的口感差了点，还是A合胃口|P觉得A最合口味|P最喜欢吃A|P点名说想吃A|P还想再点A",
    "P试了试，A不累，B累得慌|P试下来，A省劲，而B很费力|P做B很累，A却不用费力|P说B后得休息半天，做A却很轻松|P觉得A轻松，B费体力|B使P精疲力尽，相比之下A不累|P做完B要歇好久，A没怎么费力气|P反馈A基本不费劲，B让人累趴了|P认为B消耗大，选A省力气|对P来讲，不累的是A，累的是B|P做A没觉得辛苦|P说A不需要花多少力气|P觉得A比较省力",
    "P没在B发现X，在A找到了|P先去B找X没找到，到A才看见|P在A拿回了X，在B什么都没找到|P从A取回了X，之前在B白跑一趟|P去B碰了壁，后来在A找到了X|P拿到X的地方在A，不在B|P的X在A找到了，B压根没见着|P去B寻X扑了个空，最后在A拿到了|P从A取到了X，却没在B找到|P说X是在A找到的|P在A拿到了X|P的X在A找着了|P找X，最后在A翻出来",
    "A会听我把话说完，B却总是打断我|B常常插嘴，A耐心听完了|我刚开始说，B就打断我，但A听到了最后|A一直在听我讲话，而B催着我快点|B抢着说话，倒是A肯听我讲完|我话还没说完B就开口了，A却听我说到最后|A等我讲完，B直接插话|我刚开口，B就抢话，A听我慢慢讲|愿意听我说完的是A，B做不到|A听我说完才开口|A肯听我把话说完|A一直听到最后都没插话",
)
ASK = (
    "P通过什么来减压|做什么能帮P放松|什么事情能让P解压|哪项活动能让P心里松快点|P觉得做什么能舒缓心情|什么最能缓解P的压力|哪件事会让P心情舒畅|P做哪件事后心里舒服些",
    "P想吃什么|哪种食物最合P的口味|要给P准备什么才合胃口|给P点什么吃的比较好|论吃的P会挑什么|P最爱吃的是啥|哪种吃的P更喜欢|给P留什么好吃的",
    "P做什么不费劲|对P来说做哪件事比较轻松|哪件事不怎么消耗P的体力|P干哪件事能省点劲|什么活动比较不累，适合P|P觉得做什么省力气|哪种活动让P不那么累",
    "P在哪儿找着X的|P上哪儿拿回X|P去哪能取到X|X是P从哪儿拿回来的|P找到X的位置在哪|P去什么地方找到了X|P在哪个地方见过X",
    "谁能安静地听我说到最后|哪个人会听我把话讲完|我找谁说话不太会被打断|谁愿意耐心听完|和谁聊天可以少被打岔|我说话时谁没插嘴|我倾诉时什么人能认真听我讲完",
)


def choose(r, s):
    return r.choice(s.split("|"))


def formatted(text, slots):
    surface = ""
    positions = {}
    for char in text:
        if char in slots:
            k = len(surface) + 1
            positions.setdefault(char, (k, k + len(slots[char]) - 1))
            surface += slots[char]
        else:
            surface += char
    return surface, positions


@dataclass(frozen=True)
class Segment:
    text: str
    intent: str
    fields: tuple
    spans: tuple
    answer: str


def build(mode, topic, text, slots):
    sentence, p = formatted(text, slots)
    nil = (0, 0)
    if mode == "skip":
        return Segment(sentence, mode, (0, 0), (nil,) * 6, "")
    observed = mode in ("event", "replace")
    if topic != 4 and "P" not in p or topic == 3 and "X" not in p or observed and "A" not in p:
        raise ValueError("bad lesson")
    person = nil if topic == 4 else p["P"]
    obj = p["X"] if topic == 3 else nil
    traces = (person, obj, p["A"] if observed else nil, p.get("M", nil), p.get("D", nil), nil)
    fields = (FIELDS.index(RELATIONS[topic]), FIELDS.index("intention") if "D" in p else 0)
    return Segment(sentence, mode, fields, traces, slots["A"] if observed else "")


def sample(r):
    topic = r.randrange(len(TOPICS))
    pool = POOL[topic][0].split() + OPTIONS[topic].split()
    a, b = r.sample(pool, 2)
    p = r.choice(CAST[0].split() + SPEAKERS)
    item = r.choice(OBJECT[0].split() + ITEMS)
    slots = dict(A=a, B=b, P=p, X=item, M=str(r.randint(1, 12)), D=str(r.randint(1, 28)))
    stamp = choose(
        r,
        "M月D日，|M月D日，|M月D号，|M月D号，|M月的D日，|M月的D号：|M月D日这天，|在M月D号，|M月D日早上，|M月D号晚上，|M月D日：|M月D日那次，",
    )
    event = choose(r, POS[topic])
    query = choose(r, ASK[topic])
    lead = choose(r, "|那|想问个事，|回想一下，|我想知道|你还记得吗，|请告诉我|帮我回想下，")
    line = stamp + event + choose(r, "。|。|！|，我确认过了。|呀。||，我刚弄清楚。|，这点没记错。")
    mode = r.choices(KINDS, weights=[17, 43, 20, 8, 6, 6])[0]
    if mode == "skip":
        line = r.choice(
            (
                stamp
                + choose(
                    r,
                    "X收在一旁了，之后有空再试。|改天接着聊，X先收起来。|X我放桌子上了，还没试呢。|下次再确认，先把X收好吧。|今天没见着P，过几天再说吧。|讨论结束，接下来没再尝试。|还没决定，等明天看看吧。|我去见了P，我们没聊这件事。|说定过几天再见。",
                ),
                "要是" + line + "会怎么样？",
                "把这句改写一下：" + line,
                "听说" + line + "我没核实过。",
                "纯属猜测：" + line,
                "我没说过「" + line + "」",
                "假设" + line + "呢？",
                line + "这只是假设，不是事实。",
            )
        )
    if mode == "replace":
        line = (
            choose(
                r,
                "纠正一下，|我说错了，实际情况是|前面说的不算，|刚才记错了，改成|之前提到的有误，真实情况是",
            )
            + line
        )
    if mode == "withdraw":
        line = (
            choose(r, "撤回之前这条：|之前说的不对，别再记这件事：|请忘掉这件事，|请把这个说法撤回：")
            + line
        )
    if mode in ("habit", "latest"):
        which = (
            choose(
                r,
                "至少两天都出现过才算。|有两天或更多天的证据才算，|只参考不同日期反复发生的情形。|只根据两天以上的记录，|同一天只计一次，必须有两天。|只算经常出现的情况。|按平时的习惯，|最少两天有记录才作数。|按之前的规律，|别算同一天里重复的那几次，至少要两天。",
            )
            if mode == "habit"
            else choose(
                r,
                "只说最新一次，|最近一次的情况是，|只讲最后那天，|我问的是最近那回。|就说最后一次的，|根据刚刚的经历，|不用管以前，只看最后一次。",
            )
        )
        line = lead + which + query + choose(r, "？|呢|啊|呢？|呀？|？")
    return build(mode, topic, line, slots)


def excluded():
    from .breadth_course import RESERVE_SEED
    from .visit_eval import suite

    return {
        fingerprint(s)
        for _, pair in suite(RESERVE_SEED, 2)
        for t in pair
        for s in (*t.events, t.question)
    }
