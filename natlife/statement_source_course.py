"""Original synthetic training language and span supervision for source binding.

This file is never imported by the inference reader. Distinct utterances may
share people, objects or places. All identities are offsets, never str.index.
"""

from dataclasses import dataclass, field

from .statement_source import BEGIN, STATUS, TAGS


MAX_DEPTH = 5
SPEAKERS = "阿亭 小鹊 沈平 路星 钟勤 艾真 方如 王婷 陆远 张苒 萧杰 章朝 李明 郑月 罗依 乔海 小白 小新 老贺 唐然 陈明 倩倩 圆圆 阿吉 阿苏 桑叶 朝阳 小平 阿瑞 小周 宁琳 亚星 山子 嘉奇 老师 爸爸 小姨 妹妹 妈妈 小齐 王叔 小王 张阿姨 周同学 李师傅 邓主任".split()
WRITERS = "管理员 检查员 负责人 工作人员 保管员 记录员 值班员 志愿者 保安 队长 前台小哥 送货员 我 他们 我们".split()
PEOPLE_CHARS = "范凌关鲁乐莫苏云风辞夕蓝瑞茂景叶河白苗晴蓝汪雷音吴季晨秋徐林吴兰齐桐席徐穆陈方宁夏唐帆宋峰洁简江玄青顾沐知杜安雪萧玲庄肖康萍雅欢琳玉书岩"
GOODS = "扳手 小球 绳子 胡琴 画册 邮票 帽子 雨伞 扇子 记事本 梳子 放大镜 门卡 胶布 剪刀 怀表 钥匙 雨衣 手提箱 相机 钱包 水晶球 草稿纸 绘本 铅笔袋 铁壶 照片 红茶 书本 钢针 发夹 蜡笔 文件夹 印章 晴雨表 收音机 瓶子 信封 望远镜 玩具车 明信片 资料袋 铜片 温度计 笔记本 落地灯 皮箱 花瓶 窗帘 测量尺 工作证 样品 手套 原稿 运单".split()
MODIFIERS = "蓝 白 黄 红 绿 旧 新 灰 黑 粉色 透明 深色 浅色 皮制 铁制 小 大 那件 薄荷绿 银灰 深棕 米白 亮紫 海蓝 淡青 暖黄 备用 玻璃 木头 方形".split()
SITES = "书房 故居 北门 长桥 车库 广场 餐馆 门卫室 会议厅 仓库 西港 东廊 林中 花店 车站 厨房 书店 码头 岛上 学校 楼下 北楼 一楼 大厅 图书馆 教室 观景台 博物馆 市场 医务室 展览馆 储藏室 宿舍 公园 家里 工作室 小卖部 柜台 桌边 机场 仓房 西区 铁塔 茶馆 后院 河口 图书室 机房".split()
PLACES = "长阳海石林溪木月桥青兰南北白新冬秋山街站路湾栈里港岸寺庭楼房苑城馆阁巷谷村岭园"
VERBS = (
    "说|说|说|说过|提到|讲|讲过|告诉我|跟我说|转告我|转述道|转述|转告说|描述道|"
    "说起|告诉大家|在信里说|在纸上写道|在便笺里写道|留言说|回忆道|补充说|提起|"
    "向我透露|跟我讲|写道|对我说|又说|接着讲|在信上讲|在电话里说|在便条里写道|传话说"
)
QUOTES = (("「", "」"), ("“", "”"), ("『", "』"), ("‘", "’"), ('"', '"'))


@dataclass(frozen=True)
class Gold:
    status: str
    holder: tuple | None
    subject: tuple | None
    place: tuple
    chain: tuple
    agent: tuple | None


@dataclass
class Example:
    text: str = ""
    tags: list = field(default_factory=list)
    claims: list = field(default_factory=list)
    stack: list = field(default_factory=list)

    def add(self, text, tag="outside"):
        if text:
            self.text += text
            self.tags.extend([TAGS.index(tag)] + [0] * (len(text) - 1))

    def mark(self, role, text):
        start = len(self.text)
        self.text += text
        label = BEGIN[role]
        self.tags.extend([label] + [label + 1] * (len(text) - 1))
        address = (start, len(self.text))
        if role == "source":
            self.stack.append(address)
        return address

    def close(self, terminal):
        if terminal:
            self.add(terminal, "pop")
            self.stack.pop()

    def separate(self, separator, *, reset=False):
        if reset:
            self.add(separator, "clear")
            self.stack.clear()
        else:
            self.add(separator)

    def emit(self, status, template, *, x="", h="", a="", p="", prior=None, source=""):
        """Render one proposition. X/H/A/P/S are labels for the synthetic writer only."""
        roles = {
            "X": ("subject", x), "H": ("holder", h), "A": ("agent", a),
            "P": ("place", p), "S": ("source", source),
        }
        slots = {"subject": prior, "agent": None, "holder": None}
        chain = tuple(self.stack)
        previous = len(self.stack)
        for c in template:
            if c in roles:
                role, word = roles[c]
                assert word, (role, template)
                slots[role] = self.mark(role, word)
                if role == "place":
                    chain = tuple(self.stack)
            else:
                self.add(c)
        assert status in STATUS[1:] and slots["subject"] and slots["place"][1] > slots["place"][0]
        self.claims.append(Gold(status, slots["holder"], slots["subject"], slots["place"], chain, slots["agent"]))
        del self.stack[previous:]
        return slots["subject"]


def pick(r, spec):
    return r.choice(spec.split("|"))


def name(r):
    if r.random() < 0.64:
        return r.choice(SPEAKERS)
    return "".join(r.choices(PEOPLE_CHARS, k=r.choice((1, 2, 2, 2, 2, 3, 3, 4))))


def item(r):
    word = r.choice(GOODS)
    if r.random() < 0.18:
        word = "".join(r.choices(PEOPLE_CHARS + PLACES, k=r.randint(2, 4)))
    if r.random() < 0.65:
        word = r.choice(MODIFIERS) + word
    return word.removeprefix("那件")


def site(r):
    if r.random() < 0.58:
        return r.choice(SITES)
    return "".join(r.choices(PLACES, k=r.choice((2, 2, 2, 3, 3, 4, 5))))


def opener(r, ex, n, quoted=True):
    tails = []
    for _ in range(n):
        left, right = r.choice(QUOTES) if quoted else ("", "")
        ex.mark("source", name(r))
        ex.add(pick(r, VERBS))
        ex.add(pick(r, "：|，|||||") + left)
        tails.append(right)
    return tails


def _belief(r):
    start = pick(r, "H|H|H|H|H|据H的理解，|照H的想法，|H心里")
    verb = pick(r, "以为|一直以为|还以为|本来以为|原先认为|原以为|总以为|觉得|当时觉得|认为|一直认为|猜|猜测|相信|坚信|误以为|错把|认定|错误地认为|一度觉得|一直相信|误认为|原本以为|曾以为")
    if verb == "错把":
        return "H错把P当成了X的所在地"
    if start.endswith("，"):
        verb = ""
    return start + verb + pick(r, "X|X|X|，X|那件X") + pick(r, "在|还在|仍在|原来在|放在|会在|就放在|大概在|应该在|留在|藏在|去了|已经到了|被送到了|一直在") + "P"


def _status_form(r, status):
    if status == "belief":
        return _belief(r)
    if status == "hearsay":
        return pick(r, (
            "H听说X在P|H听人说X还在P|H听别人说X也许放在P|H听说X可能在P|"
            "H听到消息说X被送到P|H听朋友提起，X好像在P|H听到传言说X放在P|"
            "H听S说X在P|H听S提起X好像在P|有传言说X到了P|据说X在P|"
            "听说X在P|有人说X也许在P|传闻X留在P|有人传X可能去了P|据传X被放在P|"
            "听人讲X在P|X据说在P|X也许在P|X好像被搬到了P|X或许在P"
        ))
    if status == "hypothetical":
        start = pick(r, "如果下雨，|假如改期，|要是明天天晴，|如果有空，|要是天冷，|万一停电，|假设搬家，|如果计划不变，|要是明天有雨，|照原计划，")
        return pick(r, (
            start + "A就会把X送到P|" + start + "A将把X带到P|" + start + "A会带着X去P|"
            "原计划把X送往P|A打算把X放在P|A准备把X带去P|A原本想把X移到P|"
            "假如X在P|假设X放在P|如果X还在P|要是X去了P|如果X到了P就好了|"
            "X本来打算放到P|X将来可能会搬到P|X原定送往P|预案中X在P"
        ))
    if status == "verified":
        action = pick(r, "查实|证实|确认|已查清|亲自确认|亲自查到|亲自核实|复核后确认|查验后发现|检查后确认|核实过|亲自核对过|确认过了|查证后指出|核实了")
        return pick(r, (
            "A" + action + "，X在P|A" + action + "X现在在P|A" + action + "，实物X放在P|"
            "经A核实，X确实在P|A实际把X送到了P|A其实把X带到了P|后来天气放晴。A实际将X送到P|"
            "核实后发现X位于P|查清楚了，X在P|最后确认，X在P|X经核实就在P|"
            "X实际上放在P|实际X在P|X其实还在P|X真正的位置是P|X确实移到了P"
        ))
    if status == "correction":
        return pick(r, (
            "A核对后更正，X在P|A核查后纠正，X实际在P|A更正了记录，实物X在P|"
            "A核实后改口，X放在P|A亲自核实后更正，X现在放在P|A查证后更正，X在P|"
            "A纠正说，X现放在P|A改口说X在P|A订正后，X改放在P|"
            "纠正一下，X在P|位置写错了，X其实在P|X后来改放在P|X更正到P|"
            "记录已修正，X现在在P|更正一下，X应在P|换了地方，X改放到P"
        ))
    if status == "rejected":
        return pick(r, (
            "X不在P|X并不在P|X没有送到P|X从没去过P|X放在P的说法已被否认|"
            "X在P的记录作废了|A误把X的位置填成了P|A把X的地点错写成P|"
            "A记错了，把X写在P|A错把X记在P，已经划掉了|有人写错了，把X的地方写成P|"
            "记录上写X在P，后来确认是笔误|X在P是误传|说X在P是错的"
        ))
    return pick(r, (
        "X在P|X在P|X放在P|X刚到P|X已送至P|X搬到了P|X从前放在P|X最早在P|X去了P|"
        "X原先在P|X本来寄存在P|X还在P|X现在在P|X的位置是P|X如今放在P|X留在了P|"
        "A把X放在P|A将X带到P|A把X送去了P|A拿着X去了P|A带上X到了P|A将X搬到P|"
        "X被A放在P|X由A带到P|P放着X|P有X"
    ))


def _atom(r, ex, status, x=None, prior=None):
    form = _status_form(r, status)
    if "S" in form and len(ex.stack) >= MAX_DEPTH:
        form = "H听说X在P"
    if prior and r.random() < 0.48:
        form = form.replace("X", pick(r, "它|这件东西|该物品|它|这东西"))
    h = name(r)
    a = r.choice(WRITERS) if r.random() < 0.5 else name(r)
    return ex.emit(status, form, h=h, a=a, x=x or item(r), p=site(r), prior=prior, source=name(r))


def _noise(r):
    template = pick(r, (
        "A说今天放假|有人问X在哪里|谁知道X是不是真的在P|我没说过X在P|"
        "请问X现在在P吗|你知道X在哪吗|之前谁说过X在P|A问X在不在P|"
        "A说他很喜欢X|A认为这事值得讨论|A听说有人来了|A反驳了大家的猜测|"
        "A在P买了X|A在P看见了X|A在P碰见了我|A跟我说P下雨了|"
        "X是A的礼物|A送给了我X|A捡到了X|A忘了X是什么颜色|P在准备活动|"
        "快把X拿到P去|请别把X送去P|A的X找到了吗|A没有说过X放在P|"
        "A也不清楚X在哪|我记不起X去哪儿了|我不知道X是否在P|X好用吗|X坏了|"
        "我以为你的意思是开玩笑|大家商量周末见面|谁在P|别问我X在哪里|"
        "A在等X|A在修X|感觉X挺好看|X在充电|P开放到几点|A在P提起了X"
    ))
    return template.replace("A", name(r)).replace("X", item(r)).replace("P", site(r))


def sample(r):
    ex = Example()
    if r.random() < 0.18:
        ex.add(pick(r, "刚才，|对了，|后来|刚刚|还有，|听我说，|那天|今天|昨天|说起来，|等一下，"))
    f = r.random()
    if f < 0.14:
        tails = opener(r, ex, r.randrange(3)) if r.random() < 0.25 else []
        ex.add(_noise(r))
        for t in reversed(tails):
            ex.close(t)
    elif f < 0.47:
        _atom(r, ex, r.choice((*STATUS[1:], "belief", "fact")))
    elif f < 0.72:
        n = r.randint(1, MAX_DEPTH)
        tails = opener(r, ex, n, quoted=r.random() < 0.83)
        _atom(r, ex, r.choice(("belief", "belief", "belief", "belief", "hearsay", "hypothetical", "verified")))
        for t in reversed(tails):
            ex.close(t)
    elif f < 0.94:
        # The second assertion may be inside, outside, or one level up.
        depth = r.randrange(4)
        tails = opener(r, ex, depth, quoted=r.random() < 0.8)
        x = item(r)
        first = r.choice(("belief", "belief", "rejected", "hearsay", "fact", "hypothetical"))
        subject = _atom(r, ex, first, x)
        leave = r.choice([0, depth, depth, r.randint(0, depth)])
        if len(ex.claims[0].chain) > depth:
            leave = depth
        for _ in range(leave):
            ex.close(tails.pop())
        reset = bool((leave and ex.stack and not any(tails)) or len(ex.claims[0].chain) > depth)
        ex.separate(pick(r, "，但|；不过|。|。后来|，可是|，实际上|，然后|，不过|，可|。而|；|，然而|，"), reset=reset)
        if reset:
            tails.clear()
        second = r.choice(("verified", "verified", "correction", "correction", "belief", "fact", "rejected"))
        same = r.random() < 0.72
        _atom(r, ex, second, x if same else item(r), prior=subject if same else None)
        for t in reversed(tails):
            ex.close(t)
    else:
        x = item(r)
        a = ex.emit("rejected", pick(r, "X不在P|X并没有到P|X的位置不是P|X不是放在P"), x=x, p=site(r))
        ex.add(pick(r, "，|，而|，其实|，改正后|；"))
        ex.emit("correction", pick(r, "而是在P|实际在P|是在P|改放到了P|正确位置是P|现在在P"), prior=a, p=site(r))
    ex.add(pick(r, "。|。|。|！|呢。|啊。||"))
    assert len(ex.tags) == len(ex.text)
    return ex

