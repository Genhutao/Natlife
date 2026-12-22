"""Authored synthetic event families. Never load held-out messages or private text."""

from dataclasses import dataclass
from random import Random

from .claims import ACTIONS, PERSON, RELATIONS, Claim

PEOPLE = "小禾 林珂 云平 冬至 阿如 阿星 哲远 阿新 叶南 春海 琪琪 安平 小苏 阿晚 徐蕾 星然 阿井 修文 阿十 阿梅 老郭 萱萱 阿宁 小晓 阿远 小贺 林明 方方 阿蒙 依晴 顾长青 李子燕 阿芷 梁珂 郑小山 白微 孔雪 陈老师 表姐 我哥 邻居 舅舅 哥哥 我妹妹 小明同学 大师傅 舞台监督 新同事 莫师傅 张阿姨 前台姐姐 新队长".split()
ACTIVITIES = "例会 家长会 展销会 座谈会 成人礼 书展 棋赛 联谊 店庆 答辩 试镜 录音 体检 展会 开幕式 电影节 讲座 面试 义卖 彩排 比赛 婚宴 评审会 春游 培训 毕业展 话剧节 初赛 复试 家庭聚会 考试 年会 班会 演奏会 发布会 读书会 音乐节 决赛 开业庆典 展览 分享会 颁奖礼 选拔赛 体验课 试映会 周末活动 舞会".split()
THINGS = "气球 新花瓶 油画 雨鞋 手账本 围巾 落地灯 钢笔 衬衫 小货车 花瓶 窗帘 木箱 头盔 工服 餐桌 手套 水杯 手机 电脑 皮包 篮球 风筝 车票 玩具 门票 年票 礼服 茶壶 口琴 球鞋 画册 月卡 薄外套 电影票 蛋糕 雨衣 书桌 钥匙扣 运动鞋".split()
PETS = "那条小狗 小猫 布偶猫 小乌龟 新成员 黑猫 那本书 刚买的画册 音乐社 新来的同事 宠物狗 刚领养的小鸟 那个游戏 新的项目 社团 门口的咖啡馆".split()
PLACES = "云厅 山门 望月台 东校区 美术馆 文化宫 市民大厅 桃花园 北馆 河畔公园 旧体育场 休闲中心 操场上 西郊 广播站 学术报告厅 林间剧场 海湾剧院 文化公园 户外剧场 青竹坊 城北礼堂 会议室 教学楼 旧书店 北湖码头 音乐厅 大报告厅 西馆三楼 湖畔广场 地下放映室".split()
COLOURS = "白色 紫色 淡紫 蓝色 靛蓝 橙红 橘色 粉红 绿色 蓝绿色 银色 亮黄 黄色 茶色 奶白 深灰 湖蓝 咖啡色 天蓝色 海棠红 深棕色 铁灰色 藏青色 宝蓝 黑色 浅紫色 乳白 红色 灰白色".split()
LABEL = {
    "birthday": "生日|出生日期|生辰|过生日的日子|生日|生日|生日|生日日期",
    "date": "日期|举行日期|具体日期|举办日期|活动日期|开幕日期|开始日期|举办的日子|日子",
    "time": "开始时间|具体时间|开场时间|时间|开始的时间|开场的时间|集合时间|入场时间",
    "price": "价格|价钱|售价|单价|定价|标价|实际价格",
    "venue": "场地|举办地点|地址|地点|会场|集合地点|活动地点|场馆|举办地|具体地点",
    "colour": "颜色|配色|色彩|实际颜色|色调",
    "name": "名字|名称|全名|称呼|姓名|小名|正式名字",
    "length": "时长|持续时间|用时|长度|总时长|预计时长",
}
ASK = {
    "birthday": "哪天|几月几号|几号|哪一天|哪天来着|什么时候|几月几日",
    "date": "哪天|几月几号|几号|哪一天|什么时候|几月几日",
    "time": "几点|几点钟|什么时候|下午几点|几点来着",
    "price": "多少|多少钱|多少元|多少块|啥价",
    "venue": "哪里|哪|哪个地方|哪儿|什么地方|在哪",
    "colour": "什么颜色|啥颜色|什么色|哪种颜色|什么色儿",
    "name": "什么|啥|什么名字|哪个|啥名",
    "length": "多久|多长时间|几分钟|多少分钟|几个小时",
}
VERBS = {
    "birthday": (
        "X的生日是在V|X生于V|X是V出生的|X在V过生日|X过生日的日子是V|X的生日是V|X的生日在V|X生日V|X生日是V|X生日在V",
        "X生日是哪天|X什么时候过生日|X是哪天出生的|X生日几号|X几月几号过生日|X生日是哪一天|X的生日是什么时候",
    ),
    "date": (
        "X安排在V|X定在V|X是V那天|X将在V举行|X是V举办的|X是V开幕的|X的日子是V|X在V举办",
        "X几号举行|X几号办|X是哪天|X是几月几号|X在哪天举行|X哪天举行|X定在哪天",
    ),
    "time": (
        "X从V开始|X定在V开始|X在V开场|X是V开场的|X是V开始|X改到V开场|X要V开始",
        "X几点开始|X几点钟开场|X是几点开始的|X几点入场|X几点开幕",
    ),
    "price": (
        "X卖V|X的价钱是V|X要V|X标价V|X定价V|X一件V|X只要V",
        "X多少钱|X卖多少|X要多少块|X什么价格|X到底多少钱|X值多少钱|X现在卖什么价",
    ),
    "venue": (
        "X在V举行|X会在V举办|X的会场在V|X在V开|X安排在V举办|X的地点在V",
        "X在哪举办|X在什么地方举行|X到底在哪儿办|X在哪开|X的会场在哪儿|X在哪个场地",
    ),
    "colour": (
        "X是V的|X的颜色是V|X原来的颜色是V|X是V|X看起来是V",
        "X是什么颜色|X是啥色|X是什么色的|X什么颜色来着|X是哪种颜色",
    ),
    "name": (
        "X叫V|X的名字叫V|X的全名是V|X叫做V|X取名叫V|X的名称为V",
        "X叫什么|X叫什么名字|X叫啥|X的名字是什么|X名字叫啥|X是怎么称呼的",
    ),
    "length": (
        "X持续了V|X总共V|X总长度为V|X要花V|X一共要V|X需要V|X长达V",
        "X要多久|X持续多久|X有多长时间|X总共多长|X要花多少时间",
    ),
}
FOLLOW = {
    "ask": "现在能确定了吗|所以到底是什么|所以能确认了没|那你知道吗|这件事已经定下来了吗|能算确定了吗|那最后定下来的是哪一个|你能肯定吗|那现在呢，确定了吗|那真实情况是什么|那这事确认过了吗|到底确定没有|能得出结论了吗|到底有没有定论|原来是怎么定的|所以确切答案是什么",
    "basis": "你凭什么判定的|能确定吗，依据是什么|这个说法靠得住吗|能不能确认，为什么|依据呢|你为什么说还不能确定|你是依据哪些信息说的|说下你的依据|这里什么算事实，什么是猜测|这是我讲的事实还是推测|我有明确说过吗|这话是我确定过的还是你猜的|哪些是事实，哪些是推断|我提到的只是设想吗|能说说还缺哪些信息吗|缺的是什么信息|能确定这点吗，说下理由",
    "assumed": "我之前假定的是什么|按刚才的假设呢|刚才那个假设是什么|只问假设中的那个|说的是哪个假设|之前猜的是哪个|那个猜测的内容是什么|假定的那一个呢|按设想怎么说的",
    "source": "那个说法是哪位提出来的|之前是谁说的|是谁这么说的|说这个的人是谁|是谁把消息带来的|传来的说法出自谁|这个消息是谁告诉我的|这消息是谁说的|这个说法是谁讲的",
    "withdraw": "我撤回上个说法|这条消息不算数了|前面说的作废吧|我刚才弄错了，现在还不清楚|前面那条不对，先算未知|别认刚才那条了，撤销|上一条还没核实，撤回|刚刚那个作废了|上一句我收回",
}
VALUE_ONLY = {
    "verified": "刚核实过了，就是V|确认是V|查证后是V|已经确定为V|核实的是V|这下确认了，是V",
    "conditional": "先假定是V|当成V吧，还没定|打个比方，是V|如果是V的话就好办了|先假设是V|暂且按V来设想",
    "guess": "也许是V|可能是V，还没定|瞎猜的话是V|我猜是V|没准是V|我看大概是V吧",
    "corrected": "不对，更正为V|刚才说错了，正确的是V|我记错了，应该是V|改成V了|刚才错了，其实是V|更正一下，是V",
    "deny": "并不是V|不是V啊|不对，V是错的|V这种说法已经被否定|肯定不是V|排除V了",
    "test": "真的是V吗|是V吗|那是V对不对|你能确认是V吗|确定是V了没|是V来着吗",
}


def pick(r, values):
    return r.choice(values.split("|"))


def item(r, rel):
    return r.choice(
        PEOPLE
        if rel == "birthday"
        else THINGS
        if rel in ("price", "colour")
        else PETS
        if rel == "name"
        else ACTIVITIES
    )


def literal(r, rel):
    amount = r.randint(1, 28)
    if rel in ("date", "birthday"):
        mm = str(r.randint(1, 12))
        return pick(
            r,
            f"{mm}月{amount}日|{amount}号|{mm}月{amount}号|{amount}日|五月初三|腊月初二|十一月七号|八月二十一日|十月三日|四月十二号|三月五号|明年{mm}月{amount}号|下个月{amount}日",
        )
    if rel == "time":
        return (
            pick(r, "下午|早上|晚上|上午|")
            + str(r.randint(1, 11))
            + pick(r, "点|点半|点钟|点一刻|点十分")
        )
    if rel == "price":
        return str(r.randint(3, 968)) + pick(r, "元|元钱|块|块钱|.50元|.8元")
    if rel == "length":
        return str(r.randint(1, 84)) + pick(r, "分钟|个小时|小时|秒|分半")
    if rel == "name":
        return r.choice(
            PEOPLE + ["金豆", "短笛", "灯火", "松涛", "浅麦", "百合", "小馒头", "白鲸", "小橘", "风车"]
        )
    return r.choice(COLOURS if rel == "colour" else PLACES)


@dataclass(frozen=True)
class Lesson:
    text: str
    event: Claim
    offsets: tuple

    def target(self):
        e = self.event
        return (
            ACTIONS.index(e.action),
            RELATIONS.index(e.relation),
            PERSON.index(e.person),
            self.offsets,
        )


def render(s, action="skip", relation="implicit", person="implicit", subject="", value="", speaker=""):
    replace = {"X": subject, "V": value, "P": speaker}
    chars = []
    positions = {"X": (0, 0), "V": (0, 0), "P": (0, 0)}
    spans = {}
    for c in s:
        if action != "skip" and c in replace:
            if positions[c] != (0, 0) or not replace[c]:
                raise ValueError((c, s, replace))
            start = len(chars) + 1
            chars.extend(replace[c])
            if c == "X" and person != "individual":
                continue
            positions[c] = (start, len(chars))
            spans[c] = replace[c]
        else:
            chars.append(c)
    who = person if "X" in s else "implicit"
    return Lesson(
        "".join(chars),
        Claim(action, relation, who, *(spans.get(k, "") for k in "XVP")),
        sum(positions.values(), ()),
    )


def unrelated(r):
    from .sprout_wide import sample as other

    if r.random() < 0.34:
        return other(r)[0]
    if r.random() < 0.6:
        topic = r.choice(PEOPLE + THINGS + ACTIVITIES)
        s = pick(
            r,
            "你认识X吗|我想问下X|X说自己很害怕|X听说你能帮忙|我不想去X|你知道我最喜欢的X吗|X是谁|你喜欢X吗|你扮演X|让X给我转告一句话|我打算买X，有什么建议吗|X放在书包里|X刚从公司回来|要是X也喜欢我就好了|我能不能带X回家|我想办X|我对X没什么信心|我买了三张X，又买了四张|X停了，我有点沮丧|我想学X，能不能教我|X想让我教他学画画|X托我给你捎句话|你能跟我说说X的故事吗",
        )
        return s.replace("X", topic) + pick(r, "|？|。|啊")
    q = pick(
        r,
        "你爱我吗|你是谁|你在想什么呀|一加一等于几|我很紧张|我的生日会怎么办|我过生日应该送什么礼物|我想画一幅画|想不起来了|你刚才怎么说的|能换个表达吗|你说什么|为什么这么说|他说的话呢|先不要回答|你刚才在发呆吗|你会像人一样思考吗|你能听懂吗|我想聊聊天|今天我生日，想请你写段话|今天很高兴|我记得那天吃的是面条|为什么喜欢我|我改主意了|我想知道你现在在哪里|你什么时候说过这话|明天什么天气|昨天中午吃了啥|我昨天在学校待了两小时|我有六个苹果|为什么你觉得我紧张|假如我是一颗小树|我能把这件事告诉你吗|你在想些什么|我想开个书店，怎么弄|你最喜欢什么颜色|我要去开会了|你怎么知道的|我想听听你的理由|那要不你试试|能不能再讲具体点|他说的什么意思|不要改写|重复我的话|我不记得昨天吃了什么",
    )
    return pick(r, "|那|请问|等一下，|好吧，|我说，|") + q + pick(r, "|。|呢|啊|？")


def sample(r):
    if r.random() < 0.24:
        return render(unrelated(r))
    rel = r.choice(RELATIONS[1:] + ("birthday", "date", "birthday", "venue"))
    action = r.choice(
        ACTIONS[1:]
        + (
            "ask",
            "ask",
            "conditional",
            "verified",
            "missing",
            "statement",
            "basis",
            "report",
            "test",
            "corrected",
        )
    )
    value = literal(r, rel)
    end = pick(r, "|。|呀|嘛|呢|吧|！||")
    if action in ("ask", "test", "source", "assumed", "basis"):
        end = pick(r, "|？|?|吗？|呢|呀|啊？|呢？|？")
    if action in FOLLOW and r.random() < 0.45:
        return render(pick(r, FOLLOW[action]) + end, action)
    if action in VALUE_ONLY and r.random() < 0.15:
        return render(pick(r, VALUE_ONLY[action]) + end, action, value=value)
    x = item(r, rel)
    person = "individual"
    if rel in ("birthday", "name") and r.random() < 0.22:
        person = r.choice(("user", "user", "agent"))
        x = "我" if person == "user" else "你"
    if r.random() < 0.11:
        x = ""
        person = "implicit"
    pre = pick(r, "|嗯，|我说，|还有，|对了，|刚刚，|说回之前的事，|那||顺便问问，|说起来，||")
    speaker = r.choice([p for p in PEOPLE if p != x])
    label = pick(r, LABEL[rel])
    first = ("X" + pick(r, "的|的||的")) if x else ""
    if x and r.random() < 0.13:
        pre += pick(r, "关于X，|说起X，|提到X，|说回X，|换到X这件事，")
        first = ""
    subject = first + label
    stmt = subject + pick(r, "是|为|是|就定在|确实是|在|定为|就是|") + "V"
    query = subject + pick(r, "是|到底是|究竟是|到底在|在|") + pick(r, ASK[rel])
    if first and r.random() < 0.51:
        stmt = pick(r, VERBS[rel][0])
        query = pick(r, VERBS[rel][1])
    if action == "ask":
        pattern = pick(
            r,
            "Q|能告诉我Q|根据前面说的，Q|你知道Q|你还记得Q|我们知道Q吗|那么Q|所以Q|现在Q|究竟Q|再问一遍，Q|之前说过Q吗|我忘了，Q|我想查一下，Q|能确定L了吗|有确切的L吗|L能肯定了吗|现在可以确定L吗|我们知道L了吗|到目前为止，L确定了没有",
        )
    elif action == "basis":
        pattern = pick(
            r,
            "Q，有什么依据|现在能确定L吗，理由呢|现在能不能确认L，为什么|L这事还缺什么|为什么还不能确定L|L的根据是什么|怎么判断L的|L是我告诉你的还是猜的|你说的L是已知信息吗|Q，说说依据|L是事实还是假设|说说L怎么核实|你为什么这么判断L|关于L我们知道什么，还缺什么",
        )
    elif action == "source":
        pattern = pick(
            r,
            "L这件事是谁说的|当初谁提到L了|关于L的说法从哪来的|L的消息是谁说的|是谁告诉我L的|谁提过L|之前有谁说起了L",
        )
    elif action == "assumed":
        pattern = pick(
            r,
            "按假设，Q|之前我假定Q|假设里的Q|只说我猜的，Q|先前猜测的Q|我之前设想的Q|我刚才假设的L是什么|在假设里，Q",
        )
    elif action == "statement":
        pattern = pick(
            r,
            "S|S|S|我记得S|我告诉你，S|记一下，S|跟你说件事，S|S，记住了吗|顺便说下，S|你记着，S|记住S|今天提过，S",
        )
    elif action == "verified":
        pattern = pick(
            r,
            "我查过了，S|核实了，S|已经确认S|最后查明，S|真的核对过了，S|我刚确定了，S|查了一下，S|最新通知确认，S|S，已经核实|我现在可以肯定，S|S，这次确认无误|看过记录了，S|S，有登记记录为证|经过核实，S|证实了，S|确认一下，S",
        )
    elif action == "corrected":
        pattern = pick(
            r,
            "我记错了，其实S|更正一下，S|刚才说错了，S|以这次为准，S|S，前面那次说错了|弄错了，S才对|不是那样，S|我得改一下，S|勘误，S|别按以前说的，S|L改成V了|L应该改为V|L更新为V",
        )
    elif action == "conditional":
        pattern = pick(
            r,
            "要是S，我们就一起去|假设S，其他条件不变|如果S，就先准备礼物|假如S，那我们第二天出发|假定S|先按S来考虑|倘若S，这样就行得通|比方说，S|假如说S，就定蛋糕|先假想一下，S|不妨设S|S，这只是假设|要是S就好了|如果说S，那该怎么办|我只是举例，S|姑且假设S|先把L假定为V",
        )
        if r.random() < 0.48:
            pattern += pick(
                r,
                "。还没有定|。注意，这只是设想|，这只是假定|。我没确认过|，先别当真的|。这只是举例|，这是个假设|，先这么假设|。暂时不能当事实",
            )
    elif action == "report":
        pattern = pick(
            r,
            "P说S|P告诉我，S|刚刚听P讲，S|我只听P说过S|据P所说，S|P觉得S|P转述说S|P发消息说，S|P提过S|P声称S|P听说S|P在群里说，S|P说「S」|P说过“S”|我听说S|听别人讲S|有人说S|听说S，没核实|据说S",
        )
        if r.random() < 0.38:
            pattern += pick(
                r, "，还没证实|，真假我不知道|，不确定对不对|，这只是听来的|。我没核实过|，还不确定"
            )
    elif action == "guess":
        pattern = pick(
            r,
            "可能S|我猜S|也许S|没准S|不大确定，S吧|如果让我猜，S|我估计S|我觉得S，不过我也不确定|十有八九，S|只是猜猜，S|我印象里S，记不准了|L可能是V|L估计在V|L大概是V|L好像是V|L也许是V|L或许是V",
        )
    elif action == "test":
        pattern = pick(
            r,
            "S吗|真的S吗|S对吗|是不是S|S，是这样吗|你能确认S吗|S这事确定了吗|帮我确认一下，S吗|L是V对不对|L是不是V|L真是V吗|L是V还是我记错了",
        )
    elif action == "deny":
        pattern = pick(
            r,
            "L并不是V|L不是V|L不在V|S这事不对|S的说法被否定了|传言S，其实不对|V这个L是错的|L可以排除V了|别再说S，这个说法是错的",
        )
    elif action == "withdraw":
        pattern = pick(
            r,
            "前面说的L不算了|我撤回关于L的说法|L的消息作废了|L弄错了，撤销之前的记录|我收回之前说的L|我把L说错了，先记作未知|L之前报错了，还得再问问|撤回上次说过的L",
        )
    elif action == "missing":
        pattern = pick(
            r,
            "我没说过L。Q|我还没告诉你L，能知道吗|我以前没提过L|L我没讲过吧|我不知道L|我从没说过L，你知道吗|L我没有提过|我没告诉过你L，你知道吗|L还没定|我没有透露L，你能说出来吗|我没提过L。你能确定吗|还没说L，Q|L至今未知|之前完全没谈过L",
        )
        if pattern.count("L") + pattern.count("Q") > 1:
            # Annotate one occurrence, leaving a second reference in the surface.
            query = query.replace("X", x)
    else:
        raise ValueError(action)
    text = pre + pattern.replace("L", subject).replace("S", stmt).replace("Q", query) + end
    return render(text, action, rel, person, x, value, speaker)


def generate(seed, n):
    r = Random(seed)
    return [sample(r) for _ in range(n)]
