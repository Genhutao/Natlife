"""Compositional event lessons. Only the generator sees tags or absolute offsets.

A fact may be repeated as a counterfactual, second-hand remark, fictional
scene, question or future wish. In those scopes it must not write an episode.
"""

import re

from .occasion_model import ASK, DAYS, MODES, WORDS
from .spoken_fit import VOCAB
from .timeline import symbols

PART = (
    ("",),
    tuple("早上 清早 早晨 上午 晨起 一早 早饭时 早饭 早餐 早些时候 清晨".split()),
    tuple("中午 午间 午饭 午餐 晌午 正午 中饭 午饭时 午休那会 中午饭 午休".split()),
    tuple("下午 午后 下午茶时 下午那阵 放学后".split()),
    tuple("晚上 傍晚 晚上 晚饭 晚餐 晚饭时 黄昏 下班后 晚些时候".split()),
    tuple("深夜 半夜 夜里 凌晨 午夜 夜宵时 宵夜".split()),
)
SKY = (
    ("",),
    tuple(
        "下雨 下过雨 下着雨 正好下雨 在下小雨 暴雨 细雨蒙蒙 下了场雨 下起雨 雨天 有雨 雨很大 外面在下雨 雨下个不停 下大雨 下小雨 下雨了 外面飘着雨".split()
    ),
    tuple("下了雪 飘雪 飘着雪 下雪 下着雪 雪天 大雪 下大雪 外头有雪 下雪了".split()),
    tuple("大晴天 天晴 晴天 放晴 阳光很好 阳光明媚 天气晴朗 太阳很大 出太阳 天气很好".split()),
    tuple("刮大风 风大 刮风 风很大 大风 刮着风 起风了 一直刮风 凉风习习".split()),
    tuple("阴天 多云 天阴 阴沉沉的 阴着天 阴云密布 天阴了".split()),
    tuple("有雾 雾天 起雾 雾很大 大雾 弥漫着大雾 外面全是雾".split()),
    tuple("天气很热 很热 热得很 热死了 酷热 天气炎热 大热天 天热".split()),
    tuple("天气很冷 特别冷 好冷 很冷 天冷 天寒地冻 天气好冷 天气寒冷".split()),
)
QUESTIONS = {
    "food": "我吃了什么|我吃的是啥|吃的啥|我吃的什么东西|我吃了啥东西|我点了什么|我吃的是哪道菜|我当时点的啥|我当时吃了个啥|吃的什么|我的饭是什么|我吃的啥来着|桌上吃的是啥|我那会儿吃过什么|我到底吃了点什么|吃啥了|吃过什么来着|我吃的是什么|我都吃啥了|我那顿吃了什么|吃的是啥饭|我选了什么吃的|我那次吃了什么东西|我点的什么菜|我吃了哪样东西",
    "place": "我在哪儿|我们去哪儿了|在什么地方|我在哪里|我们当时在哪|我们去的是哪儿|地点是哪|我去了哪家店|我在啥地方|我当时人在哪|我去哪里了|我去的地方叫什么|我在哪吃的|我在哪儿吃的|我们去的哪家店|是哪儿来着|是去的哪家|当时在哪里见面来着|去的什么地方",
    "person": "我跟谁一起|我跟谁去的|我和谁一起去的|陪我的人是谁|我那天和谁一起|我碰见谁了|我旁边是谁|谁也在|我身边还有谁|我见的是谁|我和谁一块儿|我跟哪个朋友在一起|我是跟谁吃的|和我一起的那个人叫什么|同行的是谁|谁陪我去的|当时我和谁|我同谁去的",
    "activity": "我做了什么|我干嘛去了|我当时在做啥|我们做什么了|我忙的什么|我参加了什么活动|我都干了啥|那阵儿我干嘛呢|我们玩了什么|我那会儿在干什么|我做了点啥|我干了件什么事|我是去干嘛的|我做什么来着|我做了些什么",
    "feeling": "我心情如何|我当时心情怎么样|我是什么心情|我感觉怎么样|我那会情绪怎么样|我说我怎么了|我当时什么感受|我是什么感受|我是啥心情|我那阵子感觉如何|我当时的情绪是什么|我心情咋样",
    "day": "是哪天|那是哪一天|几天前|距今多久|在多少天之前|我是哪天去的|我哪天去的|那是昨天还是前天|这是哪天的事|是哪天来着|那事过去多少天了|哪一天发生的",
    "period": "是什么时候的事|在一天里的什么时候|是早上还是晚上|是吃的哪一顿|当时是什么时段|是当天什么时候|我是什么时候去的|是午饭还是晚饭|是哪顿饭|是哪个时间段",
    "weather": "当时天气怎么样|天儿怎么样|天气如何|是什么天气|天气是什么样的|那次的天气怎样|天气咋样|那会儿天气怎么样|那天的天气如何",
}
HABITS = {
    "food": "我通常吃啥|我一般会吃什么|我常吃什么|我吃什么比较多|我经常点什么|我平常吃的什么|我最常选的菜是啥|我老是吃什么",
    "place": "我常去哪|我一般去哪里|我经常去哪儿|我平时常在哪|哪家我去得最多|我总去哪家",
    "person": "我常跟谁去|我平常是和谁|我一般都和谁一块儿|我通常约谁|我跟谁一起的次数最多",
    "activity": "我通常在做什么|我经常做什么|我一般都做些什么|我常干什么|我最常做什么",
    "feeling": "我通常是什么心情|我的心情一般怎么样|我常常什么感受|我一般感觉如何",
}
PREFIX = "|||||跟你说个事，|对了，|说起来，|哦，|唉，|嗨，|你听我说，|嗯，|顺便说下，|说到这个，|话说|对啦|刚刚想起来，|我告诉你，|记一下，|我记得|"
RECALL = "|||||还记得|你记得|你能想起来|想一想|说说看，|猜猜|记不记得|帮我回忆一下，|考考你，|我忘了，|你还想得起|你再想想，|你能告诉我|我考你一个，|我之前有没有说过|你知道|回想下，|问你个事，"
EXTRAS = {
    "person": "阿棠 木木 魏晴 柳声 小鱼 小伍 马骏 阿正 星晨 小川 孔宁 雯姐 陶林 宁遥 贺斌 郁佳 七七 方圆 梁洋 李明杰 吴大爷 老周 表哥 我妈 闺蜜 同桌 妈妈 姐姐 爷爷 小学同学 我爸 同事 朋友 同学 老板 室友 小许老师 小王同学",
    "place": "老街 小院 会所 湖边 南门 码头 火车站 海边 超市 新开的面馆 巷口的小店 城南的茶馆 店里 学校门口 餐馆 山顶 咖啡厅 江边 桥下 屋顶 机场 路口 街边 夜市 公交站 公司楼下 河边 北市 老城 观景台 操场边 小卖部 面包店 图书馆对面 美食街 车站旁 新华市场 东郊 商场 附近的小摊 阿姨家",
    "food": "奶油面 小鸡炖蘑菇 溏心蛋 炒年糕 肉末茄子 粉丝 花卷 鸡排 甜品 小馄饨 卤肉饭 鸡蛋糕 炸酱面 番茄炒蛋 牛肉米线 卤煮 糯米糍 芋泥包 烧麦 煎饺 土豆炖牛肉 奶茶 麻辣烫 小笼包 拌饭 生煎 牛肉粉 青团 猪排饭 热干面 鱼香肉丝 番茄牛腩 咖喱鸡 凉皮 两个包子",
    "activity": "逛街 骑自行车 晒被子 看展览 读小说 看电影 看演出 徒步 钓鱼 折纸 吃饭 开会 练习书法 喝茶 摆摊 聊天 讨论方案 买礼物 出差 跑马拉松 打羽毛球 闲逛 追剧 去看展 散步 睡觉 练瑜伽 学做面包 拍照 买书 赶车 看球 去医院 做作业 画水彩 参加比赛 修电脑",
    "feeling": "开心 高兴 愉快 焦虑 舒服 平静 伤心 放松 失望 不高兴 兴奋 疲劳 压抑 烦躁 轻松 紧张 委屈 幸福 温暖 难过 安心 满足 感动 焦虑不安 说不出的难过 感慨 心酸",
}
BANK = {
    k: tuple(dict.fromkeys((*VOCAB[h], *EXTRAS[k].split()))) for k, h in zip(WORDS, "ALPJN", strict=True)
}
TAG = re.compile(r"<(\w+)>([^<>]+)</>")
NUMS = "零一二三四五六七八九"


def numeral(v):
    if v < 10:
        return NUMS[v]
    return (NUMS[v // 10] if v >= 20 else "") + "十" + (NUMS[v % 10] if v % 10 else "")


def pick(r, options):
    return r.choice(options.split("|"))


def clock(r, day, period):
    if day < 0:
        when = ""
    elif day == 0 or (day < 4 and r.random() < 0.88):
        when = pick(r, ("今天|今天|今儿|今日", "昨天|昨天|昨日|昨儿|昨儿个", "前天|前日", "大前天")[day])
    else:
        when = (str(day) if r.random() < 0.57 else numeral(day)) + pick(r, "天前|天前|天以前|天之前")
    slot = r.choice(PART[period])
    if day in (0, 1, 2) and period in (1, 4) and r.random() < 0.24:
        return "今昨前"[day] + {1: "早", 4: "晚"}[period]
    return when + slot


def draw(r, kind):
    part = r.choice(BANK[kind])
    if kind == "person" and r.random() < 0.35:
        part = pick(
            r,
            "小|阿|老|张|叶|李|赵|曾|吴|明|曹|乔|梁|俞|胡|苏|白|陈|郝|宋|安|沈|于|魏|陆|林|付|钟|郑|杜",
        ) + "".join(
            r.choices(
                "海安晓杰梁飞初绮铃宁宣正心光乔敏怡琪露月禾浠程依乐涵力紫浩晨枫莹云城粤静小乐昕海木",
                k=r.choice((1, 1, 2)),
            )
        )
    if kind == "place" and r.random() < 0.35:
        part = pick(
            r,
            "南山|滨海|老城|东桥|银杏|云朵|北湖|沙洲|龙泉|枫叶|绿岛|柳树|花溪|清江|老街|海滨|红枫|银沙|医院|公园|街角|老家|学校|广场|河边|林间|公司|车站|东门|学院|钱塘|河畔|隔壁|山下|鼓楼|竹林|路边|桥头",
        ) + pick(
            r,
            "茶室|餐厅|商场|面馆|公园|广场|咖啡馆|小馆|路|餐馆|旁边|对面|湖|市场|菜场|车站|电影院|中心|社区|街|书店|车库|博物馆|食堂|巷",
        )
    if kind == "food" and r.random() < 0.36:
        part = pick(
            r,
            "牛肉|猪肉|葱花|鸡丝|清汤|香辣|香菇|土豆|甜玉米|酱香|排骨|番茄|肉丝|鸡蛋|鸡肉|烧肉|牛腩|菌菇|鲜虾|什锦|酸菜|海鲜|辣椒|豆干|鱼丸|肥肠|干拌|麻酱|豆腐|卤肉|蛋黄|南瓜|豌豆|黄豆",
        ) + pick(
            r,
            "面|炒饭|粉|米线|米粉|馅饼|拌饭|饭|卷|汤|饺子|饼|粥|包子|馄饨|粉丝汤|水饺|河粉|炒面|拉面|盖饭|锅贴|烩饭|汤面|蛋饼|包",
        )
    return f"<{kind}>{part}</>"


def tagged(s, mode="ignore", target="none", day=-1, period=0, weather=0):
    out = ""
    at = 0
    coords = [[0, 0] for _ in WORDS]
    for m in TAG.finditer(s):
        out += s[at : m.start()]
        first = 1 + len(list(symbols(out)))
        out += m[2]
        coords[WORDS.index(m[1])] = [first, len(list(symbols(out)))]
        at = m.end()
    out += s[at:]
    if not out or len(out) > 94 or len(list(symbols(out))) > 94:
        raise ValueError("invalid example length")
    return (
        out,
        (MODES.index(mode), ASK.index(target), DAYS.index(day), period, weather),
        tuple(pos for ab in coords for pos in ab),
    )


EVENT = {
    "person": "和{}|跟{}|陪{}|还有{}一起|同{}|约了{}|见到了{}|和{}一起|跟{}一起|碰到了{}|跟{}一块儿|跟{}在一块|我是跟{}去的|同行的是{}|当时{}也在|碰上了{}|{}陪我|跟{}碰面",
    "place": "在{}|在{}|去了{}|在{}那边|到了{}|是在{}|就在{}|去{}|跑到{}|路过{}|地点是{}|去的是{}|那地方叫{}|从{}出来",
    "food": "吃{}|吃了{}|吃的是{}|吃过{}|吃了份{}|吃的{}|吃了碗{}|点了{}|点的是{}|吃的东西是{}|要了一份{}|尝了{}|最后点了{}|还吃了{}|吃了点{}|吃了个{}|吃的是一份{}|吃了些{}|就吃了{}|那顿是{}",
    "activity": "在{}|去{}|去{}了|去{}来着|参加了{}|一直在{}|出门{}|忙着{}|一起{}|后来去{}|还去{}|专门去{}|正好在{}|活动是{}|做的事是{}|我们去{}|当时在{}",
    "feeling": "心情很{}|我觉得{}|感到{}|心里很{}|让我很{}|真的很{}|我当时好{}|我有些{}|我挺{}的|那时我{}极了|感觉有点{}|当时的感受是{}|我特别{}|我好{}啊|心情{}",
}
CUE = {
    "person": "我和{}|我跟{}|我同{}|碰到{}|和{}一块|我跟{}一起|见到{}|和{}见面|和{}一起|{}陪我|有{}在|我陪{}|我约{}|跟{}|和{}",
    "place": "在{}|去{}|路过{}|到了{}|跑去{}|我在{}|到{}|去过{}|在{}那边|我去{}|我到{}",
    "food": "吃{}|我吃{}|我吃的{}|我点了{}|吃了{}|点{}|吃过{}|我吃过{}|吃的是{}|我点{}",
    "activity": "去{}|我{}|我去{}|在{}|我在{}|忙着{}|去参加{}|一起{}|我去{}的时候",
    "feeling": "我心情很{}|我特别{}|我感到{}|我觉得很{}|我有点{}|心情{}|我很{}|感觉{}",
}
OFF = "你吃过{}吗|我打算明天吃{}|给我推荐点吃的|我不想和{}去吃饭|原来你喜欢吃{}呀|我以前没吃过{}|我不喜欢{}|你喜欢吃什么呀|你爱吃什么|我爱吃{}|我最爱吃{}|别吃{}|我想吃{}了|我就是好奇{}好吃不|中午吃什么好|我该吃点啥|我还没吃饭|明天中午吃什么|今天中午打算吃啥|下雨天你喜欢干什么|你现在是在{}吗|室友昨天吃的是{}|听说他在{}|你看外面下雨了|想去{}，怎么去|去{}怎么走|我之前说错话了吗|我们可以在{}见面吗|知道我最喜欢吃什么吗|你觉得我今天心情怎么样|今天有点不开心|昨天我很委屈|我只想找人聊会儿|我今天有点难过|你能做我的伙伴吗|今天是星期几|你会记得我吗|我喜欢你呀|可不可以扮演{}|你会做饭吗|你听见了吗|我是什么人|你好喵|我刚说了什么|那是谁的东西|我不记得了|你知道原因吗|{}放哪儿了|你说的啥|没有这回事|我没说过|不是的|你再想想|想想别的方向|我想知道|能说更清楚点吗|给个主意|你还记得上次吗|我喜欢在{}散步|我特别喜欢{}|我很喜欢看书|我经常去公园|我常常在家吃饭|能不能直接告诉我|我刚把{}放在桌子上|今天真是糟透了|谢谢你关心|别给建议了|我不想去{}|是我想多了吗|陪我聊聊吧|{}放在柜子里|昨天的事我不想提|早安|我在哪里可以找到{}|这里的天气怎么样|刚才你说的是哪个|能不能再说一次|只回答是或否|如果明天突然下雨呢|昨天发给你的那份文件呢|我没有啊|为什么这么说|我叫什么|你爱我吗|你擅长什么|我跟朋友闹矛盾了|你怎么知道我心情不好|我给{}发了消息|桌上的{}被谁拿走啦|我现在要做些什么|{}去哪里了|吃饭没|你真是个吃货|怎么做{}|我把{}放在{}|{}的做法|我需要准备什么|写一个你和{}的故事|我刚说的第一件事是什么|你当时什么感受|好了吗|我今天有事|我好想出去玩|你吃了什么|你昨天干了什么|你喜欢干什么|我平常喜欢啥|我昨天什么都没吃|昨天没去{}|我爱吃什么|你还记得我喜欢吃什么吗|我爱做什么|你昨天吃过饭吗|你最喜欢吃什么|你今天怎么样"
CLARIFY = "补充个线索，|给你个提示，|还有个提示，|想起来了，|我是说|我指的是|是说|我问的是|我说的是|提示一下，|再想想，|换个线索，|记得是|提醒你一句，|再给你个线索，|再给你个提示，|再提示下，|有一点我记得，|应该是|就那个，|是"
REL = "那回|那天|那一次|的那次|的时候|那会儿|那阵子|那一回|的那天|的那回|那次|那顿|的那顿饭|时"
REPAIR = "刚才说错了，|更正一下，|搞错了，|我记错了，|不对，|说反了，|纠正一下，|我说错了，|那天其实|等等，实际是|准确地说，|刚才记岔了，|应该改成|等下我记错了，|更正，"
MORE = "对了，那次|那时候|当时|说的还是那次，|那一回|还有啊，那次|同一天的那顿饭，|那天还|补充一下当时的情况，|也是那一次，|就在那时，|那顿饭|对了，那天|那一顿|吃那顿饭的时候|还是说刚刚那次，"
STOP = "|。|。|！|哦|啊|。|来着|呢|呀|。|。|啦|嘛"


def grounded(r, mode):
    food = draw(r, "food")
    place = draw(r, "place")
    person = draw(r, "person")
    feeling = draw(r, "feeling")
    activity = draw(r, "activity")
    day = r.choice((-1, -1, -1, 0, 0, 1, 1, 1, 2, 2, 3, r.randrange(4, 32)))
    period = r.choice((0, 0, 1, 2, 2, 2, 3, 4, 4, 5))
    t = clock(r, day, period)
    w = 0 if r.random() < 0.65 else r.randrange(1, 9)
    weather = r.choice(SKY[w])
    if mode == "ignore":
        return tagged(
            pick(
                r,
                f"我没吃{food}|{person}说他在{place}吃了{food}|我一直想去{place}吃{food}|要不一起去{place}{activity}？|我如果去{place}，你想让我带什么？|明天我要和{person}一起{activity}。|{person}自己点了一份{food}。|{person}刚才跑去{place}吃了{food}。|{person}和我说他感觉很{feeling}。|我不想吃{food}了。|你想吃点{food}吗？|{person}昨天去{place}了，我没去。|我想学做{food}|我没去{place}，还没吃饭|我好想{activity}，就是没空|你还记不记得你在{place}吃了什么？|想吃东西吗？|我心情有点{feeling}，想听你说会儿话|你喜欢{food}还是{activity}？|我喜欢{activity}，怎么入门？|给我讲个在{place}的故事|我经常吃{food}，你呢？|现在去{place}怎么样|你喜欢吃{food}吗|不要记住我刚刚说的事|{person}的{food}太辣了|我还没和{person}吃过饭|如果昨天我吃了{food}，我现在就不会饿了",
            )
            .replace("</>", "")
            .replace("<person>", "")
            .replace("<food>", "")
            .replace("<feeling>", "")
            .replace("<activity>", "")
            .replace("<place>", "")
        )
    if mode == "record":
        head = pick(r, "|||对了，|我得告诉你，|跟你分享一下，|顺带说一句，|刚想起来，|跟你说一声，")
        first = pick(r, "我|我|我|")
        t = first + t if r.random() < 0.43 else t + first
        base = pick(
            r,
            f"跟{person}在{place}吃了{food}|和{person}一起在{place}点了一份{food}|跟{person}去了{place}，吃的是{food}|在{place}吃了碗{food}，是和{person}一起去的|在{place}和{person}吃了{food}|和{person}吃的{food}，地点是{place}|和{person}去{place}，点了份{food}吃|跟{person}吃了{food}|和{person}一块儿吃了{food}|吃了{food}|吃的{food}|吃的是{food}|吃了份{food}|在{place}吃了{food}|去{place}吃{food}了|跟{person}去{place}{activity}了|去{place}了，和{person}一起|跑到{place}去{activity}|跟{person}一起{activity}|在{place}{activity}|在{place}碰到了{person}|和{person}在{place}见了面|在{place}和{person}一起{activity}，还吃了{food}",
        )
        if weather:
            base += pick(r, f"，当时{weather}|，{weather}|，那会儿{weather}|。记得当时{weather}")
        if r.random() < 0.3:
            base += pick(
                r, f"，感觉很{feeling}|，心情特别{feeling}|，那天我挺{feeling}的|。我那时觉得很{feeling}"
            )
        return tagged(head + t + base + pick(r, "|。|。|！|来着。"), mode, "none", day, period, w)
    if mode in ("amend", "append"):
        change = mode == "amend"
        when = pick(r, REPAIR if change else MORE)
        piece = pick(
            r,
            f"吃的是{food}|我们吃了{food}|我点了{food}|是在{place}吃的|我去的是{place}|是和{person}一起的|还有{person}在|{person}也在场|我当时很{feeling}|去做的事是{activity}|是去{activity}了|跟我一起的是{person}|当时还吃了{food}|那天是在{place}|我是在{place}遇见{person}的|当时我和{person}在{place}|还去了{place}，吃了{food}",
        )
        if weather and r.random() < 0.55:
            return tagged(when + weather + pick(r, "。|呢|呀|"), mode, "none", -1, 0, w)
        return tagged(when + piece + pick(r, STOP), mode)
    if mode == "habit":
        day = -1
        t = clock(r, day, period)
        w = 0
        weather = ""
    ask = mode != "narrow"
    target = (
        r.choice(("food", "food", "food", "food", "person", "feeling", "place", "activity"))
        if ask
        else "none"
    )
    stems = [t + weather]
    if target != "person":
        stems += [t + weather + "和" + person + "一起", t + weather + "跟" + person]
    if target != "place":
        stems += [t + weather + "在" + place, t + weather + "去" + place]
    if target not in ("place", "person"):
        stems += [
            t + weather + "跟" + person + "在" + place,
            t + weather + "和" + person + "一起去" + place,
        ]
    if target != "food":
        stems += [t + weather + "吃" + food, t + weather + "点" + food]
    cue = r.choice(stems)
    if not ask:
        if not cue:
            cue = "和" + person
        return tagged(
            pick(r, "|||我说的是|我指的是|说的是|就是|是|我想问的是")
            + cue
            + pick(r, "的那次|的那一顿|的那天|的那回|那次|那回|那一顿|的那一次")
            + pick(r, STOP),
            mode,
            "none",
            day,
            period,
            w,
        )
    tail = pick(r, "的那天|那次|的那回|那一顿|的那次|的时候|那天|") if cue and cue != t else ""
    main = pick(r, HABITS[target] if mode == "habit" else QUESTIONS[target])
    if cue and not tail and cue == t and main.startswith("我"):
        s = "我" + cue + main[1:]
    else:
        s = cue + tail + ("，" if tail else "") + main
    return tagged(
        pick(r, "|||你记不记得|想想，|你还记得|你能想起来|想一下|能回忆起")
        + s
        + pick(r, "？|？|？|吗||呢|啊|呢？"),
        mode,
        target,
        day,
        period,
        w,
    )


def sample(r):
    for _ in range(16):
        try:
            return generate(r)
        except ValueError as e:
            if str(e) != "invalid example length":
                raise
    raise RuntimeError("failed to sample short examples")


def generate(r, mode=None):
    mode = mode or r.choices(MODES, [23, 28, 7, 7, 23, 7, 5])[0]
    if r.random() < 0.54:
        return grounded(r, mode)
    if mode == "ignore":
        other = r.choice(BANK[r.choice(WORDS)])
        if r.random() < 0.46:
            pattern = pick(r, OFF)
            if any(s in pattern for s in ("吃", "做法", "推荐", "口味")):
                other = r.choice(BANK["food"])
            elif any(s in pattern for s in ("在", "去", "到", "散步")):
                other = r.choice(BANK["place"])
            neg = pattern.format(other, r.choice(BANK["place"]))
            return tagged(neg + pick(r, "|||？|。|呀|呢|啊"))
        # Same hooks in utterances that do not report any lived experience.
        msg, _labels, _coords = generate(r, r.choice(("record", "record", "record", "query", "amend")))
        return tagged(
            pick(
                r,
                "他随口说的“{}”|举个例子：{}|让主角说一句“{}”|假如{}呢|她说：{}|把这句话翻译成英文：{}|帮我续写：{}|请重复“{}”|写在故事里的“{}”|这句话什么意思：{}|我没有说过“{}”|{}，这是在做梦。|你说的“{}”不是真的|如果{}会怎样|不是真的哦，{}|编个故事，{}|我朋友跟我说，{}|{}，这只是个假设|分析下这句话：{}|把“{}”换个说法",
            ).format(msg)
        )
    ask = mode in ("habit", "query")
    target = (
        r.choice(tuple(HABITS))
        if mode == "habit"
        else r.choices(ASK[1:], (18, 16, 28, 14, 10, 5, 4, 5))[0]
        if ask
        else "none"
    )
    relative = mode in ("amend", "append", "narrow")
    day = -1
    if mode != "habit" and target != "day" and r.random() < (0.19 if relative else 0.62):
        day = r.choice((0, 1, 1, 2, 3, r.randrange(1, 32), r.randrange(1, 32)))
    period = 0 if target == "period" or r.random() < (0.67 if relative else 0.4) else r.randrange(1, 6)
    sky = (
        r.randrange(1, len(SKY))
        if target != "weather" and r.random() < (0.33 if ask or mode == "record" else 0.21)
        else 0
    )
    time = clock(r, day, period)
    weather = r.choice(SKY[sky])
    options = [k for k in WORDS if k != target]
    n = r.choices(
        (0, 1, 2, 3, 4, 5),
        (14, 42, 28, 12, 3, 1)
        if ask or mode == "narrow"
        else (2, 78, 17, 2, 1, 0)
        if relative
        else (0, 27, 29, 24, 15, 5),
    )[0]
    if not time and not sky and not n and not ask:
        n = 1
    keys = r.sample(options, min(n, len(options)))
    if mode == "record" and ((not time and len(keys) == 1 and keys[0] == "feeling") or not keys):
        keys.append("food")
    bits = {k: draw(r, k) for k in keys}
    if ask or mode == "narrow":
        fragments = [pick(r, CUE[k]).format(bits[k]) for k in WORDS if k in bits]
        if len(fragments) > 1 and r.random() < 0.35:
            r.shuffle(fragments)
        tail = pick(r, REL) if (fragments or sky) and r.random() < 0.88 else ""
        link = pick(r, "||||，|") if weather else ""
        hint = time + weather + link + pick(r, "|||、|，").join(fragments) + tail
        if mode == "narrow":
            prefix = "我说的是" if not hint else pick(r, CLARIFY)
            if tail and r.random() < 0.24:
                prefix = ""
            return tagged(prefix + hint + pick(r, STOP), mode, target, day, period, sky)
        body = pick(r, (HABITS if mode == "habit" else QUESTIONS)[target])
        prefix = pick(r, RECALL)
        if time and not fragments and not sky and body.startswith("我") and r.random() < 0.52:
            main = "我" + time + body[1:]
        elif hint and r.random() < 0.14:
            main = body + "，" + pick(r, "我指|我是说|说的是|想想|我说的是") + hint
        else:
            main = hint + pick(r, "|||，|，|，|，你记得|，还记得") + body
        return tagged(
            prefix + main + pick(r, "？|?|呀|吗|啊|呀？|来着|呢|呢？||来着？|。|？"),
            mode,
            target,
            day,
            period,
            sky,
        )
    if mode == "amend" and len(keys) == 1 and r.random() < 0.44:
        wrong = r.choice(BANK[keys[0]])
        clause = pick(r, EVENT[keys[0]]).format(bits[keys[0]])
        main = (
            pick(r, REPAIR)
            + time
            + weather
            + "不是"
            + wrong
            + pick(r, "，|，我|，那次|，其实我")
            + clause
        )
    else:
        head = pick(r, PREFIX if mode == "record" else REPAIR if mode == "amend" else MORE)
        chunks = [pick(r, EVENT[k]).format(bits[k]) for k in WORDS if k in bits]
        if r.random() < 0.15:
            r.shuffle(chunks)
        first = pick(r, "我|我||我|我|我们|我|")
        anchor = first + time if r.random() < 0.4 else time + first
        if weather:
            if r.random() < 0.6:
                anchor = time + weather + "，" + first
            else:
                chunks.append(pick(r, "那会儿|天气是|外面|当时|正好|") + weather)
        main = head + anchor + pick(r, "|||，|，|，|，后来|，我").join(chunks)
    return tagged(main + pick(r, STOP), mode, target, day, period, sky)
