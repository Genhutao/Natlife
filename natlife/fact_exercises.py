"""Short Chinese conversations with extractive answers.

Each scene draws the same question and distractors whether or not its evidence
is supplied. Offsets refer to the original Python strings, after interleaving
and reordering. All randomness comes from the caller.
"""

from __future__ import annotations

from dataclasses import dataclass
from random import Random


@dataclass(frozen=True)
class Exercise:
    family: str
    turns: tuple[str, ...]
    question: str
    answers: tuple[tuple[int, int, int], ...]


def _bank(train: str, heldout: str) -> tuple[tuple[str, ...], tuple[str, ...]]:
    return tuple(train.split()), tuple(heldout.split())


_NAME = _bank(
    "阿宁 小岳 周姐 阿涛 林楠 小汪 小齐 安安 老余 阿哲 小夏 晓驰 小满 "
    "方姐 丁哥 小白 卓然 小吴 乐乐 许澄 苗苗 沈叔 阿梅 小邱 老唐 "
    "小秋 小伍 阿凯 小叶 陈晨 李师傅 方小雨 赵老师 路遥 小藕 婷婷 明远",
    "阿敏 小冯 宋哥 小周 梁姐 小顾 老马 许老师 书言 孟凡 星星 阿泽",
)
_KIN = _bank(
    "我姐 我弟 我妈 我爸 我舅 我姑 我表哥 我堂妹 我奶奶 我外婆 我室友 我邻居",
    "我妹 我哥 我姨 我堂姐 我外公 我同桌",
)
_THING = _bank(
    "耳机 充电器 保温杯 放大镜 门卡 钢笔 手表 读卡器 钥匙扣 太阳镜 移动硬盘 "
    "计算器 围巾 小风扇 相机 旧手机 折叠伞 帽子 鼠标 胶带 订书机 护腕 手电筒 "
    "笔袋 小闹钟 钱包 空调遥控器 收音机 笔记本 充电宝 乐谱 扑克牌 手套",
    "打孔器 眼镜盒 数据线 录音笔 水壶 小镜子 卡套 发带 橡皮章 口琴 怀表",
)
_SPOT = _bank(
    "鞋柜里 书桌上 茶几底下 抽屉最里边 窗台上 电视旁边 床头柜里 门后的小筐里 "
    "灰色背包里 柜子最上层 沙发扶手上 餐桌下面 客厅的架子上 靠窗的椅子上 "
    "白色纸箱里 小凳子上 玄关的托盘里 衣柜第二层 我房间的地毯上 书架顶上",
    "飘窗边 黑色手提袋里 走廊尽头的小桌上 蓝盒子里 梳妆台旁边 "
    "鞋架最上面 针线篮里 阳台的竹椅上 衣帽间的架子上",
)
_PLACE = _bank(
    "图书馆 花市 邮局 美术馆 文化宫 河边的书店 西站 小区门口 旧码头 广场 "
    "水族馆 植物园 山顶公园 科技馆 城北的商场 南门 老街 游泳馆 西湖公园 "
    "咖啡馆 大桥下的夜市 电影院 动物园 火车站 青年中心 体育馆 人民剧院",
    "博物馆 东站 市民广场 旧货市场 南山公园 陶艺馆 滑冰场 天文馆 东门的花店",
)
_CITY = _bank(
    "南京 泉州 成都 广州 宁波 大连 青岛 烟台 昆明 桂林 长沙 嘉兴 乐山 贵阳 "
    "哈尔滨 扬州 杭州 洛阳 太原 南昌 武汉 珠海 北京 绵阳 深圳 泰安",
    "苏州 重庆 温州 西宁 西安 济南 石家庄 无锡 福州 南宁",
)
_MEAL = _bank(
    "炒河粉 鱼片粥 牛肉面 猪排饭 凉皮 三鲜馄饨 麻酱拌面 蛋炒饭 土豆焖饭 "
    "煲仔饭 葱油饼 饺子 肉夹馍 海鲜意面 肠粉 炸酱面 鸡蛋灌饼 豚骨拉面 "
    "烤冷面 酸汤米粉 咖喱鸡饭 鲜虾云吞 小笼包",
    "臊子面 菜肉包 担担面 烧鹅饭 鸡丝粥 螺蛳粉 锅贴 云南米线 菠萝炒饭",
)
_DRINK = _bank(
    "豆浆 柠檬茶 酸梅汤 热可可 冰美式 蜂蜜水 苹果汁 豆乳拿铁 红茶 气泡水 "
    "冰牛奶 椰汁 桂花乌龙 抹茶拿铁 芒果冰沙 山楂汁 葡萄汽水 炭烧咖啡 "
    "西瓜汁 鲜橙汁 茉莉花茶 白开水",
    "桃汁 黑咖啡 麦茶 椰奶 桂圆茶 草莓奶昔 菊花茶 冰沙拿铁 青柠苏打水",
)
_COLOR = _bank(
    "白色 橘色 紫色 淡蓝色 藏青色 柠檬黄 焦糖色 墨绿色 银灰色 浅粉色 "
    "酒红色 薄荷绿 珊瑚粉 卡其色 米黄色 浅棕色 玫红色 金色",
    "黑色 浅灰色 深蓝色 草绿色 砖红色 咖啡色 鹅黄 乳白色",
)
_PATTERN = _bank(
    "小鹿 帆船 云朵 向日葵 小猫 鲸鱼 太阳 山峰 草莓 飞机 月牙 兔子 叶子 音符 "
    "小熊 海豚 西瓜 蘑菇 城堡 兰花",
    "雪花 小狗 火箭 樱桃 海鸥 风车 灯塔 企鹅",
)
_EVENT = _bank(
    "读书会 电影节 迎新会 话剧演出 美食节 签售会 手作课 周末市集 招聘会 "
    "春季画展 花灯会 诗歌朗诵会 动漫展 露天音乐会 羽毛球赛 摄影展 亲子运动会 "
    "公益讲座 同学聚会 舞蹈课 旧书展 观鸟活动",
    "陶艺课 音乐节 茶话会 书法展 校友会 新年晚会 篮球赛 科普讲座 萤火虫展",
)
_ACTIVITY = _bank(
    "跑步 弹吉他 学法语 练字 打羽毛球 画速写 写日记 做瑜伽 读小说 做甜点 "
    "遛狗 拼模型 听播客 玩滑板 骑车 种花 打桌球 练口琴 游泳 打太极",
    "打网球 练琴 学韩语 剪纸 烤面包 养鱼 踢球 练舞",
)
_DUTY = _bank(
    "拍照 联络场地 买水果 找主持人 发邀请函 整理名单 订餐 引导观众 "
    "布置会场 接待嘉宾 印海报 调音响 做签到表 准备奖品 买饮料 "
    "登记人数 搬桌椅 收拾场地 写开场词",
    "联系司机 安排座位 借相机 做胸牌 签收物资 设计节目单 录像 租帐篷",
)
_CAUSE = _bank(
    "家里停水了 临时要加班 有点发烧 闹钟没响 车坏了 楼下修路 赶不上末班车 "
    "突然下大雨了 房东要来修门 要接孩子放学 脚扭了 家里来了客人 最近手头紧 "
    "得去医院复查 嗓子疼 航班取消了 要搬家 把票弄丢了 突然有急事",
    "地铁停运了 腰疼 忘带证件了 要去接机 弟弟生病了 路上堵车 得回老家 水管漏了",
)
_CHANNEL = _bank(
    "小区群 家长群 单位的公告栏 同学群 车站的电子屏 社区公众号 校园广播 "
    "报纸的本地版 朋友的动态 活动官网 楼下的通知栏 电台的早间节目",
    "社团群 校报 地铁里的海报 志愿者群 社区网站 图书馆的布告栏",
)
_DAY = _bank(
    "周一 周二 周三 周四 周五 周六 周日",
    "星期一 星期二 星期三 星期四 星期五 星期六 星期天",
)
_TIME = _bank(
    "早上八点 上午九点半 中午十二点 下午两点 下午三点半 晚上七点 傍晚六点 "
    "早上七点一刻 下午四点五十 晚上八点半 上午十点二十 下午一点半",
    "上午八点半 下午三点 晚上九点一刻 中午十一点半 下午五点十分 早上六点半",
)
_PET = _bank(
    "豆包 汤圆 花卷 团子 可乐 芝麻 毛球 布丁 豆腐 皮皮 阿福 糖糕 糯米 菠萝 饼干 "
    "桃子 年糕 大壮 橘子 麻薯 花生",
    "芋圆 酸奶 雪球 棉花 咖喱 灰灰 核桃 果冻",
)
_COST = _bank(
    "五元 九块五 十二块 十六元 二十五块 三十块 四十八元 六十块 八十八元 "
    "四十元 三十八块 二十元 十一块 五十块",
    "八块六 十三元 二十七块 三十五元 六十六块 九十元 十八块 四十五元",
)
_COUNT = _bank(
    "一本 两本 三本 四本 五本 六本 七本 八本 九本 十本",
    "十一本 十二本 十三本 十四本 十五本 十六本",
)
_LINE = _bank(
    "3路 12路 28路 86路 104路 56路 92路 301路 66路 114路 29路 7路 101路 50路",
    "9路 15路 36路 48路 88路 118路 205路 330路",
)
_GOOD = _bank(
    "比赛拿了奖 申请通过了 终于放假了 买到了演出票 找到了新工作 项目做完了 "
    "考试过了 收到了手写信 小狗找回来了 花开了 多发了奖金 见到了老朋友",
    "面试过了 稿子被录用了 抽中了门票 答辩很顺利 赶上了早班车 租到了好房子",
)
_BAD = _bank(
    "钱包丢了 没抢到票 比赛输了 稿子被退了 电脑进水了 面试没过 弄坏了相机 "
    "错过了火车 航班延误了 被放了鸽子 加班到半夜 和朋友吵架了",
    "摔碎了杯子 搬家累坏了 演出取消了 论文得重写 错过了日出 考砸了",
)

# Side conversations have their own subjects and vocabulary. For a chain of
# pronouns we put them outside the chain so they cannot change a referent.
_ASIDES = _bank(
    "我刚泡了杯茶，等它凉一会儿。 我这边信号不太好，消息发得慢。 "
    "邻居家的小孩最近开始学小提琴了。 今天难得能坐下来喘口气。 "
    "这两天风可真大，晾的衣服都吹跑了。 我最近睡得挺早的，十点就困了。 "
    "对了，我种的那盆薄荷又长新叶了。 我得眯一会儿，昨晚没睡够。 "
    "刚才去倒了杯水，回来了。 小区那棵老树底下又有人在下棋。 "
    "今天一出门就闻到桂花香了。 我今天试着自己做了回蛋挞。 "
    "天一冷我就特别想吃火锅。 最近楼上装修，白天有点吵。 "
    "今天的晚霞可漂亮了，整片天都是粉的。 我刚收完衣服，差点就给雨淋了。 "
    "我手机快没电了，打字慢点。 我刚才在剥橙子，手上全是汁。 "
    "说起来，家门口那家面包店又开了。 楼下有只狸花猫跟了我一整条街。 "
    "这阵子实在太忙，连电视剧都没空追。 我这里刚下过一阵小雨。 "
    "天气一暖和，晚上就能开着窗睡了。 我昨天把头发剪短了一点。 "
    "我今天走了一万多步，腿都酸了。 电梯总算修好了，今天不用爬楼了。 "
    "我刚把阳台打扫干净，舒服多了。 我正在等外卖，还有一会儿才到。 "
    "我看了眼日历，这个月过得真快。 刚听到一首老歌，一下想起上学那会儿。",
    "院子里那棵枣树今年结了不少果子。 我正在煮粥，还要再等一会儿。 "
    "我看天气预报说这几天都很暖和。 我这边刚好有人敲门，等了几分钟。 "
    "一到换季我就爱打喷嚏。 我刚出去溜达了一圈，街上特别热闹。 "
    "最近总有几只麻雀来我家窗前。 我今天穿了双新鞋，走长路有点磨脚。 "
    "刚晾完衣服，坐下来歇会儿。 那边新修了条步道，晚上人还挺多。 "
    "刚在路口看见有人拉二胡，挺好听的。 今天忙了一圈，回过神才发现都这么晚了。",
)


class _Scene:
    def __init__(self, rng: Random, heldout: bool, missing: bool, family: str):
        self.rng = rng
        self.split = int(heldout)
        self.missing = missing
        self.family = family
        self.turns: list[str] = []

    def one(self, bank):
        return self.rng.choice(bank[self.split])

    def draw(self, bank, n=2):
        return self.rng.sample(bank[self.split], n)

    def say(self, text: str, without: str | None = None) -> int:
        """Choose among paraphrases. Draw both versions even for a missing fact."""
        turn = self.rng.choice(text.split("|"))
        if without is not None:
            other = self.rng.choice(without.split("|"))
            if self.missing:
                turn = other
        self.turns.append(turn)
        return len(self.turns) - 1

    def bind(self, facts, forms: str, without: str, targets: int = 1) -> tuple[int, ...]:
        """Use the same pool of phrasings for the answer and the distractors."""
        patterns = self.rng.sample(forms.split("|"), len(facts))
        omissions = self.rng.sample(without.split("|"), targets)
        indices = []
        for i, ((key, value), pattern) in enumerate(zip(facts, patterns)):
            absent = omissions[i].format(k=key) if i < targets else None
            indices.append(self.say(pattern.format(k=key, v=value), absent))
        return tuple(indices[:targets])

    def ask(
        self,
        train: str,
        heldout: str,
        *refs: tuple[int, str],
        mix: bool = False,
        linked: bool = False,
    ) -> Exercise:
        question = self.rng.choice((train, heldout)[self.split].split("|"))
        n = len(self.turns)
        order = list(range(n))
        if mix:
            self.rng.shuffle(order)
        extra = min(6 - n, self.rng.choice((0, 0, 0, 1, 1, 1, 1, 2, 2, 3)))
        for aside in self.draw(_ASIDES, extra):
            pos = self.rng.choice((0, len(order))) if linked else self.rng.randrange(len(order) + 1)
            order.insert(pos, len(self.turns))
            self.turns.append(aside)
        answers = []
        if not self.missing:
            for index, value in refs:
                start = self.turns[index].index(value)
                answers.append((order.index(index), start, start + len(value)))
        return Exercise(self.family, tuple(self.turns[i] for i in order), question, tuple(answers))


def _meal(s: _Scene) -> Exercise:
    a, b, c = s.draw(_NAME, 3)
    x, y, z = s.draw(_MEAL, 3)
    facts = ((a, x), (b, y), (c, z))
    (t,) = s.bind(
        facts[: s.rng.choice((2, 3))],
        "{k}午饭点了{v}，打算带走。|{k}说中午就吃{v}了。|午餐我给{k}订了份{v}。"
        "|{k}想吃{v}，已经点好了。|{k}那份午饭是{v}。|中午{k}选了{v}。",
        "{k}的午饭要打包带走。|{k}午餐让我帮忙订一份，别放葱。",
    )
    return s.ask(
        f"{a}的午饭是什么？|给{a}点了什么吃的？|{a}中午吃啥来着？|{a}那份午餐订的啥？",
        f"午餐给{a}准备的是哪样？|我刚才说{a}午饭吃什么来着？",
        (t, x),
        mix=True,
    )


def _ordered_by(s: _Scene) -> Exercise:
    a, b, c = s.draw(_NAME, 3)
    x, y, z = s.draw(_MEAL, 3)
    (t,) = s.bind(
        ((x, a), (y, b), (z, c)),
        "{v}点的是{k}，先别端走。|这份{k}是{v}点的。|{v}刚刚加了份{k}。"
        "|刚上的{k}是{v}要的。|{v}只点了一份{k}。|{v}选的{k}已经端上来了。",
        "有人点了份{k}，还没上来。|那份{k}我让店里最后上。",
    )
    return s.ask(
        f"谁点了{x}？|{x}是哪位点的来着？|要吃{x}的是谁？|谁要的那份{x}呀？",
        f"我提到的{x}是谁下的单？|当时点{x}的人叫什么？",
        (t, a),
        mix=True,
    )


def _drinks(s: _Scene) -> Exercise:
    a, b, c = s.draw(_NAME, 3)
    x, y, z = s.draw(_DRINK, 3)
    t, u = s.bind(
        ((a, x), (b, y), (c, z)),
        "{k}要喝{v}，记得给根吸管。|给{k}买的是{v}。|{k}选了杯{v}，要中杯的。"
        "|{k}说来杯{v}就好。|{k}要的饮料是{v}。|{k}点了{v}，带走的。"
        "|{k}刚在群里回了，说要{v}。|{k}也点了杯{v}，要大杯的。",
        "{k}说喝的要中杯就行。|{k}那杯记得配根吸管。|{k}那份饮料是要带走的。|{k}说想要个小杯的。",
        targets=2,
    )
    return s.ask(
        f"{a}和{b}分别想喝什么？|先说{a}再说{b}，两人点的什么饮料？|{a}喝啥，{b}又喝啥？",
        f"按{a}、{b}的顺序报一下两杯饮料？|{a}那杯是什么，{b}那杯呢？",
        (t, x),
        (u, y),
        mix=True,
    )


def _storage(s: _Scene) -> Exercise:
    x, y, z = s.draw(_THING, 3)
    a, b, c = s.draw(_SPOT, 3)
    facts = ((x, a), (y, b), (z, c))
    (t,) = s.bind(
        facts[: s.rng.choice((2, 3))],
        "我把{k}搁在{v}了。|{k}收在{v}，用完别乱放。|刚才在{v}看到了我的{k}。"
        "|{k}在{v}，我刚看见的。|我顺手把{k}放在了{v}。|{v}放着我的{k}。"
        "|{v}放着{k}，那是我新买的。|{k}还在{v}，别忘了拿。",
        "我的{k}用完就收起来了。|今天找了半天才找到{k}。",
    )
    return s.ask(
        f"我的{x}在什么地方？|要找{x}该去哪里翻？|刚才说{x}搁哪儿了？|{x}放哪来着？",
        f"想拿{x}的话要上哪儿找？|还记得我说的{x}在哪儿吗？",
        (t, a),
        mix=True,
    )


def _contents(s: _Scene) -> Exercise:
    x, y, z = s.draw(_THING, 3)
    a, b, c = s.draw(_SPOT, 3)
    (t,) = s.bind(
        ((a, x), (b, y), (c, z)),
        "{k}放的是我的{v}。|我的{v}放到{k}了。|刚才整理的时候把{v}放在{k}了。"
        "|我的{v}就放在{k}。|{k}放着{v}，是借来的。|刚把{v}放到{k}了。|{k}放的是{v}。",
        "{k}也收拾好了，只放了一件东西。|我往{k}放了点东西。",
    )
    return s.ask(
        f"{a}放了什么？|我放在{a}的是啥呀？|收拾完，什么东西在{a}？|{a}有啥来着？",
        f"我说搁到{a}的具体是哪件东西？|之前聊到{a}放着什么了吗？",
        (t, x),
        mix=True,
    )


def _moved(s: _Scene) -> Exercise:
    x, y = s.draw(_THING)
    old, new, other, mid = s.draw(_SPOT, 4)
    s.say(f"我的{x}一开始在{old}。|我之前把{x}放在{old}了。")
    if s.rng.randrange(3) == 0:
        s.say(f"早上收拾的时候又把{x}挪到了{mid}。|上午我把{x}暂时放在{mid}。")
    t = s.say(
        f"刚才又把{x}移到{new}了。|后来我给{x}换了个地方，现在在{new}。|{x}最后还是搁在了{new}。",
        f"{x}刚才又挪窝了，已经不在原处了。|我把{x}拿走了，换了地方放。",
    )
    s.say(f"我的{y}倒是一直在{other}。|{y}没动，还在{other}。")
    return s.ask(
        f"{x}这会儿放在哪？|现在要到哪里找{x}？|{x}最后挪到哪儿了？|我现在把{x}放哪儿了？",
        f"照最后一次说的，{x}如今在哪儿？|换完位置后，{x}在哪个地方？",
        (t, new),
    )


def _was_at(s: _Scene) -> Exercise:
    x, y = s.draw(_THING)
    old, new, other = s.draw(_SPOT, 3)
    t = s.say(
        f"{x}原来一直搁在{old}。|我先把{x}放在{old}，想着好找。|{old}本来放着我的{x}。",
        f"{x}原先放的地方不太好找。|我一早就把{x}收起来了。",
    )
    s.say(f"{y}是后来买的，一直在{other}。|{other}放着{y}，那个没动。")
    s.say(f"我现在把{x}改放在{new}了。|刚把{x}挪到{new}，这回好拿多了。")
    return s.ask(
        f"{x}原先放在哪里？|还没挪之前，{x}在哪儿？|一开始我把{x}搁哪儿了？",
        f"我换位置以前，{x}是在什么地方？|往前想想，{x}最早在哪？",
        (t, old),
    )


def _handoff(s: _Scene) -> Exercise:
    a, b, c, d = s.draw(_NAME, 4)
    x, y = s.draw(_THING)
    s.say(f"我的{x}原本是{a}在保管。|我起先把{x}交给{a}保管了。")
    s.say(f"昨天{b}从{a}那儿接过了{x}。|昨天换成{b}帮我拿着{x}。")
    t = s.say(
        f"今天{b}又把它交给了{c}。|刚才{c}去找{b}，把它取走了。|现在它归{c}保管了。",
        f"今天又换人了，它已经不在{b}手里。|刚才又有人把它从{b}那儿接走了。",
    )
    s.say(f"{d}只帮忙拿了{y}，别的都没经手。|{y}则是一直由{d}保管。")
    return s.ask(
        f"现在谁拿着{x}？|{x}最后交到谁手里了？|眼下{x}在谁那儿？|我得找谁拿回{x}？",
        f"这几次转手以后，谁在保管{x}？|最后接走{x}的人叫什么？",
        (t, c),
        linked=True,
    )


def _lender(s: _Scene) -> Exercise:
    a, b, c = s.draw(_NAME, 3)
    x, y = s.draw(_THING)
    t = s.say(
        f"{a}把自己的{x}借给了{b}。|{b}找{a}借了{x}。|{b}手里的{x}是从{a}那儿借的。",
        f"{b}刚借到{x}，说明天还。|{b}用的{x}是借来的。",
    )
    s.say(f"{b}把{y}借给{c}用了两天。|{c}倒是找{b}借了{y}。")
    return s.ask(
        f"谁把{x}借给了{b}？|{b}的{x}是向谁借的？|{b}要把{x}还给谁？",
        f"把{x}借出去的那个人叫什么？|{b}找哪位借到了{x}？",
        (t, a),
        mix=True,
    )


def _borrower(s: _Scene) -> Exercise:
    a, b, c = s.draw(_NAME, 3)
    x, y = s.draw(_THING)
    t = s.say(
        f"{a}拿自己的{x}借给{b}了。|{b}从{a}那儿借走了{x}。|{a}的{x}是{b}借走的。",
        f"{a}说{x}借出去了，过几天才还。|{a}的{x}刚被人借走。",
    )
    s.say(f"{a}手上的{y}是跟{c}借的。|{c}把{y}借给了{a}。")
    return s.ask(
        f"{a}把{x}借给谁了？|谁借走了{a}的{x}？|从{a}那里借{x}的是谁？",
        f"当时哪位向{a}借了{x}？|要还{x}给{a}的人是谁来着？",
        (t, b),
        mix=True,
    )


def _taste_facts(s: _Scene, *, likes: bool):
    a, b = s.draw(_NAME)
    x, y, z, w = s.draw(_DRINK, 4)

    def opinion(person, favorite, rejected):
        return (
            f"{person}最爱喝{favorite}，一点都不喜欢{rejected}。"
            f"|{person}说{rejected}喝不惯，还是最喜欢{favorite}。"
            f"|{person}不爱{rejected}，最爱的是{favorite}。"
            f"|{person}最喜欢喝{favorite}，但不喜欢{rejected}。"
            f"|{person}不爱喝{rejected}，倒是最喜欢{favorite}。"
        )

    if likes:
        missing = f"{a}说{y}太难喝了，以后不要再买。|{a}向来喝不惯{y}。"
    else:
        missing = f"{a}最喜欢喝{x}，说还有一种饮料喝不惯。|{a}最爱喝{x}，平时也试试别的。"
    t = s.say(opinion(a, x, y), missing)
    s.say(opinion(b, z, w))
    return t, a, x if likes else y


def _preference(s: _Scene) -> Exercise:
    t, a, x = _taste_facts(s, likes=True)
    return s.ask(
        f"{a}最爱喝什么？|哪种饮料是{a}最喜欢的？|{a}的最爱是哪种饮品来着？",
        f"照刚才说的，{a}最中意喝啥？|给{a}买最爱喝的，该买什么？",
        (t, x),
        mix=True,
    )


def _dislike(s: _Scene) -> Exercise:
    t, a, y = _taste_facts(s, likes=False)
    return s.ask(
        f"{a}不喜欢喝哪种饮料？|{a}喝不惯什么？|哪一种是{a}不爱喝的？",
        f"上回说{a}不喜欢的饮品是啥？|给{a}买饮料要避开哪一种？",
        (t, y),
        mix=True,
    )


def _change(s: _Scene) -> Exercise:
    x, y, z = s.draw(_MEAL, 3)
    a = s.one(_NAME)
    s.say(f"我本来打算晚上吃{x}的。|我先点了{x}当晚饭。|晚饭我一开始挑了{x}。")
    s.say(f"{a}说今晚就吃{z}，不改了。|{a}那一份是{z}，已经定了。")
    t = s.say(
        f"我又改主意了，不要{x}，换成{y}吧。|我最后改点了{y}，原来的不要了。|我还是吃{y}好了，{x}就算了。",
        f"我想了想还是把{x}取消了。|我不吃{x}了，刚把自己的那份退了。",
    )
    return s.ask(
        "那我最后决定吃啥？|我把晚饭换成什么了？|我改主意以后点了什么？|我现在选的晚饭是哪样？",
        "改完以后我晚餐吃的是啥来着？|我最后拍板选了什么当晚饭？",
        (t, y),
    )


def _first_choice(s: _Scene) -> Exercise:
    x, y, z = s.draw(_CITY, 3)
    a = s.one(_NAME)
    t = s.say(
        f"这次旅行，我一开始选的是{x}。|我最初计划去{x}玩几天。|说起这趟旅行，我原本想去{x}。",
        "这次旅行我之前已经挑过一个地方。|这趟出去玩我早就做过一版计划了。",
    )
    s.say(f"{a}一直都想去{z}玩。|{a}倒是建议我去{z}转转。")
    s.say(f"我后来还是改去{y}了，票都买好了。|最后我换了地方，定下来去{y}。")
    return s.ask(
        "我最早想去哪个城市玩？|改计划之前我原本打算去哪儿？|我最初选的旅游目的地是哪里？",
        "还没改主意时，我看中的是哪座城市？|这趟旅行我第一个想去的地方是哪儿？",
        (t, x),
    )


def _cancelled(s: _Scene) -> Exercise:
    x, y, z = s.draw(_EVENT, 3)
    t = s.say(
        f"我把{x}的报名取消了，那天有事。|{x}我已经退了，时间不合适。|我决定不去{x}了，报名也撤了。",
        "我刚取消了一项活动的报名，实在抽不出空。|有个活动我临时退了，时间不合适。",
    )
    s.say(f"{y}我还会去，已经请好假了。|{y}那边照旧，我会参加。")
    s.say(f"{z}也没变，按计划去。|我还会去{z}，和朋友说好了。")
    return s.ask(
        "我把哪个活动退了？|哪一项是我取消报名的？|我最后决定不去参加什么了？",
        "我说过退出的活动叫什么？|原来要去、后来又退掉的是哪一场？",
        (t, x),
    )


def _correction(s: _Scene) -> Exercise:
    a, b = s.draw(_NAME)
    x, y, z = s.draw(_CITY, 3)
    s.say(f"我记得{a}是{x}人。|之前我一直以为{a}的老家是{x}。")
    t = s.say(
        f"等等，我记错了，{a}老家是{y}，不是{x}。|刚问过{a}，人家是{y}人，我弄错了。|更正一下，{a}其实是{y}人。",
        f"等等，我弄错了，{a}不是{x}人。|刚问了{a}，人家说我把老家记错了。",
    )
    s.say(f"{b}才是{x}人，现在住在{z}。|我把{a}和{b}搞混了，{b}是{x}人。")
    return s.ask(
        f"所以{a}到底是哪儿人？|{a}的老家实际上在哪？|我改口后说{a}的老家在哪儿？",
        f"按改正后的说法，{a}来自哪个城市？|我最后说{a}是哪里人？",
        (t, y),
    )


def _retime(s: _Scene) -> Exercise:
    a, b = s.draw(_EVENT)
    x, y, z = s.draw(_DAY, 3)
    s.say(f"{a}的通知上写的是{x}。|{a}本来安排在{x}，我还特意记了下来。")
    t = s.say(
        f"刚收到消息，{a}改到{y}了。|{a}时间有变，改成{y}，别按旧通知走。|现在确定{y}办{a}，之前的日期不算了。",
        f"刚通知说{a}要改期，{x}不办了。|{a}换了日子，之前的通知作废了。",
    )
    s.say(f"{b}还是{z}办，时间没变。|{z}有个{b}，那个一切照旧。")
    return s.ask(
        f"{a}现在定在周几？|{a}改到星期几了？|要去{a}该留出哪一天？",
        f"按最新的安排，哪天办{a}？|改期以后{a}是礼拜几来着？",
        (t, y),
    )


def _schedule(s: _Scene) -> Exercise:
    a, b, c = s.draw(_NAME, 3)
    x, y, z = s.draw(_TIME, 3)
    (t,) = s.bind(
        ((a, x), (b, y), (c, z)),
        "跟{k}约在{v}见面。|{k}说{v}见，地点再商量。|我和{k}碰头的时间是{v}。"
        "|我约了{k}，{v}见。|{v}我得去见{k}，聊聊近况。|{k}那边说好{v}碰个头。"
        "|{k}和我约在{v}见。",
        "我和{k}也约了见面。|跟{k}见面的地方还没商量好。",
    )
    return s.ask(
        f"我约了{a}几点见？|和{a}碰头的时间是几点？|什么时间我要去见{a}？",
        f"我跟{a}见面的具体时刻你还记得吗？|说好见{a}是几点钟来着？",
        (t, x),
        mix=True,
    )


def _appointment(s: _Scene) -> Exercise:
    a, b = s.draw(_NAME)
    x, y = s.draw(_TIME)
    p, q = s.draw(_PLACE)
    t = s.say(
        f"我跟{a}约{x}在{p}碰头。|{a}约我去{p}见一面，定的{x}。|说好了，{x}我去{p}见{a}。",
        f"我跟{a}也约了，见面聊聊。|{a}想和我碰个头，已经约好了。",
    )
    s.say(f"{y}我要去{q}见{b}。|{b}约在{q}，时间是{y}。")
    if s.rng.randrange(2):
        return s.ask(
            f"跟{a}是几点、在哪里见面？|我约{a}的时间和地点分别是什么？|见{a}要几点到，去哪儿？",
            f"我跟{a}碰头的安排，先说时间再说地方？|约了几点，在哪儿见{a}？",
            (t, x),
            (t, p),
            mix=True,
        )
    return s.ask(
        f"我和{a}在哪儿见，几点见？|先说地点，再说和{a}约的时间。|见{a}去哪里，几点钟？",
        f"我跟{a}碰面的地方和时间分别是什么？|要见{a}，上哪儿，定在几点？",
        (t, p),
        (t, x),
        mix=True,
    )


def _route(s: _Scene) -> Exercise:
    a, b, c = s.draw(_PLACE, 3)
    x, y, z = s.draw(_LINE, 3)
    (t,) = s.bind(
        ((a, x), (b, y), (c, z)),
        "我要去{k}的话，坐{v}就能到。|{v}公交直达{k}，不用换车。|去{k}我一般搭{v}。"
        "|坐{v}能去{k}，下车走两步就到。|去{k}的话，我会坐{v}公交。"
        "|要是去{k}就坐{v}。|我平时去{k}常坐{v}。",
        "去{k}坐公交挺方便的。|我查过了，坐公交能直达{k}。",
    )
    return s.ask(
        f"去{a}搭几路车？|刚才说哪路公交到{a}？|我要去{a}该坐多少路？",
        f"想坐公交去{a}，前面提到的是哪一路？|坐公交到{a}该搭哪一路车来着？",
        (t, x),
        mix=True,
    )


def _weather(s: _Scene) -> Exercise:
    x, y, z = s.draw(_PLACE, 3)
    a, b = s.rng.sample(("下雨", "放晴"), 2)
    t = s.say(
        f"明天要是{a}，我就去{x}。|如果明天{a}的话，咱们去{x}吧。|我打算明天{a}就去{x}转转。",
        f"明天要是{a}，我也打算出去。|明天{a}的话，我们就换个地方玩。",
    )
    s.say(f"明天要是{b}，那就去{y}。|明天{b}的话，咱们还是去{y}。")
    s.say(f"{z}我准备下个月再去。|{z}就留到下次吧，明天肯定不去。")
    return s.ask(
        f"明天如果{a}我去哪儿？|碰上{a}，明天的目的地是哪？|万一明天{a}，我们去哪儿玩？",
        f"按刚才的计划，明天{a}就去什么地方？|我说过明天{a}的话会去哪吗？",
        (t, x),
        mix=True,
    )


def _routine(s: _Scene) -> Exercise:
    x, y, z = s.draw(_ACTIVITY, 3)
    a, b, c = s.rng.sample(("早上", "午休时", "晚上"), 3)
    (t,) = s.bind(
        ((a, x), (b, y), (c, z)),
        "我每天{k}都要{v}，已经坚持好几年了。|我习惯{k}抽空{v}。|我把{v}安排在了每天{k}。"
        "|我{k}一般会{v}，放松一下。|我每天都{v}，一般是{k}。"
        "|我{k}要留半个小时{v}。|我最近养成了{k}{v}的习惯。",
        "我每天{k}都给自己留了一点时间。|我{k}也有个老习惯，坚持挺久了。",
    )
    return s.ask(
        f"我{a}习惯做什么？|我每天{a}都干点什么来着？|我把哪项活动放在{a}了？",
        f"我说过自己{a}通常会做哪件事？|每天{a}的固定安排是什么？",
        (t, x),
        mix=True,
    )


def _source(s: _Scene) -> Exercise:
    a, b, c = s.draw(_NAME, 3)
    x, y = s.draw(_CITY)
    t = s.say(
        f"{a}告诉我，{b}上个月就搬去{x}了。|我听{a}说{b}搬到了{x}。|{b}搬去{x}这事是{a}跟我说的。",
        f"我听说{b}上个月搬去{x}了。|有人跟我说{b}已经搬到{x}去了。",
    )
    s.say(f"{c}则跟我说自己准备搬去{y}。|{c}说过阵子也要搬家，打算去{y}。")
    return s.ask(
        f"是谁告诉我{b}搬家的？|{b}搬去{x}是我听谁说的？|我从谁那儿知道{b}搬家的？",
        f"把{b}搬家的事讲给我听的是谁？|是哪位跟我提起{b}搬去{x}的？",
        (t, a),
    )


def _reported_person(s: _Scene) -> Exercise:
    a, b, c, d = s.draw(_NAME, 4)
    x, y = s.draw(_CITY)
    t = s.say(
        f"{a}刚跟我说，{b}要去{x}出差。|听{a}说，去{x}出差的那个人是{b}。|据{a}说，{b}马上就要去{x}出差了。",
        f"{a}刚跟我说，有人要去{x}出差。|听{a}说，去{x}出差的人选定了。",
    )
    s.say(f"还有，{c}说{d}下个月去{y}出差。|{c}告诉我，{d}得去{y}出差一趟。")
    return s.ask(
        f"{a}说谁要去{x}出差？|听{a}的说法，要出差的是谁？|{a}提到去{x}的那个人是谁？",
        f"按{a}的消息，派谁去{x}出差？|我听{a}说，哪位要到{x}出差来着？",
        (t, b),
        mix=True,
    )


def _suggestion(s: _Scene) -> Exercise:
    a, b, c = s.draw(_NAME, 3)
    x, y, z = s.draw(_PLACE, 3)
    (t,) = s.bind(
        ((a, x), (b, y), (c, z)),
        "聊到周末去哪儿，{k}提议去{v}。|{k}的意思是周末可以去{v}逛逛。|{k}说周末不如去{v}玩。"
        "|我记得{k}提的地方是{v}。|{k}觉得周末去{v}挺合适。"
        "|{k}推荐的是{v}，说那儿人少。|{k}说想去{v}，路上方便。",
        "说到周末去哪里玩，{k}也提了个地方。|{k}说周末出去玩挺好，有个地方想推荐。",
    )
    return s.ask(
        f"{a}建议去哪儿？|{a}提议周末去什么地方？|按{a}的想法，周末该去哪玩？",
        f"周末去哪里这个问题，{a}推荐了哪儿？|刚才{a}提的去处是哪里来着？",
        (t, x),
        mix=True,
    )


def _channel(s: _Scene) -> Exercise:
    a, b = s.draw(_CHANNEL)
    x, y = s.draw(_EVENT)
    (t,) = s.bind(
        ((x, a), (y, b)),
        "我从{v}得知了{k}的消息。|{k}的通知是{v}发的。|多亏了{v}，我才知道要办{k}。"
        "|{k}的消息来自{v}，我刚知道。|我通过{v}得知了{k}的安排。",
        "我碰巧得知了{k}的消息。|我收到了有关{k}的通知。",
    )
    return s.ask(
        f"我从哪里知道要办{x}的？|{x}的消息来自哪个渠道？|我是通过什么得知{x}的？",
        f"说起{x}，我的消息来源是什么？|{x}的通知是从哪儿传来的？",
        (t, a),
        mix=True,
    )


def _reason(s: _Scene) -> Exercise:
    a = s.one(_NAME)
    x, y = s.draw(_EVENT)
    r, other = s.draw(_CAUSE)
    t = s.say(
        f"我没去成{x}，因为{r}。|我这边{r}，所以没赶上{x}。|就因为{r}，我错过了{x}。",
        f"我有点事没去成{x}，还挺遗憾的。|我错过了{x}，原先还想去的。",
    )
    s.say(f"{a}说因为{other}，没能去{y}。|{a}也没赶上{y}，原因是{other}。")
    return s.ask(
        f"我怎么没去成{x}？|我错过{x}是因为什么？|是什么原因让我没赶上{x}？",
        f"我说过没参加{x}的具体缘由吗？|我为什么没能出席{x}来着？",
        (t, r),
    )


def _happy(s: _Scene) -> Exercise:
    x, y = s.draw(_GOOD)
    a = s.one(_NAME)
    t = s.say(
        f"我今天可高兴了，因为{x}。|让我特别开心的事是{x}。|我这回{x}，开心得睡不着。",
        "我今天碰上件特别高兴的事。|有件好事让我开心得睡不着。",
    )
    s.say(f"{a}今天也有好事，{y}。|{a}说{y}，心情也特别好。")
    return s.ask(
        "我今天为什么这么高兴？|哪件事让我特别开心？|我遇到了什么高兴事？",
        "我说自己是因为什么心情好？|还记得让我开心的那件事是什么吗？",
        (t, x),
    )


def _upset(s: _Scene) -> Exercise:
    x, y = s.draw(_BAD)
    a = s.one(_NAME)
    t = s.say(
        f"我心情不好，是因为{x}。|我今天{x}，想起来就郁闷。|我有点难过，主要是{x}。",
        "我今天有点不开心，想起来就郁闷。|我心里有件事，越想越难过。",
    )
    s.say(f"{a}也跟我诉苦，说是{y}。|{a}也挺郁闷，因为{y}。")
    return s.ask(
        "我心情不好是怎么回事？|我为什么郁闷？|我为了什么事不开心？|我今天碰到什么烦心事？",
        "说到我自己，是什么事情让我难过？|刚才我提到哪件事让我闷闷不乐？",
        (t, x),
    )


def _duties(s: _Scene) -> Exercise:
    a, b, c = s.draw(_NAME, 3)
    x, y, z = s.draw(_DUTY, 3)
    (t,) = s.bind(
        ((a, x), (b, y), (c, z)),
        "{k}负责{v}，已经说定了。|{v}这件事交给{k}了。|这次活动由{k}来{v}。"
        "|轮到{k}负责{v}，这事得早点办。|{v}那块儿归{k}管。"
        "|{k}主动接下了{v}的任务。|{v}的活儿让{k}接过去了。",
        "{k}也分到了一项任务。|{k}已经接下了自己的那份工作。",
    )
    return s.ask(
        f"{a}负责什么？|安排给{a}的活儿是什么？|分工里{a}要做什么？|这次让{a}干啥来着？",
        f"这回{a}接下的任务是哪一项？|我说过要由{a}来做哪件事？",
        (t, x),
        mix=True,
    )


def _organizers(s: _Scene) -> Exercise:
    a, b, c, d = s.draw(_NAME, 4)
    x, y, z = s.draw(_DUTY, 3)
    t = s.say(
        f"说好由{a}来{x}，{b}来{y}。|{b}负责{y}，{a}负责{x}。|{a}说自己来{x}，{y}就让{b}管。",
        f"{x}和{y}这两项已经分给两个人了。|{y}跟{x}都有人管了，分开做的。",
    )
    s.say(f"{z}需要两个人，{c}和{d}一起干。|{c}会和{d}搭档，一块儿{z}。")
    return s.ask(
        f"{x}和{y}分别归谁管？|谁负责{x}，谁负责{y}？|{x}找谁，{y}又该找谁？",
        f"先说{x}的人，再说{y}的人，分别是谁？|我说过要让谁来{x}，让谁来{y}？",
        (t, a),
        (t, b),
        mix=True,
    )


def _pet_name(s: _Scene) -> Exercise:
    a, b = s.draw(_KIN)
    x, y = s.draw(_PET)
    animal, other = s.rng.sample(("猫", "狗", "兔子", "仓鼠"), 2)
    t = s.say(
        f"{a}养了只{animal}，取名叫{x}。|{a}家那只{animal}叫{x}，特别黏人。|{x}是{a}给家里那只{animal}起的名字。",
        f"{a}家养了只{animal}，特别黏人。|{a}养的{animal}刚起好名字。",
    )
    s.say(f"{b}家的{other}叫{y}，我给取的名。|{b}养的那只{other}，名字是{y}。")
    return s.ask(
        f"{a}家的{animal}叫什么？|{a}给那只{animal}起的名字是啥？|我提到的那只{animal}叫啥来着？",
        f"{a}养的{animal}取了个什么名儿？|我要叫{a}家那只{animal}，该喊什么名字？",
        (t, x),
        mix=True,
    )


def _kin(s: _Scene) -> Exercise:
    a, b, c = s.draw(_KIN, 3)
    x, y, z = s.draw(_CITY, 3)
    (t,) = s.bind(
        ((a, x), (b, y), (c, z)),
        "{k}现在在{v}生活，已经好几年了。|{k}新搬到了{v}，目前就住那儿。|{v}是{k}现在住的城市。"
        "|{k}一直住在{v}。|{k}还在{v}住，没搬过家。"
        "|{k}最近搬去了{v}，离我近多了。|{v}那边住着{k}，有空想去看看。",
        "{k}搬到外地去住了。|{k}换了个城市生活，刚安顿下来。",
    )
    return s.ask(
        f"{a}现在住在哪座城市？|{a}目前住哪？|我说{a}在哪儿生活来着？",
        f"说回{a}，现在定居在哪个城市？|哪个地方是{a}现在的住处？",
        (t, x),
        mix=True,
    )


def _color(s: _Scene) -> Exercise:
    a, b = s.draw(_NAME)
    x, y = s.draw(_COLOR)
    p, q = s.draw(_PATTERN)
    t = s.say(
        f"{a}的杯子是{x}的，上面画着{p}。|画着{p}的{x}杯子是{a}的。|{a}用的是{x}杯子，印了{p}。",
        f"{a}的杯子上面画着{p}。|印着{p}的那个杯子是{a}的。",
    )
    s.say(f"{b}喝水用的是{y}杯子，印着{q}。|有个画了{q}的{y}杯子，是{b}的。")
    return s.ask(
        f"{a}那个杯子是什么颜色？|{a}用哪种颜色的杯子？|{a}的水杯什么色来着？",
        f"要挑出{a}的杯子，应该认准什么颜色？|我说过{a}的杯子是哪种颜色吗？",
        (t, x),
        mix=True,
    )


def _clue(s: _Scene) -> Exercise:
    a, b, c = s.draw(_NAME, 3)
    x, y, z = s.draw(_PATTERN, 3)
    (t,) = s.bind(
        ((x, a), (y, b), (z, c)),
        "{v}的双肩包上绣着{k}。|绣着{k}的那个背包归{v}。|{v}背的包绣了个{k}。"
        "|{v}那个包绣着{k}，一眼就能认出来。|绣了{k}的包是{v}背来的。"
        "|绣着{k}的背包是{v}的。|{v}的双肩包上绣着{k}。",
        "有个背包上绣着{k}，放在门口。|门边那个双肩包上绣的是{k}。",
    )
    return s.ask(
        f"绣着{x}的背包是谁的？|谁的包上绣了{x}？|看到绣着{x}的包，该还给谁？",
        f"那只带{x}刺绣的双肩包归哪位？|背包上绣着{x}的人叫什么？",
        (t, a),
        mix=True,
    )


def _features(s: _Scene) -> Exercise:
    a, b = s.draw(_NAME)
    x, y = s.draw(_COLOR)
    p, q = s.draw(_PATTERN)
    t = s.say(
        f"{a}那把伞是{x}的，印着{p}。|{a}的伞上画着{p}，底色是{x}。|{a}买了把{x}的伞，图案是{p}。",
        f"{a}也买了把伞，伞面挺好看的。|{a}那把伞很好认，伞面上有图案。",
    )
    s.say(f"{b}的伞上印了{q}，底色是{y}。|{b}选了把{y}的伞，上面有{q}。")
    if s.rng.randrange(2):
        return s.ask(
            f"{a}的伞是什么颜色，画了什么？|{a}那把伞的底色和图案是什么？|{a}的伞啥颜色，印着啥？",
            f"请依次说说{a}那把伞的颜色、花样。|{a}拿的伞什么色，上面是什么图案？",
            (t, x),
            (t, p),
            mix=True,
        )
    return s.ask(
        f"{a}的伞画了什么，底色是什么？|{a}那把伞的图案和颜色分别是啥？|{a}的伞上印了什么，伞是什么色？",
        f"先说{a}的伞面图案，再说底色。|{a}买的伞有啥图案，配了什么颜色？",
        (t, p),
        (t, x),
        mix=True,
    )


def _indirect_location(s: _Scene) -> Exercise:
    a, b = s.draw(_NAME)
    x, y = s.draw(_THING)
    p, q = s.draw(_SPOT)
    s.say(f"{a}把{x}寄存在我这儿了。|{x}是{a}暂时放在我这儿的。")
    s.say(f"{b}留在我这里的是{y}。|{b}则托我保管{y}。")
    (t,) = s.bind(
        ((x, p), (y, q)),
        "我刚把{k}收在了{v}。|{k}就放在{v}，很好找。|我把{k}放到了{v}。|{k}就搁在{v}，随时可以拿。",
        "我刚把{k}收起来了。|{k}我也找好地方放了。",
    )
    return s.ask(
        f"{a}寄存的东西放哪儿了？|要拿{a}留给我保管的东西，该去哪儿找？|{a}那件东西我放哪了？",
        f"{a}托我收着的东西现在在哪个位置？|我把{a}寄放的物品搁在什么地方？",
        (t, p),
        mix=True,
    )


def _indirect_owner(s: _Scene) -> Exercise:
    a, b = s.draw(_NAME)
    x, y = s.draw(_COLOR)
    p, q = s.draw(_PATTERN)
    s.say(f"{x}那本相册封面有{p}。|{x}相册的封面上印的是{p}。")
    s.say(f"{y}的相册上面画着{q}。|有本相册是{y}的，封面是{q}。")
    (t,) = s.bind(
        ((x, a), (y, b)),
        "我把{k}那本送给了{v}。|{v}收到的是{k}的相册。|我把{k}的相册送给了{v}。|{v}拿到的礼物是{k}那本相册。",
        "{k}的相册也已经送人了。|那本{k}的，我也送出去了。",
    )
    return s.ask(
        f"封面有{p}的相册送给谁了？|谁收到了画着{p}的那本相册？|带{p}图案那本给谁了？",
        f"拿到封面印了{p}的相册的人是谁？|我把有{p}的那本相册送给了哪位？",
        (t, a),
        mix=True,
    )


def _pronoun(s: _Scene) -> Exercise:
    a, b = s.draw(_NAME)
    x, y = s.draw(_THING)
    people = s.rng.sample(((a, x), (b, y)), 2)
    for when, (who, item) in zip(("上午", "下午"), people):
        s.say(f"我{when}在门口碰见了{who}。|{who}{when}来过我家一趟。|{when}来找我的是{who}。")
        omitted = "这回人家还给我带了样东西。|对方顺路给我捎了份礼物。"
        i = s.say(
            f"这回人家特意把{item}带来了。|对方还带了{item}给我。"
            f"|人家带来的东西是{item}，我挺惊喜的。|这一位带来的是{item}，让我收好。",
            omitted if who == a else None,
        )
        if who == a:
            t, period = i, when
    return s.ask(
        f"{a}带了什么给我？|{period}那位给我带了什么？|{a}送来的具体是什么东西？",
        f"我从{a}手里收到了哪样东西？|还记得{a}来找我时捎来的是什么吗？",
        (t, x),
        linked=True,
    )


def _his_idea(s: _Scene) -> Exercise:
    a, b = s.draw(_CITY)
    x, y = s.draw(_ACTIVITY)
    male, female = ("我弟", "我姐") if not s.split else ("我哥", "我妹")
    first, second = s.rng.sample(((male, "他"), (female, "她")), 2)
    who, pronoun = first
    other, their = second
    s.say(f"{who}刚从{a}回来，准备休息一阵。|昨天{who}从{a}回来了。")
    t = s.say(
        f"{pronoun}说最近想试试{x}。|{pronoun}给自己定了个目标，想坚持{x}。|{pronoun}想找点事做，打算{x}。",
        f"{pronoun}说想培养一个新的爱好。|{pronoun}也想试试新鲜事。",
    )
    s.say(f"{other}还在{b}，年底才回来。|我问了{other}，现在还留在{b}呢。")
    s.say(f"{their}说自己最近想试试{y}。|{their}打算有空就{y}。")
    if s.rng.randrange(2):
        s.turns = s.turns[2:] + s.turns[:2]
        t += 2
    return s.ask(
        f"{who}最近想做什么？|{who}想尝试的活动是什么？|从{a}回来的那位打算干点什么？",
        f"我说{who}最近对什么活动有兴趣？|在爱好这事上，{who}有什么打算？",
        (t, x),
        linked=True,
    )


def _quantity(s: _Scene) -> Exercise:
    a, b, c = s.draw(_NAME, 3)
    x, y, z = s.draw(_COUNT, 3)
    (t,) = s.bind(
        ((a, x), (b, y), (c, z)),
        "给班里捐书，{k}捐了{v}。|{k}这次一共捐了{v}书。|{k}捐的书我数过了，有{v}。"
        "|{k}捐的书有{v}，刚送到。|{k}一口气捐了{v}书。"
        "|{k}这边捐了{v}书，都是新的。|{k}捐的书是{v}，已经记下了。",
        "{k}也给班上捐了书。|{k}这次还捐了一些旧书。",
    )
    return s.ask(
        f"{a}捐了几本书？|{a}捐的书有多少本？|我说{a}一共捐了多少本书？",
        f"这回{a}送给班里的书是几本来着？|捐书的时候，记在{a}名下的有几本？",
        (t, x),
        mix=True,
    )


def _price(s: _Scene) -> Exercise:
    a, b, c = s.draw(_THING, 3)
    x, y, z = s.draw(_COST, 3)
    (t,) = s.bind(
        ((a, x), (b, y), (c, z)),
        "我在旧货摊买的{k}花了{v}。|摊主卖的{k}要价不高，{v}就买下了。|我花{v}买了{k}，是旧的。"
        "|{k}我花了{v}，也是淘来的。|二手{k}是{v}买的。"
        "|另外买的{k}花了{v}。|我还花{v}买了{k}。",
        "我在旧货摊买了{k}，还讲了价。|那个摊位的{k}是我买的。",
    )
    return s.ask(
        f"我买{a}花了多少钱？|{a}是多少钱买的？|买{a}我具体花了多少？",
        f"我当时掏了多少钱买下{a}？|我说过买{a}具体付了多少吗？",
        (t, x),
        mix=True,
    )


def _next_stop(s: _Scene) -> Exercise:
    a, b, c, d = s.draw(_PLACE, 4)
    s.say(f"我昨天第一站去了{a}，第二站是{b}。|我先逛了{a}，接着去了{b}。")
    t = s.say(
        f"从{b}出来我直接去了{c}。|离开{b}，下一站就是{c}。|紧接着我又跑了趟{c}。",
        f"从{b}出来我还在别的地方停了一站。|离开{b}我又顺路去了个地方。",
    )
    s.say(f"最后才去{d}，到那儿天都黑了。|逛完那一站，我才去最后一站{d}。")
    return s.ask(
        f"{b}之后紧接着去哪了？|我离开{b}后的下一站是哪儿？|刚从{b}出来我就去了哪里？",
        f"紧挨着{b}后面的那一站是什么地方？|我从{b}出来先去了哪一站？",
        (t, c),
        linked=True,
    )


def _previous_stop(s: _Scene) -> Exercise:
    a, b, c, d = s.draw(_PLACE, 4)
    s.say(f"我今天最先去的是{a}。|今天跑了好几个地方，先去了{a}。")
    t = s.say(
        f"然后是{b}，从那儿直接去了{c}。|下一站我去了{b}，紧接着去了{c}。|我又去了{b}，出来就直奔{c}。",
        f"中间还去了一个地方，然后才去{c}。|第二站办了点儿事，第三站才是{c}。",
    )
    s.say(f"离开{c}我还去了趟{d}。|最后又去了{d}，这才回家。")
    return s.ask(
        f"去{c}之前的上一站是哪儿？|我是从哪里直接去的{c}？|排在{c}前面那一站是哪儿？",
        f"我刚离开哪个地方就去了{c}？|紧挨着{c}之前，我去的是哪里？",
        (t, b),
    )


def _queue(s: _Scene) -> Exercise:
    a, b, c, d = s.draw(_NAME, 4)
    t = s.say(
        f"我们四个轮流发言，{a}第一个上台。|这次有四个人发言，打头阵的是{a}。",
        "一共有四个人发言，第一位讲得特别快。|今天四个人上台发言，第一位讲了两分钟。",
    )
    s.say(f"第二个是{b}，第三个轮到{c}。|中间两位，先是{b}发言，然后是{c}。")
    u = s.say(
        f"最后上台发言的是{d}。|轮到{d}发完言，这一轮就结束了。",
        "最后一位也上台讲完了，时间刚好。|第四位讲完，这一轮就结束了。",
    )
    if s.rng.randrange(2):
        return s.ask(
            "最先和最后发言的分别是谁？|谁第一个上台，谁最后一个？|开头和收尾的发言人是谁？",
            "按顺序说说第一位和第四位发言人的名字。|是谁打头阵，最后又轮到了谁？",
            (t, a),
            (u, d),
        )
    return s.ask(
        "谁最后发言，谁最先发言？|先说收尾的，再说头一个上台的，分别是谁？|最后和最开始发言的依次是谁？",
        "先报第四位发言人的名字，再报第一位的。|最后上台的是谁，开场那位又是谁？",
        (u, d),
        (t, a),
    )


def _before_after(s: _Scene) -> Exercise:
    a, b, c, d = s.draw(_NAME, 4)
    t = s.say(
        f"今天排队交表，{a}就排在{b}前一位。|{b}是紧跟着{a}来交表的。",
        f"今天交表的时候，{b}前面还排着一个人。|{b}排第二个交表，前面那位到得特别早。",
    )
    u = s.say(
        f"{b}后面紧挨着的是{c}。|{b}刚交完，紧接着就轮到{c}。",
        f"排在{b}后面的那位也交完了。|紧跟{b}的那个人交表时出了点小岔子。",
    )
    s.say(f"又过了几个人，才轮到{d}交表。|再往后隔了好几位，{d}才排到。")
    return s.ask(
        f"紧挨着{b}的前一位和后一位分别是谁？|谁排在{b}正前面，谁排在正后面？|{b}前后紧挨着哪两个人？",
        f"交表时，在{b}前一个和后一个的各是谁？|先说紧挨{b}的前一人，再说后一人。",
        (t, a),
        (u, c),
        linked=True,
    )


def _different_days(s: _Scene) -> Exercise:
    a, b, c = s.draw(_MEAL, 3)
    day, other, third = s.rng.sample(("前天", "昨天", "今天"), 3)
    (t,) = s.bind(
        ((day, a), (other, b), (third, c)),
        "我{k}午饭吃的是{v}，分量刚好。|{k}中午我点了{v}，味道挺不错。|{k}那顿午餐是{v}。"
        "|我{k}中午吃了{v}，是同事推荐的。|{k}午餐点的是{v}，还挺香。"
        "|{k}中午我吃了{v}，没加辣。|我{k}的午饭是{v}。",
        "我{k}午饭就在楼下吃的。|{k}中午我点了份外卖，味道不错。",
    )
    return s.ask(
        f"我{day}的午餐是什么？|{day}中午吃的什么来着？|我{day}午饭点了啥？",
        f"我刚才讲{day}午饭吃了哪样东西来着？|说回{day}，中午我吃了什么？",
        (t, a),
        mix=True,
    )


_FAMILIES = (
    _meal,
    _ordered_by,
    _drinks,
    _storage,
    _contents,
    _moved,
    _was_at,
    _handoff,
    _lender,
    _borrower,
    _preference,
    _dislike,
    _change,
    _first_choice,
    _cancelled,
    _correction,
    _retime,
    _schedule,
    _appointment,
    _route,
    _weather,
    _routine,
    _source,
    _reported_person,
    _suggestion,
    _channel,
    _reason,
    _happy,
    _upset,
    _duties,
    _organizers,
    _pet_name,
    _kin,
    _color,
    _clue,
    _features,
    _indirect_location,
    _indirect_owner,
    _pronoun,
    _his_idea,
    _quantity,
    _price,
    _next_stop,
    _previous_stop,
    _queue,
    _before_after,
    _different_days,
)


def sample(rng: Random, heldout: bool = False) -> Exercise:
    """Draw one scene. Missing evidence occurs in approximately 15% of draws."""
    generate = rng.choice(_FAMILIES)
    return generate(_Scene(rng, heldout, rng.random() < 0.15, generate.__name__[1:]))
