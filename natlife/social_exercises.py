"""Conversational follow-ups about people, relationships and speaking roles.

The outer voice is always the user. Within quotes, the speaker and addressee
are bound locally. Paired scenes can omit the evidence for just one query.
"""

from __future__ import annotations

from random import Random

from .fact_exercises import Exercise


def _bank(train: str, heldout: str):
    return tuple(train.split()), tuple(heldout.split())


_PERSON = _bank(
    "周简 李遥 许禾 林青 何冉 顾川 小郝 阿南 小柯 小黎 晓燕 张遥 梁辰 沈音 小秦 "
    "阿坤 程诺 范晓晴 赵岩 老冯 程叔 袁阿姨 柏舟 刘姐 小安 林阿姨 杨森 老陆 "
    "唐叔 陆珊 孟扬 阿兰 小池 阿鹏 胡杰 小杜 方雅 季明 余帆 杨思远 王小琴 "
    "童乐 杜小雨 宋阿姨 潘宁 蔡姐 何师傅 钱哥 阿泰 景文 叶莉 小孟 周师傅 "
    "江宁 乐言 夏桐 黄海燕 丁一 彭飞 刘远 乔珊 小卢 陈叔 马姐 苏晨 柳清",
    "赵星 王茜 阿玲 小郑 钱姐 关旭 江然 小金 柯洋 阿斌 侯爷爷 洪姨 方远 "
    "沈薇 陶子 华宁 小梅 江勇 孙阿姨 林果 吴小蕾 陈师傅 叶非 秀英 段晴",
)
_NEUTRAL = _bank(
    "阿岚 阿越 小诺 小可 文文 木子 辰辰 小圆 小川 诺诺 小禾 阿冬 小乐 小易 "
    "小宁 小星 晨曦 小凡 小贝 可心 飞飞 嘉嘉",
    "小秋子 元元 一一 阿飞 小风 小雨点 田田 佳音 林林 小童",
)
_ALIAS = _bank(
    "小麦 阿九 蓝莓 阿满 竹子 皮蛋 山茶 阿树 桔子 大米 小新 小葵 六六 云朵儿 "
    "栗子 小桃 贝壳 小鱼 麻团 飞鱼 阿宝 松子 小北 西瓜皮 阿七 小卷 糖豆 西西",
    "小雀 阿喜 葡萄干 小芽 泡芙 椰子 风铃 小宇 布谷 阿梨 豆苗 土豆",
)
_KIN = _bank(
    "表姐 堂弟 舅舅 叔叔 姑姑 妹妹 姨妈 婶婶 姐姐 爷爷 大伯 表哥 堂妹 外甥 "
    "堂哥 弟弟 小姨 婶子 大姨 姑妈",
    "表弟 堂姐 姑父 伯母 嫂子 侄女 姨父 舅妈 哥哥 外甥女",
)
_PEER = _bank(
    "同事 室友 邻居 老同学 搭档 发小 球友 同桌 牌友 队长 老师",
    "校友 合伙人 组长 同学 班长 教练 同乡",
)
_CAST = _bank(
    "列车员 水手 画家 店长 厨师 邮差 船长 侦探 导游 魔术师 旅客 服务员 医生 "
    "护士 记者 摄影师 棋手 老板 裁缝 售货员 探险家 管家 司机 鼓手 歌手 舞者 "
    "工程师 修表匠 驿站掌柜 老船工 木匠 送报员 书店店员 快递员 牧羊人 消防员",
    "花匠 乘客 教授 诗人 牙医 渔夫 维修工 店小二 修鞋匠 飞行员 舵手 调音师 管理员 场务 演奏家 护林员",
)
_JOB = _bank(
    "做海报 搬道具 清点人数 接电话 准备茶水 领队 发节目单 选音乐 订蛋糕 "
    "搭台子 排座次 拍集体照 买车票 接人 拿快递 订花 打扫教室 记账 做字幕 "
    "搬音箱 带路 整理照片 招呼客人 给大家化妆 取道具 开场 关灯 拿钥匙",
    "调灯光 安排车辆 写通知 统计票数 借场地 看行李 分礼物 开门 拉幕 发号码牌 "
    "买零食 确认名单 画背景 订酒店",
)
_PROP = _bank(
    "草帽 皮箱 怀旧相机 红围脖 扇子 金属哨子 竹篮 手杖 工具箱 黑伞 木剑 "
    "小提琴 油灯 白手套 假花 望远镜 旧报纸 小鼓 烛台 线装书 话筒 大衣 "
    "文件袋 小木盒 木笛 绳子 罗盘 小黑板",
    "帆布袋 大喇叭 纸风筝 手摇铃 茶壶 水桶 徽章 丝巾 长笛 地图册 折扇 灯笼",
)
_GIFT = _bank(
    "手链 茶叶 毛线帽 拼图 八音盒 帆布包 明信片 模型船 围棋 果篮 咖啡豆 "
    "台灯 小夜灯 彩色铅笔 洋娃娃 一套漫画 手工香皂 木雕 水彩笔 拍立得 暖手宝 "
    "胸针 棒球帽 音乐盒 小音箱 蛋黄酥 随身听 绘本 风景画 盆栽 卡包 书签",
    "墨镜 急救包 串珠 纸扇 零钱包 大熊玩偶 绿萝 手工皮带 旅行杯 发卡 调色盘 桌游",
)
_PLACE = _bank(
    "南广场 钟楼底下 客运站 街角那家花店 桥头 北门口 江堤边 西门岗亭 "
    "操场边 校门口 老槐树下 电影院门口 红砖楼下 海边栈道 咖啡店门口 老车站 "
    "河边长椅 社区中心 后门口 石桥边 地铁口 东广场 商场一楼 小卖部旁边 "
    "码头入口 书城门口 湖心亭 路口的报摊 新开的面馆 便利店门口",
    "西广场 南门外 天桥底下 老厂房前 篮球场边 音乐厅门口 北站 三号出口 "
    "邮筒旁边 香樟树下 小剧场门口 美院后街 儿童公园门口",
)
_TIME = _bank(
    "明早八点 下午两点半 后天傍晚 明晚七点 周末中午 周日下午 周五晚上 "
    "下周二早上 周六上午 明天午休时 周四傍晚 下周一中午 周三晚上",
    "明天早饭后 周六傍晚 礼拜天下午 周二晚上 星期五中午 下周三早上 下周四下午",
)
_WORDS = _bank(
    "我先来 还有座位吗 明天见 等一下 我回来了 出发吧 别急 我有办法 再试一次 "
    "你听见了吗 谁在敲门 该吃饭了 太好了 又见面了 请进 还有人吗 跟我走 "
    "我找到路了 你冷不冷 这是哪儿 快看外面 风停了 有人来了 快跑",
    "走这边 先别走 我来开门 请坐 你迟到了 要下雪了 刚好赶上 借过一下 别回头 轮到我了 不用担心 船靠岸了",
)
_EVENT = _bank(
    "聚餐 彩排 班会 联欢会 话剧排练 露营 茶会 义卖 迎新晚会 春游 小组会 "
    "毕业聚会 辩论赛 合唱比赛 手工课 合影 家庭聚会 小型演出 生日会 读诗会",
    "灯光秀 家长会 围棋赛 团建 宿舍聚餐 合唱排练 换书会 座谈会 送别会 画展",
)
_NEWS = _bank(
    "演出提前了 门票卖完了 车站搬了 比赛延期了 热水停了 食堂开门了 "
    "操场在翻修 电梯检修 老楼要拆了 周末有演出 车票降价了 教室换了 "
    "社团要招人 老街封路了 海报印好了 公交改线了 图书馆要闭馆了",
    "队服到了 乘车点变了 商场开业了 周五停课 球馆修好了 飞机晚点了 新桥通车了 活动改期了 名单出来了",
)
_FOOD = _bank(
    "蛋挞 绿豆糕 烤栗子 酸奶碗 枣糕 麻花 糖炒栗子 红豆饼 肉松卷 泡菜饼 "
    "芒果干 曲奇 小蛋糕 山药糕 甜甜圈 蓝莓派 蛋卷 南瓜饼 凤梨酥 桃酥 牛轧糖",
    "芝士挞 蛋黄派 桔子糖 红薯干 桂花糕 榴莲酥 抹茶卷 马蹄糕 米糕 苹果派",
)
_ACTIVITY = _bank(
    "学游泳 去踏青 练合唱 看球赛 逛书展 做灯笼 去赶集 学素描 看日落 看话剧 "
    "去划船 去钓鱼 看星星 看展览 去野餐 拍短片 练台词 去露营 做陶器 去赏花",
    "去滑雪 去采茶 听相声 做手工 学摄影 逛花展 看木偶戏 打保龄球 学做菜",
)
_GROUP = _bank(
    "合唱团 话剧社 跑团 登山队 轮滑社 摄影社 乐队 排球队 读书小组 篮球队 "
    "民乐团 文学社 车友会 舞蹈队 武术社 自行车队",
    "民谣社 羽毛球队 美术社 管乐团 皮划艇队 朗诵团 园艺社 鼓乐队",
)
_GIVEN = _bank(
    "宁 晨 越 青 彦 婉 文静 海涛 佳慧 乐天 建平 文清 榕 欢 荣 欣 知夏",
    "棋 琳 凡 芸 昊 言 山海 思语 嘉乐 宏飞",
)
_SURNAME = _bank(
    "常 罗 贺 朱 冯 蒋 高 曾 于 任 韦 韩 卫 茅 崔 吴 谭 陆 邵",
    "金 廖 杜 姚 石 熊 翟 冉 董 曹",
)
_ASIDE = _bank(
    "你听着会不会有点乱？ 我是不是说得太快了？ 我打字慢了点儿，你别介意。 "
    "你觉得这样安排合适吗？ 刚才有人敲门，我去看了一眼。 我说到哪儿了？ "
    "你有没有过这种经历？ 这几个人你分得清吗？ 你说巧不巧？ "
    "等会儿呀，我回条消息。 有点绕，咱们慢慢说。 我想想还有什么没说的。 "
    "你平时爱看舞台剧吗？ 说远了，接着聊刚才的。 我先喝口水，嗓子都干了。 "
    "你那边听得清吗？ 我差点忘了跟你说这事。 我今天说话有点没条理。 "
    "我家楼下的树开始落叶了。 说到这个，我倒想起件好玩的事。 我刚到家，外面可冷了。 "
    "明天会不会下雨啊？ 今天天气挺好，我想出去走走。 等等，刚才信号断了一下。 "
    "有人给我打电话，刚挂。 有时候真搞不懂大家在想什么。 你先不用评价。 "
    "你先听我把这段说完。 对了，晚上吃点什么好呢？ 我最近又开始听老歌了。",
    "我是不是越讲越乱了？ 还有个小插曲，差点就漏了。 我表达得还算清楚吗？ "
    "等我一下，刚刚手机没声了。 我缓一缓再往下说。 说了这么多你会不会无聊？ "
    "你有碰到过相似的事吗？ 你愿意听我再讲两句吗？ 我们接着上回的事聊吧。 "
    "让你选的话，你会怎么做呀？ 这两天风特别大，出门都得戴帽子。 我刚吃完饭，出来散步了。 "
    "先不说这个，你今天怎么样？ 有人按门铃，我刚去开了个门。 我突然想吃点甜的。",
)
_HEAD = _bank(
    "那 所以 诶， 嗯， 对了， 等等， 话说 回到刚才， 我再问一句， 我想想， "
    "我确认下， 照刚才说的， 这么说， 让我捋捋，",
    "哎， 那么 说回来， 再问个事儿， 我理一下， 顺便问问， 就刚刚那段， 这么一来，",
)
_TAIL = _bank("啊 呢 来着 呀", "来着啊 来着呀 来着呢")


class _Dialog:
    def __init__(self, rng: Random, heldout: bool, missing: bool, family: str):
        self.rng = rng
        self.split = int(heldout)
        self.missing = missing
        self.family = family
        self.turns: list[str] = []

    def one(self, bank):
        return self.rng.choice(bank[self.split])

    def draw(self, bank, count=2):
        return self.rng.sample(bank[self.split], count)

    def pick(self, variants: str) -> str:
        return self.rng.choice(variants.split("|"))

    def say(self, forms: str, omit: str | None = None) -> int:
        line = self.pick(forms)
        if omit is not None:
            hidden = self.pick(omit)
            if self.missing:
                line = hidden
        self.turns.append(line)
        return len(self.turns) - 1

    def facts(self, pairs, forms: str, without: str, targets=(0,)):
        """Assign paraphrases before deciding which fact the question needs."""
        variants = self.rng.sample(forms.split("|"), len(pairs))
        indices = [0] * len(pairs)
        for i in self.rng.sample(range(len(pairs)), len(pairs)):
            key, value = pairs[i]
            form = variants[i]
            omitted = self.pick(without)
            if self.missing and i in targets:
                form = omitted
            indices[i] = len(self.turns)
            self.turns.append(form.format(k=key, v=value))
        return indices

    def ask(
        self, train: str, test: str, *spans: tuple[int, str], mix=False, linked=False, follow=False
    ) -> Exercise:
        stem = self.pick((train, test)[self.split])
        head = self.one(_HEAD) if self.rng.random() < 0.43 else ""
        tail = ""
        if head and (head[0] == stem[0] or stem.startswith(("所以", "那么", "那我"))):
            head = ""
        if (
            stem.endswith(
                (
                    "谁",
                    "啥",
                    "什么",
                    "哪里",
                    "哪儿",
                    "哪位",
                    "哪个",
                    "哪一位",
                    "哪个人",
                    "哪一个",
                    "哪件事",
                    "谁了",
                    "什么人",
                )
            )
            and self.rng.random() < 0.4
        ):
            tail = self.one(_TAIL)
        mark = self.rng.choice(("？", "？", "？", "", ""))
        if len(head + stem + tail + mark) > 35:
            head = ""
        question = head + stem + tail + mark
        order = list(range(len(self.turns)))
        if mix:
            self.rng.shuffle(order)
        n = min(6 - len(order), self.rng.choice((0, 0, 0, 1, 1, 1, 1, 2, 2)))
        for aside in self.draw(_ASIDE, n):
            if follow:
                pos = 0
            elif linked:
                pos = self.rng.choice((0, len(order)))
            else:
                pos = self.rng.randrange(len(order) + 1)
            order.insert(pos, len(self.turns))
            self.turns.append(aside)
        answers = []
        if not self.missing:
            for i, value in spans:
                start = self.turns[i].index(value)
                answers.append((order.index(i), start, start + len(value)))
        return Exercise(self.family, tuple(self.turns[i] for i in order), question, tuple(answers))


def _parts(s: _Dialog, side: int):
    x, y, z = s.draw(_CAST, 3)
    a = s.one(_PERSON)
    lines = s.facts(
        (("我", x), ("你", y), (a, z)),
        "这次演出{k}来扮{v}。|台上那个{v}是{k}演的。|剧本里{k}的角色是{v}。"
        "|排练的时候{k}演{v}。|这场戏里{v}由{k}来演。|这回{k}拿到的是{v}这个角色。",
        "{k}这回也有个角色，戏份还不少。|{k}这次演的是个配角。|{k}也要上台演一段。",
        targets=(side,),
    )
    return lines[side], (x, y)[side]


def _my_role(s: _Dialog) -> Exercise:
    return s.ask(
        "我演谁|我这回拿到的是什么角色|说说我扮的是谁|剧里安排我演什么|那我是什么身份|我来演哪个",
        "我在戏里是干什么的|我上台要扮成谁来着|刚才给我分的角色是什么|我这边扮演的是哪位",
        _parts(s, 0),
        mix=True,
    )


def _your_role(s: _Dialog) -> Exercise:
    return s.ask(
        "你演谁|你呢，分到什么角色了|戏里你是什么身份|这回让你扮谁了|你来演哪个|刚才说你演什么",
        "轮到你上台得扮成哪一位|给你的那个角色叫什么|你在戏里是干什么的|你负责出演谁",
        _parts(s, 1),
        mix=True,
    )


def _our_names(s: _Dialog) -> Exercise:
    mine, yours = s.draw(_ALIAS)
    t = s.say(
        f"咱们聊天时你就叫我{mine}好了。|我想让你喊我{mine}，听着亲切。|叫我{mine}吧，别连名带姓地叫。",
        "你平时就喊我的小名吧。|我想让你给我起个好记的称呼。",
    )
    u = s.say(
        f"我以后喊你{yours}，你觉得怎么样？|你的小名就定成{yours}吧。|我给你起了个昵称，叫{yours}。",
        "我也想给你取个好听的小名。|我以后也用昵称叫你吧。",
    )
    if s.rng.randrange(2):
        return s.ask(
            "你叫我什么，我又叫你什么|咱俩的小名分别是啥，先说我的|我的昵称和你的昵称分别是什么",
            "先报我的小名，再报你的|平时你怎么喊我，我怎么喊你",
            (t, mine),
            (u, yours),
            mix=True,
        )
    return s.ask(
        "我叫你什么，你叫我什么|先说你的小名，再说我的|你的昵称和我的昵称各是什么",
        "咱们互相怎么称呼，先说我给你取的|你的小名叫啥，我的小名呢",
        (u, yours),
        (t, mine),
        mix=True,
    )


def _call_me(s: _Dialog) -> Exercise:
    old, new, other = s.draw(_ALIAS, 3)
    s.say(f"一开始我说过，叫我{old}就行。|咱们刚认识时，你一直喊我{old}。")
    s.say(f"我还是照旧叫你{other}。|你那边不变，我喊你{other}就好。")
    t = s.say(
        f"不过我想换个称呼，以后叫我{new}吧。|别喊我{old}了，我更喜欢你叫我{new}。"
        f"|说回我，以后你喊{new}就行，原来的不用了。",
        f"不过以后不要再叫我{old}了。|我的小名想换一个，原来那个先别喊了。",
    )
    return s.ask(
        "现在你该叫我什么|怎么称呼我来着|我想让你喊我啥|我要你以后怎么叫我|现在喊我什么好",
        "换过以后我的昵称是什么|再见到我你要怎么喊|咱俩说好你怎么称呼我",
        (t, new),
    )


def _call_you(s: _Dialog) -> Exercise:
    old, new, mine = s.draw(_ALIAS, 3)
    s.say(f"我之前给你起的小名是{old}。|我记得之前一直叫你{old}。")
    t = s.say(
        f"这次给你改个昵称，改成{new}。|我不喊你{old}了，换成{new}怎么样？就这么定了。"
        f"|从现在起我管你叫{new}，以前那个不算了。",
        f"以后我不想再喊你{old}，准备给你换个称呼。|你的昵称我打算换掉。",
    )
    s.say(f"你叫我{mine}就好，我的不改。|我自己的昵称还是{mine}，就用这个。")
    return s.ask(
        "我现在该怎么叫你|给你改成什么昵称了|你的小名换成啥了|我打算以后喊你什么",
        "你还记得我新给你取的名字吗|我现在管你叫什么来着|你最新的称呼是哪一个",
        (t, new),
    )


def _our_tasks(s: _Dialog) -> Exercise:
    x, y, z = s.draw(_JOB, 3)
    a = s.one(_PERSON)
    t, u, _ = s.facts(
        (("我", x), ("你", y), (a, z)),
        "这次{k}负责{v}，说好了啊。|{v}的活儿归{k}。|{k}的任务是{v}。"
        "|安排一下，由{k}来{v}。|分工表上写的是{k}负责{v}。",
        "{k}也有件事要做。|{k}这边的任务挺轻松。|分给{k}的活儿不难。",
        targets=(0, 1),
    )
    if s.rng.randrange(2):
        return s.ask(
            "我干啥，你干啥|我跟你各负责什么|咱俩怎么分的工，先说我|我做什么，你做什么",
            "我这边要忙什么，你那头又要忙什么|先讲我的活儿，再讲你的",
            (t, x),
            (u, y),
            mix=True,
        )
    return s.ask(
        "你做什么，我做什么|你跟我分别负责啥|咱们各干哪件事，先说你的|你干啥，我干啥",
        "先讲你的活儿再讲我的|你要忙哪件事，那我呢",
        (u, y),
        (t, x),
        mix=True,
    )


def _swap(s: _Dialog) -> Exercise:
    x, y, z = s.draw(_JOB, 3)
    a = s.one(_PERSON)
    mine = bool(s.rng.randrange(2))
    t, u = s.facts(
        (("我", x), ("你", y)),
        "开始说好{k}来{v}。|原先{k}负责{v}。|{v}一开始是{k}的活儿。|起先安排{k}去{v}。",
        "开始也给{k}安排了一项任务。|原先{k}还有件事要干。",
        targets=(int(mine),),
    )
    s.say(f"{a}就负责{z}，这个不动。|{a}还是去{z}，照旧就行。")
    s.say(
        "现在咱俩的任务对调，其他人的照旧。|我跟你换一下，咱俩互换工作。|改一下，我干你的那份，你干我的。"
    )
    if mine:
        return s.ask(
            "那我现在干啥|换完以后我负责什么|我接手的活儿是什么|这回轮到我做什么了",
            "对调之后我的任务变成了哪件|按新分工我该去做啥",
            (u, y),
            linked=True,
        )
    return s.ask(
        "现在你干啥|换过来以后你负责什么|你接手的活儿是哪件|你这回要做什么了",
        "按新分工该你做哪件事|对调之后你要忙什么",
        (t, x),
        linked=True,
    )


def _ellipsis(s: _Dialog) -> Exercise:
    a, b = s.draw(_PERSON)
    x, y = s.draw(_CAST)
    s.say("我们刚在聊大家这次都演谁。|说起排戏，咱们对一下每个人的角色吧。")
    t = s.say(
        f"{a}演{x}，戏份不多。|说好让{a}来扮{x}。|{x}那个角色是{a}拿到的。",
        f"{a}这次也参加演出。|{a}的角色没几句台词。",
    )
    s.say(f"{b}呢，演的是{y}。|至于{b}，安排的角色是{y}。|我记得{b}扮的是{y}。")
    return s.ask(
        f"那{a}呢|{a}呢|换成{a}呢|{a}那边呢|说到{a}，演的谁",
        f"再说说{a}呢|轮到{a}呢|{a}分到的呢",
        (t, x),
        follow=True,
    )


def _our_props(s: _Dialog) -> Exercise:
    a, b = s.draw(_CAST)
    x, y = s.draw(_PROP)
    mine = bool(s.rng.randrange(2))
    s.say(f"这段戏我演{a}，你演{b}。|对一下角色，你是{b}，我是{a}。")
    t, u = s.facts(
        ((a, x), (b, y)),
        "给{k}的道具是{v}。|{k}出场要拿着{v}。|{v}是给{k}准备的道具。|咱们让{k}拿{v}上台吧。",
        "{k}的道具我已经准备好了。|{k}上台也得拿样东西。",
        targets=(int(not mine),),
    )
    if mine:
        return s.ask(
            "我上台拿什么|按角色分，我的道具是啥|我该带哪样东西出场",
            "演我这个角色得拿着什么|我登场时手里该有什么",
            (t, x),
            linked=True,
        )
    return s.ask(
        "你上台拿啥|按你的角色，该给你什么道具|你出场得带上什么",
        "轮到你演的时候手里拿哪样东西|咱们准备给你的道具叫什么",
        (u, y),
        linked=True,
    )


def _portraits(s: _Dialog) -> Exercise:
    a, b, c = s.draw(_PERSON, 3)
    x, y, z = s.draw(_CAST, 3)
    t, _, _ = s.facts(
        ((a, x), (b, y), (c, z)),
        "排练时{k}扮演{v}。|这次让{k}演{v}，你觉得合适吗？|{v}选了{k}来演。"
        "|{k}在戏里的身份是{v}。|{v}这个角色给了{k}。|剧里那个{v}是{k}演的。",
        "{k}也要上台，台词不算多。|{k}在戏里演了个小角色。",
    )
    return s.ask(
        f"{a}演什么|{a}呢，是什么角色|我说{a}扮的谁|{a}在戏里是谁|{a}的角色叫什么",
        f"分到{a}手上的角色是哪位|{a}那一角演的是什么人|{a}出演的是哪一个",
        (t, x),
        mix=True,
    )


def _relative(s: _Dialog) -> Exercise:
    a, b, c = s.draw(_NEUTRAL, 3)
    x, y, z = s.draw(_KIN, 3)
    t, _, _ = s.facts(
        ((a, x), (b, y), (c, z)),
        "{k}是我{v}，我们经常见面。|我{v}叫{k}，名字很好记。|说到家里人，{k}是我{v}。"
        "|我给你提过{k}吧？那是我{v}。|我的{v}叫{k}。|{k}啊，就是我{v}。",
        "{k}跟我也是亲戚。|家里还有个亲戚叫{k}。|{k}也算是我们家的人。",
    )
    return s.ask(
        f"{a}是我什么人|{a}跟我啥关系|我该管{a}叫什么|{a}是我的哪位亲戚|{a}跟我是什么关系",
        f"按亲戚关系说我得喊{a}什么|我说过{a}是我的谁吗|{a}在我家是什么辈分，具体怎么称呼",
        (t, x),
        mix=True,
    )


def _relative_name(s: _Dialog) -> Exercise:
    a, b, c = s.draw(_NEUTRAL, 3)
    x, y, z = s.draw(_KIN, 3)
    t, _, _ = s.facts(
        ((x, a), (y, b), (z, c)),
        "我{k}名叫{v}，现在住得离我挺近。|{v}就是我{k}，平时挺忙的。|我{k}叫{v}。"
        "|说起来，{v}是我的{k}。|我的{k}你还记得吗？叫{v}。",
        "我{k}也住在这附近。|我最近还见到我{k}了。",
    )
    return s.ask(
        f"我{x}叫什么|谁是我{x}|我{x}叫啥名|我说的{x}是哪一个|我{x}的名字呢",
        f"还记得我那位{x}的名字吗|哪位是我的{x}来着|我提过{x}叫什么名字吗",
        (t, a),
        mix=True,
    )


def _relationship(s: _Dialog) -> Exercise:
    a, b, c, d = s.draw(_NEUTRAL, 4)
    x, y = s.draw(_PEER)
    t = s.say(
        f"{a}跟{b}常见面，{a}是{b}的{x}。|{b}有个{x}叫{a}。|{a}是{b}的{x}，俩人挺熟。",
        f"{a}和{b}本来就认识。|{b}很早就认识{a}了。",
    )
    s.say(f"{c}是{d}的{y}，我们也见过。|{d}的{y}就是{c}，难怪眼熟。")
    return s.ask(
        f"{a}是{b}的什么人|{a}跟{b}是什么关系|对{b}来说{a}是什么人|刚刚说{a}是{b}的谁",
        f"{b}跟{a}怎么认识的，{a}是{b}的什么人|按刚才的介绍，{a}是{b}的哪一位",
        (t, x),
        mix=True,
    )


def _alias(s: _Dialog) -> Exercise:
    a, b, c = s.draw(_PERSON, 3)
    x, y, z = s.draw(_ALIAS, 3)
    t, _, _ = s.facts(
        ((a, x), (b, y), (c, z)),
        "群里大家都管{k}叫{v}。|{k}的群昵称是{v}。|群里的{v}就是{k}，我才知道。"
        "|{k}在群里用的名字是{v}。|我们平时喊{k}就喊{v}。",
        "{k}在群里也用了个昵称。|{k}没用真名进群。",
    )
    return s.ask(
        f"{a}的昵称是什么|我们都怎么叫{a}|{a}在群里叫什么|大家喊{a}啥|{a}用的哪个网名",
        f"找{a}的话我在群里搜什么名字|我说过{a}的群名片上写着什么吗|群里平时怎么称呼{a}",
        (t, x),
        mix=True,
    )


def _which_friend(s: _Dialog) -> Exercise:
    a, b = s.draw(_PERSON)
    x, y = s.draw(_PEER)
    p, q = s.draw(_FOOD)
    s.say(f"{a}是我{x}，{b}是我{y}。|我{y}叫{b}，我{x}叫{a}。")
    t, _ = s.facts(
        ((x, p), (y, q)),
        "我{k}最爱吃{v}，每回都买。|{v}是我{k}最喜欢的点心。"
        "|要说我{k}最爱吃的，那就是{v}。|我{k}最喜欢吃{v}。",
        "我{k}也有最爱吃的点心。|我{k}每回都买同一种点心。",
    )
    return s.ask(
        f"{a}最爱吃什么|想买{a}最喜欢的点心该买啥|我说{a}最爱哪种点心|{a}最喜欢吃啥",
        f"有什么吃的是{a}的最爱|{a}最中意的那种点心叫什么",
        (t, p),
        linked=True,
    )


def _same_name(s: _Dialog) -> Exercise:
    name = s.one(_NEUTRAL)
    a, b = s.draw(_GROUP)
    x, y = s.draw(_GIFT)
    s.say(f"我认识两个{name}，别弄混了。|巧吧，俩朋友都叫{name}。")
    t, _ = s.facts(
        ((a, x), (b, y)),
        "{k}的那个送了我{v}。|{v}是{k}那位送我的。|我收到的{v}来自{k}那位。|在{k}的那个人给我送了{v}。",
        "{k}那位也给我带了份礼物。|在{k}的那个送了我点东西。",
    )
    return s.ask(
        f"{a}的{name}送我什么|我从{a}那个{name}手里收到了啥|说的是{a}那个{name}，送的啥",
        f"两个{name}里面，在{a}的送了我哪样东西|{a}那位{name}送给我的礼物是什么",
        (t, x),
        linked=True,
    )


def _same_surname(s: _Dialog) -> Exercise:
    surname = s.one(_SURNAME)
    left, right = s.draw(_GIVEN)
    a, b = surname + left, surname + right
    x, y = s.draw(_JOB)
    s.say(f"今天帮忙的两位都姓{surname}。|我们这儿有两个小{surname}，经常叫混。")
    t, _ = s.facts(
        ((x, a), (y, b)),
        "负责{k}的那位叫{v}。|{v}说好来{k}。|{k}这事归{v}管。|{v}的任务是{k}。",
        "负责{k}的那个也姓" + surname + "。|有一位是来{k}的。",
    )
    return s.ask(
        f"负责{x}的那位全名叫什么|哪个小{surname}负责{x}，说全名|{x}的是谁，名字说全",
        f"姓{surname}的两位里，让谁来{x}了，叫什么全名|刚提到{x}那个人的姓名是什么",
        (t, a),
        linked=True,
    )


def _family_gift(s: _Dialog) -> Exercise:
    a, b = s.draw(_NEUTRAL)
    x, y = s.draw(_KIN)
    p, q = s.draw(_GIFT)
    s.say(f"{a}是我的{x}，{b}是我的{y}。|我{x}叫{a}，我{y}叫{b}。")
    t, _ = s.facts(
        ((a, p), (b, q)),
        "我给{k}挑的是{v}。|寄给{k}的礼物是{v}。|{v}是我给{k}买的礼物。|我想了半天，给{k}买了{v}。",
        "我给{k}也备了份礼物。|寄给{k}的礼物已经到了。",
    )
    return s.ask(
        f"我给我{x}买了什么|送我{x}的是啥|我{x}的礼物是哪样|我帮{x}挑的什么礼物",
        f"我给{x}选的那份礼物是什么|我刚说送给我{x}的是哪件东西",
        (t, p),
        linked=True,
    )


def _older_younger(s: _Dialog) -> Exercise:
    a, b, c = s.draw(_NEUTRAL, 3)
    t = s.say(
        f"他们家三个孩子，最大的叫{a}。|三个人里年龄最大的是{a}。|这家有仨孩子，老大是{a}。",
        "他们家三个孩子，大的已经工作了。|三个人里年纪最大的还在外地。",
    )
    s.say(f"{b}排行第二，刚上大学。|排在中间的叫{b}，你见过的。")
    u = s.say(
        f"最小的那个是{c}。|{c}是家里的老幺。|至于{c}，是三个里面最小的。",
        "最小的还在读高中。|老幺年纪还小。",
    )
    if s.rng.randrange(2):
        return s.ask(
            "老大和老幺分别叫什么|谁年纪最大，谁最小|最大的叫啥，最小的呢",
            "先说大孩子的名字，再说小的|这家老大老三依次是哪两位",
            (t, a),
            (u, c),
            linked=True,
        )
    return s.ask(
        "最小的是谁，最大的是谁|老幺和老大分别叫什么|从小的说起，最小和最大的叫啥",
        "先说最小那个的名字，再说老大的|这家老三和老大依次是哪两位",
        (u, c),
        (t, a),
        linked=True,
    )


def _quote_parties(s: _Dialog, side: int):
    a, b, c, d = s.draw(_PERSON, 4)
    x, y = s.draw(_PLACE)
    quote = s.pick(f"我在{x}等你|我去{x}等你|我就在{x}等你过来")
    no_speaker = f"有人对{b}说“{quote}”。|{b}收到一条消息，“{quote}”。"
    no_listener = f"{a}给人留言说“{quote}”。|{a}说了句“{quote}”。"
    t = s.say(
        f"{a}对{b}说“{quote}”。|{b}收到了{a}的消息，“{quote}”。"
        f"|{a}给{b}留了句话，“{quote}”。|{b}听见{a}跟自己说“{quote}”。",
        (no_speaker, no_listener)[side],
    )
    s.say(f"{c}跟{d}说“我在{y}等你”。|{d}收到{c}的留言，“我去{y}等你”。")
    return t, (a, b)[side], x, quote


def _quoted_i(s: _Dialog) -> Exercise:
    t, name, place, line = _quote_parties(s, 0)
    return s.ask(
        f"“{line}”这个我是谁|谁说要在{place}等人|在{place}等人的叫什么|提到{place}的那句是谁说的",
        f"说“{line}”的是哪位|约在{place}的那句话里，“我”指哪一个人",
        (t, name),
        mix=True,
    )


def _quoted_you(s: _Dialog) -> Exercise:
    t, name, place, line = _quote_parties(s, 1)
    return s.ask(
        f"“{line}”里的你指谁|说在{place}等，是等谁|谁被约去{place}了|提到{place}那句是说给谁听的",
        f"“{line}”这句话说给了哪位|要去{place}赴约的那个“你”是指哪一位",
        (t, name),
        mix=True,
    )


def _quote_gift(s: _Dialog) -> Exercise:
    a, b, c, d = s.draw(_PERSON, 4)
    x, y = s.draw(_GIFT)
    t = s.say(
        f"{a}给{b}发消息说“我给你买了{x}”。|{b}收到{a}的短信，“我给你挑了{x}”。"
        f"|{a}对{b}说“我送你的礼物是{x}”。",
        f"我听到有人说“我给你买了{x}”。|有条短信里说“我送你的礼物是{x}”。",
    )
    s.say(f"{c}对{d}说“我给你准备了{y}”。|{d}收到{c}的消息，“我给你买了{y}”。")
    if s.rng.randrange(2):
        return s.ask(
            f"{x}是谁送给谁的|谁给谁买了{x}|说{x}那句里，我和你分别是谁",
            f"关于{x}，先说送礼人，再说收礼人|提到{x}时，发话和听话的分别是哪位",
            (t, a),
            (t, b),
            mix=True,
        )
    return s.ask(
        f"{x}是谁收到的，谁送的|说到{x}，先说收礼的再说送的|提到{x}那句里的你和我各是谁",
        f"关于{x}，先报收礼人的名字再报送礼人的|说{x}时，被送礼物的和送礼物的是谁",
        (t, b),
        (t, a),
        mix=True,
    )


def _who_said(s: _Dialog) -> Exercise:
    a, b, c = s.draw(_PERSON, 3)
    x, y, z = s.draw(_WORDS, 3)
    t, _, _ = s.facts(
        ((x, a), (y, b), (z, c)),
        "“{k}”这句是{v}说的。|{v}朝我喊了句“{k}”。|我听见{v}说“{k}”。"
        "|{v}当时的原话是“{k}”。|我记得“{k}”是{v}说的。",
        "我还听见一句“{k}”。|还有人说了句“{k}”。",
    )
    return s.ask(
        f"“{x}”是谁说的|哪位说了“{x}”|谁说的“{x}”|那句“{x}”出自谁",
        f"讲“{x}”的那个人叫什么|说过“{x}”的究竟是哪一位",
        (t, a),
        mix=True,
    )


def _exact_words(s: _Dialog) -> Exercise:
    a, b, c = s.draw(_PERSON, 3)
    x, y, z = s.draw(_WORDS, 3)
    t, _, _ = s.facts(
        ((a, x), (b, y), (c, z)),
        "{k}说了句“{v}”。|“{v}”，这是{k}的原话。|轮到{k}，只说了“{v}”。"
        "|我只听见{k}说“{v}”。|{k}说的是“{v}”。",
        "{k}也说了一句，声音很轻。|{k}在旁边插了句话。",
    )
    return s.ask(
        f"{a}说了什么|{a}的原话是啥|说说{a}那句原话|{a}说的那句呢|{a}怎么说的",
        f"能复述{a}说的那句话吗|{a}当时讲了哪几个字|把{a}那句照原样说一遍",
        (t, x),
        mix=True,
    )


def _line_actor(s: _Dialog) -> Exercise:
    a, b = s.draw(_PERSON)
    x, y = s.draw(_CAST)
    p, q = s.draw(_WORDS)
    t, _ = s.facts(
        ((x, a), (y, b)),
        "这场戏里{k}是{v}演的。|{v}扮演的是{k}。|{k}这个角色由{v}出演。|安排{v}演{k}。",
        "演{k}的人已经定下来了。|{k}的扮演者刚刚选好。",
    )
    s.facts(
        ((x, p), (y, q)),
        "{k}说的台词是“{v}”。|“{v}”这句是{k}的词。|{k}出场就说“{v}”。",
        "",
        targets=(),
    )
    return s.ask(
        f"说“{p}”的演员是谁|念“{p}”那句的演员叫什么|“{p}”这句台词该哪个演员说",
        f"要讲“{p}”的那个角色是谁演的|负责念“{p}”的演员名字是什么",
        (t, a),
        linked=True,
    )


def _messenger(s: _Dialog) -> Exercise:
    a, b, c, d = s.draw(_PERSON, 4)
    x, y = s.draw(_NEWS)
    first = bool(s.rng.randrange(2))
    t = s.say(
        f"{a}告诉我{x}，说这事是听{b}讲的。|{b}先说了“{x}”，后来是{a}转告我的。"
        f"|“{x}”是{b}最先说的，传话给我的是{a}。",
        f"{a}听人说{x}，回来就转告了我。" if first else f"有人把{b}说的“{x}”转告了我。",
    )
    s.say(f"{c}告诉我{y}，说是从{d}那儿听的。|{d}先跟{c}说{y}，后来{c}告诉我了。")
    if first:
        return s.ask(
            f"“{x}”这事，最早是谁说的|“{x}”这消息最早来自谁|“{x}”是从谁那儿传出来的",
            f"关于“{x}”，最初把消息传出来的人叫什么|最先提起“{x}”的是哪一个人",
            (t, b),
            mix=True,
        )
    return s.ask(
        f"谁把“{x}”的事转告我的|直接跟我说“{x}”的是谁|“{x}”是我听谁转述的",
        f"把“{x}”的消息传到我这里的是哪位|关于“{x}”，最后是哪个人告诉我的",
        (t, a),
        mix=True,
    )


def _pass_it_on(s: _Dialog) -> Exercise:
    a, b, c, d, e, f = s.draw(_PERSON, 6)
    x, y = s.draw(_EVENT)
    t = s.say(
        f"{a}托{b}通知{c}来参加{x}。|{b}受{a}委托，去通知{c}来{x}。|{x}的事，{a}让{b}转告{c}。",
        f"{a}托人通知{c}参加{x}。|{a}已经请人给{c}捎了{x}的消息。",
    )
    s.say(f"{d}让{e}通知{f}参加{y}。|{y}那边，{e}受{d}委托去通知{f}。")
    return s.ask(
        f"{x}这事谁帮忙传的话|{a}托谁去通知{c}|谁负责通知{c}参加{x}|{a}是请谁去捎的话",
        f"{a}和{c}中间负责传话的叫什么|关于{x}，受托去通知人的那位是谁",
        (t, b),
        mix=True,
    )


def _who_asked(s: _Dialog) -> Exercise:
    a, b, c, d = s.draw(_PERSON, 4)
    x, y = s.draw(_ACTIVITY)
    t = s.say(
        f"{a}问{b}“你想不想{x}？”|{b}听到{a}问自己“要一起{x}吗？”|“要不要{x}？”这是{a}问{b}的。",
        f"有人问{b}“想不想{x}？”|{b}收到一条邀请，问要不要{x}。",
    )
    s.say(f"{c}问{d}“一起{y}怎么样？”|“要不要{y}？”这是{c}问{d}的。")
    return s.ask(
        f"谁问{b}要不要{x}|提议{x}的人是谁|{x}是谁先开口问的|问{b}的那个人叫什么",
        f"发出{x}这个邀请的是哪位|主动问{b}想不想{x}的叫什么名字",
        (t, a),
        mix=True,
    )


def _delivery(s: _Dialog) -> Exercise:
    a, b, c, d, e, f = s.draw(_PERSON, 6)
    x, y = s.draw(_GIFT)
    t = s.say(
        f"{a}拜托{b}把{x}送给{c}，说是生日礼物。|{b}跑了一趟，替{a}把{x}交给了{c}。"
        f"|{a}给{c}买了{x}，托{b}带过去了。",
        f"{a}托人把{x}捎给了{c}。|{c}收到的{x}是{a}找人送过去的。",
    )
    s.say(f"{e}替{d}跑了个腿，把{y}送到了{f}手里。|{d}给{f}买了{y}，让{e}带过去了。")
    return s.ask(
        f"{x}是托谁带的|{a}找谁给{c}送礼物|谁帮{a}跑的腿|把{x}送过去的中间人是谁",
        f"替{a}把{x}捎过去的人叫什么|帮忙把{x}带给{c}的是哪一位",
        (t, b),
        mix=True,
    )


def _new_recipient(s: _Dialog) -> Exercise:
    a, b, c = s.draw(_PERSON, 3)
    x, y = s.draw(_GIFT)
    s.say(f"你觉得{x}拿来送人合适吗？我本来是想送给{a}的。|我给{a}挑了{x}，还没送出去。")
    t = s.say(
        f"后来想想不太合适，我把{x}送给{b}了。|{a}已经有了，那份{x}最后给了{b}。"
        f"|我改了主意，{x}转送给了{b}。",
        f"{a}说用不上，我就把{x}送给别人了。|我换了个收礼人，{x}没给{a}。",
    )
    s.say(f"{c}收到的才是{y}，那份我没换过。|至于{y}，我还是照原计划送给了{c}。")
    return s.ask(
        f"所以{x}最后归谁了|{x}后来送谁了|到底谁收到了{x}|{x}改送给谁了",
        f"最终拿到{x}的那个人叫什么|换了人以后，{x}是送给哪位的",
        (t, b),
    )


def _gift_direction(s: _Dialog) -> Exercise:
    a, b = s.draw(_PERSON)
    x, y, z = s.draw(_GIFT, 3)
    t = s.say(
        f"{a}过生日那天，我送给{a}的是{x}。|我给{a}的生日礼物是{x}。|{x}是我买来送给{a}的。",
        f"我也给{a}送过一份礼物。|{a}生日时收到了我准备的礼物。",
    )
    u = s.say(
        f"我过生日的时候，{a}倒是送了我{y}。|{a}送给我的是{y}。|我从{a}那儿收到的礼物是{y}。",
        f"{a}也给我送过礼物。|我也收到了{a}的回礼。",
    )
    s.say(f"另外一份{z}是{b}送我的，一直没舍得拆。|{b}还给我寄来了{z}。")
    if s.rng.randrange(2):
        return s.ask(
            f"我送{a}什么，{a}送我什么|我和{a}互送了什么，先说我送的|先说我送给{a}的，再说我收到的",
            f"我给{a}挑了什么，又从{a}那收到了什么|和{a}交换的礼物，按我送、我收的次序说",
            (t, x),
            (u, y),
        )
    return s.ask(
        f"{a}送我什么，我送{a}什么|跟{a}互送礼物，先说我收到的再说我送的",
        f"从{a}那儿拿到什么，给{a}的又是什么|先报{a}送我的礼物，再报我送给{a}的",
        (u, y),
        (t, x),
    )


def _meeting_moved(s: _Dialog) -> Exercise:
    a, b = s.draw(_PERSON)
    x, y, z = s.draw(_PLACE, 3)
    s.say(f"我跟{a}约了见面，开始说好去{x}等。|一开始我和{a}定的碰头地点是{x}。")
    t = s.say(
        f"{a}怕我找不到路，刚发消息改在{y}见了。|刚跟{a}商量了一下，改去{y}碰面。"
        f"|我和{a}最后选了{y}，原来的地方不去了。",
        f"{a}刚说换个地方碰头，不去{x}了。|我跟{a}已经换了见面地点，旧的别记了。",
    )
    s.say(f"我和{b}另有约，还是在{z}见，这个没变。|跟{b}说好的碰头地点是{z}，别记串了。")
    return s.ask(
        f"现在去哪儿见{a}|我跟{a}改到哪儿碰头了|等{a}的话该去哪|{a}现在约我在哪见",
        f"照后来说的，跟{a}见面得去什么地方|和{a}换完以后的见面地点是哪儿",
        (t, y),
    )


def _meeting_initial(s: _Dialog) -> Exercise:
    a, b = s.draw(_PERSON)
    x, y, z = s.draw(_PLACE, 3)
    t = s.say(
        f"最早我跟{a}说，要不咱们就在{x}见吧。|原先{a}约我在{x}碰头。|我和{a}本来定的是{x}。",
        f"我和{a}最早定过一个见面的地方。|本来{a}约我在另一个地方碰头。",
    )
    s.say(f"{b}也约了我，想在{z}见个面聊两句。|我跟{b}约在{z}，这个时间比较晚。")
    s.say(f"后来{a}说那边太吵，咱俩就改到{y}见了。|最后我和{a}换了个地方，改在{y}见面。")
    return s.ask(
        f"{a}最开始约我在哪见|改之前我跟{a}约在哪儿|我和{a}原来定的是哪里",
        f"还没换地方前，我和{a}本来在哪儿碰面|最初说的跟{a}见面的地方是哪儿",
        (t, x),
    )


def _meeting_pair(s: _Dialog) -> Exercise:
    a, b = s.draw(_PERSON)
    x, y = s.draw(_PLACE)
    p, q = s.draw(_TIME)
    t, _ = s.facts(
        ((a, x), (b, y)),
        "跟{k}说好了在{v}碰面。|我去{v}找{k}，到时候再聊。|{k}约的地方是{v}。",
        "{k}约的地方离我有点远。|我和{k}已经选了地方见面。",
    )
    u, _ = s.facts(
        ((a, p), (b, q)),
        "见{k}的时间我记下了，是{v}。|{k}那边定在{v}。|{v}我就去跟{k}碰头。",
        "跟{k}见面的时间也定了。|我也记下了和{k}约的时间。",
    )
    if s.rng.randrange(2):
        return s.ask(
            f"我什么时候去哪见{a}|{a}约的时间和地点呢|我跟{a}几时见，在哪见",
            f"按时间、地点的顺序说说和{a}的约定|去见{a}，什么时间，在哪儿碰头",
            (u, p),
            (t, x),
            mix=True,
        )
    return s.ask(
        f"在哪儿见{a}，什么时候|跟{a}的约定，先说地方再说时间|{a}约的地点和时间呢",
        f"先说和{a}碰头的地点，然后说约的时间|和{a}见面在哪儿，什么时间",
        (t, x),
        (u, p),
        mix=True,
    )


def _replacement(s: _Dialog) -> Exercise:
    a, b, c = s.draw(_PERSON, 3)
    x, y = s.draw(_JOB)
    s.say(f"我们还有个活儿是{x}，本来交给了{a}。|说好由{a}去{x}的，我都写进名单了。")
    s.say(f"{c}那边是{y}，已经确认过了。|{y}是{c}的活儿，这个没变。")
    t = s.say(
        f"刚才{a}临时有事，请{b}替自己去{x}了。|现在换成{b}来{x}，{a}请假了。"
        f"|有人说能顶上，{a}手头那件事就交给{b}了。",
        f"{a}刚请了假，已经有人接手了。|{x}临时换了人，{a}有事来不了。",
    )
    return s.ask(
        f"现在谁去{x}|{a}的活儿谁接手了|后来换谁了|{x}最后落到谁头上|谁顶了{a}的班",
        f"变动之后谁负责{x}|替下{a}的是哪位|最后接过{a}那份差事的叫什么",
        (t, b),
        follow=True,
    )


def _answer_to_invite(s: _Dialog, accepts: bool):
    a, b, c = s.draw(_PERSON, 3)
    x = s.one(_ACTIVITY)
    s.say(f"我在群里问大家，周末要不要一起{x}？|我打算{x}，刚问了问朋友们谁愿意一起去。")
    t, u, _ = s.facts(
        (("算我一个", a), ("我就不去了", b), ("还得再看看", c)),
        "{v}回了一句“{k}”。|{v}说“{k}”。|“{k}”，这是{v}刚刚回我的。|{v}发来一条消息，说“{k}”。",
        "还有人回了一句“{k}”。|我还收到了一条回复，“{k}”。",
        targets=(0 if accepts else 1,),
    )
    return (t, a) if accepts else (u, b)


def _accepted(s: _Dialog) -> Exercise:
    return s.ask(
        "谁明确说要参加|说好一起去的是谁|谁答应了|谁说要算一个|确定去的那位叫什么",
        "刚才哪位给了肯定答复|谁已经说好要跟我去了|报名要去的是哪个人",
        _answer_to_invite(s, True),
        follow=True,
    )


def _declined(s: _Dialog) -> Exercise:
    return s.ask(
        "谁明确说不去|推掉邀请的是谁|谁拒绝了|哪个人说不参加|谁已经说了不去了",
        "回绝了我邀请的那位叫什么|谁已经确定不跟我一起了|说了不来的那个人是谁",
        _answer_to_invite(s, False),
        follow=True,
    )


def _recast(s: _Dialog) -> Exercise:
    a, b, c = s.draw(_NEUTRAL, 3)
    x, y, z = s.draw(_CAST, 3)
    s.say(f"开头排戏的时候我记得{a}演{x}。|之前不是说{x}这个角色让{a}演吗？")
    t = s.say(
        f"我刚看了下名单，记反了，{a}演{y}，{b}才演{x}。"
        f"|不对，我说错了，演{x}的是{b}，{a}演的是{y}。"
        f"|等等，{x}是{b}演的才对，{a}其实演{y}。",
        f"不对，{a}演的是{y}，演{x}的另有其人。|刚核对过，{a}扮的是{y}，不是{x}。",
    )
    s.say(f"{c}扮演{z}，这个我倒是没记错。|我还查了下{c}那一栏，演的是{z}。")
    return s.ask(
        f"所以{x}到底是谁演的|演{x}的究竟是谁|刚才纠正过，{x}是谁演来着",
        f"照改口后的说法，{x}的扮演者叫什么|查清楚以后谁才是{x}的演员",
        (t, b),
    )


def _switch_roles(s: _Dialog) -> Exercise:
    x, y, z = s.draw(_CAST, 3)
    a = s.one(_PERSON)
    t = s.say(
        f"原先我演{x}，你演{y}，记得吧？|刚开始你要演{y}，我来演{x}。",
        "原先咱俩各自分到了一个角色。|咱们两个一开始都分好了角色。",
    )
    s.say(f"{a}还是演{z}，这个角色保持不动。|别动{a}的角色，还是让人家演{z}。")
    s.say("现在咱俩换个角色吧，就你和我互换。|刚才改了，我演你那个，你接我的角色。")
    if s.rng.randrange(2):
        return s.ask(
            "换完以后我演谁，你演谁|现在我俩演谁，先说我的|现在我和你分别演哪个角色",
            "咱俩互换之后先说我扮的，再说你扮的|这会儿我的身份和你的身份分别是什么",
            (t, y),
            (t, x),
            linked=True,
        )
    return s.ask(
        "交换后你演谁，我演谁|现在你和我各自演什么|先说你现在的角色，再说我的",
        "换过来之后你扮哪位，我扮哪位|如今你和我的角色依次是哪两个",
        (t, x),
        (t, y),
        linked=True,
    )


def _seats(s: _Dialog) -> Exercise:
    a, b, c = s.draw(_PERSON, 3)
    s.say(f"拍大合照时我们都面向镜头，{c}站在我身后。|我们排好队拍照，{c}站我后面。")
    t = s.say(
        f"{a}站在我左边，跟我挨着。|紧挨着我左手边的是{a}。",
        "我左边紧挨着站了一个人。|我左手边那位离我很近。",
    )
    u = s.say(
        f"我右手边站的是{b}。|{b}就挨着我站在右边。",
        "我右边也站着一个人。|我右手边那位个子挺高。",
    )
    if s.rng.randrange(2):
        return s.ask(
            "我左边和右边各是谁|合照里，谁在我左边，谁在我右边|按我的左手到右手，说说旁边两人",
            "站我身旁的两位，先报左边再报右边|我左手侧是谁，右手侧又是谁",
            (t, a),
            (u, b),
            linked=True,
        )
    return s.ask(
        "谁站我右边，谁站我左边|我的右手边和左手边分别是哪两位|右边是谁，左边呢",
        "先讲我右侧那位，再讲左侧那位|站在我身旁的右边和左边各叫什么",
        (u, b),
        (t, a),
        linked=True,
    )


def _dialogue_reply(s: _Dialog) -> Exercise:
    a, b, c, d = s.draw(_PERSON, 4)
    x, y = s.draw(_FOOD)
    s.say(f"{a}问{b}“我去买点心，你想吃什么？”|{a}在电话里问{b}，想吃点什么？")
    t = s.say(
        f"对方回了一句“我想吃{x}”。|听到问题，对方说“帮我买{x}吧”。",
        "对方回答说自己想吃点甜的。|对方也说了想吃的点心。",
    )
    s.say(f"另一边，{c}也在问{d}想吃什么。|后来{c}又问{d}“你呢，吃点啥？”")
    s.say(f"{d}说想来点{y}。|对方回的是“给我买{y}吧”。")
    return s.ask(
        f"{b}想吃什么|{a}问到的那位想吃啥|{b}说想买什么点心",
        f"回答{a}的人点名要了哪种点心|要照{b}自己的意思，应该给{b}买什么",
        (t, x),
        linked=True,
    )


_FAMILIES = (
    _my_role,
    _your_role,
    _our_names,
    _call_me,
    _call_you,
    _our_tasks,
    _swap,
    _ellipsis,
    _our_props,
    _portraits,
    _relative,
    _relative_name,
    _relationship,
    _alias,
    _which_friend,
    _same_name,
    _same_surname,
    _family_gift,
    _older_younger,
    _quoted_i,
    _quoted_you,
    _quote_gift,
    _who_said,
    _exact_words,
    _line_actor,
    _messenger,
    _pass_it_on,
    _who_asked,
    _delivery,
    _new_recipient,
    _gift_direction,
    _meeting_moved,
    _meeting_initial,
    _meeting_pair,
    _replacement,
    _accepted,
    _declined,
    _recast,
    _switch_roles,
    _seats,
    _dialogue_reply,
)


def sample(rng: Random, heldout: bool = False) -> Exercise:
    """Draw a social follow-up. The call consumes only the supplied RNG."""
    family = rng.choice(_FAMILIES)
    return family(_Dialog(rng, heldout, rng.random() < 0.15, "social_" + family.__name__[1:]))
