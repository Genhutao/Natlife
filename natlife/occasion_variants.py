"""Additional compositional event training with optional action inflections.

No held-out prompts or answers are read. Surface aspect within a verb phrase
has a separate tag and is not part of the canonical action direction.
"""

from .occasion_lessons import BANK, REPAIR, SKY, clock, draw, pick, sample, tagged
from .occasion_model import ASK, MODES


def mark(field, s):
    return f"<{field}>{s}</>"


def action(r, past):
    if r.random() < 0.34:
        s = r.choice(BANK["activity"])
        return mark("activity", s), None
    verb, obj = pick(
        r,
        "画/水彩画 山水画 肖像 小鸟 风筝 墙画|去/赶集 旅行 面试 爬山 购物 上课|看/电影 表演 舞台剧 篮球赛 展览 日落 烟火 比赛 海豚 音乐剧 魔术|听/音乐会 讲座 报告 相声 故事 戏曲 演讲|逛/书市 集市 展会 庙会 菜市 古镇|练/瑜伽 舞蹈 单车 拳 击剑 口语 长笛 素描 吉他 钢琴 排球|学/游泳 跳舞 画画 绘画 滑冰 做菜 编程 法语 乐器|拍/照片 海鸥 夕阳 风景 纪录片 全家福 夜景 荷塘 樱花 老虎|打/网球 羽毛球 排球 桌球 篮球 扑克 太极 鼓|种/树 花 蔬菜 萝卜 薄荷|摘/葡萄 苹果 蓝莓 梨 果子 草莓 西瓜|捡/贝壳 松果 树叶 石头 玻璃瓶|帮/忙 厨|送/材料 书 牛奶 货 花 包裹 资料 快件 礼物 盒饭|买/书 票 文具 菜 衣服 奶茶 礼物 玩具|寄/信 快递 资料 包裹 贺卡|修/单车 自行车 电脑 耳机 门窗 桌椅 手机|挖/土 土豆 野菜 地瓜 沙坑|下/棋 象棋 跳棋 五子棋 国际象棋|踢/球 足球 毽子|做/志愿者 手工 报告 演示 作业 义工 菜 蛋糕 直播|开/车 会 班会 讲座|整理/档案 邮件 材料 图书 房间|搬/东西 桌子 行李 书 文件 家具 箱子|爬/山 树 楼梯|排练/节目 舞蹈 舞台剧 戏剧|参加/晚会 比赛 活动 培训 演出|唱/歌 戏|跳/舞 绳|钓/鱼 虾|散/心 步|骑/车 马 单车|办/手续 证件 业务|取/药 钱 快递 号|洗/衣服 车 碗 鞋|准备/会议 材料 考试 聚会|接/人 孩子 客户|找/人 钥匙 资料 工作|表演/小品 魔术 节目|演/戏 话剧|换/鞋 衣服 轮胎|领/奖 资料 证件|包/粽子 水饺|做/馒头 烧卖 面包",
    ).split("/")
    aspect = pick(r, "|||了|了|了|过|过|") if past else ""
    return mark("activity", verb + aspect + r.choice(obj.split())), len(verb) if aspect else None


def cast(r):
    if r.random() < 0.45:
        return draw(r, "person")
    return mark(
        "person",
        r.choice(
            "吴梁李周郑万陈蒋钱余洪方马付高张黄苏石罗孟冯范林何夏柯黄杜宁宋蒋丁章王朱凌钟董顾伊左曾郝蒋阮韩金赵"
        )
        + pick(
            r, "叔|老师|爷爷|姨|哥|姐|师傅|奶奶|同学|先生|阿姨|伯|医生|师兄|婶|外婆|太太|大哥|主任|师姐"
        ),
    )


def location(r):
    if r.random() < 0.45:
        return draw(r, "place")
    prefix = pick(
        r,
        "|||河东|报社|人民|龙湖|红星|华侨|牡丹|市|新|江北|东湖|中山|东城|民俗|紫竹|老|中心|山上|第一|胜利|工人|人民路|红河|西津|河岸|小河|南浦|海滨|滨江|江边|青云|和平|松林|北岸|西湖|青山|实验",
    )
    base = pick(
        r,
        "大学|学校|礼堂|村|小学|路|街|医院|大楼|水库|江畔|镇|湿地|浴场|博物馆|广场|馆|游泳馆|展馆|电影院|书店|艺术中心|小区|球场|体育场|学校操场|活动室|会馆|文化中心|剧院|教室|亭|山|公园|书房|工作室|单位|咖啡厅|餐厅|饭店|茶馆|面摊|小吃店|拉面馆|餐车|球馆|生活馆|车站|邮政局|小卖铺|店|青年旅社|音乐厅|少年宫|社区中心|俱乐部|树下|海滩|水边|公园门口|河边|山坡|河滩|花园|门口|码头|街口|林|书局|农场|商场|路口|草地|路桥|公园旁|集市",
    )
    return mark("place", prefix + base)


def raw(r):
    mode = r.choices(MODES[:6], [14, 41, 5, 6, 27, 7])[0]
    person, place, food, mood = cast(r), location(r), draw(r, "food"), draw(r, "feeling")
    target = r.choices(ASK[1:], (14, 14, 14, 17, 11, 10, 11, 9))[0] if mode == "query" else "none"
    query = mode in ("query", "narrow")
    day = -1 if target == "day" or r.random() < 0.56 else r.choice((0, 1, 1, 2, 3, r.randrange(3, 32)))
    period = 0 if target == "period" or r.random() < 0.53 else r.randrange(1, 6)
    sky = r.randrange(1, 9) if target != "weather" and r.random() < 0.22 else 0
    w = r.choice(SKY[sky])
    t = clock(r, day, period)
    act, pos = action(r, not query)
    if mode == "ignore":
        return tagged(
            pick(
                r,
                "我本来想|我打算|我明早要|下周我准备|我明天可能要|我希望能|他说他|她|如果我|他昨天|我没有|我没跟他们|我做梦梦到自己|书里的男主角|本来计划|我准备明天|我差点|我没去过|明天也许会|想不想一起|有时间咱们一起|不是我，是他|从来没有|我听他们说你",
            )
            + pick(r, "和|跟|约|陪")
            + person.split(">")[1].split("<")[0]
            + pick(r, "到|去|在")
            + place.split(">")[1].split("<")[0]
            + act.split(">")[1].split("<")[0]
            + pick(r, "。||？|吧|的事。")
        ), 0
    placepart = pick(r, "去|去|到|在|在|来到|跑去|在|进了|赶到|到达|去了|来到了") + place
    peer = (
        pick(r, "跟|和|和|陪|与|帮|替|给|带|同|跟着|陪着|约|约上|约了|带着")
        + person
        + pick(r, "||||||一起|一块儿|一块")
    )
    meal = (
        pick(
            r,
            "吃|吃|吃了|吃过|点了|要了|吃了一份|吃的|点的|尝了|喝了|尝|吃的是|午餐吃了"
            if period == 2
            else "吃|吃|吃了|吃过|点了|要了|吃了一份|吃了碗|吃的|点的|尝了|喝了|尝|吃的是",
        )
        + food
    )
    feeling = (
        pick(
            r,
            "心情很|我很|心里挺|我非常|我好|感觉|那时候我|感觉挺|心里有点|很|特别|有点|感到|我当时很|我当时挺|我觉得有些",
        )
        + mood
        + pick(r, "|||||的")
    )
    if query:
        use_peer = target != "person" and r.random() < 0.45
        use_place = target != "place" and r.random() < 0.54
        pair = [peer] if use_peer else []
        if use_place:
            pair.insert(r.randrange(len(pair) + 1), placepart)
        if target != "activity" and r.random() < 0.63:
            pair.append(pick(r, "||去|一起|") + act)
        elif target != "food" and r.random() < 0.43:
            pair.append(meal)
        if not pair and not t:
            pair = [placepart if target != "place" else peer]
        stem = t + w + "".join(pair)
        if mode == "narrow":
            return tagged(
                pick(
                    r, "|我说|说的是|我想问|我想说的是|就|说起来，|就是|哦，|还有，|记得应该是|我问的是"
                )
                + stem
                + pick(
                    r,
                    "那一趟|的那回|的时候|那一次|那回|的那次|那次|那天|那件事|的那次呀|那阵儿|那一场|那一餐|那年|的那顿|那一回呢",
                ),
                mode,
                target,
                day,
                period,
                sky,
            ), 0
        ask = {
            "person": "我跟谁去的|同行的有谁|我旁边那位叫什么|还有谁同行|谁去过|我和谁同去|当时身边有谁|跟我一块的是谁|我约的是谁|和我在一起的是谁|我是跟谁去吃的|跟谁去的|那人叫什么|我陪的是谁|谁跟我去的|谁也去了|我帮了谁|当时有谁在|我跟谁在那儿|一起去的人是谁|同伴是谁|是和哪位朋友去的|我当时和谁一块|对方是谁|我带谁去了",
            "place": "我去的哪儿|地方叫什么|是在哪|我去哪了|我在哪里做的|我当时在哪儿|地点是哪里|当时去了哪儿|我们在哪儿碰面的|去了哪里|我人在哪儿|去的是哪里|我是在什么地方|我在哪做的|哪家店里|哪儿做的|在哪家店吃的|在哪个地方|所在的地点叫什么|在何处|我们在哪|究竟去哪儿了|我去了哪|我去了哪家|在哪儿吃的|我去过什么地方",
            "food": "吃啥了|我那回吃的啥|我点了哪道菜|吃的是哪种食物|我吃的是什么来着|吃的啥呀|我那顿吃了什么东西|我点了啥|我吃了啥|吃了什么|我吃的是什么东西|点了什么菜|我都吃了啥|我吃过什么|吃的是什么呢|吃了什么来着|我吃啥了|我吃了什么来着|我那天吃的什么|我选的什么吃的|我当时吃的啥|我吃的啥|当时吃了啥|我点的餐是什么|我点的哪个|我吃了什么饭",
            "activity": "去干嘛|我干了什么|我是去做什么的|去了干啥|我具体干啥了|玩的什么|干了什么事|我去是为了干嘛|我忙啥呢|我做的是哪件事|我去干什么了|我到底做了什么事|我玩了啥|我在那里做了什么|干的是啥|我那时候在干嘛|我干嘛来着|做了点什么事|具体做了什么|我做的哪件事|忙了些什么|干嘛了|做的是什么|做了什么|我忙什么来着|我都做了什么|我做什么了|我在那里干什么|我是去干吗的|在忙什么",
            "feeling": "那时我什么感觉|我感受如何|我的心情呢|我情绪如何|我是什么感觉|心里什么滋味|那时候感觉如何|我是什么心情来着|我当时觉得怎么样|心情怎样|我的情绪呢|我的情绪怎么样|我有什么感觉|我觉得如何|我感觉怎样|我那时的感受是什么|我是什么情绪|我当时怎么样|当时心情怎么样|我的心情是什么|心情怎么样|我当时情绪如何",
            "day": "发生在哪天|是具体哪天|我那天是几天前去的|是在哪一天|距今几天|是在哪天呀|说的是几天前的事|那一趟是几天前|是哪天做的|发生在几天前|是多久以前|是在什么时候去的|具体哪天|是前几天|是几天前的事情|这件事是哪一天的|是哪一天的事|我到底哪天去的|那是几天之前",
            "period": "是什么时段|是在白天还是晚上|我那会儿是白天还是夜里|在一天里算什么时候|是什么时间段|我是在早上还是下午去的|那天大概几点钟|早中晚哪个时候|是早晨还是夜里|当天什么时间去的|是下午还是晚上|那趟是几点|是一天中什么时候|是哪个时段|具体时间是早上还是中午|那一顿是早午晚哪餐|是早饭还是午饭|是早上中午还是晚上|是白天还是晚上",
            "weather": "天气呢|外面什么天气|当时外面是啥天气|我说那天气候怎么样|天是什么样的|当天下不下雨|是什么样的天气|那回的天气呢|天气是什么|外头的天气如何|天气什么样|什么天气|天怎么样|天气好不好|那天是啥天气|天气怎样|我记过当时的天气吗|天气当时怎样",
        }[target]
        question = pick(r, ask)
        tail = (
            pick(
                r,
                "|||||那次|那一回|那天|那一趟|时|那会儿|的那天|那顿|的时候|那回|当时|的那次|那趟|那一回|那件事",
            )
            if pair
            else ""
        )
        clause = pick(r, "我|我|我|我们||") + stem + tail
        if r.random() < 0.16:
            q = question + "，" + pick(r, "我是问|说的是|我指|就是|这回是|只说") + clause
        else:
            q = (
                pick(
                    r,
                    "|||||我问|我说的是|我想问|帮我想想|你想想|我记不清了，|你还记得|你记得|对了，|你能不能想想|那|就|我指的是",
                )
                + clause
                + pick(r, "|，|，|，|，具体|，当时|")
                + question
            )
        return tagged(q + pick(r, "？|？|呀|？|呢|?|来着|啊？|"), mode, target, day, period, sky), 0
    p = pick(r, "我|我|我|我|我||我们")
    core = pick(
        r,
        f"{peer}{placepart}|{placepart}{peer}|{peer}{placepart}|{peer}|{placepart}|{placepart}|{placepart}|",
    )
    if r.random() < 0.32:
        body = core + meal
    else:
        body = core + act
    if r.random() < 0.28:
        body += "，" + feeling
    if r.random() < 0.28 and core:
        body = core + "，" + feeling
    if mode == "record":
        head = pick(r, "|||||||对了，|刚才|其实|那天|刚刚|顺路|上次|刚回来，|我跟你说，|记着，")
    else:
        head = pick(
            r,
            REPAIR
            if mode == "amend"
            else "那时候我还记得，|再补充一点，|就刚说的那件事，|那次其实|还有当时|有个细节忘说了，|补充下，|对了，那一次|那时|那一回|我还想起一件事，|我刚忘了说，|我前面没提到，|对了，那顿饭",
        )
        if r.random() < 0.57:
            body = pick(r, f"{peer}|{placepart}|{meal}|{feeling}|{act}")
    if w:
        w = (
            pick(
                r,
                "，当时|，外面|，那天|，天气|，天上|，那时还|，天|，正好|，那会儿|，天气是|，当时是|，那会儿是|，正|，",
            )
            + w
            + pick(r, "|||了")
        )
    s = head + (p + t if r.random() < 0.65 else t + p) + body + w + pick(r, "|。|。|。|！|啊|哦")
    out = tagged(s, mode, target, day, period, sky)
    return out, (out[2][6] + pos if pos and act in body else 0)


def example(r):
    for _ in range(12):
        try:
            if r.random() < 0.26:
                return sample(r), 0
            return raw(r)
        except ValueError as e:
            if str(e) != "invalid example length":
                raise
    raise RuntimeError("empty batch")
