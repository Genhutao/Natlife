"""Paired Chinese conversations for following two or three linked facts.

Read each world into a fresh conversation in event order. The one-based
sources are in reasoning order, which need not be the order of the messages.
"""

from random import Random


_PEOPLE = (
    "小裴", "阿茂", "容姐", "简宁", "小范", "海燕", "夏青", "阿康",
    "嘉乐", "周叔", "小林", "老邵", "阿哲", "贾姨", "方舟", "小谭",
)
_MOODS = (
    "失望", "兴奋", "惭愧", "忐忑", "高兴", "恼火", "感动", "担心",
    "欣慰", "害怕", "惊喜", "无奈", "尴尬", "自豪", "惆怅", "着急",
)
_OBJECTS = ("铜钱", "琴拨片", "纪念币", "顶针", "纽扣", "袖扣", "小吊坠", "徽章", "图钉")
_CONTAINERS = (
    "铁皮盒", "绒布袋", "木匣子", "塑料盒", "收纳袋", "针线盒", "小皮包", "纸盒", "竹筒",
)
_ROOMS = (
    "客厅", "书房", "储藏室", "主卧", "餐厅", "次卧",
    "画室", "茶室", "衣帽间", "琴房", "客房", "厨房",
)
_PACKAGES = (
    "那台咖啡机", "那卷地毯", "那箱瓷碗", "那把折叠椅", "那套积木",
    "那床被子", "那箱橙子", "那摞杂志", "那双球鞋", "那口砂锅", "那捆竹席", "那副球拍",
)
_VENUES = (
    "游泳馆", "汽车站", "面包店", "公园", "图书馆", "地铁站",
    "电影院", "理发店", "美术馆", "火车站", "咖啡馆", "商场",
)
_PLANS = (
    "去赶海", "去看球赛", "去听评书", "去逛展", "去摘草莓", "去拍夜景",
    "去试试攀岩", "去泡温泉", "去坐缆车",
)
_LOST = ("雨披", "水壶", "草帽", "风衣", "相机", "羽毛球拍", "围巾", "帆布包", "墨镜")
_SPOTS = (
    "后备箱里", "前台旁边", "长椅上", "楼梯口", "售票处门口",
    "更衣室里", "服务台上", "休息区的沙发上", "寄存柜里",
)
_PARTS = ("掌柜", "船长", "裁缝", "画家", "花匠", "琴师", "渔夫", "管家", "厨娘")
_TIMES = (
    "昨天上午", "今天早上", "前天中午", "昨天下午", "前天晚上", "昨天夜里",
    "上周六下午", "上周五晚上", "上周日早上",
)
_SNACKS = ("蛋卷", "花生酥", "锅巴", "麻花", "曲奇", "米饼", "小馒头", "桃酥", "山楂片")
_STORAGE = (
    "茶几上", "点心柜里", "密封罐里", "餐边柜上", "藤篮里", "保鲜袋里",
    "餐盘里", "玻璃碗里", "饭盒里", "抽屉里", "厨房的柜子里", "茶水间的架子上",
)
_HOBBIES = (
    "下围棋", "做陶艺", "练书法", "玩飞盘", "滑旱冰", "吹口琴", "跳绳", "打快板", "放风筝",
)
_ASIDES = (
    "扇子在窗边的矮桌上。", "那本字典放回书架了。", "笔筒里插着一支铅笔。",
    "护腕我放球包里了。", "那张明信片夹在日记本里。", "花露水放在洗手台上。",
)


# Each pair gives the first fact and its question. s and c are the external
# subject and condition. x is the value that selects a branch of the story.
_PROMPTS = {
    ("where", "where"): (
        ("我把{s}装进{x}里了。", "要找{s}，我得去哪个房间？"),
        ("{x}里装着我的{s}。", "装着{s}的东西搁在哪间屋？"),
        ("{s}是我收在{x}里的。", "我想去拿{s}，该往哪个房间走？"),
    ),
    ("parcel", "emotion"): (
        ("{s}是{x}帮我签收的。", "替我收了{s}的那个人心情咋样？"),
        ("快递员把{s}交到{x}手里了。", "从快递员手里接过{s}的人，现在是什么心情？"),
        ("{x}替我收下了快递送来的{s}。", "收下{s}的那位这会儿感觉怎么样？"),
    ),
    ("parcel", "where"): (
        ("帮忙收下{s}的人是{x}。", "收了{s}的那个人现在在哪儿？"),
        ("{x}给我签收了{s}。", "我去哪儿能找到替我签收{s}的人？"),
        ("送货上门时，{s}让{x}给接了。", "接了{s}的那位这会儿人在哪儿呢？"),
    ),
    ("intention", "emotion"): (
        ("{x}打算{s}。", "想{s}的那位现在心情如何？"),
        ("说自己准备{s}的是{x}。", "准备{s}的那个人这会儿感觉怎么样？"),
        ("{x}已经计划好要{s}了。", "计划要{s}的人，眼下是什么心情？"),
    ),
    ("heard", "emotion"): (
        ("{x}告诉我，{s}在{c}。", "跟我说{s}在{c}的人心情怎么样？"),
        ("我是听{x}说{s}放在{c}的。", "说{s}放在{c}的那一位，现在是什么心情？"),
        ("说{s}就在{c}的是{x}。", "告诉我{s}在{c}的那个人，这会儿感觉咋样？"),
    ),
    ("scene", "emotion"): (
        ("排这出戏的时候，你演{x}。", "戏里分给你演的角色现在心情怎么样？"),
        ("咱们对戏，你扮的是{x}。", "你扮的那个人在戏里是什么心情？"),
        ("这场的{x}由你来演。", "这场戏中，你演的那个人物感觉如何？"),
    ),
    ("meal", "where"): (
        ("我{s}吃的点心是{x}。", "我{s}吃的那种点心，剩下的在哪儿？"),
        ("{s}我吃了点{x}。", "我{s}吃的东西还有些没吃完，放哪儿了？"),
        ("{x}是我{s}吃的零食。", "我想接着吃{s}吃过的零食，去哪儿拿？"),
    ),
    ("preference", "intention"): (
        ("我平常最喜欢{x}了。", "谁打算做我平常最喜欢的那件事？"),
        ("要说我最爱的活动，那就是{x}。", "我最爱的那项活动，谁准备去做？"),
        ("{x}是我的头号爱好。", "说起我的头号爱好，谁也打算试试？"),
    ),
    ("preference", "intention", "emotion"): (
        ("我最热衷的事就是{x}。", "有人打算做我最热衷的事，那人心情怎么样？"),
        ("我闲下来最爱{x}。", "有人准备做我闲下来最爱干的事，你记得那人是什么心情吗？"),
        ("在我的爱好里，{x}排第一。", "有人想试试我排在第一位的爱好，那位这会儿心情咋样？"),
    ),
}


# The same wording can be used for either branch. y becomes the next x on a
# three-edge path. Roles have their own frames to avoid mixing actor and part.
_LINKS = {
    ("where", "where"): (
        "{x}放在{y}。", "现在{y}里放着{x}。", "我把{x}搁在{y}了。",
    ),
    ("parcel", "where"): (
        "{x}现在就在{y}。", "这会儿在{y}的是{x}。", "{x}人还在{y}呢。",
    ),
    ("meal", "where"): (
        "剩下的{x}我放在{y}了。", "{x}没吃完的那份在{y}。", "{y}放着剩下的{x}。",
    ),
    ("scene", "emotion"): (
        "戏里的{x}眼下很{y}。", "{x}这个角色现在挺{y}的。", "这一幕里，{x}心里有点{y}。",
    ),
    ("preference", "intention"): (
        "{y}打算{x}。", "计划要{x}的是{y}。", "{y}说自己准备{x}。",
    ),
}
_FEELING = ("{x}这会儿挺{y}的。", "{x}刚说自己觉得很{y}。", "眼下{x}心里有点{y}。")


def _dealer(rng):
    piles = {}

    def draw(pool, count):
        if len(piles.get(pool, ())) < count:
            piles[pool] = rng.sample(pool, len(pool))
        return tuple(piles[pool].pop() for _ in range(count))

    return draw


def _setting(fields, draw):
    """Supply two possible branches and a third, unqueried thread."""
    first, last = fields[0], fields[-1]
    subject = condition = ""
    if first == "where":
        subject, other = draw(_OBJECTS, 2)
        branches = draw(_CONTAINERS, 3)
        extra = f"{other}放进{branches[2]}里了。"
    elif first == "parcel":
        subject, other = draw(_PACKAGES, 2)
        branches = draw(_PEOPLE, 3)
        extra = f"{other}由{branches[2]}签收。"
    elif first == "intention":
        subject, other = draw(_PLANS, 2)
        branches = draw(_PEOPLE, 3)
        extra = f"{branches[2]}正打算{other}。"
    elif first == "heard":
        subject, = draw(_LOST, 1)
        condition, other = draw(_SPOTS, 2)
        branches = draw(_PEOPLE, 3)
        extra = f"{branches[2]}说{subject}在{other}。"
    elif first == "scene":
        branches = draw(_PARTS, 3)
        extra = f"跟你搭戏的那位演{branches[2]}。"
    elif first == "meal":
        subject, other = draw(_TIMES, 2)
        branches = draw(_SNACKS, 3)
        extra = f"我{other}吃的是{branches[2]}。"
    else:
        branches = draw(_HOBBIES, 3)
        extra = f"我表妹最喜欢{branches[2]}。"

    if last == "where":
        pool = {"where": _ROOMS, "parcel": _VENUES, "meal": _STORAGE}[first]
    else:
        pool = _PEOPLE if last == "intention" else _MOODS
    endings = draw(pool, 4)
    people = draw(_PEOPLE, 3) if len(fields) == 3 else ()
    return subject, condition, branches, extra, endings, people


def _case(rng, draw, fields, index, switch_first):
    subject, condition, branches, extra, endings, people = _setting(fields, draw)
    opening, question = _PROMPTS[fields][index % 3]
    context = {"s": subject, "c": condition}
    final_forms = _LINKS.get(fields[-2:], _FEELING)
    frames = rng.sample(final_forms, 3)
    mids = rng.sample(_LINKS["preference", "intention"], 3) if people else ()

    def start(branch):
        return opening.format(x=branches[branch], **context)

    def end(branch, value):
        return frames[branch].format(x=(people or branches)[branch], y=value)

    # Paths 0 and 1 coexist even if the first fact changes. Path 2 is a
    # distractor, with a different subject or condition for the same relation.
    facts = {"start": start(0), "end0": end(0, endings[0]), "end1": end(1, endings[1])}
    if people:
        for i in range(2):
            facts[f"mid{i}"] = mids[i].format(x=branches[i], y=people[i])
    facts["extra"] = extra
    if people:
        if rng.randrange(2):
            facts["extra_link"] = mids[2].format(x=branches[2], y=people[2])
    else:
        facts["extra_link"] = end(2, endings[3])
        if rng.randrange(2):
            facts["aside"] = rng.choice(_ASIDES)

    order = list(facts)
    rng.shuffle(order)
    if switch_first:
        order.remove("start")
        order.insert(0, "start")
        if people:
            for i in range(2):
                a, b = order.index(f"mid{i}"), order.index(f"end{i}")
                if a > b:
                    order[a], order[b] = order[b], order[a]
    elif order[0] == "end0":
        order[0], order[-1] = order[-1], order[0]

    def world(alternate):
        branch = int(switch_first and alternate)
        answer = endings[2] if alternate and not switch_first else endings[branch]
        events = facts.copy()
        events["start"] = start(branch)
        events[f"end{branch}"] = end(branch, answer)
        path = ["start"]
        if people:
            path.append(f"mid{branch}")
        path.append(f"end{branch}")
        return {
            "events": tuple(events[key] for key in order),
            "sources": tuple(order.index(key) + 1 for key in path),
            "answer": answer,
        }

    category = "_".join(fields)
    return {
        "id": f"{category}-{index + 1:03d}",
        "category": category,
        "fields": fields,
        "subject": subject,
        "condition": condition,
        "question": question.format(**context),
        "worlds": (world(False), world(True)),
    }


def cases(seed=783409, repeats=3):
    """Return one pair per path and round, rotating through three oral frames."""
    if repeats < 0:
        raise ValueError("repeats must be nonnegative")
    rng = Random(seed)
    dealers = {fields: _dealer(rng) for fields in _PROMPTS}
    rows = []
    for index in range(repeats):
        for fields, draw in dealers.items():
            rows.append(_case(rng, draw, fields, index, len(rows) % 2 == 0))
    return rows
