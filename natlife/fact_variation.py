"""Question variation, syntactic analogies and noisy concept histories, for training only."""

from dataclasses import replace

from .fact_exercises import Exercise, sample
from .fact_train import draw
from .timeline import symbols

FRONT = (
    "",
    "诶，",
    "想起来了，",
    "那",
    "对了，",
    "你记得",
    "你还记不记得，",
    "说起来，",
    "来，",
    "刚才提到的那个事，",
    "我说的这些里面，",
    "要是没记错的话，",
    "你听我说了那么多，",
    "仔细想想，",
    "还有啊，",
    "先不说别的。",
    "我指上次那件事。",
    "等等，",
    "你能说出",
    "啊对，",
)
BACK = (
    "？",
    "？",
    "",
    "呢",
    "来着",
    "呀？",
    "啊。",
    "呢？",
    "嘛",
    "，我忘了。",
    "，你还记得不？",
    "，简单说。",
    "？简短点就好。",
    "。帮我回忆一下。",
    "，我上面讲过吗",
    "？我记不清了。",
)
PREFIX = (
    "其实",
    "我刚想起来，",
    "说个趣事，",
    "还有个事，",
    "诶，",
    "哦，",
    "接着说，",
    "补一句，",
    "噢，",
    "当时呢，",
    "总之，",
    "不说前面那个了。",
    "这次，",
    "嗯，",
    "对了，",
    "我记得，",
    "忘了说了，",
    "嗯。",
)
POST = (
    "",
    "。",
    "！",
    "。就这事。",
    "，还挺巧。",
    "。",
    "。我没记错。",
    "。大致上是这么回事。",
    "，印象很深。",
    "，嗯。",
    "。嗯，我就说这么多。",
)
CHOICES = (
    ("为什么", "为啥", "是因为什么", "是什么缘故"),
    ("谁", "哪位", "什么人", "哪个人"),
    ("哪儿", "哪里", "什么地方", "哪边"),
    ("什么", "啥", "什么呀"),
    ("一开始", "之前", "原本", "起初"),
    ("现在", "目前", "如今", "这会儿"),
    ("最后", "最终", "后来"),
    ("帮我", "麻烦你", "请你"),
    ("具体", "到底", "究竟"),
    ("哪天", "哪一天", "什么时候"),
    ("名字", "称呼", "名儿"),
    ("搁在", "放在", "收在"),
)
ASK = {
    "person": ("谁", "哪位", "什么人", "哪个人", "哪一个"),
    "location": ("哪儿", "哪里", "什么地方", "哪一处", "哪个位置"),
    "date": ("哪天", "什么时候", "什么时间"),
    "count": ("多少", "几个", "多少来着"),
    "other": ("啥", "什么", "哪一个", "哪个"),
}
PERSON = {
    "ordered_by",
    "lender",
    "borrower",
    "source",
    "reported_person",
    "organizers",
    "indirect_owner",
    "kin",
}
LOCATION = {"storage", "moved", "was_at", "route", "next_stop", "previous_stop", "indirect_location"}
DATE = {"retime", "schedule", "appointment"}
COUNT = {"price", "quantity"}
CHARACTERS = "余田景满孙齐庄周古华赵萧叶生明季夏雨海北湖晓兰西琥京水香秋星如远风南晚花灯山林桥路馆楼汤湖亭店堂书酒木石青曲白龙春新岛林光亮心辰天向白园松江山河绿茶果爱安云"
PEOPLE = "胡周许王陈江郭廖李陶余吴刘范沙邵沈徐冬齐韩崔葛钱薛林冯蔡"
ENDINGS = "阁馆巷街堂庭轩城路镇园店站坪桥岛房楼斋湖塔亭村厂院坊殿里社庙"
ACTIONS = (
    ("来演", "演的是", "饰演", "扮演", "负责扮演", "被安排演"),
    ("选了", "挑了", "最后选择", "看中", "喜欢", "挑的是"),
    ("负责", "要带", "会带上", "被分到的任务是买", "要去买", "来准备"),
    ("刚刚认识了", "请来了", "拜访了", "特意请来", "第一个见到的是"),
    ("送给我的礼物是", "带给我", "送我", "寄来了", "帮我买了", "为我准备了"),
    ("想去", "喜欢去", "打算去", "去了", "最近在逛", "去过"),
    ("说起", "提到过", "在说", "谈起", "聊过", "顺便提及"),
)
QPAIRS = (
    ("演的是谁", "扮的什么", "演了哪个角色"),
    ("最终选的什么", "挑了哪个", "选的是啥"),
    ("要带什么", "要准备点啥", "带啥来"),
    ("见到了谁", "见过谁", "当时见的是哪位"),
    ("送我啥", "给我的是什么", "送的哪样东西"),
    ("去的哪儿", "去哪个地方", "去哪里"),
    ("那边有什么", "提过什么东西", "说到的是啥"),
)
THINGS = (
    "玩偶",
    "口琴",
    "收音机",
    "树叶",
    "邮票",
    "地图册",
    "老照片",
    "香囊",
    "棉鞋",
    "徽章",
    "纸扇",
    "水彩笔",
    "书签",
    "表链",
    "风铃",
    "烟花",
    "橙子",
    "灰猫",
    "花盆",
    "冰淇淋",
    "明信片",
    "相册",
    "刻刀",
    "行李箱",
    "吉他",
    "小手鼓",
    "风筝",
    "背包",
    "手电",
    "鲜花",
)
ROLES = (
    "女王",
    "守卫",
    "魔术师",
    "铁匠",
    "管家",
    "怪盗",
    "邻居",
    "猎人",
    "厨师",
    "演员",
    "船长",
    "水手",
    "救生员",
    "渔夫",
    "花匠",
    "服装师",
    "主角",
    "巫师",
    "乐师",
    "国王",
    "仆人",
    "裁缝",
    "士兵",
)
OTHERS = (
    "同学",
    "阿姨",
    "舅妈",
    "姑姑",
    "家人",
    "同事",
    "同桌",
    "搭档",
    "邻居",
    "老师",
    "搭档",
    "发小",
    "姐姐",
    "爸爸",
    "朋友",
    "老伴",
)


def _name(rng):
    return rng.choice(PEOPLE) + "".join(rng.choices(CHARACTERS, k=rng.choice((1, 2, 2))))


def _title(rng, category):
    if category == 0:
        return rng.choice(ROLES)
    if category == 3:
        return _name(rng)
    if category == 5:
        return "".join(rng.choices(CHARACTERS, k=rng.choice((1, 2, 3, 4)))) + rng.choice(ENDINGS)
    return rng.choice(
        ("", "", "白色", "旧", "新", "蓝色", "漂亮的", "黑色", "那份", "珍藏的", "一件")
    ) + rng.choice(THINGS)


def _scene(rng):
    k = rng.randrange(len(ACTIONS))
    names = []
    values = []
    count = rng.choice((2, 2, 3, 4))
    while len(values) < count:
        n = rng.choice((_name(rng), _name(rng), "我" + rng.choice(OTHERS), "我同事", "我室友"))
        v = _title(rng, k)
        if any(n in y or y in n or n in v or v in y or y in v for y in names + values):
            continue
        names.append(n)
        values.append(v)
    target = rng.randrange(count)
    inverse = rng.random() < 0.43
    unknown = rng.random() < 0.16
    lines = []
    refs = []
    for i, (n, v) in enumerate(zip(names, values, strict=True)):
        act = rng.choice(ACTIONS[k])
        if i == target and unknown:
            if inverse:
                line = rng.choice(("有人", "还有一个人", "另外一个朋友")) + act + v
            else:
                line = n + rng.choice(("的情况我暂时还不知道", "还没决定", "这次没说话", "没告诉我结果"))
        else:
            line = n + act + v
            if i == target:
                phrase = n if inverse else v
                start = line.index(phrase)
                refs.append((i, start, start + len(phrase)))
        lines.append(line + "。")
    if inverse:
        mark = rng.choice(("谁", "哪位", "哪个人"))
        q = rng.choice(
            (
                mark + rng.choice(ACTIONS[k]) + values[target],
                rng.choice(ACTIONS[k]) + values[target] + "的是" + mark,
            )
        )
    else:
        q = names[target] + rng.choice(QPAIRS[k])
    return Exercise("relation", tuple(lines), q + "？", tuple(refs))


def shuffle_question(rng, x):
    q = x.question.rstrip("。，？！?！呀吗呢 ")
    if not q:
        return x
    for choices in CHOICES:
        if rng.random() < 0.39:
            for word in choices:
                if word in q:
                    q = q.replace(word, rng.choice(choices))
                    break
    return replace(x, question=rng.choice(FRONT) + q + rng.choice(BACK))


def cloze(rng, x):
    if len(x.answers) != 1:
        return x
    i, l, r = x.answers[0]
    text = x.turns[i]
    category = (
        "person"
        if x.family in PERSON
        else "location"
        if x.family in LOCATION
        else "count"
        if x.family in COUNT
        else "date"
        if x.family in DATE
        else "other"
    )
    before = text[:l].split("，")[-1]
    after = text[r:].split("，")[0].rstrip("？。！")
    if len(before + after) < 4:
        return x
    return replace(x, question=before + rng.choice(ASK[category]) + after + "？")


def decorate(rng, x, noise=True):
    offsets = []
    turns = []
    anchors = {i for i, _, _ in x.answers}
    for i, line in enumerate(x.turns):
        pre = rng.choice(PREFIX) if rng.random() < 0.34 else ""
        if rng.random() < 0.25 and (i not in anchors or line[-1] in "。！"):
            line = line.rstrip("。！") + rng.choice(POST)
        if noise and rng.random() < 0.18:
            turns.append(
                rng.choice(
                    (
                        "嗯？",
                        "之前还说到哪了？",
                        "你先听我说。",
                        "那你觉得呢？",
                        "哈哈。",
                        "接着说。",
                        "说错了没？",
                        "我刚回来。",
                        "好吧，那继续。",
                        "还没说完。",
                    )
                )
            )
        offsets.append((len(turns), len(pre)))
        turns.append(pre + line)
    answers = tuple((offsets[i][0], l + offsets[i][1], r + offsets[i][1]) for i, l, r in x.answers)
    return replace(x, turns=tuple(turns), answers=answers)


def varied(rng):
    from .social_exercises import sample as social

    p = rng.random()
    if p < 0.22:
        return draw(rng)
    if p < 0.33:
        x = draw(rng)
        while x.family != "ordinary":
            x = draw(rng)
        return decorate(rng, x)
    if p < 0.61:
        x = sample(rng)
    elif p < 0.88:
        x = social(rng)
    else:
        x = _scene(rng)
    if rng.random() < 0.12 and not x.family.startswith("social_"):
        x = cloze(rng, x)
    if rng.random() < 0.76:
        x = shuffle_question(rng, x)
    if rng.random() < 0.7:
        x = decorate(rng, x)
    if len(list(symbols(x.question))) > 90:
        raise ValueError("excess question length")
    return x
