"""Single-event Chinese recall pairs. Present each alternative in a fresh history."""

from random import Random


_ITEMS = (
    "读卡器", "指甲钳", "卷尺", "校徽", "钥匙扣", "发卡", "小手电", "门禁卡",
    "印章", "手表", "眼镜布", "充电头", "拆信刀", "口哨", "胶棒", "存储卡",
    "小镜子", "领带夹", "耳塞", "蓝牙耳机", "零钱包", "胸针", "打火机", "车钥匙",
    "修正带", "挂坠", "印泥", "书签", "小梳子", "橡皮筋",
)
_PLACES = (
    "鞋柜顶上", "玄关抽屉里", "茶几底下", "窗台上", "床头柜里", "洗手台边上",
    "电视柜上", "书桌底下", "枕头底下", "柜子最上层", "穿衣镜旁边", "微波炉顶上",
    "沙发扶手上", "阳台架子上", "餐桌上", "打印机旁边", "冰箱顶上", "钢琴凳上",
    "衣帽架旁边", "梳妆台上", "鱼缸边上", "楼梯口的柜子上", "门口的矮凳上", "洗衣机上",
)
_NAMES = (
    "阿栋", "珊珊", "小岑", "阿晴", "老杜", "丹姐", "小贺", "安安", "齐叔",
    "小满", "冬梅", "阿蓉", "陶哥", "小孟", "大勇", "小姚", "老魏", "苗苗",
)
_PARCELS = ("那箱芒果", "新买的台灯", "那套茶具", "那袋猫粮", "那箱牛奶", "新订的画册")
_MOODS = ("难过", "紧张", "委屈", "失落", "烦躁", "郁闷", "焦虑", "沮丧")
_TIMES = ("今天中午", "昨天晚上", "前天早上", "上周六中午", "昨天早上", "上周日晚上")
_FOODS = (
    "牛肉面", "韭菜盒子", "肉馄饨", "小笼包", "海鲜粥", "豆皮", "葱油饼", "凉皮",
    "馒头", "蛋炒饭", "米线", "锅贴",
)
_HOBBIES = (
    "拼模型", "打羽毛球", "跳舞", "爬山", "织围巾", "弹尤克里里",
    "画水彩", "打台球", "做手账", "拍鸟", "逛花市", "钓鱼",
)
_ROLES = (
    "记者", "侦探", "医生", "保安", "律师", "摄影师", "厨师", "房东", "店长",
    "快递员", "导游", "司机",
)
_ACTIVITIES = (
    "去听音乐会", "学滑板", "去看日出", "报名学游泳", "去摆摊", "去露营",
    "参加合唱团", "去做志愿者", "学做面包",
)
_TOOLS = (
    ("拖地", "平板拖把", "胶棉拖把", "旋转拖把"),
    ("削皮", "手摇削皮机", "刨皮器", "水果刀"),
    ("搬箱子", "折叠推车", "平板车", "手拉车"),
    ("扫院子", "竹扫帚", "塑料扫帚", "棕毛扫帚"),
    ("擦玻璃", "海绵擦", "长柄刮水器", "纤维抹布"),
    ("切菜", "小菜刀", "陶瓷刀", "不锈钢菜刀"),
)


# A template pair shares all its details except the answer. The queried subject
# and any condition are kept verbatim in both the statement and the question.
_FORMS = {
    "where": (
        ("我把{subject}放{answer}了，{other}还在{decoy}。", "我把{subject}放哪儿了？"),
        ("{answer}放着{subject}，我差点儿就没看见。", "刚说哪儿放着{subject}来着？"),
        ("{decoy}那个是{other}，{subject}在{answer}呢。", "那{subject}在哪儿啊？"),
    ),
    "update": (
        ("{subject}本来在{decoy}，我刚把它挪到{answer}了。", "{subject}现在搁哪儿了？"),
        ("现在{answer}放着{subject}，之前是放在{decoy}的。", "挪过以后，{subject}在哪儿？"),
        ("收拾屋子时我从{decoy}拿走了{subject}，转手放到了{answer}。", "最后我把{subject}放哪儿了？"),
    ),
    "verify": (
        ("听人说{subject}在{decoy}，我去找了一圈，原来在{answer}。", "{subject}到底在哪儿？"),
        ("我刚在{answer}亲眼看到了{subject}，压根不在{name}说的{decoy}。", "我在哪儿看到了{subject}？"),
        ("按{name}的说法，{subject}在{decoy}，可我是在{answer}找到的。", "后来在哪儿找着{subject}的？"),
    ),
    "route": (
        ("我把{subject}和{other}搁一块儿了，{other}就在{answer}。", "那我去哪儿拿{subject}？"),
        ("{answer}放着{other}，{subject}跟它放在同一个地方，{decoy}那个是空盒子。", "{subject}在哪儿放着呢？"),
        ("我先把{other}放到了{answer}，{subject}也跟{other}放一起了。", "上哪儿找{subject}去？"),
    ),
    "parcel": (
        ("送{subject}那会儿我没在，{answer}替我签收了。", "{subject}是谁替我收的？"),
        ("是{answer}接的{subject}，{name}就帮忙打了个电话。", "谁接了{subject}来着？"),
        ("快递员先问了声{name}在不在，最后把{subject}交到了{answer}手上。", "{subject}最后交给谁了？"),
    ),
    "emotion": (
        ("我倒挺高兴的，可{subject}说自己有点{answer}。", "{subject}说自己是什么心情？"),
        ("有点{answer}的是{subject}，我自个儿倒挺开心的。", "刚说{subject}心情怎么样？"),
        ("散场时{subject}说心里挺{answer}的，我那会儿还挺兴奋呢。", "散场那会儿，{subject}感觉怎么样？"),
    ),
    "heard": (
        ("{name}说{subject}在{decoy}，{answer}却说{subject}在{condition}。", "谁说{subject}在{condition}的？"),
        ("跟我说{subject}搁在{condition}的是{answer}，{name}聊的是{other}。", "{subject}放在{condition}这事儿，我听谁说的？"),
        ("我问了俩人，{answer}说{subject}在{condition}，{name}说{other}也在{condition}。", "说{subject}在{condition}的那个人是谁来着？"),
    ),
    "meal": (
        ("我{subject}吃的是{answer}，{decoy}都让{name}吃了。", "我{subject}吃了啥？"),
        ("那份{answer}是我{subject}吃的，{decoy}我一口没碰。", "还记得我{subject}吃的什么吗？"),
        ("{subject}本来想吃{decoy}，我临时改了主意，吃了{answer}。", "{subject}我最后吃了什么呀？"),
    ),
    "preference": (
        ("要说爱好，我最喜欢{answer}，{decoy}纯粹是陪人凑热闹。", "我最喜欢干什么来着？"),
        ("我姐喜欢{decoy}，我就爱{answer}。", "我自己的爱好是啥？"),
        ("一有空我就喜欢{answer}，{name}倒是更喜欢{decoy}。", "有空的时候我喜欢做什么？"),
    ),
    "scene": (
        ("咱俩演一段，你来当{answer}，我演{decoy}。", "我让你演谁来着？"),
        ("我演{decoy}，{answer}归你演，咱俩先对一遍词儿。", "这段里你的角色是啥？"),
        ("这场戏里，演{answer}的是你，演{decoy}的是我。", "这场戏你扮演什么人？"),
    ),
    "intention": (
        ("我问谁打算{subject}，{answer}说正有这个打算，{name}说没空。", "谁打算{subject}来着？"),
        ("计划要{subject}的是{answer}，{name}只是帮着查了下时间。", "谁有{subject}的计划？"),
        ("{name}还没想好干啥，{answer}倒是已经决定要{subject}了。", "刚说谁准备{subject}？"),
    ),
    "choice": (
        ("{task}我先试了{decoy}，又试了{answer}，后面那种省劲多了。", "我试过的两样里，用哪个{task}更省劲？"),
        ("用{answer}{task}省力些，{decoy}我也试过，累得手酸。", "照我的体验，用什么{task}比较省力？"),
        ("这两样我都试过了，{task}的话，用{answer}比用{decoy}省劲。", "我觉得用什么{task}没那么累？"),
    ),
}


def _deals(rng, pool, size=1):
    """Draw disjoint groups until the pool needs reshuffling."""
    while True:
        order = rng.sample(pool, len(pool))
        for start in range(0, len(pool) - size + 1, size):
            yield order[start:start + size]


def cases(seed=821795, repeats=3):
    """Return twelve paired probes per round, cycling through three phrasings."""
    if repeats < 0:
        raise ValueError("repeats must be nonnegative")
    rng = Random(seed)
    items = _deals(rng, _ITEMS, 2)
    places = _deals(rng, _PLACES, 3)
    names = _deals(rng, _NAMES, 3)
    speakers = _deals(rng, _NAMES)
    parcels = _deals(rng, _PARCELS)
    moods = _deals(rng, _MOODS, 2)
    times = _deals(rng, _TIMES)
    foods = _deals(rng, _FOODS, 3)
    hobbies = _deals(rng, _HOBBIES, 3)
    roles = _deals(rng, _ROLES, 3)
    activities = _deals(rng, _ACTIVITIES)
    tools = _deals(rng, _TOOLS)
    rows = []

    def add(category, answers, subject="", condition="", **context):
        forms = _FORMS[category]
        event, question = forms[index % len(forms)]
        context.update(subject=subject, condition=condition)
        rows.append({
            "id": f"{category}-{index + 1:03d}",
            "category": category,
            "events": [event.format(answer=a, **context) for a in answers],
            "question": question.format(**context),
            "answers": answers,
            "subject": subject,
            "condition": condition,
        })

    for index in range(repeats):
        for category in ("where", "update", "verify", "route"):
            item, other = next(items)
            a, b, decoy = next(places)
            add(category, [a, b], item, other=other, decoy=decoy, name=rng.choice(_NAMES))

        a, b, name = next(names)
        add("parcel", [a, b], next(parcels)[0], name=name)
        add("emotion", next(moods), next(speakers)[0])

        item, other = next(items)
        place, decoy, _ = next(places)
        a, b, name = next(names)
        add("heard", [a, b], item, place, name=name, other=other, decoy=decoy)

        a, b, decoy = next(foods)
        add("meal", [a, b], next(times)[0], decoy=decoy, name=rng.choice(_NAMES))
        a, b, decoy = next(hobbies)
        add("preference", [a, b], decoy=decoy, name=rng.choice(_NAMES))
        a, b, decoy = next(roles)
        add("scene", [a, b], decoy=decoy)
        a, b, name = next(names)
        add("intention", [a, b], next(activities)[0], name=name)

        task, *options = next(tools)[0]
        a, b, decoy = rng.sample(options, 3)
        add("choice", [a, b], task=task, decoy=decoy)
    return rows


def negatives():
    """Give each utterance its own empty history. No utterance asserts a fact."""
    return [
        "要是卷尺在鞋柜顶上就好了。",
        "假如我把胸针挪到窗台上，会不会太显眼？",
        "打个比方，要是阿晴收了那箱梨呢？",
        "想象一下，要是小姚比我还紧张，会是什么样？",
        "假设我昨天晚上吃了锅贴，后面该怎么编？",
        "要是我喜欢打台球，咱俩说不定能聊上半天。",
        "假如让你演医生，你会怎么开场？",
        "要是陶哥打算去露营，他会带啥？",
        "要是用海绵擦更省劲，那就好办了。",
        "别弄反了，我可没说门禁卡在茶几底下。",
        "我没把领带夹从窗台挪到餐桌上。",
        "谁说是阿栋收的那套茶具？我可没这么说。",
        "我没说冬梅心里委屈啊。",
        "小孟可没跟我说耳塞在床头柜里。",
        "我今天中午并没吃牛肉面。",
        "别误会，我没说自己爱钓鱼。",
        "我从来没让你演侦探。",
        "我没说过小贺有学滑板的打算。",
        "我没说用平板车搬箱子更省力。",
        "车钥匙会不会在洗手台边上？我瞎猜的。",
        "光凭这句话就能认定是丹姐签收的吗？",
        "光看表情就说安安失落，会不会想多了？",
        "也许是老杜说书签在书桌底下吧，记不清了。",
        "说不准我前天早上吃的是米线，也可能记岔了。",
        "难道提了两句爬山就算喜欢爬山了？",
        "光凭这句台词就猜你演记者，会不会太早？",
        "猜小岑想去摆摊，这猜得也太远了吧？",
        "没试过怎么就知道竹扫帚更省劲呢？",
        "帮我看看小手电在不在电视柜上。",
        "麻烦把眼镜布和书签放在一起。",
        "能不能问问齐叔有没有收那箱牛奶？",
        "帮我问问苗苗是不是有点烦躁。",
        "帮我查查是谁说印泥在玄关抽屉里的。",
        "能不能给我推荐几种适合当早饭的粥？",
        "帮我想一句关于爱好是画水彩的广告词。",
        "帮忙找个适合导游这个角色的演员。",
        "替我打听一下谁打算报名学游泳。",
        "帮我比较一下这两把拖把哪个省力。",
        "小说里那句“印章放在冰箱顶上”要删掉吗？",
        "练习断句用的是“阿蓉替我签收了那袋猫粮”。",
        "台词里的“我很高兴，珊珊很委屈”要怎么念？",
        "把例句“昨天晚上我吃了馄饨”翻成英文。",
        "故事里写着“我最喜欢织围巾”，改成第三人称吧。",
        "剧本上那句“你演厨师，我演司机”是谁写的？",
        "把“老魏计划去看日出”当成造句练习就好。",
        "练习册里的“用水果刀更省劲”算比较句吗？",
        "那串车钥匙现在在哪儿？",
        "后来是谁帮我接的快递啊？",
        "小满那会儿心情怎么样？",
        "我上周日晚上吃了什么？",
        "我最喜欢做什么来着？",
        "刚才给你分的是哪个角色？",
        "到底谁打算去听音乐会呀？",
        "我试过的两样东西，哪个用着更轻松？",
    ]
