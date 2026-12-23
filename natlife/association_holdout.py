"""Two independent tellings of a conversation, with one factual edit per pair."""

from random import Random


_NAMES = ("晓芸", "文浩", "瑞雪", "梁婧", "程越", "何川", "许苒", "陆凯", "郑琳", "孟飞")
_FEELINGS = ("泄气", "委屈", "开心", "紧张", "沮丧", "踏实", "烦躁", "激动", "焦虑", "难过")
_PARCELS = ("电烤箱", "羽绒服", "落地灯", "登山杖", "酸奶机", "打印纸", "榨汁机", "空气炸锅")
_SPORTS = ("打壁球", "踢毽子", "练瑜伽", "跳街舞", "打排球", "玩滑板", "打乒乓球", "游泳")
_SITES = ("广播站", "保卫处", "校医院", "学生活动室", "培训室", "校史馆", "演播室", "体育馆")
_TIMES = ("昨天午饭", "今天早饭", "前天晚饭", "昨天早饭", "上周六晚饭", "上周日午饭")


# Subject, possible intermediate values, possible final values, then two
# independent scripts. The extra line introduces a competing thread.
_STORIES = {
    "where_where": (
        ("工作证", "调音器", "领夹麦", "备用电池", "转接头", "节目单"),
        ("化妆包", "双肩包", "电脑包", "工具箱", "登机箱", "帆布袋"),
        ("道具间", "录音棚", "舞蹈室", "化妆间", "放映室", "配音室", "排练厅", "休息室"),
        (
            ("刚收工，我顺手把{s}塞进了{x}。", "我得跑哪间屋才能拿到{s}啊？",
             "我把{x}留在{y}了。", "{t}收在{z}里。"),
            ("找{s}的话，东西就在{x}里。", "我忘了，取{s}得去哪个房间来着？",
             "{x}一直都在{y}。", "{z}里边放的是{t}。"),
        ),
    ),
    "parcel_emotion": (
        _PARCELS, _NAMES, _FEELINGS,
        (
            ("配送员送{s}上门时，签字收货的是{x}。", "替我签收{s}的人今天心情怎么样？",
             "{x}说今天自己挺{y}的。", "{t}这单是{z}签的。"),
            ("{s}这笔订单上，签收人写的是{x}。", "签收{s}的那位，情绪怎么样啊？",
             "今天{x}心里有点{y}。", "帮忙接下{t}的叫{z}。"),
        ),
    ),
    "parcel_where": (
        _PARCELS, _NAMES,
        ("花店", "菜市场", "社区中心", "修车铺", "洗衣店", "药房", "便利店", "咖啡厅"),
        (
            ("我网购的{s}，{x}代收了。", "我想找代收{s}的那位，上哪儿找人？",
             "看定位，{x}人就在{y}。", "{z}帮我收了快递里的{t}。"),
            ("送{s}的师傅把货交给了{x}。", "{s}这单，接货的人现在在哪儿？",
             "{x}说自己还在{y}呢。", "{t}那一单交给了{z}。"),
        ),
    ),
    "intention_emotion": (
        ("看话剧", "逛夜市", "骑单车", "跑半马", "学摄影", "参加读书会"),
        _NAMES, _FEELINGS,
        (
            ("{x}说周末有个安排，打算{s}。", "周末打算{s}的那位，今天心情咋样啊？",
             "今天{x}整个人都挺{y}的。", "{z}周末准备{t}。"),
            ("这礼拜准备{s}的就是{x}。", "说好要{s}的那个人，眼下情绪怎么样？",
             "照{x}自己的说法，现在心里挺{y}的。", "{t}是{z}这周的计划。"),
        ),
    ),
    "heard_emotion": (
        ("头盔", "保温杯", "记分牌", "网球拍", "运动服", "扩音器"),
        _NAMES, _FEELINGS,
        (
            ("{s}在{c}，这话是{x}跟我讲的。", "跟我讲{s}在{c}的那位，今天心情如何？",
             "{x}今天感觉特别{y}。", "按{z}的说法，{s}在{d}。"),
            ("{x}发消息说，{s}搁在{c}。", "发消息告诉我{s}在{c}的人，这会儿心里是什么感受？",
             "聊天时{x}说自己这会儿挺{y}的。", "{z}发消息说{s}在{d}。"),
        ),
    ),
    "scene_emotion": (
        (), ("书生", "县令", "捕快", "伙计", "货郎", "郎中", "镖师", "秀才"), _FEELINGS,
        (
            ("这回排古装小品，{x}这个角色给你了。", "分给你的那个角色在这段里是什么心情？",
             "这段里的{x}其实很{y}。", "跟你对词的演员扮{z}。"),
            ("来对个词儿，你这次扮演{x}。", "按剧情，你扮演的人物这时候心情怎么样？",
             "剧本里写的是，{x}这时心里挺{y}的。", "我在这出戏里客串{z}。"),
        ),
    ),
    "meal_where": (
        _TIMES, ("煎饺", "烧麦", "葱花卷", "馅饼", "肉包", "豆沙包", "春卷", "蒸饺"),
        ("保温箱", "蒸锅", "保鲜盒", "冰柜", "餐盒", "冷藏柜", "电饭锅", "蒸笼"),
        (
            ("说到{s}，我吃了几个{x}。", "我{s}吃的那样东西，余下的搁哪儿了？",
             "{x}还剩了点，都放进{y}了。", "{t}我吃的是{z}。"),
            ("我{s}就吃了{x}。", "{s}我吃的东西还剩一点，装在哪儿来着？",
             "没吃完的{x}收在{y}里。", "我{t}吃了{z}。"),
        ),
    ),
    "preference_intention": (
        (), _SPORTS, _NAMES,
        (
            ("运动里头，我最中意的就是{x}。", "我最中意的运动，今天谁打算练？",
             "{y}今天打算{x}。", "我室友最喜欢{z}。"),
            ("比起别的运动，我还是最爱{x}。", "谁准备做我最爱的那项运动？",
             "刚聊到运动，{y}说今天准备{x}。", "{z}是我同桌最爱的运动。"),
        ),
    ),
    "preference_intention_emotion": (
        (), _SPORTS, _FEELINGS,
        (
            ("这么多运动里，我最喜欢的还是{x}。", "有人打算练我最喜欢的运动，那人现在什么心情？",
             "{x}刚才说自己心里挺{y}的。", "我同事最中意{z}。"),
            ("我最喜欢的锻炼方式是{x}。", "准备按我最喜欢的方式锻炼的那位，心情怎么样啊？",
             "{x}现在觉得特别{y}。", "我邻居最爱{z}。"),
        ),
    ),
}


def _make(rng, category, index, first_edit, deal):
    subjects, links, results, scripts = _STORIES[category]
    fields = tuple(category.split("_"))
    long_path = len(fields) == 3
    s, t = deal(subjects, 2) if subjects else ("", "")
    c, d = deal(_SITES, 2) if fields[0] == "heard" else ("", "")
    x, other, z = deal(links, 3)
    a, b, spare, foil = deal(results, 4)
    root, question, link, distraction = scripts[index % 2]
    alternate_link = scripts[1 - index % 2][2]
    context = dict(s=s, t=t, c=c, d=d, z=z)
    speakers = deal(_NAMES, 2) if long_path else (x, other)
    fixed = {
        "topic": root.format(x=x, **context),
        "answer": link.format(x=speakers[0], y=a),
        "alternative": alternate_link.format(x=speakers[1], y=b),
        "distraction": distraction.format(**context),
    }
    if long_path:
        fixed["plan"] = f"{speakers[0]}打算今天{x}。"
        fixed["other_plan"] = f"{speakers[1]}说今天准备{other}。"
    else:
        fixed["foil"] = rng.choice((link, alternate_link)).format(x=z, y=foil)

    order = list(fixed)
    rng.shuffle(order)
    if first_edit:
        order.remove("topic")
        order.insert(0, "topic")
    elif order[0] == "answer":
        order[0], order[-1] = order[-1], order[0]

    def version(changed):
        messages = fixed.copy()
        switch = first_edit and changed
        if switch:
            messages["topic"] = root.format(x=other, **context)
        elif changed:
            messages["answer"] = link.format(x=speakers[0], y=spare)
        path = ["topic"]
        if long_path:
            path.append("other_plan" if switch else "plan")
        path.append("alternative" if switch else "answer")
        return {
            "events": tuple(messages[k] for k in order),
            "sources": tuple(order.index(k) + 1 for k in path),
            "answer": b if switch else (spare if changed else a),
        }

    return {
        "id": f"assoc-{category}-{index + 1:03d}",
        "category": category,
        "fields": fields,
        "subject": s,
        "condition": c,
        "question": question.format(**context),
        "worlds": (version(False), version(True)),
    }


def cases(seed=861053, repeats=2):
    """Return balanced pairs with fresh vocabulary in each round."""
    if repeats < 0:
        raise ValueError("repeats must be nonnegative")
    rng = Random(seed)
    pools = {}

    def deal(bank, count):
        key = (category, bank)
        if len(pools.get(key, ())) < count:
            pools[key] = rng.sample(bank, len(bank))
        return tuple(pools[key].pop() for _ in range(count))

    rows = []
    for i in range(repeats):
        for category in _STORIES:
            rows.append(_make(rng, category, i, len(rows) % 2 == 0, deal))
    return rows
