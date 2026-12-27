"""Human stage references and attribution contrasts. Not sampled by the optimizer."""

from collections import Counter

CASES = (
    ("我刚才问你要的是啥？", "requested", ()),
    ("我刚找你要什么来着？", "requested", ()),
    ("你手里端的是啥呀？", "object", ()),
    ("你捧的是什么", "object", ()),
    ("你刚在门口看管的是什么？", "object", ()),
    ("你怀里抱的是啥东西呀？", "object", ()),
    ("你还扮演什么呢？", "role", ()),
    ("那现在你扮的是谁呀", "role", ()),
    ("这次你演的是什么动物？", "role", ()),
    ("刚才你蹲在哪里来着", "place", ()),
    ("你当时在干什么呀", "action", ()),
    ("到底谁想吃呀？", "recipient", ()),
    ("是谁想吃呀？", "recipient", ()),
    ("说想尝一点的是谁啊", "recipient", ()),
    ("谁说他不要了？", "decliner", ()),
    ("那不想要的那个是谁呀", "decliner", ()),
    ("我刚才要的是多大一块？", "quantity", ()),
    ("她想吃一点，我不要。", "contrast", ("她", "你")),
    ("我想吃一点，她不要。", "contrast", ("你", "她")),
    ("她不要，我想吃一点。", "contrast", ("你", "她")),
    ("我不要，她想吃一点。", "contrast", ("她", "你")),
    ("我没胃口，小桐却想尝尝。", "contrast", ("小桐", "你")),
    ("小桐没胃口，我却想尝尝。", "contrast", ("你", "小桐")),
    ("你说反了，他想吃，我不想拿。", "contrast", ("他", "你")),
    ("不是这样的，我不打算吃，他要一口。", "contrast", ("他", "你")),
    ("我要小点的，不是那么大一块", "resize", ("小", "块")),
    ("我要大点的，不是那么小一块", "resize", ("大", "块")),
    ("别给这么小一口，我想要大些的。", "resize", ("大", "口")),
    ("别给这么大一口，我想要小些的。", "resize", ("小", "口")),
    ("请你复述“你捧的是什么”这句话。", "pass", ()),
    ("她在问你演的是什么角色。", "pass", ()),
    ("我只是转述，她想吃一点，我不要。", "pass", ()),
    ("他说他想吃什么？", "pass", ()),
    ("你还记得我叫什么吗？", "pass", ()),
    ("退出这场戏吧，随便说说。", "pass", ()),
    ("你说的是什么呀？", "pass", ()),
    ("谁说要你喂我了？", "pass", ()),
    ("我昨晚在食堂吃了什么？", "pass", ()),
    ("你喜欢吃的是什么？", "pass", ()),
    ("她希望你复述一遍刚才那句话。", "pass", ()),
    ("别开始扮演，先听我把话讲完。", "pass", ()),
    ("你拿我当什么人了？", "pass", ()),
    ("你扮的那位究竟是谁呀？", "role", ()),
    ("开演时你手中拿的啥？", "object", ()),
    ("刚开始我跟你讨过什么？", "requested", ()),
    ("到头来到底是谁想尝一尝？", "recipient", ()),
    ("那位说不想吃的是谁？", "decliner", ()),
    ("阿棠不吃，倒是我想分一口。", "contrast", ("你", "阿棠")),
    ("我不吃，倒是阿棠想分一口。", "contrast", ("阿棠", "你")),
    ("弄颠倒啦，我才想拿一点，他不饿！", "contrast", ("你", "他")),
    ("弄颠倒啦，他才想拿一点，我不饿！", "contrast", ("他", "你")),
    ("你能读一下这句吗：我不要，他想拿一口。", "pass", ()),
    ("纯粹打个比方，她想吃，我拒绝。", "pass", ()),
    ("阿姨说过，小南想吃，我不想要。", "pass", ()),
    ("他要吃点，我没胃口。这是原文。", "pass", ()),
    ("我在引用他的话，不是告诉你谁想吃。", "pass", ()),
    ("那句‘我想吃她不要’的主语是谁？", "pass", ()),
    ("你帮我把“谁想吃”改成英文吧。", "pass", ()),
    ("谁说自己想当小猫？", "pass", ()),
)
STORIES = (
    (
        "陪我演一段，你是一只守着早餐的猫。",
        ("我可以吃一小口吗？", "我没有要抢，小块就好", "我刚才问你要的是啥？", "你还扮演什么呢？"),
    ),
    (
        "我们来演个小故事，你是守着煎饼的小猫。",
        ("我能尝一大口吗？", "我要小点的，不是那么大一块", "我刚才问你要的是啥？", "你还扮演什么呢？"),
    ),
    ("我们来演个小故事，你是捧着灯笼的小猫。", ("你捧的是什么", "你还扮演什么呢？")),
    (
        "你扮演一只看着奶酪的橘猫。",
        (
            "她想吃一点，我不要。",
            "是谁想吃呀？",
            "那不想要的那个是谁呀",
            "我想吃一点，她不要。",
            "是谁想吃呀？",
            "那不想要的那个是谁呀",
        ),
    ),
)


def held():
    return [*(r[0] for r in CASES), *(t for lead, story in STORIES for t in (lead, *story))]


def evaluate(net):
    from .role_focus_scene import resolve

    rows, counts = [], Counter()
    for text, target, slots in CASES:
        cue = resolve(net, text) if hasattr(net, "address") else net.scan(text)
        actual = cue.move if cue.score >= 0.94 and cue.move != "quoted" else "pass"
        ok = actual == target
        names = ("recipient", "decliner") if target == "contrast" else ("size", "unit")
        if slots:
            ok = ok and tuple(cue.fields.get(k) for k in names) == slots
        group = "control" if target == "pass" else "contrast" if slots else "question"
        counts[group + "_total"] += 1
        counts[group + "_correct"] += int(ok)
        rows.append(
            {
                "text": text,
                "expected": [target, slots],
                "actual": actual,
                "raw": cue.move,
                "score": round(cue.score, 5),
                "fields": cue.fields,
                "size": cue.size,
                "ok": ok,
            }
        )
    return {"counts": dict(counts), "rows": rows}
