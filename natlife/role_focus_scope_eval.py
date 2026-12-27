"""Isolated questions and direct follow-ups, separate from supervision."""

PROBES = (
    ("你真的给过我东西了吗？", "history"),
    ("我刚才跟你要东西了吗？", "history"),
    ("我真的拿到布丁了吗？", "history"),
    ("我刚才吃到东西了吗？", "history"),
    ("所以我已经接到你那块了吗？", "history"),
    ("我没有说要吃，你先别分。", "decline"),
    ("我都没开口要，别忙着递呀。", "decline"),
    ("我没说过我要拿，别给我留啦。", "decline"),
    ("喵喵，你捧的是什么？", "object"),
    ("你怀里是什么？", "object"),
    ("喵呜，你手里护的什么呀？", "object"),
    ("这场戏你还演什么呀？", "role"),
    ("骑士，你扮的是哪一位啊？", "role"),
    ("我刚想问你讨的是什么东西？", "defer"),
    ("不演啦", "defer"),
    ("她说她不想要，你不用管我。", "defer"),
    ("我没有要抢，小块就好", "defer"),
    ("她想吃一点，我不要。", "defer"),
    ("我不想你打断我，先听我讲。", "defer"),
    ("你想吃啥呢？", "defer"),
    ("我又没说不吃，分小点儿。", "defer"),
    ("我问你想不想吃了吗？", "defer"),
    ("帮忙重复一下“我没说想吃，别分给我”。", "quoted"),
    ("她跟别人说我根本不想吃，不要递给我。", "quoted"),
    ("我在举例，喵喵，你捧着啥？", "quoted"),
)
RUNS = (
    ("请你演一只捧着灯笼的小猫。", ("能分我一口吗？", "喵喵，你捧的是什么？")),
    ("请你扮演一只守着布丁的猫。", ("我没有说要吃，你先别分。", "我刚才跟你要东西了吗？")),
    (
        "我们来演个小故事，你是守着煎饼的小猫。",
        ("我能尝一大口吗？", "我要小点的，不是那么大一块", "你真的给过我东西了吗？"),
    ),
)


def held_scope():
    return [*(t for t, _ in PROBES), *(t for start, steps in RUNS for t in (start, *steps))]


def evaluate(net):
    results = []
    for text, expected in PROBES:
        cue = net.scan(text)
        actual = cue.move if cue.score >= 0.94 else "defer"
        results.append(
            dict(
                text=text,
                expected=expected,
                actual=actual,
                raw=cue.move,
                score=round(cue.score, 5),
                ok=expected == actual,
            )
        )
    return dict(rows=results, ok=sum(r["ok"] for r in results), total=len(results))
