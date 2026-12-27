"""Post-fit transfer cases. Never imported by the reader or optimizer."""

from dataclasses import replace
from types import SimpleNamespace

from .affect_follow import propose

REPHRASE = (
    ("这……？", "doubt"),
    ("诶？", "doubt"),
    ("你说这些是为什么啊", "doubt"),
    ("你为什么问我这个呀？", "doubt"),
    ("你这是啥意思呀", "doubt"),
    ("你那句我没听清，问了我什么？", "readback"),
    ("等等，你刚是问我啥来着", "readback"),
    ("刚刚对我提的问题是什么？", "readback"),
    ("不是，你没理解我的意思啊", "repair"),
    ("我想说的不是这样。", "repair"),
    ("你这次猜歪了，完全没听懂。", "repair"),
    ("可以安慰一下我么？", "comfort"),
    ("陪我坐一小会儿就好。", "comfort"),
    ("别想办法了，我只是想有人在。", "defer"),
    ("谢谢呀，我现在其实挺放松的", "defer"),
    ("没，我说的是小满的心情。", "defer"),
    ("后来我去跑了一圈，好多了", "defer"),
    ("我又不是说你没听懂", "defer"),
    ("不，我今天已经不生气了！", "defer"),
    ("你说的有道理", "defer"),
    ("我刚才问你什么？", "defer"),
    ("你刚才回答我的那段话呢", "defer"),
    ("能不能先什么都别说", "defer"),
    ("我让你分析了吗？", "defer"),
    ("算啦，那件事情不提了。", "defer"),
    ("换个轻松的主题怎么样", "defer"),
    ("那不说这个啦，你会唱歌吗？", "defer"),
    ("什么时候能看到月亮？", "defer"),
    ("我跟你说过我叫什么吗？", "defer"),
    ("来，接着装一只橘猫。", "defer"),
    ("他问我为啥那样说。", "defer"),
    ("请你读一下‘你想安慰我吗’", "defer"),
    ("你说过‘要怎么做？’这句话吗", "defer"),
    ("刚才她问了你什么？", "defer"),
    ("现在几点？", "defer"),
    ("？明天有雨吗", "defer"),
    ("我不觉得难受，我挺开心的。", "defer"),
    ("嗯嗯，知道啦。", "defer"),
    ("好，能举个具体例子吗", "defer"),
    ("你想不想吃橘子？", "defer"),
)


def checks(net):
    from .affect_follow_check import DAY, QUESTION, conversation, respond

    results = []

    def add(group, text, expected, actual, line="", sources=()):
        results.append(
            dict(
                group=group,
                text=text,
                expected=expected,
                actual=actual,
                line=line,
                sources=sources,
                ok=expected == actual,
            )
        )

    base = conversation(net)
    for text, expected in REPHRASE:
        q = propose(base, text, DAY, 1, 6.0)
        add(
            "rephrase",
            text,
            expected,
            q.details["move"] if q else "defer",
            q.text if q else "",
            q.sources if q else (),
        )
    for label, report, answer, mood, expected in (
        ("upset", "我最近难过极了", "听着让人难过。你愿意说说发生了什么吗？", "sad", "comfort"),
        ("pleased", "今天我特别高兴", "这真是个好消息！你想和谁分享？", "happy", "surprise"),
        ("peer", "她最近很委屈", "对方挺委屈的。你现在还好吗？", "sad", "defer"),
        ("unrelated", "我今天整理了抽屉", "你是说那个蓝色的抽屉吗？", "other", "defer"),
        ("role", "我最近难过极了", "喵，我在。", "sad", "defer"),
        ("no_delivery", "我最近难过极了", "", "sad", "defer"),
        ("quoted", "我最近难过极了", "他说的是“到底发生什么了？”", "sad", "defer"),
    ):
        c = conversation(net, report, answer, mood, role="cat" if label == "role" else "none")
        q = propose(c, "？", DAY, 1, 6.0)
        add(
            "context",
            label,
            expected,
            q.details["angle"] if q else "defer",
            q.text if q else "",
            q.sources if q else (),
        )
    for condition in (
        "expired",
        "future",
        "next_day",
        "resumed",
        "missing",
        "incomplete",
        "deferred",
        "spontaneous",
        "edited",
        "copy",
        "active_role",
        "pending",
    ):
        c = conversation(net)
        day, now = DAY, 6.0
        f = c.live_flow
        if condition == "expired":
            now += 120
        if condition == "future":
            now = 1.0
        if condition == "next_day":
            day += 1
        if condition == "resumed":
            c.turn += 1
        if condition == "missing":
            c.tape = None
        if condition == "incomplete":
            c.live_flow = replace(f, context=replace(f.context, delivery="empty"))
        if condition == "deferred":
            c.floor_action = "defer"
        if condition == "spontaneous":
            c.live_flow = replace(f, sends=1, last_send=(123,))
        if condition == "edited":
            c.live_flow = replace(f, notions=(SimpleNamespace(turn=c.turn, revoked=True),))
        if condition == "copy":
            c.tape = replace(c.tape, mode=1)
        if condition == "active_role":
            c.active_role = "cat"
        if condition == "pending":
            c.simulation = object()
        q = propose(c, "？", day, 1, now)
        add("guard", condition, "defer", q.details["move"] if q else "defer")
    a = conversation(net)
    b = conversation(net, reply="先别急。需要我做些什么？")
    x = respond(a, "？", 6.0)
    y = respond(b, "？", 6.0)
    for subject, c, question in (("first", a, "想从哪儿说起？"), ("second", b, "需要我做些什么？")):
        reply = respond(c, QUESTION, 7.0)
        add(
            "isolation",
            subject,
            True,
            bool(x and y and reply and question in reply["line"] and reply["sources"] == (1, 2, 3)),
            reply["line"] if reply else "",
        )
    return results
