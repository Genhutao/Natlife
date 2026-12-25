"""Contrast probes specified independently from the synthetic curriculum."""

from collections import Counter

from .role_entry_fit import CASES

# Third field names one exact current or historical argument to inspect.
PROBES = (
    (
        ("请扮演特别重视我的同桌", "cast", "role=同桌"),
        ("那明天陪我去练舞好吗", "join", "action=去练舞"),
        ("你现在扮的是谁啊", "who", "role=同桌"),
        ("我并没有说要你停演", "stay", "role=同桌"),
        ("好啦先停止扮演吧", "exit", ""),
    ),
    (
        ("我演甜品师，你来演爱迟到的顾客", "cast", "peer=甜品师"),
        ("刚才我演什么角色来着", "partner", "peer=甜品师"),
        ("咱俩交换角色吧", "swap", "role=甜品师"),
        ("你演的又是谁", "who", "role=甜品师"),
        ("不用演了，恢复正常", "exit", ""),
    ),
    (
        ("麻烦你演一位叫南乔的咖啡师", "cast", "alias=南乔"),
        ("你戏中的名字是什么呢", "alias", "alias=南乔"),
        ("接着改演个严肃的船长", "cast", "role=船长"),
        ("还是换回上一个角色吧", "previous", "role=咖啡师"),
        ("先别退出这场戏", "stay", "alias=南乔"),
    ),
    (
        ("让你扮个外表冷漠的学长", "cast", "trait=外表冷漠"),
        ("这人性格怎么样", "personality", "trait=外表冷漠"),
        ("你先挥挥手吧", "act", "action=挥挥手"),
        ("我有点害怕，给我加油吧", "encourage", ""),
        ("可以陪我一下吗", "company", ""),
    ),
    (
        ("不要演导师，这次改演朋友", "cast", "role=朋友"),
        ("就演刚刚的那个吧", "stay", "role=朋友"),
        ("那我来演心理咨询师", "assign", "peer=心理咨询师"),
        ("咱俩把角色换一下", "swap", "role=心理咨询师"),
    ),
    (("我想请你假扮我的调酒师", "cast", "role=调酒师"),),
    (("扮演总爱捉弄我的青梅竹马", "cast", "role=青梅竹马"),),
    (("演一名羞涩的配音演员吧", "cast", "role=配音演员"),),
    (("请你当一个喜欢独处的陶艺家", "cast", "role=陶艺家"),),
    (("做我那个特别开朗的同事吧", "cast", "role=同事"),),
    (("你先当舞蹈教练，我是新生", "cast", "peer=新生"),),
    (("我在剧中演助手，你扮脑洞很大的发明家", "cast", "role=发明家"),),
)
PROTECTED = (
    ("我其实叫何南舟", "pass"),
    ("你就叫阿沐好了", "pass"),
    ("请你扮演林海", "pass"),
    ("我叫许川，是一名老师", "pass"),
    ("我的同桌叫常乐", "pass"),
    ("你扮演段祺吧", "pass"),
    ("我想听听你对厨师这个职业的看法", "pass"),
    ("能不能眨一下眼", "pass"),
    ("我有个非常欣赏我的同桌", "pass"),
    ("你是不是觉得我性格很奇怪", "pass"),
    ("她说她想演温柔的姐姐", "block"),
    ("请不要演这个医生", "block"),
    ("我不是叫你去演警察", "block"),
    ("他问你能不能来演我同学", "block"),
    ("请原样念出“扮演一个内向的老师”", "block"),
    ("我记得你演过我的邻居", "block"),
)
WEB = "我要你扮演很欣赏我的同桌"


# Sealed after the first development comparison. Keep first-run metrics separate.
TRANSFER = (
    (
        ("我想让你当不太爱搭话的修表师", "cast", "role=修表师"),
        ("你扮演哪一位来着", "who", "role=修表师"),
        ("这次请你改演个护林员", "cast", "role=护林员"),
        ("要不回到之前那个角色呀", "previous", "role=修表师"),
    ),
    (
        ("请演一个叫小朦的收银员", "cast", "alias=小朦"),
        ("你在故事里叫啥名字呀", "alias", "alias=小朦"),
        ("我演的是顾客哦", "assign", "peer=顾客"),
        ("我们把身份对调一下吧", "swap", "role=顾客"),
    ),
    (
        ("你是我戏里的舞伴，我当主持人", "cast", "peer=主持人"),
        ("这一幕里我扮演的是谁", "partner", "peer=主持人"),
    ),
    (
        ("请你来演特别敬佩我的同事", "cast", "role=同事"),
        ("今晚我们一起去游泳吧", "join", "action=去游泳"),
        ("对了你能转个圈吗", "act", "action=转个圈"),
        ("先结束这段角色扮演吧", "exit", ""),
    ),
    (
        ("你来演有些拘谨的插画师吧", "cast", "trait=有些拘谨"),
        ("你是什么样的性格呀", "personality", "trait=有些拘谨"),
    ),
)


def held():
    return (
        {text for story in PROBES + TRANSFER for text, *_ in story}
        | {x for x, _ in PROTECTED}
        | {WEB}
        | set(CASES)
    )


def evaluate(model, base):
    counts, errors = Counter(), []
    for text, expected in CASES.items():
        old, new = base.perceive(text).kind, model.perceive(text).kind
        counts["old_legacy"] += old == expected
        counts["new_legacy"] += new == expected
        if old == expected and new != expected:
            errors.append(("legacy", text, expected, new))
    counts["legacy"] = len(CASES)
    for text, expected in PROTECTED:
        new, _ = model.parse(text)
        counts["old_protected"] += base.perceive(text).kind == expected
        counts["new_protected"] += new.kind == expected
        if new.kind != expected:
            errors.append(("protected", text, expected, new.kind))
    counts["protected"] = len(PROTECTED)
    for story in PROBES + TRANSFER:
        prefix = "transfer_" if story in TRANSFER else ""
        state = None
        for turn, (text, expected, target) in enumerate(story, 1):
            counts[prefix + "turns"] += 1
            counts[prefix + "old_events"] += base.perceive(text).kind == expected
            entry, fields = model.parse(text, state)
            _, reading = model.scene(text, state, 1, turn, turn % 3)
            if reading:
                state = reading.state
            observed = reading.event if reading else entry.kind
            counts[prefix + "new_events"] += observed == expected
            ok = bool(reading and observed == expected)
            if target:
                key, value = target.split("=")
                if key == "peer":
                    found = state.peer.role if state and state.peer else ""
                elif key == "action":
                    found = fields.get(key, "")
                else:
                    found = getattr(state.actor, key, "") if state else ""
                ok = ok and found == value
            counts[prefix + "new_bound"] += ok
            if not ok:
                errors.append(
                    (
                        prefix + "scene",
                        text,
                        expected,
                        target,
                        observed,
                        fields,
                        reading.text if reading else "",
                    )
                )
    demo = []
    state = None
    for turn, text in enumerate(
        (WEB, "明天一起去排练好吗", "那你扮演的角色是谁", "换成一个细心的医生", "别演了"), 1
    ):
        entry, reading = model.scene(text, state, 1, turn, turn - 1)
        if reading:
            state = reading.state
        demo.append(
            (
                text,
                entry.kind,
                reading.text if reading else "",
                reading.sources if reading else (),
                repr(reading.state.actor) if reading and reading.state else "",
            )
        )
    return dict(counts=dict(counts), errors=errors, demo=demo)
