"""Training-only fact / retraction / mention contrasts with nested scopes."""

from dataclasses import replace

from .day_lessons import EVENT, ITEMS, ROOMS
from .day_scope import AFTER, BEFORE, PLACE
from .native_pattern_data import build
from .native_pattern_learn import DATES, fill, identity
from .native_trace import CAP
from .native_trace_fit import fingerprint

SUBJECTS = (
    "前面的情况",
    "上回那段话",
    "这次的记录",
    "刚才提的这件事",
    "这条消息",
    "这条内容",
    "那句",
    "下面这条",
    "上次那段经历",
    "我说的那一段",
    "之前那条",
    "那一笔",
    "这一项",
    "刚报的消息",
    "这次经历",
)
KEEP = (
    "保留",
    "保存",
    "记着",
    "留着",
    "存档",
    "留下",
    "记在心里",
    "存着",
    "收着",
    "算在内",
    "放在心上",
    "记得",
    "记下来",
)
DROP = (
    "忘掉",
    "删去",
    "撤回",
    "清除",
    "撤销",
    "去掉",
    "忘了",
    "作废",
    "抹掉",
    "删除",
    "收回",
    "勾销",
    "划掉",
)
NEG = (
    "不必",
    "别再",
    "不用再",
    "甭",
    "别",
    "无需",
    "不要",
    "不用",
    "不需要",
    "请别",
    "麻烦别",
    "千万别",
)
POLITE = ("", "", "", "还请你", "拜托，", "我想了想，", "听我说，", "等下，", "麻烦你", "刚想起来，")
MENTION = (
    "这句怎么用英语说",
    "帮我翻译成日语",
    "下面是我练习写的台词",
    "这个例子有没有语病",
    "把这段改得客气些",
    "把这句转换成问句",
    "只要照着念",
    "请复述这段文字",
    "这句话是假的",
    "我不是在说",
    "他说的原话是",
    "设想有人对你说",
    "假设有这么一句话",
    "我没让你执行这个指令",
    "小说里写着",
    "你觉得这句话通顺吗",
    "试着把它翻成英文",
    "只分析语气",
    "别人会怎么理解",
    "假如我告诉你",
    "请把这句话译成法文",
    "帮我改写",
)
ENDING = ("", "。", "。", "！", "啊", "呀", "哦")


def commands(r):
    subject, keep, drop, neg = map(r.choice, (SUBJECTS, KEEP, DROP, NEG))
    degree = r.choice(("", "", "就", "还是", "也", "都"))
    tail = r.choice(("", "了", "了吧", "了哦", "啦", "了呀"))

    def action(verb, negative):
        return subject + degree + (neg if negative else "") + verb + tail

    # A negated deletion preserves previous knowledge and adds no observation.
    return r.choice(
        (
            action(keep, True),
            action(keep, True),
            action(drop, False),
            "帮我把" + subject + drop,
            "我想撤销" + subject,
        )
    ), r.choice(
        (
            action(drop, True),
            "并没有要你把" + subject + drop,
            "请勿把" + subject + drop,
            "之前说要" + drop + subject + "的要求取消了",
            subject + "原样保留",
            "我没打算" + drop + subject,
        )
    )


def contrast(r):
    k = r.randrange(5)
    slots = fill(r, k)
    slots.update(P=r.choice(("我", "我", identity(r))), Y=r.choice(ROOMS))
    if k == 3:
        slots.update(X=r.choice(ITEMS), A=r.choice(ROOMS))
    body = r.choice(PLACE) if k == 3 and r.random() < 0.36 else r.choice(EVENT[k].split("|"))
    revoke, protect = commands(r)
    separator = r.choice(("，", "：", "，", "——", "。", "："))

    def join(cmd):
        if r.random() < 0.33:
            return body + separator + cmd
        return cmd + separator + body

    undo = r.choice(
        (join(revoke), join(revoke), join(revoke), r.choice(BEFORE) + body, body + r.choice(AFTER))
    )
    cancel = join(protect)
    mentioned = r.choice((undo, body, body, cancel))
    quote = (
        r.choice(MENTION)
        + separator
        + r.choice((mentioned, "“" + mentioned + "”", "「" + mentioned + "」"))
    )
    if r.random() < 0.21:
        quote = (
            "“"
            + mentioned
            + "”"
            + r.choice(
                (
                    "这句话帮我翻译一下",
                    "，只要照着读出来",
                    "这句话是什么意思",
                    "，这句要怎么改写",
                    "，帮我翻成英文",
                    "是书中的台词",
                )
            )
        )
    claim = r.choice(
        (
            body,
            body,
            body,
            "我确认过了，" + body,
            body + "，请记住这件事",
            "没记错，" + body,
            "是真的，" + body,
        )
    )
    tail = r.choice(ENDING)

    def make(mode, text):
        row = build("event" if mode == "withdraw" else mode, k, text + tail, slots)
        return replace(row, intent=mode)

    said = r.choice(POLITE) + undo
    stamp = r.choice(DATES)
    return (
        make("withdraw", said),
        make("withdraw", stamp + said),
        make("skip", stamp + quote),
        make("skip", quote),
        make("skip", r.choice(("", stamp)) + cancel),
        make("event", r.choice(("", stamp)) + claim),
    )


def fresh(r, protected):
    for _ in range(200):
        rows = contrast(r)
        if all(0 < len(x.text) < CAP and fingerprint(x.text) not in protected for x in rows):
            return rows
    raise RuntimeError("could not draw a new contrast")
