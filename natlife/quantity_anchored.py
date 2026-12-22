"""Mix short- and long-range discourse changes with inventory and constraint lessons.

Each negative comes from a separate training generator or an independently drawn
utterance. No benchmark prompts, conversations or profile records are used.
"""

from . import clue_lessons, felt_lessons, participant_frame_lessons, role_goal_examples
from .quantity_digits import spell
from .quantity_lessons import CONSTRAINTS, choose, construct, sample
from .quantity_variants import broader


def task(r):
    def pick(words):
        return choose(r, words)

    def other():
        source = r.choice((clue_lessons, felt_lessons, participant_frame_lessons, role_goal_examples))
        row = source.sample(r)
        return row[0] if source is clue_lessons else row.text

    mode = r.randrange(20)
    if mode < 10:
        return sample(r)
    if mode == 10:
        return broader(r)
    if mode in (11, 12):
        unit, name, left, right = r.choice(
            (
                ("条", "锦鲤", "游走", "游来"),
                ("只", "小鸟", "飞走", "飞来"),
                ("艘", "渡船", "开走", "开来"),
                ("辆", "大巴", "驶离", "驶来"),
                ("匹", "马", "跑开", "跑来"),
                ("只", "松鼠", "溜走", "跑过来"),
                ("名", "客人", "离开", "进来"),
                ("盏", "灯", "熄灭", "亮起来"),
            )
        )
        x = r.randint(2, 92)
        f = spell if r.random() < 0.5 else str
        values = dict(a=f(x), b=f(r.randint(1, x)), unit=unit, item=name)
        op = "minus" if mode == 11 else "plus"
        style = pick("digits|normal|normal")
        end = pick("，用数字写|。单报数字|，只用数字") if style == "digits" else ""
        return construct(
            [
                pick("刚开始|这边有|起先有|这儿有|能看到|本来|总共|"),
                ("a",),
                ("unit",),
                ("item",),
                pick("。|，|、"),
                pick(
                    "后来|一转眼|接着|又|接下来|其中"
                    if mode == 11
                    else "后来|突然|又|另外|接着|这时候又"
                ),
                ("b",),
                unit,
                pick("都|又|刚好|||"),
                left if mode == 11 else right,
                pick("了，|了。|，"),
                pick(
                    "眼下有多少|还有几"
                    + unit
                    + "|现在共多少"
                    + unit
                    + "|这样的话有几"
                    + unit
                    + "|剩下多少"
                    + unit
                ),
                "？",
                end,
            ],
            values,
            op,
            "event",
            style,
        )
    quote = other()[:21]
    lead = pick("你提过|上次你说过|方才我说|你刚回答|她解释说|你的意思是|有人跟我说")
    quote = lead + pick("「|‘|“") + quote + pick("”。|’，|」。")
    if mode == 13:
        content = pick(CONSTRAINTS)
        if r.random() < 0.45:
            content += pick("，也|，又|，另外|，而且|，") + pick(CONSTRAINTS)
        return construct(
            [
                quote,
                pick("可眼下|可是|有个问题，|问题在于|实际的麻烦是|只是|可是这回|但"),
                ("note",),
                pick(
                    "，这事还能做吗？|。能想想别的招吗？|，还可行吗？|。那我该如何安排？|，还能照原样来吗？|。"
                ),
            ],
            {"note": content},
            "note",
            "event",
            "normal",
        )
    if mode == 14:
        return construct(
            [
                pick("还是上个方案，|回头说正事，|至于老计划，|重新考虑最初的事，|话说回来，|"),
                pick("当初我|我具体|咱们当初|之前我|当时我|一开始"),
                pick(
                    "遇到什么阻碍|有哪些麻烦|卡在什么地方|哪一点办不到|提过哪些难处|有什么不便之处|顾虑些什么|存在哪些制约"
                ),
                pick("呢？|？|来着？|，还想得起来吗？"),
            ],
            {},
            "recall",
            "event",
            "normal",
        )
    if mode in (15, 16):
        text = other()
    elif mode == 17:
        text = (
            quote
            + pick(
                "，你能换个例子吗|，凭什么这么认为|，你能讲详细点吗|，你说的和我的话有关系吗|，这个信息是从哪来的|，我可没有这样讲|，你说的是我还是别人|，这说法跟后来讲的冲突吗|，往下会发生什么|，这当中有多少属于猜测|，这样说的理由呢|，那你说的第一步呢"
            )
            + "？"
        )
    elif mode == 18:
        text = pick("之前，|我更正一下，|给你重说，|对不起，说反了，|换个话说，|刚才我说错啦，|这回|")
        text += pick("你|我|楼下那位|同学|阿贵") + pick(
            "并没有生气|没觉得开心|有些害臊|其实在着急|只是有点累|其实很想休息|怕被人笑|只是不舒服"
        )
        text += pick("。|，才没那么生气。|，一点也不开心。|，没有不耐烦。|，你记得没？")
    else:
        text = pick("回头想想，|你还记得|再试着回忆下，|我之前问过，|再帮我看看，|说回刚才那个人，|")
        text += pick(
            "我是什么感觉|谁最伤心|事情的经过是什么|最后一次我讲的情绪是什么|我最初的心情是什么|那个地方叫什么|东西换到哪里去了|是谁拜托谁的|东西放在什么地方|我对你说过什么|哪天去的|刚才谁来了|事情就发生在那里吗|你要扮演什么|那件东西叫什么|要往哪个地方去找|我最喜欢干什么|是谁告诉你的|该由谁来解决|你能想起来吗"
        )
        text += pick("？|来着？|呢？")
    return construct([text[:86]], {}, "none", "event", "normal")
