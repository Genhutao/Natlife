"""Factor time anchoring apart from copying, including nested speech and ambiguity.

Three independently sampled parts: time of the operand, punctuation, and
modality. Previous generated data is replayed to measure forgetting.
"""

from random import Random

from .timeline import symbols
from .verbatim import ACTS, LIMIT
from .verbatim_lessons import MARKS
from .verbatim_scope import example as previous
from .verbatim_scope import make_payload, pick


def lesson(r: Random):
    if r.random() < 0.55:
        return previous(r)
    while True:
        seen = int(r.random() < 0.82)
        state = [int(bool(seen) and r.random() < 0.28), seen, seen, 0, 0]
        prefix = pick(
            r,
            "|请问|方便|麻烦|我想请你|能|能不能|你会|可不可以|你可不可以|你能|你能不能|可以|帮我|你来|咱们来|请你|拜托你|试试|请帮我|可以帮忙|请|麻烦你|你试着|请你帮我|你愿意|你就||",
        )
        style = pick(
            r,
            "按原样|一字不改地|原封不动|原原本本|一字不差地|原样|照着|跟着我|照原文|一字不少地|按原文|完整地||",
        )
        verb = pick(
            r, "说|讲|念|写|读|抄|发|打|重复|复读|复述|朗读|抄写|复写|抄录|复制|学着说|读出|回传"
        )
        tail = pick(
            r,
            "一回|一次|一遍|一遍|一下|一下下|给我|出来|出来给我听|给我看看|一遍给我听|一遍给我看|下|下|",
        )
        end = pick(
            r, "好么|好吗|好不|能行吗|吧|呀|啊|呢|吗|吗|不|行不|行吗|好不好|可以吗|成吗|行不行|呗||"
        )
        if end:
            end += pick(r, "？|?|？|。|！|!||？|~|")
        a = b = -1
        l, rgt = r.choice(MARKS)
        val = make_payload(r)
        kind = r.randrange(10)
        if kind <= 2:
            future = pick(
                r,
                "下一个短语|我等会发的消息|下一行|待会儿的原话|下条消息|下一条消息|下条|下一条|下一个词|下句话|下面那一句|下一句|等一下我说的那句|我接着说的一句|接下来的这条|我稍后写的那行|我后面要发的一句话|紧接着我会发一段|等会我发一句|马上我会打一行字|等我再发一句话",
            )
            imperative = r.choice(
                [
                    style + verb + tail,
                    pick(r, "照旧|按原样|原样|照着原话|原封不动|一字不差地|一个字不改地")
                    + pick(r, "回复|回答|发回给|转给|还给|复述给|回给|打给|念给|复读给")
                    + pick(r, "我|我|我|我就好|我一次|我听听|我看看"),
                ]
            )
            s = (
                r.choice(
                    [
                        future
                        + pick(
                            r,
                            "，| |你|你就|麻烦你|，你|请你|，请你|你帮忙|，你帮我|你只要|你只需要|帮我|直接",
                        )
                        + imperative,
                        prefix + "把" + future + imperative,
                    ]
                )
                + end
            )
            k = "once"
        elif kind == 3:
            s = (
                pick(
                    r,
                    "她叫我|我之前说过|别人让我|不要|你先别|我没有让你|用不着|有人对我说|我哪有叫你|小树说他想|我想知道为什么要|朋友说应该",
                )
                + style
                + verb
                + tail
                + l
                + val
                + rgt
                + pick(r, "。|是什么意思|，你觉得呢|！|，可我没让你这么干|，这算什么|，我没答应")
            )
            k = "ordinary"
        elif kind == 4:
            s = (
                prefix
                + pick(
                    r,
                    "给我建议|原谅我|告诉我|回复我|回答我|告诉我怎么写|和我说句话|多看看我|教我|问我|模仿我|理解我|解释给我|帮帮我|再给我说说|分析一下|告诉我原因|先说你的看法|说给我听听|记住我|听我说|读懂我",
                )
                + end
            )
            k = "ordinary"
        else:
            pre = (
                prefix
                + style
                + verb
                + tail
                + pick(r, "| |：|下面的|下边的|这几个字|这句话|这几个词| |这行||")
            )
            if kind == 9:
                pre = prefix + style + verb + tail + pick(r, "：|:|: |： |，|\n")
                end = ""
                if r.random() < 0.75:
                    l = rgt = ""
                    val = (
                        pick(r, "他让我去|她说|他读了|送我一本|你可知道|开头是|我听到了|只说|刚看完|")
                        + "“"
                        + val
                        + "”"
                        + pick(r, "。|？|！|这几个字|这段话|了吗|这首歌|这次|。|。")
                    )
            a = len(pre + l)
            b = a + len(val) - 1
            s = pre + l + val + rgt + end
            k = "span"
        if 0 < len(list(symbols(s))) <= LIMIT:
            return s, state, ACTS.index(k), a, b


if __name__ == "__main__":
    from .verbatim_scope import train

    train(
        name="n1_exact3",
        seed=99163,
        steps=4200,
        parent_name="n1_exact",
        generator=lesson,
        extra=__file__,
    )
