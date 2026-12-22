"""Train the operation and its speech scope jointly, with paired near-identical surface forms."""

from .quantity_contrast import batch as rehearsal
from .quantity_contrast import pair
from .quantity_lessons import choose, construct, sample


def contrast(r):
    pick = lambda words: choose(r, words)
    if r.random() < 0.55:
        item = r.choice(pair(r))
    else:
        item = sample(r)
    while item.op in ("none", "note", "recall", "unknown") or len(item.text) > 57:
        item = sample(r)
    text = item.text
    l, h = r.choice((("“", "”"), ("‘", "’"), ("「", "」"), ("『", "』"), ('"', '"'), ("", "")))
    label = pick("一段对白|剧本|文案|卡片|纸上|小黑板|班长|老师|姐姐|那个人|广播里")
    phrase = pick(
        "翻成英语|原样打出来|念一遍|换种说法|翻成另一种语言|写成日文|译成中文|复述一下|检查语病|标注拼音|缩成一句话|逐字照抄"
    )
    lead = pick("能请你|我想让你|你能不能|劳烦|能否|麻烦你|帮忙|请你|请|")
    q = l + text + h
    other = r.choice(
        (
            lead + phrase + pick("下面这句话|这句|这段对话|这段话||") + pick("：|:|，| ") + q,
            lead
            + pick("把|将|试着把")
            + q
            + pick("这句|这行字|这段文字|这道题||")
            + phrase
            + pick("。|好吗？|！|"),
            q + pick("这句话请|。帮我|，这题先别算，|，请你|这部分只需要|——") + phrase + "。",
            label
            + pick("说|写着|有句话是|提到|好像说")
            + q
            + pick(
                "，谁说的？|，你信这种话吗？|，是真的吗？|，你理解这句话的语气吗？|，我可不是这个意思。"
            ),
            "这句"
            + q
            + "是"
            + pick("台词|比喻|举例|传言|练习题|歌词|误传")
            + "，"
            + pick("别记账。|不用算。|说话的那个人是谁？|只分析句子本身。"),
        )
    )
    if len(other) > 90:
        return contrast(r)
    # The none example carries no active address. Every positive has exactly
    # the same numbers and speaker names as its negative sibling.
    return item, construct([other], {}, "none", "event", "normal")


def batch(r, size):
    k = size // 8
    return [x for _ in range(k) for x in contrast(r)] + rehearsal(r, size - 2 * k)
