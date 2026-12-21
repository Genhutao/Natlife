"""Balance isolated negation with negation of a previously negated feeling."""

from .meaning import EXTRA
from .meaning_train import lesson
from .reappraise_train import change, train
from .stance_lessons import Stance


def polarity(r):
    p = r.random()
    if p < 0.48:
        return change(r)
    if p < 0.72:
        text, name, _, form = lesson(r)
        if name in EXTRA and name != "recovery" and form != "quoted":
            return Stance(text, "neutral", "plain", "unknown")
        return change(r)
    pick = lambda s: r.choice(s.split("|"))
    start = pick("我|刚才我|现在我|我这会儿|这会儿我|我现在|其实我|我真的|只是我|我刚才|真的||||")
    end = pick("啊|哦|呀|呢|。|！|，别担心|，就是有点累|，只是话少了些|||")
    pos = pick("开心|快乐|高兴|愉快|舒服|满意")
    neg = pick("伤心|难过|悲伤|委屈|难受|低落|沮丧|失落")
    outer = pick(
        "没有|并没|并不是|不是|并没有|又不是|也不是|也没有|并非|没说|没觉得|没有觉得|没有说|真的没有|其实没有|真的不是"
    )
    inner = pick("不|不|不|不太|不怎么")
    if p < 0.79:
        text, mood = outer + inner + pos, "neutral"
    elif p < 0.86:
        text, mood = outer + inner + neg, "sad"
    elif p < 0.925:
        text, mood = pick("还是|也|真的|仍然|有点|就是|其实||") + inner + pos, "sad"
    else:
        text, mood = (
            pick("已经|早就|真|现在真的|早已|现在|一点也||") + pick("不再|不|不怎么") + neg + "了",
            "relieved",
        )
    return Stance(start + text + end, mood, "plain", "self")


if __name__ == "__main__":
    train(
        3400, name="n1_polarity", seed=341875, parent="n1_reappraise", sample=polarity, source=__file__
    )
