"""Use one aligned slot per operator, including when optional discourse words precede it."""

from .expression import LIMIT
from .expression_comparison_fit import draw as replay
from .expression_ellipsis_fit import VERSION as PARENT
from .expression_fit import run
from .expression_lessons import draw

VERSION = "n1_expression_consistent"


def canonical(row):
    # The same "再" used to receive two different labels when sampled as
    # part of the verb or independently. Only training supervision changes.
    s, act, style, tags = row
    tokens = list(tags)
    for i, t in enumerate(tags[:-1]):
        if s[i] in "再又就还" and t in ("plus", "minus", "times", "split") and tags[i + 1] == "continue":
            tokens[i : i + 2] = ["out", t]
    return s, act, style, tuple(tokens)


def frame(r):
    def pick(s):
        return r.choice(s.split("|"))

    while True:
        text, act, style, tags = draw(r)
        if act != "compute" or len(text) > 44:
            continue
        l = next(i for i, k in enumerate(tags) if k != "out")
        h = len(tags) - next(i for i, k in enumerate(reversed(tags)) if k != "out")
        s = pick("|||小猫，|那好，|请你|好吧，|先说清楚，|这题|我问的呢，|听一下，")
        pre = pick(
            "暂时别|现在不要|你不用|你可以不|没让你|别急着|先别|别忙着|先不必|请不要|不一定要|不需要|不用|不要|先不|我没说要你|暂时不用"
        )
        pre += pick(
            "求值|算结果|给我答案|解答|算答案|报出结果|计算|算出来|算这道题|把它算完|真算|算|算出结果|作答|求得数|给出答案"
        )
        post = pick(
            "你觉得我说的是什么意思|你理解了什么|我问你啥|你知道我在问什么吗|这是啥意思|是什么运算|你听懂没有|能讲讲题意吗|我在让你干嘛|能不能看懂|你会怎么选|想不想做|说说你理解的要求|我在问啥|你知道要干什么了吧|我叫你做什么|听出来了吗|我提的要求是什么|说下题目|你说我什么意思|我说要你干什么|讲一讲这道题的意思|你能看得明白吗|我想让你做什么|我提了什么要求"
        )
        sep = pick("，|，|，|。| |：|；|,|!|")
        left, right = r.choice(
            [
                (pre, post),
                (post, pre),
                (pre + sep + post, ""),
                ("", pre + sep + post),
                (post + sep + pre, ""),
                ("", post + sep + pre),
            ]
        )
        a = s + left + sep
        z = sep + right + pick("||。|？|！|？|?|~")
        line = a + text[l:h] + z
        if len(line) <= LIMIT:
            return line, "compute", "plain", ("out",) * len(a) + tags[l:h] + ("out",) * len(z)


def sample(r):
    return canonical(frame(r) if r.random() < 0.15 else replay(r))


if __name__ == "__main__":
    run(
        VERSION,
        seed=728419,
        steps=2280,
        draw_sample=sample,
        parent=PARENT,
        count=91500,
        rate=0.00047,
        source=("expression_ellipsis_fit", "expression_comparison_fit", "expression_consistent_fit"),
    )
