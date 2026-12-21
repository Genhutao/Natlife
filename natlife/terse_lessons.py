"""Improve recall of terse, unmarked locations without assuming every noun pair is factual."""

import importlib

from .clue_lessons import sample as replay
from .sprout_lessons import target, word
from .sprout_train import train
from .studio import SCENES, SPEAKERS
from .synthetic_long import SITES


def sample(r):
    if r.random() < 0.64:
        return replay(r)
    pick = lambda s: r.choice(s.split("|"))
    x = r.choice(
        [
            word(r),
            word(r),
            word(r),
            r.choice(SPEAKERS),
            pick("小|阿|老|大|谢|吴|林|钟|周|何|白|唐|卢|陈|赵|郭")
            + r.choice("米安雨河禾木禾音少云丽海棠远乐月青天霞沐山沫西朵然宁昕禾楚秋雨芬飞华"),
        ]
    )
    if not x or len(x) > 8:
        return sample(r)
    container = r.random() < 0.2
    op = "container" if container else "located"
    y = r.choice(
        [target(r, op), target(r, op), r.choice(SCENES + SITES) if not container else target(r, op)]
    )
    if x == y or not y or len(y) > 8:
        return sample(r)
    head = pick(
        "其实|后来|对了，|这会儿|原本|另外，|你记一下，|还有|目前|刚才|哦对|结果|我看见|听我说，|我发现|更正一下，|对了|确认了，|||||||||||||||||"
    )
    mid = pick(
        "在|在|在|在|在|现在在|已经在|目前在|就在|待在|在|去到|到了|移到|刚到|放在|搁在|放到了|改放在|给我放在|收在|跑到|搬去|挪到"
    )
    end = pick("里|里头|里边|里面|内|中") if container else pick("|||||那边||")
    end += pick("。|。|。|了|啊|呢|呀|来着|哦|呢。|。|！||||")
    if r.random() < 0.15:
        return (
            head + pick("如果|我猜|要是|万一|并非|我记不清是不是") + x + mid + y + end,
            "plain",
            [(), ()],
            False,
        )
    hot = r.random() < 0.12
    if hot:
        head = pick("这很重要，|务必记住，|请记牢，|特别重要，|这一次别忘了，") + head
    a = len(head)
    b = a + len(x) + len(mid)
    return head + x + mid + y + end, op, [(a, a + len(x)), (b, b + len(y))], hot


if __name__ == "__main__":
    train(
        steps=3600,
        seed=712510,
        base="n1_sprout_clues",
        name="n1_sprout_terse",
        data=importlib.import_module("natlife.terse_lessons"),
        rate=0.000155,
    )
