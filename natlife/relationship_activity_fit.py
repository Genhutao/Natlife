"""Rehearse reflection versus acting oneself versus somebody's work.

Older courses rightly ignored activity questions before object slots existed.
Don't reward them for abstention again when the same construction is now in scope.
"""

import re

from .relationship import SKIP, TRACE
from .relationship_affect_fit import NAME as PARENT
from .relationship_affect_fit import course
from .relationship_fit import run, signature
from .relationship_scope_fit import contexts
from .relationship_witness_fit import bind

NAME = "n1_relationship_activity"
CONTRASTS = {
    signature(t)
    for t in (
        "你喜欢自己做饭吗",
        "你喜欢自己动手烧菜么",
        "你喜欢自己看书吗",
        "你喜欢自己吃饭吗",
        "你喜欢我自己画的画吗",
        "你喜欢我画的画还是我",
        "你喜欢我做饭吗",
        "你喜欢自己做主吗",
        "你也爱自己做的饭吗",
        "你喜欢的是你自己吗",
        "你能自己做饭吗",
        "她喜欢自己做饭吗",
    )
}
ACTIVITY = re.compile(
    r"你.{0,7}(?:喜欢|爱|欣赏).{0,6}(?:自己|亲手|亲自|独自|一个人|我).{0,4}(?:做饭|下厨|做菜|画画|看书|读书|吃饭|旅行|做的|写的|画的|烤的)"
)


def examples(r):
    for t, v in course(r):
        if v == SKIP and ACTIVITY.search(t):
            continue
        if signature(t) not in CONTRASTS:
            yield t, v
    for t, v in practice(r):
        if signature(t) not in CONTRASTS:
            yield t, v


def practice(r):
    p = lambda s: r.choice(s.split("|"))
    h = p(
        "||||||||嗯，|那|那好，|小猫，|请问|我想问问|你说，|告诉我|我很好奇|顺便问一下，|也就是说，|我想知道|哦，|还有|话说|我问一下|好奇，|我只是想知道"
    )
    q = p(
        "吗|吗|吗|嘛|吗|吗|么|吗喵|不|不呀|呢|吗呀|吗？|是不是|对吧|吧|吗喵|么喵|嘛喵|吗啊|吗呀|是吗|呢？"
    ) + p("|||||||？|!|啊|喵|？|。|呀")
    v = p(
        "爱|喜欢|喜欢|喜欢|爱|最喜欢|是不是喜欢|喜欢|爱不爱|喜不喜欢|会不会喜欢|也喜欢|比较喜欢|很喜欢|平时喜欢|也爱|真的喜欢|会喜欢|究竟爱不爱|是不是也爱|喜欢不喜欢|到底喜欢|特别喜欢|喜欢上|会爱上|真的爱"
    )
    u = p("你|你|你|你|你|你自己|你呢，你|小猫你|你自己也|你本人|你也|像你这样的模型|你平常|你是不是")
    own = p(
        "自己|自己|自己|自己|你自己|自己在家|自己亲手|亲手|独自|一个人|亲自|自己一个人|单独|独自一人|自己动手|为自己|给自己|你自个儿|自己一个人在家|在家自己"
    )
    act = p(
        "画画|看书|读书|吃饭|看电影|打球|吃点东西|旅行|去旅行|听音乐|写代码|玩游戏|写文章|散步|走走|跑步|看小说|逛街|创作|唱歌|画图|吃晚饭|做手工|喝咖啡|玩|吃早餐|运动|跳舞|去散步|做玩具|写故事|喝茶|写作|打游戏|拼图|搭积木|写诗"
    )
    cook = p(
        "下厨|烧饭|做饭|做饭|做饭|做饭|煮饭|做菜|烧菜|炒菜|做饭吃|做饭菜|做早餐|做晚饭|煮面|煮面条|烤蛋糕|包饺子|烹饪|下厨房|做甜品|煮粥|烧菜做饭|煮汤|煲汤|做午饭|烤面包|做吃的|煮东西|蒸包子|自己煮饭|烤饼干"
    )
    for action, obj in ((act, "pastime"), (cook, "cooking")):
        yield h + u + v + own + action + q, ("item", "agent", obj, "warm")
        yield (
            h
            + p(
                "她|他|我|我朋友|小雪|别人|他自己|我自己|她自己|你觉得我|你猜她|你说他|他也|我记得我|你以为我"
            )
            + v
            + own
            + action
            + q,
            SKIP,
        )
        yield (
            h
            + u
            + p(
                "想不想|能|为什么|自己要|能不能|可以|会|是不是应该|要|今天|有没有|会不会|得|是不是要|有没有打算|愿意|想|打算|打不打算|刚刚还在"
            )
            + own
            + action
            + q,
            SKIP,
        )
    author = p(
        "我|我|我|我自己|我自己|我刚才|我昨天|我亲手|我一个人|我亲自|我今天自己|我自己动手|我自己在家|我为你|我上次|我特意给你"
    )
    food = p("做的|亲手做的|做出来的|准备的|做好的|烧的|煮的|刚做的|给你做的|亲自做的") + p(
        "饭|饭|菜|午餐|菜肴|晚饭|饭菜|面条|汤|甜点|蛋糕|这道菜|便当|那道菜|吃的|饺子|面|肉|点心"
    )
    work = p(
        "画的画|画的猫|写的代码|写的诗|画的图|设计的游戏|做的手工|编的故事|写的故事|做的游戏|写的字|写的作品|做的衣服|拍的照片|做的模型|做的玩具|写的文章|画的风景|做的卡片|画的插画|拍的短片|做的东西|做的饰品|做的东西"
    )
    for product, obj in ((food, "food"), (work, "work")):
        yield h + u + v + author + product + q, ("item", "agent", obj, "warm")
        yield (
            h
            + p("我|我真的|他|她|我朋友|我的同学|我家人|我妈|听说他|她真的|我记得他")
            + v
            + author
            + product
            + q,
            SKIP,
        )
    yield (
        h + u + v + p("自己|你自己|自己|你自己|自己|你自身|你本人|自个儿|现在的自己") + q,
        ("ask", "agent", "reflexive", "warm"),
    )
    yield (
        h
        + u
        + v
        + p(
            "什么|做什么|做什么饭|吃什么东西|吃什么饭|吃什么|自己决定|独立思考|自己做主|吃啥|什么口味|怎么做饭|吃哪种菜|谁做的饭|谁的画|自己做决定|自己判断|什么食物|什么样的画|自己算|自己做选择|哪种饭"
        )
        + q,
        SKIP,
    )


if __name__ == "__main__":
    run(
        seed=649125,
        steps=4250,
        name=NAME,
        parent=PARENT,
        resume=True,
        draw=examples,
        count=3850,
        rate=0.00031,
        schema=TRACE,
        examples=contexts,
        binding=bind,
        sources=(
            "relationship_scope_fit.py",
            "relationship_witness_fit.py",
            "relationship_affect_fit.py",
            "relationship_activity_fit.py",
        ),
    )
