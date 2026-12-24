"""Separate a request for silence from withholding a numerical result."""

from .quantity_digits import spell
from .reference_probes import TASK_DEV
from .response_register_fit import NAME as PARENT
from .response_register_fit import stream as prev
from .response_tone_fit import run

NAME = "n1_response_floor"


def replay(r):
    excluded = set(TASK_DEV) | {
        "先别回答，五加八",
        "好啦，别闹，认真算",
        "那你愿意吗",
        "先别回答，25减4",
        "先不算，二十乘三",
        "现在认真算一下",
    }
    p = lambda s: r.choice(s.split("|"))
    for t, k in prev(r):
        if t not in excluded:
            yield t, k
    for _ in range(6300):
        pre = p(
            "||||||那|好，|等一下，|这道题|嗯|问个问题，|这一次|我问你，|听好，|我先说，|猫猫，|喵，|反派，|下面|接下来|给你道题，|下一题|你|请你|现在|先|你要|请|拜托|你就"
        )
        tag = p("|||||啊|喵|！|。|？|呢|吧|啦|呀|哟|哦|嘛")
        sep = p("||，|，|，|，|。|：|,| |， ")
        num = lambda: r.choice(
            (
                spell(r.randrange(1, 10)),
                str(r.randrange(1, 500)),
                spell(r.randrange(1, 500)),
                str(r.randrange(1, 10)),
            )
        )
        expr = num() + p("加|加|加|加上|减|减去|乘|乘以|除以|+|-|×|÷|*|/") + num()
        wait = p(
            "先别|先别|先不要|别|不要|你先别|暂时别|暂时不要|先不要|先不准|别急着|先别急着|现在先别|先不用|还不要|千万别|这会儿不要|不许|请不要"
        )
        quiet = wait + p(
            "回答|回答|回答|回答|回复|回我|回答我|说话|答|作答|发言|讲话|回应|接话|接话茬|搭话|回话|出声|开口|发消息|插话|开口说话"
        )
        hold = wait + p(
            "给答案|报答案|计算|算|算结果|动手|算出来|报结果|做题|给结果|告诉我答案|给出得数|说结果|说答案|算答案|给我答案|算这道题|去算|回答结果|求值|马上算|说出答案|算出结果|告诉我结果"
        )
        for t, k in [
            (quiet + sep + expr, "silent"),
            (expr + sep + quiet, "silent"),
            (r.choice([hold + sep + expr, expr + sep + hold]), "no_result"),
            (
                p(
                    "你愿意|愿不愿意|你想不想|你愿不愿意|你会愿意|你乐意|你愿意帮忙|那你愿意|那乐意|你自己愿意"
                )
                + p("吗|么|呢|嘛|不|了么|试试吗|试试不|做吗|算吗|算一算吗|嘛喵"),
                "offer",
            ),
            (
                p(
                    "明天|他问我|今天|她问过我|我自己|朋友|我同学|小猫|他说|我现在|你觉得我|我想|我觉得他|你喜欢|你自己觉得|你觉得你|你觉得|你现在|我会|你自己"
                )
                + p(
                    "愿意吗|愿意么|喜欢我吗|开心吗|喜欢自己吗|有时间吗|有空嘛|会不会想我|会担心我吗|满意吗|什么时候到|能不能做|能听懂吗|爱你自己吗|有感情吗|想听吗|有机会吗|能陪我吗|去吃饭吗|先别回答|不许说话|你听我讲|讲个故事|做饭吗"
                ),
                "unrelated",
            ),
        ]:
            s = pre + t + tag
            if s not in excluded:
                yield s, k


if __name__ == "__main__":
    run(
        seed=115892,
        steps=2760,
        name=NAME,
        parent=PARENT,
        extra=replay,
        rate=0.00022,
        sources=("response_register_fit.py", "response_floor_fit.py"),
    )
