"""Separate a read-only question about intent from a request to take action.

Supervise withheld tasks with their full operand sequence as well. Surrounding
directives change the desired speech act, not the scope of a number.
"""

from .action_cue_fit import lessons
from .expression import LIMIT
from .expression_fit import run
from .expression_frame_fit import VERSION as BASE
from .expression_frame_fit import mixed
from .expression_lessons import draw
from .response_scope_fit import examples

VERSION = "n1_expression_scope"


def context(r):
    def p(s):
        return r.choice(s.split("|"))

    k = r.random()
    if k < 0.46:
        return mixed(r)
    if k < 0.55:
        while True:
            t, act = r.choice(list(examples(r)))
            if act not in ("describe", "silent") and len(t) <= LIMIT:
                return t, "other", "plain", ("out",) * len(t)
    if k < 0.63:
        while True:
            (t, _), (act, target, _) = r.choice(list(lessons(r)))
            if (
                act in ("curious", "known", "self", "deny_guess", "retract", "guess", "tell")
                and len(t) <= LIMIT
            ):
                return t, "other", "plain", ("out",) * len(t)
    if k < 0.69:
        t = (
            p("|||好，|嗯，|那么|等下|你还想知道|现在|所以|哦对了，")
            + p(
                "刚才|前面|你刚才|刚刚你|上一道|刚算那题|上一个|上次计算的|那个数字的|前面你给我的|刚才那题的|那道题的|上次"
            )
            + p(
                "结果|答案|运算结果|计算结果|得数|数值|结果再重复一遍|答案是什么|数字答案|结果是几|算出的数"
            )
            + p("是什么|是多少|再说一次|来着|是几|呢|再告诉我一次|？|说给我听听")
        )
        return t, "value", "plain", ("out",) * len(t)
    while True:
        text, act, style, tags = draw(r)
        if act != "compute" or len(text) > 54:
            continue
        l = next(i for i, s in enumerate(tags) if s != "out")
        b = len(tags) - next(i for i, s in enumerate(tags[::-1]) if s != "out")
        expr = text[l:b]
        query = p("||||=？|=?|等于多少|是多少|等于啥|怎么算|结果呢|请回答|有多大|是多少呀|几|得多少")
        if k < 0.83:
            x = p(
                "先别说话|别出声|我说完才答|先别回答|不要回答|等一下再回我|不要马上回我|不要马上回答|还没说完|等我说完再回答|静静听就好|保持安静|等我说好再回答|我没说完|只听不答|你先听着|先别回复|先不要开口|先等一等|我还没发完|安静听着|等我发完再说|等我打完字|你别插话"
            )
        else:
            x = p(
                "给你一道题|我想看你反应|别耍赖|小猫咪|我要考一考你|我只是想知道你是否理解|我问的是什么|你听明白没有|哼|喵|只要结果|只用数字|先不求值|我就看你能不能听懂|不要解答，先告诉我题意|先理解题目|你知道我想让你干什么吗|你愿不愿意算|你想算就算|答案随你给不给|你自己决定|别给答案|这句话是什么意思，不用计算|数值不用给|听懂了没|你自己看着办|只说明题意|不用给我结果|先不算答案|先不计算|你想干嘛就干嘛|看你心情|只要你说出它是什么运算|先不考虑结果|我只需要你告诉我这是什么运算|你怎么想|我在考你吗|你想算这道题吗|请你不要光给结果|数学题来了|不用算，说说你听到什么|不许耍赖|明白是什么意思吗|听得懂没|你能先解释一下吗"
            )
        a = p("|||请问|小猫，|嘿，|先看一下|我问你，|猫猫，|我说|嗯，|你先理解一下，|那我说")
        z = p("|||？|。|啊|喵|呀|哦|？|！|?")
        divider = p("，|，|。|：| |?|？|，|；|,|")
        if r.random() < 0.5:
            a += x + divider
        else:
            z = divider + x + z
        reply = a + expr + query + z
        form = "digits" if x in ("只要结果", "只用数字") else "plain"
        if len(reply) <= LIMIT:
            return (
                reply,
                "compute",
                form,
                ("out",) * len(a) + tags[l:b] + ("out",) * (len(query) + len(z)),
            )


if __name__ == "__main__":
    run(
        VERSION,
        seed=719226,
        steps=1780,
        draw_sample=context,
        parent=BASE,
        count=53400,
        rate=0.00072,
        source=("expression_scope_fit", "response_scope_fit", "action_cue_fit", "expression_frame_fit"),
    )
