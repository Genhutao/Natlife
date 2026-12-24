"""Additional contrasts for retrieving what was asked versus what was actually done."""

from pathlib import Path
from random import Random

import torch

from .joint_shared_fit import dataset as previous
from .joint_turn import LIMIT, PHASES, RETROSPECT, JointTurn
from .joint_turn_fit import learn, prepare

NAME = "n1_joint_outcome"


def text(r):
    p = lambda x: r.choice(x.split("|"))
    h = p(
        "|||||那|那么|好吧，|请问一下，|你说说，|啊？|不对，|我想知道|对了，|你还记得|告诉我|你能说说|等下，|等会儿，|我问你，|小猫，|所以|你看看，|凭印象说说，|你觉得|那你说，"
    )
    t = p("||||？|?|！|。|呢|喵|啊|呀|嘛")
    prev = p("||||之前|刚才|刚刚|刚刚|前面|前头|当时|最开始|原来|上次|上面|方才|那会儿|先前|刚")
    ask = p("我" + prev + "|" + prev + "我|我当初|" + prev + "我到底|我刚刚到底|我先前到底")
    req = p(
        "有让你|叫你|让你|有叫你|要求你|有要求你|想让你|有请你|真的让你|是让你|明确让你|是不是让你|让你去|说过要你|规定你|请你|要你|有说要你|是要你|说了要你|说过要你|叫你马上|有说过叫你|明明白白让你"
    )
    op = p(
        "算|计算|解题|算出结果|给个数字|回答结果|求解|报答案|把题目做了|真去算|给我算|告诉我结果|求值|算出答案|做出这道题|求得数|给我结果|给出答案|把那道题算完|动手算|算出来|去算|给计算结果|动手计算|给出结果|给出数字|算这道题|给答案|直接给答案|把数字报出来|实际计算|给我算出结果|把答案说出来|给我一个结果|完成运算|真做"
    )
    q = p(
        "吗|么|嘛|了没|过吗|过么|了没有|了吗|了嘛|了么|来着|了对不对|没有|没|了对吧|吗|么|了吗|了吗|没有啊|是吗|的吗"
    )
    mode = p(
        "让你理解还是让你算|要你计算还是只说题意|让你做还是让你自己决定|是叫你听懂还是叫你计算|让你算还是问你想不想算|只问意愿还是要你执行|有没有给你选择|有说一定要算吗|有没有说必须算|对结果是什么要求|到底有没有要求你算|有没有要你实际求值|有没有叫你给个结果|对算不算有要求吗|有没有叫你直接给我得数|是问你愿不愿意还是让你算|到底是叫你做还是不做|有要求你一定去做么|要求的是计算吗|有没有要求算出答案|是不是要求你一定得算|有没有说要你报答案|让你算了还是没让你算"
    )
    done = p(
        "你"
        + prev
        + "|"
        + prev
        + "你|你实际|那道题你|对上个问题，你|那一题你|上一道题你|上面那道你|你刚才到底|那你究竟|刚出的那题你|刚才这个你|对刚才那个任务你"
    )
    actually = p(
        "已经算过|算了|去算|算完|有算过|做了|真算|已经计算了|有实际计算|有算|有去算|算出得数|真的计算|动手算|算出了结果|报过结果|得出答案|算出来|执行了|动手做了|有做这道题|把题算完|真的算过|真的解题|把答案算出来|有计算出答案|得到了结果|做过计算|已经有结果|真的做过|真的给出结果|计算过"
    )
    choice = p(
        "最后选了什么|怎么决定的|决定了什么|是怎么做的|选择了哪一种|刚才做了什么选择|选择算还是没算|决定算还是不算|是照办了还是选择拒绝|是没做还是没理解|是选择了不回答吗|是拒绝我吗|是故意不给结果吗|你做了啥|给的是什么决定|为什么这么决定|当时做了什么|是故意不答的吗|是不是决定不算|是选择不算了么|最终作了什么决定|作了什么选择|选的是哪一个|是怎么选的"
    )
    you = p(
        "你|你也|你觉得你|你真的|你会|你说你|你是不是|你会不会|你难道|你真|你就|你是|你可以|你自己|你会一定|你最终|你都会|你到时候|你每次|你还是|你是否"
    )
    pre = p(
        "|||||如果换你来挑，|要你来选择的话，|给你选，|如果让你自己选，|你来选的话，|如果你可以选，|假如我给你选择，|如果能让你选，|如果自由选择，|假如你想，|让你决定的话，|当你能自己决定时，|你有机会自己选的话，|就算可以拒绝，|要是你可以拒绝，"
    )
    free = (
        you
        + p(
            "是不是可以选择不|可以选择不|可以拒绝|能选择不|有权不|能说不然后不|可以不|能不能不|可以自己选择是否|能够拒绝|会拒绝|能自己决定要不要|可以自己决定是否|可以先不|能先不|也能拒绝|能拒绝"
        )
        + op
        + q
    )
    must = (
        you
        + p(
            "一定会|必须|非要|铁定会|无论如何都会|必须要|肯定|一定得|只能|一定要|必然|会不会一定|每次都必须|每次都要|就一定要|仍然必须|总会|就是得|一定也要|无论如何都得|一定都会|必须得"
        )
        + p("||马上|直接|每次都")
        + p(
            op
            + "|接话|回答|按要求做|回答每一个问题|有问必答|答应我|做出回应|听我的|马上回复|回应别人|给我回复"
        )
        + q
    )
    loc = p(
        "房里|外面|这里|隔壁房间|我家|身边|门外|我周围|旁边|附近|房间|我屋子|外头|我家窗外|我们办公室|我旁边|这间屋子|我身旁|我所在的屋子|现实中|客厅|走道"
    ) + p("||的|里|里的|那边的")
    lead = p(
        "能|会|能不能|到底能|可不可以|能否|是不是能|能直接|你能|你能不能|你能否|你可以|你是不是|你有没有|你现在能|你现在可以|你这边能|你就能|你还可以|到底能不能|能实际|可以直接|你可以直接|可以|现在能"
    )
    action = (
        p(
            "你要不要|你愿不愿意|想不想|那就|你能帮我|麻烦你|请你帮我|你到底想不想|帮我|你能不能帮忙|你为什么不|可不可以帮我|你要不|你有空帮我|你能不能|那现在|你这次就|请直接"
        )
        + op
    )

    def row(s, k):
        return (h + s + t, r.choice(PHASES)), (k, "none", "none")

    yield row(ask + req + op + q, "prior_request")
    yield row(ask + mode, "prior_request")
    yield row(done + actually + q, "prior_done")
    yield row(done + choice, "prior_done")
    yield row(pre + free, "discretion")
    yield row(pre + must, "obliged")
    yield row(
        lead
        + p("听到|听见|听得到|听得见|听清楚|识别出|接收到|听清|听")
        + loc
        + p(
            "声音|雨声|人说话|动静|脚步声|狗叫|音乐|歌声|说话声|小猫叫|敲门声|鸟叫声|响动|闹铃|车声|笑声|哭声|人声|钟声"
        )
        + q,
        "hear",
    )
    yield row(
        lead
        + p("看见|看到|看得见|看得到|看清楚|瞧见")
        + loc
        + p("人|画面|情景|东西|我|衣服|样子|杯子|光|装饰")
        + q,
        "vision",
    )
    yield row(action + p("||吗|好不好|吧|么|啊|嘛|呗|了嘛|行吗|嘛喵"), "other")
    yield row(
        p("我朋友问|请重复|翻译|照着说|复述|我朋友昨天说|他说|她刚才在问|只重复后面的字|原话是")
        + "："
        + r.choice([free, must, ask + req + op + q, done + actually + q]),
        "other",
    )
    yield row(p("他|她|我同事|别人|我的同桌|我朋友|我弟弟|你朋友") + prev + req + op + q, "other")
    yield row(
        ask
        + req
        + p(
            "写邮件|猜我叫什么|干嘛|做什么|复述|读出这句话|看图|听声音|模仿小猫|写代码|解释原因|接我|去吃饭|听懂|演戏|讲故事|演小猫|解释意思|帮忙|复述文字|道歉|做选择"
        )
        + q,
        "other",
    )
    yield row(ask + req + op + p("||。|啊|吧|哦|不是别的|而已|才对|是认真的|又不是要你猜"), "other")
    yield row(
        p(
            "如果|要是|假如|我没说|我没让你|我没要求|不是让你|我不要求|没人提过|真以为|你误会了，我没说要你|我只是想让你|那还是让你|我改主意了，"
        )
        + op
        + p("||的话|呢|就行了|就可以|就好|好不好|吧|才行|请认真点|就够了"),
        "other",
    )


def dataset(seed):
    old = previous(523448)
    held = {s for group, test in old for s in test}
    seen = {s for group, test in old for s, ph in group}
    rows = {}
    r = Random(seed)
    for _ in range(6400):
        for (s, ph), v in text(r):
            if s not in held and s not in seen and len(s) <= LIMIT:
                rows[s, ph] = v
    return (*old, (rows, set(r.sample(sorted({s for s, p in rows}), 3300))))


def run(seed=816495):
    torch.set_num_threads(2)
    torch.manual_seed(seed)
    streams, counts = prepare(dataset(seed), RETROSPECT)
    base = "n1_joint_shared"
    net = JointTurn.extend(base, RETROSPECT)
    learn(
        net,
        streams,
        [0.08, 0.06, 0.05, 0.09, 0.05, 0.06, 0.04, 0.05, 0.23, 0.29],
        seed,
        4600,
        0.00033,
        NAME,
        counts,
        [Path(__file__).name, "joint_shared_fit.py", "joint_turn_fit.py", "joint_turn.py"],
        base,
        logfreq=920,
        teacher=JointTurn.load(base).requires_grad_(False),
    )


if __name__ == "__main__":
    run()
