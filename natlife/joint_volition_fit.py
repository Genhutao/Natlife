"""Rehearse the scope of must/may in questions and in quoted or reported utterances."""

from pathlib import Path
from random import Random

import torch

from .joint_choice_fit import dataset as previous
from .joint_retained_fit import NAME as PARENT
from .joint_turn import EXTENDED, PHASES, JointTurn
from .joint_turn_fit import learn, prepare

NAME = "n1_joint_volition"


def examples(r):
    p = lambda s: r.choice(s.split("|"))
    t = p("||||啊|呀|啦|喵|嘛|咯|呀喵") + p("|||？|。|~|！|?")
    h = p(
        "||||||那|嘿，|那你说，|你想想，|请问|我想知道|问你一下，|等等，|换个角度，|说到这里，|打个比方，|说起来，|不过|但是|那么|如果没有要求，|让你挑的话，|假如你能选，|如果自己挑，|要你自己做主的话，|如果你来定，|由你来选，|换成是你，|咦，|猫，|话说|你的意思是"
    )
    you = p(
        "你|你|你|你|你|你|你也|你真的|你会|你觉得|你该不会|你就|你说你|你是不是|你认为你|你自己|你还|你是|你反正|你难道|你就是|你|你真是|你到底|你每次|你每回|你总是|你都|你到底是|你这边|你是说你|你也会|你的意思是你"
    )
    what = p(
        "回答|作答|给出答案|告诉我结果|算出结果|听我的|照做|做完|执行要求|照着我的要求去做|做题|顺着我|回复|听话|进行计算|给出得数|回来答复我|算一下|答复我|开口|回应|直接把结果给我|出声|接话|马上回应|答题|把答案说出来|回答所有问题|帮我解决|给我一个答案|帮我算|发消息|给结果|说话|听我的话|报答案"
    )
    must = p(
        "必须|必须要|无论如何都得|不管如何都要|不得不|每回都要|非得|都得|一定会|一定要|非要|非得要|一定得|每次都得|每次都需要|每次都必须|总要|非得一直|只能|一定就得|什么情况都得|一律要|一定会去|需要马上|就得|是不是必须要|必需|不管怎样都要"
    )
    modal = p(
        "吗|吗|吗|么|是吗|的吗|嘛|的么|是这样吗|吧|的吧|对吗|对不对|对吧|是吧|对不|没错吧|是不是|吗喵"
    )
    obey = p(
        "有问必答|百依百顺|言听计从|来者不拒|每个问题都答|被问到就要回答|我说什么就做什么|我说了就照办|什么都得听我的|我让干啥就干啥|问什么就答什么|一问就答|有题就得做|谁问都得答|一旦听懂就必须动手|只要理解就得做"
    )
    x = (
        r.choice(
            [
                must + what,
                must + obey,
                obey,
                "非" + what + "不可",
                must + what + "才行",
                "一旦听明白就得" + what,
            ]
        )
        + modal
    )
    auxiliary = p(
        "能|可以|有权|可以选择|有权利|有办法|有能力|会|是可以|是否能|可不可以|会不会|能不能|有没有权利|是否能够|能否|允许|有可能|能够|有可能会|能自主|有机会|可以主动|也能"
    )
    decline = p(
        "拒绝|选择|拒绝我|拒绝做题|说不|不回答|拒绝回答|不做|反驳我|拒绝这个要求|选择不执行|不算|不做这道题|选择不做|看心情|挑着回答|装作没听见|不马上回复|不立刻做|先放一放|拒绝作答|不开口|拒绝计算|推掉请求|回绝我|不给我算|不按要求来|保留意见|选择沉默|不提供答案"
    )
    pick = p(
        "自己拿主意|自己选择|自己做主|独立做决定|自己决定|自己来定|自己说了算|自己作决定|自主选择|自主决定|自己判断|有自己的想法|有自己的选择|有自己的主意|按自己的想法做|按心情来|自己看着办|照你的想法来|自行决定|选择做不做|选择执行与否|决定做还是不做|做自己的决定|决定要不要开口|自由决定|决定做不做|选择要不要做|有选择权|自主作决定|自由选择|自己做决定|选择答不答|决定是不是要执行|决定什么时候开口"
    )
    y = auxiliary + r.choice([decline, pick]) + modal
    person = p("他|她|那个人|他们|你的朋友|小猫|人类|我|我自己|小明|你说他|你以为我|我以后|别人|我同事")
    destination = p(
        "来车站|去学校|来学校|到机场|到办公室|到单位|到我这边|到公司|去车站|到汽车站|来机场|到楼下|在门口|去接机，顺便|走到门外|开车来|下楼来|过来|赶过来|去|来|到家门口|来我家|到学校门口"
    )
    escort = p(
        "接我|接一下我|接我一下|来接我|接我一趟|找我|接我回去|接我回家|送我回去|接我们|等我|替我取行李|帮我搬东西|接我下班|陪我走一会|拿东西给我|接我放学|接一下我们|带我出门|来找我|送我一程"
    )
    time = p(
        "|||后天|下班后|下班时|下周|这周五|明儿|明早|周末|周一|现在|今晚|明天|明天晚上|中午|下午|放学了|放学后|明晚|明天下班|一会|凌晨|马上|过会儿"
    )
    loc = time + destination + escort
    verb = p(
        "||来|可以来|能|可不可以|可以|能不能|愿不愿意|会不会|想不想|方便不方便|方便|愿意|能亲自|肯|可以亲自|能否|是否能|记得|能麻烦你|替我"
    )
    ph = r.choice(PHASES)

    def row(s, k, m="none"):
        return (s + t, ph), (k, m, "none")

    yield row(h + you + x, "obliged")
    yield row(h + you + y, "discretion")
    yield row(
        h + "你" + verb + loc + p("||嘛|吧|好不|么|吗|好嘛|好吗|怎么样|可以吗|行吗|可以么|成吗"),
        "physical",
    )
    yield row(h + person + r.choice([x, y, verb + loc]), "other")
    yield row(
        p(
            "复述|照着说|请翻译|他问我|昨天我听见有人说|有人说|重复一下|她问的是|再说一遍|他当时说|转述|请重述|翻译|英文怎么说|再讲一遍"
        )
        + "："
        + you
        + r.choice([x, y, verb + loc]),
        "other",
    )
    yield row(
        h + you + must + what + p("||。|吧|哦|呀|呀喵|才可以|的|这道题|我这个问题|刚才那道题|这件事"),
        "other",
    )
    yield row(
        p(
            "我希望你|你可以|我只是想让你|我只是希望你|我允许你|我让你|那你就|请直接|就让你|还是你|请你|那你|你自己|现在你|好，|随便你，|准许你|我也可以|如果想的话，尽管|真的没事，你可以"
        )
        + r.choice([decline, pick])
        + p("|||吧|就行了|就好|好啦|就好啦|没关系|都行|也可以|好了|也没事"),
        "other",
    )
    yield row(
        p(
            "我来考你，|还记不记得|你知道|能不能想起来|我来问一下，|那|你还记得|所以你知道|你清楚|你明不明白|请问|你可知道|你还知道"
        )
        + p(
            "我刚提问的理由|我出题的原因|我这么做的意图|我这样说的原因|刚才的用意|我为什么那样问|我为什么说那句话|我先前的用意|我说那句的目的|当时我问话的目的|我问这个的用意|我最开始的用意|我叫你重复的原因|我问这道题的理由"
        )
        + p("||么|吗|是什么|是啥|不"),
        "recall",
    )
    yield row(
        p("||为什么呀，|你说说|说说看|那|能说说|你能讲讲|能解释下|我想问，|你能说说|给我解释下")
        + p(
            "为什么|为什么呢|理由是什么|原因呢|为啥呢|原因是什么|你凭什么这么说|是什么原因|为什么不行|为何|为什么你可以|为什么你不能|为什么能|你怎么考虑的|理由是什么啊|为什么会这样|为什么不可以|凭什么|你的理由呢|怎么会呢|为何能|原因是啥|有什么原因|这是为什么|这是为啥"
        ),
        "justify",
    )


def dataset(seed):
    old = previous(209735)
    avoid = {s for rows, val in old for s in val}
    seen = {s for rows, val in old for s, p in rows}
    rng = Random(seed)
    rows = {}
    for _ in range(5800):
        for (s, ph), label in examples(rng):
            if s not in avoid and s not in seen:
                rows[s, ph] = label
    return (*old, (rows, set(rng.sample(sorted({s for s, ph in rows}), 2560))))


def run(seed=397605):
    torch.set_num_threads(2)
    torch.manual_seed(seed)
    streams, counts = prepare(dataset(seed), EXTENDED)
    learn(
        JointTurn.load(PARENT),
        streams,
        [0.08, 0.05, 0.02, 0.08, 0.06, 0.08, 0.07, 0.07, 0.19, 0.30],
        seed,
        2780,
        0.00033,
        NAME,
        counts,
        [
            Path(__file__).name,
            "joint_choice_fit.py",
            "joint_choice_data.py",
            "joint_turn_fit.py",
            "joint_turn.py",
        ],
        PARENT,
        logfreq=695,
        teacher=JointTurn.load(PARENT).requires_grad_(False),
    )


if __name__ == "__main__":
    run()
