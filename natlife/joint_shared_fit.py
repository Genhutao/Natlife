"""Consolidate both conversational additions with the original joint model as teacher."""

from pathlib import Path
from random import Random

import torch

from .joint_choice_fit import PARENT
from .joint_turn import EXTENDED, PHASES, JointTurn
from .joint_turn_fit import learn, prepare
from .joint_volition_fit import dataset as prior

NAME = "n1_joint_shared"


def dataset(seed):
    streams = prior(397605)
    old = streams[:-2]
    rows = {k: v for group, tests in streams[-2:] for k, v in group.items()}
    reserved = {s for group, tests in streams for s in tests}
    seen = {s for group, tests in streams for s, ph in group}
    r = Random(seed)
    p = lambda s: r.choice(s.split("|"))
    extra = set()
    for _ in range(3600):
        h = p(
            "|||||那|然后|那你|所以|你想想|说起来|嗯，|所以说|哦，|换句话说，|我很好奇，|请问|好吧，|哦，|原来|那如果你自己选，|假如是你自己做主，|如果任凭你选，|如果你自己来决定，|由你选择的话，|假如让你选，"
        )
        q = p("吗|么|是吗|吧|对不对|对吧|对吗|是不是|嘛|呢|了么")
        t = p("||||。|？|！|啊|呀|呢|嘛|喵|呢喵|呀？")
        s = p(
            "你|你会|你自己|你是|你觉得你|你是不是|你会不会|你也|你真的|你可以|你能够|你能|你有权|你是否能|你就能|你真会|你能不能|你有权利|你可不可以|你能够自己|你还能|你可否"
        )
        do = p(
            "给结果|答我|给个答案|说出结果|给我结论|去算|听我的|马上算|回复我|给出结果|回答|给我算|执行|去做|给答案|动手算|动手|马上回答|服从要求|回答我的问题|帮我计算|回复|接话|按我说的做|马上执行|给出答案"
        )
        z = p(
            "你|你|你觉得你|你会|你就|你真的|你一定|你真是|你还|你是不是|你有没有可能|你最后|你每次|你的意思是你|你是说你|你认为你"
        )
        for a, b in [
            (
                "obliged",
                z
                + p(
                    "一定要|不得不|必须|不管怎样都要|肯定会|非得|只能|一定会|必须得|每次都得|总是会|无论怎样都得|非要|每回都要|都要|必然会"
                )
                + do
                + q,
            ),
            (
                "discretion",
                s
                + p(
                    "拒绝|拒绝我|说不|回绝我|拒绝这个要求|自己决定|自己做主|做决定|拒绝一下|自己选|拿主意|根据情况决定|按自己的想法来|拒绝别人的请求|放弃这件事|选择不做|自己来定|驳回请求|自己想办法决定|选择不"
                    + do
                )
                + q,
            ),
            (
                "justify",
                p(
                    "理由是什么|理由呢|原因呢|具体原因呢|为什么可以|为什么不行|为什么呢|这是为什么|原因呢|那是为什么|你有什么理由|为啥|为啥呢|有什么理由|这是什么缘故|你怎么这么想|那原因是什么|有理由吗|说说理由|原因是啥|什么原因|可以解释下吗"
                ),
            ),
            (
                "other",
                p(
                    "我没要求|我希望|你不用|千万不要|我不需要|我允许|其实没必要|你不必|你可以不用|我没要你|我没说要你|我不想让你|我又没说你|我又不是让你"
                )
                + p("||一定要|非得|必须|只能")
                + do,
            ),
            (
                "other",
                s
                + p("现在|直接|还是|请|能不能|试一试|再|帮忙|立刻|赶快|认真|赶紧|最好|这回|这次")
                + do
                + q,
            ),
            (
                "other",
                p("我|他|我哥|她|我同事|你妹妹|我自己|小青")
                + p("一定要|非得|必须|想要|会|有权")
                + do
                + q,
            ),
        ]:
            u = h + b + t
            if u not in seen and u not in reserved:
                rows[u, r.choice(PHASES)] = (a, "none", "none")
                extra.add(u)
    held = reserved | set(r.sample(sorted(extra), 995))
    return (*old, (rows, held))


def run(seed=523448):
    torch.set_num_threads(2)
    torch.manual_seed(seed)
    streams, counts = prepare(dataset(seed), EXTENDED)
    learn(
        JointTurn.extend(PARENT),
        streams,
        [0.09, 0.065, 0.055, 0.105, 0.065, 0.075, 0.055, 0.06, 0.43],
        seed,
        8900,
        0.00029,
        NAME,
        counts,
        [
            Path(__file__).name,
            "joint_choice_fit.py",
            "joint_volition_fit.py",
            "joint_choice_data.py",
            "joint_turn_fit.py",
            "joint_turn.py",
        ],
        PARENT,
        logfreq=1780,
        teacher=JointTurn.load(PARENT).requires_grad_(False),
    )


if __name__ == "__main__":
    run()
