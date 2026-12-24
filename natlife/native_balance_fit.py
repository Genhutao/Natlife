"""Target absent evidence, near names and corrections in the cue encoder.

The same entities and syntactic frames occur on both sides. Each pair
is independently labeled before any weight update. These are training
generators only and have no access to the later memory runtime.
"""

import argparse

import torch

from .native_alignment_data import curriculum
from .native_alignment_fit import Alignment
from .native_alignment_probe import inputs as protected_transfer
from .native_balance_cases import inputs as protected_balance
from .native_boundary_data import extras
from .native_clause_data import curriculum as clauses
from .native_discourse_data import contrastive
from .native_trace import SEED
from .native_trace_fit import fingerprint, train


def situations(r):
    p = lambda s: r.choice(s.split("|"))
    head = p(
        "|||||||嗯，|说起来，|喂，|我想起来了，|告诉你个事，|对了，|话说回来，|对了啊，|你先听我讲，|等下，|记得吗，|其实|说到这个，|说起来啊，|啊，"
    )
    root = p(
        "手账|冰刀|小鼓|旧书|彩笔|饭盒|灯泡|茶杯|车钥匙|名牌|拐杖|扑克牌|计算器|玩偶|冲浪板|草帽|听筒|眼镜|小茶壶|饼干|电池|手风琴|公章|名片|钢笔|吉他|相机|鼠标|卷尺|剪刀|棋子|花瓶|插头|画笔|保温瓶|钢琴|小提琴|木梳|信纸|图钉|乐谱|圆珠笔|头盔|护照|日历|颜料|口琴|吹风机|遥控器|螺丝|蓝牙耳机|白瓷碗|马克杯|球拍|合照|礼物|铜镜|烟斗|徽章|长靴|雨衣|文件|明信片|便当|笔记本"
    )
    adjective = p(
        "||绿色|蓝色|橙色|白色|红色|黄|黑|红|皮质|木头|方形|圆形|小|风铃|枫叶|樱花|枫木|长柄|红枫|银色|玉石|象牙色|金色|白瓷|旧|方头|丝绒|印花|黑白|小号|大号|短柄|透明"
    )
    a = adjective + root
    b = a + p(
        "盖|套|袋|包|架|盒|头|壳|筒|挂件|配件|底座|扣|托|柜|模型|箱|夹|照片|收纳袋|外包装|包装盒|替换芯|说明书|零件|支架|收藏册|套子|标签|手柄|卡|清单|封面"
    )
    place = p(
        "储藏室|客厅|厨房|楼下|书架|办公室|南门|台灯旁|门廊|书房|南窗|大堂|工坊|琴房|茶室|码头|一楼|车库|画室|天台|教室|角落|茶几|床头|枕头边|小抽屉|饭厅|宿舍|柜台|阳台|右边|鞋柜|门厅|浴室|仓库|前台|小院|书桌|四楼|前厅|石台边|露台|展厅|工棚|碗柜"
    )
    other = p(
        "西院|礼堂|会议室|柜顶|后门|水池边|大厅|小屋|院里|铁柜|花房|大衣柜|干燥箱|东楼|暗格|长椅旁|工具车|西厅|壁橱|餐桌下|橱窗|台阶上"
    )

    def sentence(f):
        return head + f.replace("X", a).replace("Y", b).replace("L", place).replace("M", other)

    def pair(x, y, u, v):
        return ((sentence(x), (("where", u, "", v),)), (sentence(y), (("where", u, "", ""),)))

    for key, item, dest, loc in [(a, "X", "L", place), (b, "Y", "M", other)]:
        decl = p(
            "我已经把X放到L了|我把X放在L啦|这会儿X就在L|X，搁L那边了|X在L，刚看见的|L那儿能找到X|X落在L没拿|后来我在L找到了X|现在X就放L|我把X移到了L|刚翻了翻，X在L|X让我收进L了|我刚才把X留在L了|X拿去L了|我把X送到了L|我刚确认过，X在L|好像是M，找了半天发现X其实在L|我本来猜X在M，核对完才发现是L|没照你说的放，X还在L|大家都说X在M，但我在L才找到它"
        )
        if item == "Y":
            decl = decl.replace("X", "Y").replace("M", "@").replace("L", "M").replace("@", "L")
        query = p(
            "想找X去哪儿|X是塞哪了|上次X归到哪里去了|想拿走X得去什么地方呀|告诉我去哪找X|X最后在哪个位置|X现在在哪儿呢|去哪里拿X啊|那件X呢，得上哪拿|要找X，去哪翻|我说的X，搁哪了|当时我把X送去了哪里|X现在收在哪里呢|X的位置还记得么|我得去哪里找X|你知道X究竟在哪儿吗|上次提过的X放哪儿了|X那东西是在哪放着来着|我到哪拿X才行"
        ).replace("X", item)
        yield pair(
            decl + p("||。|。|啊|啦|，你记一下|，别跑错地方|，现在记清了"),
            query + p("||？|？|啊|呀|来着|呢"),
            key,
            loc,
        )
    modifier = p(
        "我猜|估计|也许|八成|说不定|我瞎猜啊，|兴许|大概|搞不好|会不会|我猜测|没准|好像|可能|我怀疑|应该|我不确定，|我感觉|或许|貌似|也可能"
    )
    hedge = p(
        "吧|呢|，不一定|，我猜的|，我还没去找|，没检查|，只是猜想|啊，我不敢肯定|，都是猜测|，我也说不准|，我没有亲眼见到|，没证实过|，先别当真|，我乱猜的|，我还得确认|，我瞎说的|，我也没谱|，还没确认过|，谁知道呢"
    )
    request = p(
        "帮我|请|有空|你能不能|麻烦你|劳驾|明天|下次|请你|记得|记着|拜托|一会儿|明早|过一会|要不|待会儿|不妨|回头|下班前|晚些时候|待会麻烦你|明天下午帮我|明天记得|你能|你可以|我想请你|下回麻烦你"
    )
    instruction = p(
        "把X放到L|把X放在L|给我把X送到L|把X送往L|把X留在L|带着X去L|把X拿到L|把X搁到L|把X送去L|把X挪到L|去L拿X|把X收进L|把X移到L|把X带去L"
    )
    claim = p(
        "我把X放在L了|X就搁在L|我把X收在L|X被我送到L了|我刚把X挪到L|我在L找到X|X现在在L|X让我丢在L了"
    )
    neg = [
        p(
            "X"
            + modifier
            + "在L|X"
            + modifier
            + "放在L|"
            + modifier
            + "X在L|"
            + modifier
            + "我把X留在L了|"
            + modifier
            + "X被放到L"
        )
        + hedge,
        request
        + instruction
        + p(
            "|||。|哦|啊|吧|好吗|行吗|成吗|，可以不|，听到了吗|，行不|，行么|，劳驾了|，可以吗|，拜托了|，行不行啊|，能做到吗"
        ),
        p(
            "告诉我这句话的意思：|念一下这句：|我举个例子：|以下是剧本：|把这句翻译一下：|我在写一篇小说，里面有句|课文写着|今天的例句是|假如我对你说|如果别人跟你说|这段台词是|练习用的句子是|这篇文章里的例子是|朗读下面这句话："
        )
        + p("“|‘|「|『|")
        + claim
        + p("”|’|」|』||。|，你怎么看"),
        claim
        + p(
            "。开玩笑的。|，这事没发生过|——举个例子而已|，这是编的|，我只是演示一下怎么说|，当然是骗你的|……才怪！|，我瞎编的|，前面这句别当真|，完全是个假设|？我没这么说|，这话是错的|？我可没这么说过"
        ),
        p(
            "我没说过|我不记得有说过|从没说过|难道我说过|我可不曾说过|我压根没说|没人说过|我根本没说过|我可没说"
        )
        + claim
        + p("||啊|吧|呢|。|！|？"),
        p("你说“|听说过这句吗，‘|讨论一下「|分析一下这句：|假如“|我想问问“|别把这句‘")
        + claim
        + p("”的含义|’当成事实|”是啥意思|」这句话|”会怎样呢|’怎么翻译|”能不能润色一下"),
    ]
    for j in range(0, len(neg), 2):
        yield ((sentence(neg[j]), ()), (sentence(neg[j + 1]), ()))


class Balance(Alignment):
    sources = (
        *Alignment.sources,
        "native_balance_fit.py",
        "native_balance_cases.py",
        "native_alignment_probe.py",
    )
    lr = 0.00022

    def initialize(self, net, ledger, blocked):
        blocked.update(fingerprint(t) for t in (*protected_transfer(), *protected_balance()))
        return super().initialize(net, ledger, blocked)

    def extend(self, samples, r, blocked, ledger, totals):
        samples.extend(r.sample(list(extras(r)), 5))
        samples.extend(r.sample(clauses(r), 6))
        samples.extend(r.sample(contrastive(r), 8))
        samples.extend(curriculum(r))
        samples.extend(situations(r))
        samples[:] = self.filter_pairs(samples, blocked, ledger, totals)

    def contrast(self, net, out, samples):
        # Penalize an unintended association to a neighbouring object or
        # an unintended write. All marks come from the generated course.
        loss = super().contrast(net, out, samples)
        pairs = [
            (2 * i, a[0][:3])
            for i, ((_, a), (_, b)) in enumerate(samples)
            if a and b and a[0][:3] == b[0][:3]
        ]
        if not pairs:
            return loss
        i = torch.tensor([i for i, k in pairs])
        a = out.cue[i, 0]
        b = out.cue[i + 1, 0]
        sim = b @ a.T
        same = torch.tensor([[i == j for _, j in pairs] for _, i in pairs])
        positives = (0.96 - sim[same]).relu().square().mean()
        negatives = (sim.masked_fill(same, -1.0).max(dim=1).values - 0.48).relu().square().mean()
        return loss + positives + 2.2 * negatives


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--tag", default="v7")
    p.add_argument("--steps", type=int, default=3600)
    p.add_argument("--seed", type=int, default=SEED + 9814)
    train(**vars(p.parse_args()), curriculum=Balance())
