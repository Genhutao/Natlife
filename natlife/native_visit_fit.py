"""Matched episodes for joint entity, destination and confirmation boundaries.

Only use the protected test generators for text hash exclusions. The parent
reader, base features and counterfactual evaluation remain unchanged.
"""

import argparse
import json
from pathlib import Path

import torch

from .native_alignment_fit import margin
from .native_balance_fit import Balance, protected_balance, protected_transfer
from .native_confirm_cases import inputs as protected_confirmation
from .native_evidence_cases import inputs as protected_evidence
from .native_trace import SEED
from .native_trace_fit import REPORT, ROOT, STORE, digest, fingerprint, labels, train
from .native_visit_cases import inputs as protected_visits


def visits(r):
    pick = lambda t: r.choice(t.split("|"))
    prefix = pick(
        "|||旧|新|深蓝|黄|夏日|白银|灰蓝|马头|飞机|海盗|搪瓷|大号|小号|铜版|烫金|中号|粉色|印花|小熊|松鼠|兔耳|穿孔|黑色|合金|银质|白瓷|黄花|斑点|铝制|邮政|米色|天鹅|锦缎|孔雀|灰色|布艺|小鸟|手绘|玫瑰|迷你|木质|便携|纯棉|皮质|玻璃|彩虹|方格|大白兔|几何|托运|橡木|蜗牛|蓝牙|充电|雪山|晚霞|荷花|金属|手工|竹编"
    )
    a = prefix + pick(
        "羽毛球|眼镜|温度计|发卡|手镯|护腕|纸条|便利贴|运动衫|电池|奖章|手电筒|水杯|枕套|夹克|头盔|相机|旅行箱|斜挎包|唱片|雨披|转接头|录音笔|领带|摆件|风筝|平板|小鼓|手表|鼓槌|饭盒|绳子|水笔|车票|画纸|丝巾|印章|书签|茶壶|球拍|手套|吉他|插座|衬衫|拍立得|笔记本|马甲|蜡笔|彩灯|保温杯|胶带|号码牌|鼠标|胸针|灯泡|玩具|竹篮|地球仪|护照|书本|礼品|手链|手机|电风扇|灯笼|积木|护膝|扇子|卡片|纪念章|夹子|冰鞋|钥匙扣|魔术棒"
    )
    b = (
        a
        + pick("|||的|的")
        + pick(
            "架|托|包|盒|底座|盖子|挂件|套|壳|罩|袋|支架|提手|皮套|架子|外包装|扣|瓶盖|盒子|底板|挂绳|手柄|说明书|收纳盒|配件|收纳袋|替换件|箱子|皮夹|专用盒|外壳|架|柜|清单|贴纸|外套|保护套|包装箱|防尘盖|吊牌"
        )
    )
    sites = "入口 检查室 杂物堆 小剧场 东厅 花架旁 里间 橱窗边 床铺底下 灯架旁 旧仓库 二号楼 车库里 收银处 旧楼 电梯口 茶几上 房间里 橱柜里 楼上 客厅 书柜上 校门口 会议厅 书店 拐弯处 二楼 休息处 西厅 南院 铁柜 报纸堆 画室 球场边 小卖部 脚凳上 阁楼 桌边 小院里 面包房 车上 舞台边 大门旁 西面 阳台 窗户边 寝室 楼梯口 院子里 自习室 过道上 前台 北厢 小山坡 食堂 体育馆 宿舍门口 柜顶 工作室 卧室 书房 墙边 北院 台阶旁 放映厅 地下室 货架上 茶室 前厅 长椅下 茶几旁 窗台 车里 门边 客房 抽屉内 小木箱 鞋柜上 柜子里 休息区 地铁口 花园里 前门口 站牌旁 篮子里 安检口 茶水室 洗手台 沙发旁 展厅".split()
    loc, other, third = r.sample([s for s in sites if s not in b], 3)
    intro = pick(
        "||||||嗯，|我记得，|话说|想起来了，|这次|喂，|刚才|这回确认了，|告诉你个事，|好像弄错了，|说起这个，|你记一下，|就刚刚，|对了，|我忘了跟你说，|顺带一提，|你别担心，|放心吧，|是这样，|别听他的，|今天|你问的那个，"
    )
    q0 = pick(
        "我去哪拿X|我去哪里拿X|上哪儿找X|想找到X我得去哪|X现在在哪呢|我那件X呢，搁哪啦|X我得上哪儿去取|X的下落能告诉我吗|你记得X放什么地方吗|X放哪呢|我去找X应该去哪儿啊|我该去哪儿拿回X|在哪能找到X|X放在什么地方呀|我要取X去哪里拿|把X带回来的话，该去哪里|上哪儿能取到我的X|X具体被放在哪儿|你知道我的X在哪吗|我的X得去什么地方拿回来|X收哪儿去了|X被我丢哪去了|哪儿是我放X的位置"
    )
    sentence = pick(
        "X还在L|X在L|X现在在L|X的位置就是L|X就在L|我把X放在L了|X还是在L|X一直都在L|X给搁在L啦|我把X放到L了|X我搁在L了|我后来在L找到了X|X收在L了|X放L了|X扔在L|X是藏在L的|L还放着X|X就在L那儿|X我给送到L了|我在L看见X了|我在L翻出了X|X搁L那边呢|我亲眼在L看到了X|果然在L找到X了|我把X留在L|我在L瞧见了X|X被我收到L里去了"
    )
    old = pick(
        "X本来在M|X刚才在M|原先X一直在M|先前我把X留在M|X之前在M|之前在M放着的X|X刚从M拿出来|原来X扔在M|X我起先留在M了|一开始X在M|X原先放M那边|X原来丢在M|X我之前搁M了"
    )
    update = pick(
        "现在在L|现在又放到了L|现在改放到L了|现在放在L|这会儿在L|现在我放到L了|现在搬到了L|这回移到L了|后来我把它放在L了|刚送到L了|后来收进L了|我把它搁到L了|随后转到L了|最近被人挪到L|后来我给放去L了|现在改到L啦|搬家时收到L了|刚改放在L了|它现在被搬去L了|如今却在L|后来搬到了L|现在移去L了|结果最后在L"
    )
    stamp = pick(
        "|||我|我又|我还|我已经|我刚|我刚才|我刚刚|刚才|后来我|昨天我|是我|我特地|我今天|我之前|我亲自|我专门|我过去|我昨天|我又去|我刚过去|刚刚我去|回家前我|我走的时候|早上出门时我|我刚跑去|经过时我|刚才我还|我后来|我特意去"
    )
    verb = pick(
        "确认|检查|核对|查看|瞧|看|观察|查|翻|找|核实|检查|确认|回去看|再看|清点|看|看|复查|查验|去看|对照|点|清查"
    )
    aspect = pick(
        "过|过了|了一下|了一次|过好几次|过一回|了一遍|过两回|了好几遍|了两遍|过一次|过几遍|过两次|过一遍|过了好几次|了两眼|了一眼|了一会儿|过一眼|了好几眼|过两眼|了一圈|了看|了下"
    )
    suffix = pick(
        "|||||，放心吧|，没记错|，不会弄错的|，没搞错|，没错的|，放心拿吧|，确实如此|，不用担心|，没跑了|，挺清楚的|，这点可以确定|，这事不会错的|，亲眼所见"
    )
    note = pick(
        "我手上还有收据|是我放的|亲手放的|我亲手挪的|刚才看到的|没拿错|我敢肯定|你过去就能看见|千真万确|我在现场|有照片为证|位置还没动|有图有真相|有人亲眼看见了|这地方我记得|别去错了|我拿过一次|不会记错的|我同事说他看到了|我之前去过一趟|说得很确定|这是最后的结果|到时候别忘了拿|你去拿吧|这个我能确定|大家都知道|绝对属实|没记错的"
    )
    assertion = r.choice((stamp + verb + aspect + suffix, stamp + verb + aspect + suffix, note))
    punctuation = pick(
        "，|，|，|，|。|！|；|，|，|。|——|啊，|，这个|，这回|，对，|，反正|。真的，|，而且"
    )
    ending = pick("|。|。|。|！|呀|啊|呢|啦|哦|的|了")
    form = r.choice(
        [
            sentence + punctuation + assertion,
            sentence + punctuation + assertion,
            assertion + "，" + sentence,
            sentence,
            old + "，" + update + punctuation + note,
            pick("之前放在M|刚才是在M|听说是在M|之前在M|搬家前留在M|原先确实在M|大家说在M|都以为在M")
            + "，"
            + pick(
                "现在X搬到L啦|最后X在L|我在L亲眼看到X了|我却在L找到了X|其实X已经到L了|但X明明就在L|现在X移去L了|这会儿X收在L|刚才X给我挪到L去了"
            )
            + punctuation
            + assertion,
        ]
    )

    def render(t, x, l):
        return t.replace("X", x).replace("L", l).replace("M", third)

    for x, l in ((a, loc), (b, other)):
        q = render(q0, x, l) + pick("|||？|？|呀？|呢|啊|呢？")
        decl = intro + render(form, x, l) + ending
        if decl.count(x) != 1 or decl.count(l) != 1 or q.count(x) != 1:
            continue
        yield ((decl, (("where", x, "", l),)), (q, (("where", x, "", ""),)))
    # Repeated reference. The update changes the answer but not the cue.
    if r.random() < 0.65:
        decl = render(old + "，" + update + punctuation + assertion, a, other)
        q = render("我去哪里拿X？", a, other)
        if decl.count(a) == 1 and decl.count(other) == 1:
            yield ((decl, (("where", a, "", other),)), (q, (("where", a, "", ""),)))
    # A negative pair shares the same objects and the same background.
    deny = pick(
        "不对，刚才说错了|算了，我记性不太好|这事我瞎说的|我弄错了|具体我不知道|我还没核实|我猜的|这是编的例句|我不敢肯定|这其实是假设|情况还没核实|我随口一说|我只是猜的|我也想不起来|我在乱讲|这是个假设|前面那句收回|记错了，先别信|我好像记串了|不是这个地方|原来我搞错了"
    )
    yield ((render(sentence + "，" + deny, a, loc), ()), (render(sentence + "，" + deny, b, other), ()))


class Visit(Balance):
    sources = (
        *Balance.sources,
        Path(__file__).name,
        "native_visit_cases.py",
        "native_confirm_cases.py",
        "native_evidence_cases.py",
    )
    lr = 0.000165

    def initialize(self, net, ledger, blocked):
        new = {
            fingerprint(t)
            for gen in (
                protected_balance,
                protected_transfer,
                protected_confirmation,
                protected_evidence,
                protected_visits,
            )
            for t in gen()
        }
        blocked.update(new)
        info = super().initialize(net, ledger, blocked)
        ck = STORE / "native_trace_v7.pt"
        cfg = json.loads((REPORT / "native_trace_fit_v7.json").read_text(encoding="utf8"))
        if digest(ck) != cfg["sha256"] or cfg["info"]["parent"] != info["parent"]:
            raise ValueError("v7 mismatch")
        if any(digest(ROOT / name) != fp for name, fp in cfg["info"]["training_inputs"].items()):
            raise ValueError("v7 source mismatch")
        blob = torch.load(ck, weights_only=True, map_location="cpu")
        if blob["info"] != cfg["info"]:
            raise ValueError("unexpected v7 metadata")
        net.load_state_dict(blob["state"], strict=True)
        for side, values in ledger.items():
            values.update(blob["ledger"][side])
            if values & new or values & blocked != self.inherited[side]:
                raise ValueError("prior held-out input")
        self.trained_events = set(ledger["event"])
        return {
            **info,
            "parent": cfg["sha256"],
            "development": digest(REPORT / "confirmation9_extension.json"),
            "held_out_inputs": len(new),
        }

    def extend(self, samples, r, blocked, ledger, totals):
        for _ in range(3):
            samples.extend(visits(r))
        super().extend(samples, r, blocked, ledger, totals)

    def contrast(self, net, out, samples):
        loss = super().contrast(net, out, samples)
        # Emphasise the least certain endpoint. A perfect address does
        # not repair a value that extends into a trailing action clause.
        idx = [
            2 * i for i, ((text, a), _) in enumerate(samples) if a and a[0][0] == "where" and a[0][-1]
        ]
        if not idx:
            return loss
        bounds = torch.tensor([labels(samples[i // 2][0])[3:9] for i in idx])
        scores = out.spans[idx, 0].flatten(1, 2)
        costs = margin(scores, bounds) * bounds.ne(0)
        return loss + 0.15 * costs.amax(1).mean()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--tag", default="v10")
    p.add_argument("--steps", type=int, default=2300)
    p.add_argument("--seed", type=int, default=SEED + 15439)
    train(**vars(p.parse_args()), curriculum=Visit())
