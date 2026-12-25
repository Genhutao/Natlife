"""Perturb lexical identity, attachment, clause order and sentence boundaries.

The extra lessons label arguments of one dated proposition per utterance.
They never access the model's failure transcripts or an evaluation answer.
"""

import argparse
from collections import Counter
from hashlib import sha256
from random import Random

import torch
from torch.nn.utils import clip_grad_norm_

from .native_pattern_data import (
    ASK,
    ITEMS,
    KINDS,
    OPTIONS,
    POOL,
    POS,
    SPEAKERS,
    build,
    choose,
    excluded,
    sample,
)
from .native_pattern_fit import SOURCES, loss_fn
from .native_pattern_runtime import components
from .native_phase import PhaseTrace
from .native_trace import CAP, batch
from .native_trace_fit import (
    REPORT,
    ROOT,
    STORE,
    base,
    digest,
    fingerprint,
    write_report,
)

NAME_CHARS = "枫杉月乐安湘霜一日五鸣方小辞诗远月南好数山巧冬夏白帆纪声景时灵麦乐想西星晨初行笑河苏木清慕越七柚青雨沐杨川朵依漫然柔安静禾渔文林光章若昕田敏曦李茶夏风悦盈甜森"
PREFIX = "||说起来，|对了，|你还记得吧，|还有一条，|再补一句，|说到上回那件事，|说件小事。|刚想起来，|上次我跟你讲到哪了？|当时是这样的。|我想再确认一下。"
FILL = "||那天|顺便提一下，|说来也奇怪，|挺有意思的，|反正|有件事，|我印象特别深。|我看了一下记录。|你听我说，|换句话说，"
WEAK = (
    "感觉更烦躁了/越做越郁闷/反而增加了压力/一点都不解压/只会让心情更糟/越想越烦/使人焦虑",
    "没有什么味道/不太想吃/味道一般/吃腻了/吃了就不想再来/实在不合口味/吃了一半就放下了",
    "很吃力/太消耗体力了/累得不行/要歇上一阵/很费劲/做完得缓好一会儿/消耗太大/没什么力气做完",
    "根本没看到/到处找了却找不到/没有找到/空跑了一趟/一无所获/没拿到/没找着/连影子都没见",
    "打断了我/却只顾着自己说/没耐心听/老是插话/一句都不让我讲/不想听我说完/不停插嘴/还没等我说完就抢着说",
)
STRONG = (
    "能让人静下来/让心情好了不少/帮助舒缓了压力/让人松了口气/有用，能消解烦恼/过后就不太烦了/是解压的好办法/让人感觉轻松愉快",
    "吃多少都不腻/才对胃口/味道更好/是最想加一份的/值得再吃一回/更好吃/吃了还想要/吃着很可口",
    "挺省力的/几乎不消耗体力/不怎么费劲/一点也不累/轻松多了/做完气都不喘/没花多少力气/没怎么累",
    "才找着/找回/翻出/取回/拿到/顺利领到/终于找到/重新拿到了/寻回",
    "听我讲完了/一直在认真倾听/听到最后都没有打断我/没有打断我/安静地听我说了半天/耐心听我讲完/愿意让我慢慢说/让我说完了整件事/听我讲到了最后",
)
TAILS = (
    "缓解压力/松一口气/让自己放松下来/解解压/调节心情/摆脱烦恼/让心情变好",
    "愿意再吃一份/觉得合胃口/想吃/喜欢/吃着比较满意/会想再点",
    "节省力气/不用耗费太大体力/不觉得累/不太费劲/轻轻松松做完/省点体力",
)
QUESTIONS = (
    "有什么办法能让P不那么紧张|对P而言，哪项活动能V|想帮PV，该选什么|做什么事有助于PV|P靠什么V|哪种活动对PV有帮助|P的减压方式是什么|P压力大的时候，做什么比较好",
    "P喜欢哪道吃的|什么食物是PV的|下次带什么吃的给P比较好|如果再点一份，P会选哪样|P对哪种食物评价高|P说过爱吃啥|打算请P吃点东西，选哪样好|P对什么东西比较有食欲",
    "P选哪件事才会比较省力|干什么P不会喊累|给P安排点不费力的活动，挑哪一种|P的体力更适合做什么|什么事情对P来说不太耗体力|哪样对P而言比较省劲|哪项活动对P来说不费力气",
    "P是从哪个地方拿到X的|P从什么地方取回了X|X是在哪被P找到的|P去哪里能找回X|P最后是到哪儿寻回X的|P去过什么地方拿X|P拿到X的地点是什么|X是P在什么地方翻出来的",
    "想好好跟人说件事，去找谁好|谁听我说完了再开口|谁是比较有耐心的听众|我想找个人听我诉苦，找谁|如果我想不受打扰地把话说完，该找谁|我讲话的时候谁没打断我|我倾诉的时候谁听得认真|哪位肯一直听下去",
)
MISLEADING = "今天大家都没说话。|把X放进抽屉里，我们就散了。|后来把X放在门口，没再碰了。|明天再说吧，今天都不试了。|等以后有机会再聊。|X已经放好了，剩下的明天再试。|只打了个招呼就各自回去了。|先把X收好，改日再试试。|桌子上搁着X。|P最后没来，今天的事没结果。|X还在，今天没有新进展。|有了结论再告诉我。|先别说了，X暂时由我保管。|不知道P怎么想。|这次的结果还没定。"


def name(r):
    return "".join(r.choices(NAME_CHARS, k=r.choices([1, 2, 3], weights=[1, 9, 3])[0]))


def scene(r, kind):
    weak = r.choice(WEAK[kind].split("/"))
    strong = r.choice(STRONG[kind].split("/"))
    if kind == 3:
        return (
            choose(
                r,
                "P在A才拿回X，在B扑了空|P先去B，减，后来却在A加X|P去B减，最后去A加X|去B减，P在A才找到了X|P从A加X，之前去B减|P有个X，当时在A找到的|P说在A加X，而在B没有|P找X去了B，没找到，结果在A加|P最后在A翻到了X，没在B找到|X在A被P找到了，在B找了半天也没用|P跑到A加X|P的X，当时是在A拿的",
            )
            .replace("减", weak)
            .replace("加", strong)
        )
    if kind == 4:
        if r.random() < 0.28:
            return (
                choose(
                    r,
                    "我话还没讲清，B就接话了，倒是A加|B不想听下去，A却陪我聊到了最后|我刚开口B就插嘴，后来A加|和B说时总被打断，换了A便能说完|我说得很慢，A也加，反观B却减|A加",
                )
                .replace("加", strong)
                .replace("减", weak)
            )
        first = ""
    else:
        first = choose(
            r,
            "P觉得|P说|P当时的评价是，|P试过之后发现，|P说过这样的话：|P告诉我，|P跟我提起过，|据P说，|P的看法是：|对P来说，|P试完的感受就是，|P跟我说，",
        )
    conjunction = choose(r, "，可|，但|，倒是|，反倒是|，而|，|，相比之下|，不过|。相反，|；")
    good = "A" + choose(r, "||||倒|却|真的") + strong
    bad = "B" + choose(r, "||||却|确实") + weak
    if kind == 1 and r.random() < 0.40:
        return choose(
            r,
            "P尝过A和B，吃不够的还是A|P都试了一下，B和A里更喜欢A|P吃了B、A两样，夸的是A|尝了B跟A，P最想再吃一次的是A|P选的是A，B不太想吃|P点了A和B，后来又单点了A|P把A跟B都吃了，最后最喜欢的还是A|P吃完说最喜欢的是A|P说B不太行，还要一份A|P喜欢A的味道，不喜欢B|P说要再来点A",
        )
    if kind < 3 and r.random() < 0.29:
        return (
            choose(
                r,
                "B减，P说A加|在P看来，B减，A却加|P说，B减，相形之下A加|B减，P反而觉得A加|P自己觉得A加|说起B，P认为减，而A加|A加，这就是P的感受",
            )
            .replace("加", strong)
            .replace("减", weak)
        )
    return first + (good + conjunction + bad if r.random() < 0.5 else bad + conjunction + good)


def transfer(r):
    if r.random() < 0.25:
        return sample(r)
    k = r.randrange(5)
    options = OPTIONS[k].split() + POOL[k][0].split()
    a, b = r.sample(options, 2)
    if k == 4 or r.random() < 0.12:
        a, b = name(r), name(r)
        while b == a:
            b = name(r)
    slots = dict(
        A=a,
        B=b,
        P=name(r) if r.random() < 0.58 else r.choice(SPEAKERS),
        X=name(r) if r.random() < 0.4 else r.choice(ITEMS),
        M=str(r.randint(1, 12)),
        D=str(r.randint(1, 31)),
    )
    mode = r.choices(KINDS, weights=[17, 40, 21, 12, 5, 5])[0]
    if mode in ("habit", "latest"):
        prefix = choose(
            r,
            "|回想一下，|想问你个事。|随口问问。|你翻一下记忆，|你说过的事我有点不确定。|那|你知道吗？|你还记不记得，",
        )
        if mode == "habit":
            ask = choose(
                r,
                "平常|平时|从此前几次来看，|有至少两天记录才算。|按一再出现的情况，|得跨过两天才当真。|出现过两天才能算习惯。|同日多次只能算一次，至少要跨两天。|别只看刚才，要有不止一天的依据。|前后得有两天的记录，|按几次的经历来判断，|只算多天都有的。|需要两天以上的支持。|至少有两个不同的日子才作数。|按重复出现的结果回答。|看一般规律。|按一贯表现，|不管这次例外，平时",
            )
        else:
            ask = choose(
                r,
                "先不说平时，最后一回|只管最近那天。|最近那次|只讲最新的结果。|不谈习惯，我问上次。|前面先不管，最后一次|只看最近的那条，|就上回，|最后记下的那次，|我只关心最新的情况。|单说最近一次。|看最后一回，",
            )
        query = choose(r, QUESTIONS[k] if r.random() < 0.72 else ASK[k])
        if k < 3:
            query = query.replace("V", r.choice(TAILS[k].split("/")))
        line = (
            prefix
            + ask
            + choose(r, "||||那|你觉得|能说说|回想下，|想问一下，")
            + query
            + choose(r, "？|呢？|啊？|呀|？没把握就说不知道。")
        )
    else:
        date = choose(
            r,
            "M月D号，|M月的D号，|M月D日，|M月D号下午，|M月D日晚上，|在M月D号那天，|M月D日那一次。|M月D日的事。|M月D号那回，|M月D号：|M月的D日，",
        )
        prefix = choose(r, PREFIX) + date + choose(r, FILL)
        msg = choose(r, POS[k]) if r.random() < 0.17 else scene(r, k)
        line = (
            prefix + msg + choose(r, "。|。|！|呀。|。当天就这样。|呢。|，这回确认了。|。我记得很清楚。")
        )
        if mode == "skip":
            if r.random() < 0.50:
                line = prefix + choose(r, MISLEADING)
            else:
                line = (
                    choose(
                        r,
                        "我只是举个例子，|我不确定这句话是真是假：|假如|完全是想象的场景。|有个传闻没证实：|请复述：|这是编的，|有这样一个假设。|翻译成英文：|我没有说：|传闻，别信：",
                    )
                    + line
                )
        if mode == "withdraw":
            line = (
                choose(
                    r,
                    "请把之前的记录忘掉：|别再记这件事了。|撤回这件事：|我想清除这个记忆。|请忘掉之前那件事：|我收回说过的话，",
                )
                + line
            )
        if mode == "replace":
            line = (
                choose(
                    r,
                    "纠正旧记录，|其实记反了，应该是|更正一下，|前面都是错的，实际是|之前我说得不准确，改成|前面记错了，正确的是|这件事需要改一下，",
                )
                + line
            )
    return build(mode, k, line, slots)


def train(tag, steps, width, seed, parent, gate):
    if not tag.isalnum() or min(steps, width) <= 0:
        raise ValueError("bad configuration")
    dst = STORE / f"pattern_{tag}.pt"
    report = REPORT / f"pattern_fit_{tag}.json"
    if dst.exists() or report.exists():
        raise FileExistsError(tag)
    torch.set_num_threads(1)
    r = Random(seed)
    torch.manual_seed(seed)
    tok, net, _ = base(PhaseTrace)
    net, _, info, ledger = components(net, parent, gate)
    previous = len(ledger)
    protected = excluded()
    if ledger & protected:
        raise ValueError("parent overlap")
    net.train()
    for name, p in net.named_parameters():
        p.requires_grad_(
            name.split(".")[0]
            not in {"frame_gain", "shift", "relations", "cue_gain", "sensitivity", "empty"}
        )
    opt = torch.optim.AdamW([p for p in net.parameters() if p.requires_grad], lr=0.00037)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=0.00003)
    log = []
    counts = Counter()
    n = exact = 0
    total = 0.0
    for i in range(1, steps + 1):
        examples = []
        while len(examples) < width:
            x = transfer(r)
            key = fingerprint(x.text)
            if key in protected or len(x.text) >= CAP:
                counts["excluded"] += 1
                continue
            ledger.add(key)
            examples.append(x)
            counts[x.intent] += 1
        sample = batch(tok, [x.text for x in examples])
        loss, hits = loss_fn(net(sample), examples)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        sched.step()
        n += 1
        exact += hits
        total += float(loss.detach())
        if i == 1 or i % 200 == 0 or i == steps:
            log.append(dict(step=i, loss=round(total / n, 6), exact=round(exact / (n * width), 6)))
            print(log[-1], flush=True)
            n = exact = 0
            total = 0.0
    meta = dict(
        parent=info["reader"],
        tag=tag,
        source=parent,
        steps=steps,
        width=width,
        seed=seed,
        parameters=sum(p.numel() for p in net.parameters() if p.requires_grad),
        sources={
            f: digest(ROOT / f)
            for f in (*SOURCES, "native_pattern_transfer.py", "native_pattern_runtime.py")
        },
        counts=counts,
        log=log,
        distinct=len(ledger),
        inherited=previous,
        held=len(protected),
        ledger=sha256("".join(sorted(ledger)).encode()).hexdigest(),
        scope="Mixed lexical, order and clause perturbations. Synthetic slot labels, exact is a training diagnostic. Development probes informed data design; retain a separate blind transfer test.",
    )
    with dst.open("xb") as f:
        torch.save(dict(info=meta, state=net.state_dict(), ledger=sorted(ledger)), f)
    write_report(report, dict(**meta, sha256=digest(dst)))
    print("done", tag, len(ledger), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--tag", required=True)
    p.add_argument("--steps", type=int, default=3800)
    p.add_argument("--width", type=int, default=36)
    p.add_argument("--seed", type=int, default=148750)
    p.add_argument("--parent", default="days1")
    p.add_argument("--gate", default="d1")
    train(**vars(p.parse_args()))
