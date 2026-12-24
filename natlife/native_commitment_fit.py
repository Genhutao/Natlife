"""Counterfactual changes to the status of a whole embedded utterance.

An explicit assertion and its retraction have the same address, topic
and proposed value. Their effect on the weight update should differ.
"""

from collections import Counter
from random import Random
from time import monotonic

import torch

from .native_alignment_fit import exclusions
from .native_assertion_fit import (
    CAP,
    REPORT,
    ROOT,
    STORE,
    PhaseTrace,
    Status,
    base,
    batch,
    digest,
    fingerprint,
    manifest,
    new_batch,
    protected_texts,
    supervise,
    write_report,
)
from .native_assertion_fit import NAME as PARENT
from .native_telling_data import HOBBIES, MEALS, NAMES, SITES, THINGS

NAME = "native_commitment_v3"


def context(r):
    p = lambda s: r.choice(s.split("|"))
    for _ in range(5):
        item = p(
            "||你的|我的|他那|那件|蓝色|那块|棕色|那个|小|新的|白|橘色|一箱|她的|大号|旧|黑色的"
        ) + r.choice(THINGS)
        where = r.choice(SITES)
        topic = r.choice([1, 1, 1, 1, 1, 2, 5, 6, 8])
        fact = {
            1: item
            + p(
                "到了|已经到|放在|现在在|在|让人放去|就放在|就搁在|搁|留|送去|在|摆|就在|搁到|摆在|留在|放|收进|送进"
            )
            + where
            + p("|||呢|啦|了|那儿|那里|了呀|来着"),
            2: r.choice(NAMES)
            + p("刚才|现在|那时|最近|")
            + p("挺开心的|很难过|不太高兴|感到委屈|有点害怕|很紧张|特别生气"),
            5: p("昨天一早|今天中午|周一早上|前天晚上")
            + p("我吃的是|我吃了|吃的就是|我吃的")
            + r.choice(MEALS),
            6: p("我很喜欢|我现在喜欢|我喜欢|我最爱") + r.choice(HOBBIES),
            8: r.choice(NAMES) + p("打算|计划|想去|准备去") + r.choice(HOBBIES),
        }[topic]
        prefix = p(
            "||对了，|嗯，|上次你问，|跟你说，|这件事啊，|你喜欢问这个，|听我说，|等一下，|他问了，|想不起来了，|回头想想，"
        )
        end = p("||。|！|呀|啊|哦|呢|啦|吧|，你看呢|，好吧")
        maybe = p(
            "没准儿|或许|说不定|我估计|多半|有可能|可能|大概|兴许|估摸着|好像|猜测|怕是|八成|也许|感觉像是|似乎|估计|隐约觉得"
        )
        doubt = p(
            "还不敢肯定|我也没谱|我也说不好|这我哪知道|我还要确认|说不好|我也不知道|谁知道呀|没法确定|我不太确定|我根本没看到|我也说不准|暂时不知道|信不信由你|我记不清楚|我也拿不准|真没把握|我没核对|刚才只是我猜的|没准记错了|不一定是这样|这得核实|别认定了|反正说不清"
        )
        future = (
            p("我得|先|得|还要|你最好|等我|我要|我得再|非得|还需要|要不|过两天|回头|明天|稍后")
            + p(
                "去找找|去看看|核实|去确认一下|再去瞧瞧|去看一眼|到现场看看|看一下|再问问|去打听打听|去那边看一看|再去问一下|再等等|看过|问过|检查|找过|去一趟|翻翻记录|再去查查"
            )
            + p(
                "才能确定|就知道了|再说吧|再告诉你|才知道|才能知道|才清楚|才有数|才好说|再下结论|再答复你|才明白|之后再说|才可以确定|才敢肯定"
            )
        )
        check = p(
            "已经核实了|我现在确定了|确认过了|刚刚核实清楚了|我亲眼看到的|这次核实过|反复查证过了|刚刚确认了|的确没错|这点我确定|顺便说一声|记住了|我看过了|肯定没错|我刚刚查了一遍|跟你确认一下结果"
        )
        earlier = (
            p("刚才|之前|我前面|我前天|我上次|我上午|早先|先前|早上|前头")
            + p("那个说法|的推测|说的|那次|告诉你的那个|说的另一处|那个猜想|讲的|说的别的答案")
            + p("错了|算了|不算数|忘掉吧|别信|弄错了|不对|才错了|有错|误会了|说反了|不作数")
        )
        quote = p('“ ”|「 」|‘ ’|《 》|" "').split()
        quoted = quote[0] + fact + quote[1]
        yield (
            prefix
            + r.choice(
                [
                    maybe + fact + "，" + future,
                    doubt + "，" + maybe + fact + "，" + future,
                    maybe + fact + "，" + doubt,
                    fact + "？" + future + "。" + doubt,
                    maybe + fact + "，" + doubt + "，" + future,
                    doubt + "，" + maybe + fact,
                ]
            )
            + end,
            0,
            0,
        )
        yield (
            prefix
            + r.choice(
                [
                    check + "，" + fact + "，" + earlier,
                    earlier + "，" + check + "，" + fact,
                    fact + "，" + earlier,
                    earlier + "，" + fact,
                    fact + "，" + check,
                ]
            )
            + end,
            2,
            topic,
        )
        yield (
            prefix
            + r.choice(
                [
                    p(
                        "你看|说说|分析|把|请把|看看|帮我看看|能把|请你把|试着把|我写了|这句话是|他造的句子叫|例子是|练习句子：|复述句子|我想让你分析|把例句|让你看看"
                    )
                    + quoted
                    + p(
                        "中提到的人名列出来|用英文重写|有哪些主语|念给我听|的语法讲一下|改成疑问句|念一遍|这句话改一下|写成英文|这个句子的主语找出来|里面表达位置的字标出来|中有几个词|这句话对吗|里的名词找出来|用另一种语言说|抄一下|的那个地点删掉|再说一遍|这句话是什么意思|造个句子|这句有毛病吗"
                    ),
                    p(
                        "我随便写句|假如|虚构一句|朗读：|你造个句子说|我刚举例说|打比方说|我编的故事里|他说的是台词：|能不能把这句改一下："
                    )
                    + quoted,
                ]
            )
            + end,
            0,
            0,
        )
        yield (
            prefix
            + fact
            + p("。|，|……|？|啊，")
            + p(
                "口误，我说错了|我这句说反了|不对，我这就说错了|刚才这句话不对|说岔了|等等这句不是真的|这话我收回|我可没说这事是真的|糟糕，这话当我没说|瞎编的，别信|刚说错了，等我再看看|这是别人瞎说的|我随口一猜|我是说假如"
            )
            + end,
            0,
            0,
        )
        yield prefix + check + "，" + fact + end, 2, topic


def train(steps=1050, seed=849317):
    pt = STORE / (NAME + ".pt")
    dst = REPORT / (NAME + ".json")
    if pt.exists() or dst.exists():
        raise FileExistsError(pt)
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.manual_seed(seed)
    r = Random(seed)
    old = manifest(PARENT)
    if digest(STORE / (PARENT + ".pt")) != old["sha256"]:
        raise ValueError("parent drift")
    for k, h in old["sources"].items():
        if digest(ROOT / k) != h:
            raise ValueError(k)
    weights = torch.load(STORE / (PARENT + ".pt"), map_location="cpu", weights_only=True)
    tok, net, _ = base(PhaseTrace)
    net.load_state_dict(weights["net"])
    net.requires_grad_(False)
    m = Status(net)
    m.load_state_dict(weights["status"])
    opt = torch.optim.AdamW(m.parameters(), lr=0.000162, weight_decay=0.007, foreach=False)
    decay = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=0.000018)
    ban = {fingerprint(t) for t in protected_texts()}
    ban.update(exclusions(manifest("native_trace_probe_v5")))
    seen = set()
    log = []
    init = monotonic()
    counts = Counter()
    for step in range(1, steps + 1):
        examples = list(new_batch(r))
        cases = r.sample(examples, 84) + list(context(r))
        rows = [row for row in cases if len(row[0]) < CAP and fingerprint(row[0]) not in ban]
        seen.update(fingerprint(row[0]) for row in rows)
        text, role, topic = zip(*rows, strict=True)
        loss, action, right = supervise(m, batch(tok, text), torch.tensor(role), torch.tensor(topic))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        decay.step()
        counts.update(status=len(rows), status_exact=int(action), role_exact=int(right))
        if step == 1 or step % 350 == 0:
            entry = dict(step=step, seconds=round(monotonic() - init, 2), **counts)
            print(entry, flush=True)
            log.append(entry)
    if seen & ban:
        raise RuntimeError("overlap")
    sources = {**old["sources"], "native_commitment_fit.py": digest(ROOT / "native_commitment_fit.py")}
    info = dict(seed=seed, steps=steps, parents=old["parents"], continued=old["sha256"], sources=sources)
    with pt.open("xb") as f:
        torch.save(
            dict(
                net=weights["net"],
                status=m.state_dict(),
                inputs=sorted(seen | set(weights["inputs"])),
                **info,
            ),
            f,
        )
    write_report(
        dst,
        dict(
            **info,
            sha256=digest(pt),
            training_counts=dict(counts),
            params=sum(p.numel() for p in m.parameters()),
            blocked=len(ban),
            history=log,
            scope="Continue only the trainable evidence encoder with contrasts including pending verification, embedded language and revision scope.",
        ),
    )


if __name__ == "__main__":
    train()
