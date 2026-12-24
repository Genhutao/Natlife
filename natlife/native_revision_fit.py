"""Matched current and prior references, with stable decisions on ordinary rehearsal."""

from collections import Counter
from copy import deepcopy
from random import Random
from time import monotonic

import torch
from torch.nn import functional as F

from .native_amendment_fit import (
    CAP,
    HOBBIES,
    MEALS,
    NAMES,
    PARENT,
    REPORT,
    ROOT,
    SITES,
    STORE,
    THINGS,
    PhaseTrace,
    Status,
    base,
    batch,
    context,
    contrasts,
    digest,
    exclusions,
    fingerprint,
    manifest,
    new_batch,
    pairs,
    protected_texts,
    supervise,
    write_report,
)
from .native_revision_pairs import pairs as reserved

NAME = "native_amendment_v5"


def extra(r):
    p = lambda s: r.choice(s.split("|"))
    for field in (1, 1, 5, r.choice((2, 5, 6, 8))):
        obj = r.choice(THINGS)
        place = r.choice(SITES)
        name = r.choice(NAMES)
        s = {
            1: obj
            + p(
                "在|放在|搁在|到了|被放在|我送到了|就放在|丢在|落在|已经放到了|就搁|拿到|被搁在|就放|在|在"
            )
            + place,
            5: p("周一上午|昨天下午|周三上午|前天中午|昨晚|今天上午|上周一早晨|前天晚上|周五早上")
            + p("我吃了|我吃的是|我吃的就是|我吃过|我吃了点")
            + r.choice(MEALS),
            2: name
            + p("有点孤单|不太安稳|有点失落|挺开心|特别难过|很兴奋|觉得伤心|很生气|有些焦急|有点紧张"),
            6: p("我最喜欢|我喜欢|我爱|我很喜欢") + r.choice(HOBBIES),
            8: name + p("打算去|准备去|想去|打算|计划去|想要去") + r.choice(HOBBIES),
        }[field]
        h = p(
            "|||||我知道了，|跟你确认一下，|再说一遍，|上回说岔了，|我记起来了，|今天刚看到，|之前记错了，|我搞错过，|别听上次的，|上回不对，|前天说得不对，|这回我来说，|对了，|哦，|我刚弄明白，|再跟你说说，|之前说错了，|不要信上一次说的，|改一下，|上次说错了，"
        )
        sep = p("，|。|！|，|，|。|，嗯，|，我想起来了，|，啊，|，哦，")
        end = p("|。|！|呢|的|啊|哦|呀|啦|，别记错了|，好吧|，抱歉|，跟你说一声|，你知道了吧")
        ref = p(
            "这句|这句话|刚才这句话|这个版本|现在这句|我刚说的|前面半句|这一条|最新这条|这次的说法|前面这一句|这一条记录|这一版|新说的这句|现在这个答案|上半句|这半句话|眼下这一条|我这次说的|这一回的说法|我刚讲的|刚才这句|这一句|刚发的这句|上面这句话|这次|这条"
        )
        pos = p(
            "才是真的|没记混|说对了|是真的|才算数|才是对的|是真的啊|才准确|没错|我核验过|核对好了|才作数|是正确的|我确认|没说反|就是最终结果|是对的|刚才确认过了|要算数|我没说错|可以记住|别当成假的|准确无误|我核过了|可以放心记|没有问题"
        )
        neg = p(
            "又弄错了|我说反了|不是事实|作废|也不作数|说错了|有误|我又记混了|是乱猜的|只是我的猜想|也错了|说反了|我也不敢确定|也没准|也许不对|也不准确|没当真|我想岔了|也是错的|不算数|不是真的|不作数|是瞎蒙的|我撤回|是我瞎说的|是我乱编的|是错的|也是口误|我说错了|其实不确定"
        )
        yield h + s + sep + ref + pos + end, 2, field
        yield h + s + sep + ref + neg + end, 0, 0
        former = p(
            "先前|前段时间|早先|前几天|昨天|前天|刚开始|第一回|前一阵子|之前|第一次|起初|最初|上个星期|原本|我先前|昨晚|上周|一开始|最开始|上一回|上月|过去|上一次"
        )
        yield (
            h
            + s
            + sep
            + former
            + p(
                "我记成|我还以为是|我一直以为是|我看成了|我错记成|我还记成了|差点记成了|我把时间记成|我误以为是|我记错成了|好像记成"
            )
            + p("五月|星期一|下个月|周三|星期天|晚上|早上|周五|星期二|周六|下午|星期四|中午|明天|前天")
            + p("了|呢|啦|了呢|来着|了啊|呢，搞错了"),
            2,
            field,
        )
        yield (
            h
            + s
            + sep
            + p("起初|刚才|上次|早先|最开始|原来|原先|之前|昨天|当时|我刚才")
            + p(
                "记岔了|记反了|说错了|弄反了|讲反了|看错了|口误了|说错时间了|我说错了|说的有误|我才想岔了|的才不对|是口误|讲的那个不对|我弄错了|记成别的了"
            )
            + end,
            2,
            field,
        )
        yield (
            h
            + s
            + sep
            + p(
                "等等，记错了|不对不对|哎不对|不是的|不是，等会儿|不对，我说错了|不，我说反了|我记混了|不对啊|又说错了|不是这样的|不对，怎么会呢|啊不对|不对，想岔了|等等，不对|错啦|搞错了|这话不对|这不是事实"
            )
            + p("，|！|，我想起来了，")
            + "那天"
            + p(
                "我在外地|我没吃饭|我没去|是别人干的|我没上班|他根本没来|我没吃东西|我就没在家|我压根就不在|我没有出门|我没吃午饭|我没回家|我没吃晚饭|是休息日|我根本就没吃|我睡过了"
            )
            + end,
            0,
            0,
        )
        yield (
            h
            + s
            + sep
            + p(
                "只是我猜的|这话我猜的|这是我编的|纯属推测|我是猜的|全靠猜|也就是我猜的|别信我，我没注意|只是我瞎说的啦|不过就是我的想象|纯粹是我蒙的|只是按印象猜的|你别当真，我没记住|纯属瞎蒙|是我想当然|是我瞎蒙的|我瞎猜的|我估计的|我瞎猜的别记|我其实记不清|我没有印象了|我完全想不起来|我没什么印象|这事儿还没核对|我想不起来了|这是不是真的我也没底"
            )
            + end,
            0,
            0,
        )
        yield (
            p("你觉得|想问一下|我不太清楚，|我听说|我想想，||||")
            + obj
            + p(
                "该不会|是不是|大概|会不会|莫非|难道|搞不好|不至于|没准|总不会|说不定|或许|可能|是不是还|也许|该不会还|会不会还|似乎还|该不至于还"
            )
            + p("搁在|放在|在|就在|留在|丢在|落在")
            + place
            + p("吧，|啊，|嘛，|？|吧？|呢？|，")
            + p(
                "我确实没印象|我不太清楚|我早忘了|我也说不准|这我哪记得|我没有把握|我不记得了|这事我没印象|实在想不起来|其实我想不起来了|我不敢确定|说不定|我没注意|我没记住|其实没有印象|我忘光啦|我其实没记住|我不知道|我只是猜的|可能是吧"
            )
            + end,
            0,
            0,
        )


def train(steps=1370, seed=123456):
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
    teacher = deepcopy(m).requires_grad_(False).eval()
    opt = torch.optim.AdamW(m.parameters(), lr=0.000105, weight_decay=0.007, foreach=False)
    decay = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=0.000018)
    ban = {fingerprint(t) for t in protected_texts()}
    ban.update(exclusions(manifest("native_trace_probe_v5")))
    ban.update(fingerprint(t) for _, a, b in contrasts() for t in (a, b))
    ban.update(fingerprint(t) for _, a, b in reserved() for t in (a, b))
    seen = set()
    log = []
    init = monotonic()
    counts = Counter()
    for step in range(1, steps + 1):
        examples = list(new_batch(r))
        plain = r.sample(examples, 57) + r.sample(list(context(r)), 16)
        cases = plain + r.sample(list(pairs(r)), 17) + list(extra(r))
        rows = [row for row in cases if len(row[0]) < CAP and fingerprint(row[0]) not in ban]
        seen.update(fingerprint(row[0]) for row in rows)
        text, role, topic = zip(*rows, strict=True)
        loss, action, right = supervise(m, batch(tok, text), torch.tensor(role), torch.tensor(topic))
        # The parent does not label new examples. Preserve its response
        # surface only where it agrees with a labelled rehearsal item.
        sample = [x for x in plain if x in rows][:30]
        text0, role0, _ = zip(*sample, strict=True)
        u = batch(tok, text0)
        _, baseline, _ = teacher(u)
        _, current, _ = m(u)
        stable = baseline.argmax(1).eq(torch.tensor(role0))
        kl = F.kl_div(
            F.log_softmax(current / 2.0, dim=1), F.softmax(baseline / 2.0, dim=1), reduction="none"
        ).sum(1)
        loss = loss + 0.64 * (kl * stable).sum() / stable.sum().clamp_min(1)
        # Pairs differ only by the operator on a shared proposition.
        related = cases[-28:]
        counter = [e for i in range(0, 28, 7) for e in related[i : i + 2]]
        if all(e in rows for e in counter):
            _, intent, _ = m(batch(tok, [x[0] for x in counter]))
            evidence = (intent[:, 2] - intent[:, 0]).view(-1, 2)
            loss = loss + 0.045 * (8.0 - evidence[:, 0] + evidence[:, 1]).relu().mean()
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
    sources = {
        **old["sources"],
        **{
            f: digest(ROOT / f)
            for f in (
                "native_amendment_cases.py",
                "native_amendment_fit.py",
                "native_revision_fit.py",
                "native_revision_pairs.py",
            )
        },
    }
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
            scope="Warm start at v3. Rehearsal, margin on paired status, and parent KL on correctly labelled replay. No change to the decoder, address extraction or long-term update.",
        ),
    )


if __name__ == "__main__":
    train()
