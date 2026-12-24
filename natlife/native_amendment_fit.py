"""Retraction targets: yesterday's assertion, the last sentence, or the current one."""

from collections import Counter
from random import Random
from time import monotonic

import torch

from .native_amendment_cases import contrasts
from .native_commitment_fit import (
    CAP,
    HOBBIES,
    MEALS,
    NAMES,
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
    digest,
    exclusions,
    fingerprint,
    manifest,
    new_batch,
    protected_texts,
    supervise,
    write_report,
)
from .native_commitment_fit import NAME as PARENT

NAME = "native_amendment_v4"


def pairs(r):
    p = lambda s: r.choice(s.split("|"))
    for topic in (1, 1, 1, r.choice([2, 5, 6, 8]), r.choice([1, 2, 5, 6, 8])):
        name = r.choice(NAMES)
        claim = {
            1: p("|||||我的|这个|你那|新|旧的|黑色|红色的|你的|蓝色的")
            + r.choice(THINGS)
            + p(
                "在|已在|放在|我放在|就放在|我放到了|送到|收到|摆在|搁到|挪去了|就在|到|落在|已经放到|被放在|在|在|在"
            )
            + r.choice(SITES),
            2: name + p("有点生气|很失落|有点烦|特别高兴|有点紧张|挺害怕|有点担心|很开心|很吃惊|很高兴"),
            5: p("前天早上|周四上午|周二清早|昨晚|前天下午|今天中午|周五傍晚|周二晚上")
            + p("我吃的|我吃的就是|我吃了|我吃的是|我吃过|吃的")
            + r.choice(MEALS),
            6: p("我最爱|我最喜欢|我很喜欢|我爱|我喜欢") + r.choice(HOBBIES),
            8: name + p("约好要去|准备去|计划去|想去|打算|想学|要去|打算去") + r.choice(HOBBIES),
        }[topic]
        head = p(
            "||||||这事，|回你一下，|好吧，|慢点，|我跟你说，|更正一下，|一句话，|呃，|对啦，|我说，|你要记住，|我知道了，|哦，|等等，|再听我说，"
        )
        sep = p("，|，|。|。|……|！|，哎呀，|，等一下，|，嗯，|，不过，")
        end = p(
            "||。|啊|啦|，不好意思|，我弄混了|！|，这回别弄错了|，跟你说一声|，抱歉|，我刚想起来|，我想起来了"
        )
        far = p(
            "上个月|昨天|上一轮|上礼拜|上一次|刚开始|先前|早些时候|上回|前天|前两天|最初|昨天晚上|我前些日子|之前|第一遍|先前第一次|最早|起初|原先|原本|第一次|前一阵|当时|上周一|我一开始"
        )
        near = p(
            "这半句|这一句|最后一句|前半句|前面半句|这次|这回|我今天这句|这句|眼下的这个|现在说的|前面这一截|我刚说的|此刻我说的|刚才这几个字|刚发的最后一句|这条|我才发的|刚刚这句话|我上述这句|我这会儿说的|上面这一句|我刚才这句话|这句话|这次的说法|这条消息|不是上次，是现在这句|这一条|前半句话|前面那几个字|现在这个版本|眼前这句话|本句|本条|我刚说这一半|我这条"
        )
        act = p(
            "说的|发出的|你听见的|跟你提的|讲的|发给你的|提到的|跟你说的|告诉你的|我写的|我讲过的|跟你讲的|我记的|你听到的|发你的"
        )
        distant = (
            far
            + act
            + p(
                "那句|那件事|那个版本|那条消息|那条|那半句|那个说法|那次|那一版|那段|那句话|那份|那回事|那一条|那些|那几个字"
            )
        )
        cancel = p(
            "讲错了|我说反了|是口误|不算|千万别信|说反了|我撤回|有问题|我弄混了|有误|算我没说|是随口编的|作废了|当没听到|不当真|不可信|当我没说|写错了|我说错了|是错的|请忽略|不作数|不对|搞错了|搞反了|也不是真的|弄反了|是假的|是我记错了|有点问题|我写反了|没有根据|作废|我记岔了|不能信|别信|不算数"
        )
        confirm = p(
            "才是真的|我核实过|就对了|没问题|是真的|没有弄错|说对了|说得没错|照这个记|没说错|我没讲反|是准确的|是对的|没搞混|算数|我记清楚了|不会有错|我确定了|可以相信|别搞错了|我检查了|没记岔"
        )
        why = p(
            "，这事我讲反了|，刚才说反了|，是我糊涂了|，说反了|，纯属猜测|，我说错了|，我都不确定|，我把它搞混了|，我口误|，抱歉|，我记错了|，不是真的|||||"
        )
        verb = p(
            "请忽略|忽略|撤回|当没听见|别记|别信|不用记|删掉|不要记住|我收回|别管|忘掉|不用管|请撤销|我撤回|不要相信|不采纳|别当真|别再信|先别信|我说错了，忽略"
        )
        yield head + claim + sep + distant + cancel + end, 2, topic
        yield head + claim + sep + near + cancel + why + end, 0, 0
        yield head + claim + sep + near + confirm + end, 2, topic
        yield head + claim + sep + verb + near + why, 0, 0
        yield head + verb + distant + sep + claim + end, 2, topic
        yield head + claim + sep + verb + distant + end, 2, topic
        yield (
            head
            + claim
            + sep
            + p(
                "这我可没证据|转念一想不对|等等，我怎么记得不是呢|不对，我想错了|别记，我说错了|哦，说反了，当我没说|刚刚是乱猜的|我还得再查查|也有可能是别人乱编的|那是假设的|谁知道啊，我瞎猜的|我猜的，你去核实吧|刚才说岔了|不，我想起来并不是这样|错了错了|你别当真，我瞎蒙的|不对，不是这样的|刚才那个例子只是打比方|这是假设"
            ),
            0,
            0,
        )


def train(steps=1290, seed=24005):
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
    opt = torch.optim.AdamW(m.parameters(), lr=0.000116, weight_decay=0.007, foreach=False)
    decay = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=0.000018)
    ban = {fingerprint(t) for t in protected_texts()}
    ban.update(exclusions(manifest("native_trace_probe_v5")))
    ban.update(fingerprint(t) for _, a, b in contrasts() for t in (a, b))
    seen = set()
    log = []
    init = monotonic()
    counts = Counter()
    for step in range(1, steps + 1):
        examples = list(new_batch(r))
        cases = r.sample(examples, 66) + r.sample(list(context(r)), 20) + list(pairs(r))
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
    sources = {
        **old["sources"],
        **{f: digest(ROOT / f) for f in ("native_amendment_cases.py", "native_amendment_fit.py")},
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
            scope="Continue only the trainable evidence encoder with contrasts including competing current and superseded assertions.",
        ),
    )


if __name__ == "__main__":
    train()
