"""Independent continuation for composition across two to four assertions."""

import json
import random
import time

import torch

from .statement_source import CHECKPOINT, ROOT, StatementReader
from .statement_source_course import Example, MAX_DEPTH, QUOTES, pick, site
from .statement_source_refine import _saying, _speaker, extra
from .statement_source_train import digest, objective, save
from .statement_source_transfer import _make, thing


COMPOSED = CHECKPOINT.with_name("statement_source_composed.pt")
PARENT = CHECKPOINT.with_name("statement_source_refined.pt")


def _verb(r):
    if r.random() < 0.42:
        return _saying(r)
    timeword = pick(r, "之前|当初|这时|过后|随即|刚|曾|还|低头|接着|悄悄|又|小声|特地|转身|回头|笑着||")
    via = pick(r, "私信|发信|来电|通话时|在日记上|写信|写了行字|给我|向他|对我|在短信中|用邮件|打电话|当面|顺口|||")
    statement = pick(r, "说|讲|补充说|说过|提到|转告|透露|转述道|写道|提起过|回复说|留言|说起|提过|告诉我|表示|讲道|发来消息|坦言")
    return timeword + via + statement


def _fragment(r, status):
    if status == "belief":
        adv = pick(r, "却|并非故意，仍|还|倒|曾经|偏偏|始终|仍|也|则|原先|那时|开始|从前|一向|起初||")
        verb = pick(r, "认为|相信|误认为|以为|心想|猜想|误以为|这么想，|坚信|认定|猜|感到|总以为|一直以为|本以为|觉得|确信")
        relation = pick(r, "在|大概在|该在|还在|也在|搁在|放在|被带到了|可能仍在|确实在|位于|应该还在|就在|留在")
        return "H" + adv + verb + "X" + relation + "P"
    if status == "hearsay":
        info = pick(r, "听别人讲|听人说起|听说过|最近听说|听说|听来消息说|听朋友说|据传|听人讲|听来的消息是，")
        relation = pick(r, "或许在|在|就在|留在|被送到|放在|已在|可能还在|现在在|已经运到")
        return "H" + info + "X" + relation + "P"
    if status == "verified":
        return pick(r, "A核对过了，X在P|A核实后发现X在P|A查实了，X现在在P|A已经查明X还在P|A最终确认X被送到P|A复查过，X确实在P")
    if status == "correction":
        return pick(r, "A更正记录，X放在P|A纠正道，X实际在P|A改口了，X放在P|A重新核对后更正，X其实在P|A订正为X在P")
    if status == "rejected":
        return pick(r, "X没有在P|X真的不在P|X并未放在P|X压根不在P|X根本就没去P|X在P的记录已撤回")
    return _make(r, status)


def compose(r):
    ticket = r.random()
    if ticket < 0.46:
        return extra(r)
    ex = Example()
    if ticket < 0.53:
        form = pick(r, (
            "H不愿意说X在哪|你有听过X在P这回事吗|X在P这句话是谁说的|A说X在哪了吗|"
            "H曾问X在P的事是真的吗|我没见过X在P|X在起作用|A在等消息|A在过马路|A在打球|"
            "A在P帮忙收拾X|A在P用过X|A说X是他买的|A在解释X的作用|X在动|别问我X去了哪里"
        ))
        ex.add(form.replace("H", _speaker(r)).replace("A", _speaker(r)).replace("X", thing(r)).replace("P", site(r)))
        ex.add(r.choice(("。", "？", "")))
        return ex
    x = thing(r)
    n = r.choice((2, 2, 3, 3, 4)) if ticket < 0.78 else 1
    for i in range(n):
        ends = []
        if n == 1 or r.random() < 0.20:
            depth = r.randint(1, MAX_DEPTH if n == 1 else 2)
            for _ in range(depth):
                left, right = r.choice(QUOTES)
                ex.mark("source", _speaker(r))
                ex.add(_verb(r) + left)
                ends.append(right)
        status = r.choice(("belief", "belief", "hearsay", "verified", "correction", "rejected", "fact", "hypothetical"))
        if n == 1:
            status = r.choice(("belief", "belief", "belief", "verified"))
        if n > 1 and i == 0:
            status = r.choice(("belief", "hearsay", "fact", "hypothetical"))
        elif n > 1 and i == n-1:
            status = r.choice(("verified", "correction", "rejected", "belief"))
        if status == "fact" and ends:
            status = "hearsay"
        form = _fragment(r, status)
        ex.emit(status, form, x=x if r.random() < 0.73 else thing(r), h=_speaker(r),
                a=_speaker(r), p=site(r), source=_speaker(r))
        for terminal in reversed(ends):
            ex.close(terminal)
        if i < n-1:
            ex.add(pick(r, "。|，|，可|。后来|，然而|；|，但是|，另外|；不过|。结果|，反倒是|。过了会儿，"))
    ex.add(pick(r, "。|。|呀。|啊|呢||！"))
    return ex


def train(steps=1440, seed=684797, size=20):
    if COMPOSED.exists():
        raise FileExistsError(COMPOSED)
    meta = json.loads((ROOT / "results" / (PARENT.stem + "_train.json")).read_text(encoding="utf8"))
    if digest(PARENT) != meta["sha256"] or not all(
        digest(ROOT / file) == checksum for file, checksum in meta["sources"].items()
    ):
        raise ValueError("parent checkpoint or curriculum has changed")
    torch.set_num_threads(2)
    torch.manual_seed(seed)
    rng = random.Random(seed)
    net = StatementReader.load(PARENT).model.train()
    opt = torch.optim.AdamW(net.parameters(), lr=0.00055, weight_decay=0.009)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=0.000065)
    history = []
    began = time.monotonic()
    for k in range(1, steps+1):
        rows = [compose(rng) for _ in range(size)]
        if any(len(c.chain) > MAX_DEPTH for row in rows for c in row.claims):
            raise ValueError("oversized chain")
        opt.zero_grad(set_to_none=True)
        loss, _, _ = objective(net, rows, replace=0.13)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.5, error_if_nonfinite=True)
        opt.step()
        schedule.step()
        if k == 1 or k % 360 == 0 or k == steps:
            info = dict(step=k, elapsed=round(time.monotonic()-began, 2), batch_loss=round(loss.item(), 5))
            history.append(info)
            print(info, flush=True)
    save(net, COMPOSED, meta["threshold"])
    meta["third_pass"] = dict(seed=seed, steps=steps, batch=size, parent_sha256=meta["sha256"], progress=history)
    meta["sources"]["statement_source_composed.py"] = digest(ROOT / "statement_source_composed.py")
    meta["sha256"] = digest(COMPOSED)
    (ROOT / "results" / (COMPOSED.stem + "_train.json")).write_text(
        json.dumps(meta, indent=2) + "\n", encoding="utf8"
    )


if __name__ == "__main__":
    torch.set_num_interop_threads(1)
    train()

