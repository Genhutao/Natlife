"""Continue speech-act training, holding addressing and value extraction fixed."""

from collections import Counter
from random import Random
from time import monotonic

import torch

from .native_alignment_fit import exclusions
from .native_alignment_probe import inputs as legacy
from .native_assertion_cases import assertions
from .native_balance_cases import inputs as temporal
from .native_confirm_cases import inputs as revised
from .native_confirm_fit import matched
from .native_evidence import Status
from .native_evidence_cases import inputs as challenged
from .native_evidence_fit import course as replay
from .native_evidence_fit import supervise
from .native_metric_cases import inputs as near
from .native_phase import PhaseTrace
from .native_telling_cases import inputs as protected
from .native_telling_data import HOBBIES, SITES, THINGS, course
from .native_telling_external import UNSEEN
from .native_telling_fit import NAME as PARENT
from .native_telling_fit import manifest
from .native_telling_probe import episode_inputs
from .native_trace import CAP, batch
from .native_trace_fit import (
    REPORT,
    ROOT,
    STORE,
    base,
    digest,
    fingerprint,
    labels,
    write_report,
)
from .native_visit_cases import inputs as visits

NAME = "native_assertion_v2"


def protected_texts():
    for gen in (legacy, temporal, revised, challenged, near, protected, visits):
        yield from gen()
    yield from episode_inputs(UNSEEN)
    for _, a, b in assertions():
        yield a
        yield b


def contrasts(r):
    pick = lambda s: r.choice(s.split("|"))
    for _ in range(3):
        obj, place, alt = r.choice(THINGS), r.choice(SITES), r.choice(SITES)
        item = pick("那件|那个|我的|新的|旧的|紫色|漂亮的|蓝色的|木制|带花纹的|你的|他们的|||") + obj
        intro = pick(
            "||||是这样，|我告诉你，|不好意思啊，|哦，|我说，|你问的那个，|慢着，|昨天|刚才|后来啊，"
        )
        proposition = (
            item
            + pick(
                "我放在|已经到了|送到|搁在|我搁在|挪到|留在|收在|现在在|已经放到|放回|在|放到了|我放到|让人放到|就摆在"
            )
            + place
            + pick("|了|呢|了啊|啦")
        )
        uncertain = pick(
            "大概|说不准|兴许|说不定|八成|多半|有可能|也许|可能|怕是|应该|没准|我估摸着|或许|指不定|好像|疑似|依稀记得|我猜"
        )
        doubt = pick(
            "我不敢保证|你再核实一下|还要去看看|我也不确定啊|得问一声|我没亲眼看见|等看清楚再说|我不确定|我其实没看见|我得实地确认|谁知道呢|不一定是真的|不太敢确定|现在还不敢肯定|这是猜的|我可没把握"
        )
        cancel = pick(
            "我口误了|刚才讲错了|我说岔了|说反了|这句我撤回|当我没说|我得重想|我乱讲的|不是真事|我记混了|不算啊|这件事是我编的|不好意思说错啦|前面是我搞混了|我刚那话作废|我想错了"
        )
        proof = pick(
            "我亲自放的|我亲眼见过|看清楚了|我确定|刚刚查实了|后来核对过了|这次说准了|没记错|事实就是这样|我看到了|刚找到了|已经核实过了|现在有把握了|这次确认了|刚才我又看过了"
        )
        after = pick("，|……|？|！|。|。啊不，|——|？啊，|，等等，")
        yield (
            intro
            + proposition
            + after
            + cancel
            + pick(
                "！||，别急|，先不算|，回头再找|，先别记|，我先看一下|，之后我再说|，稍后再确认|，我也不知道在哪"
            ),
            0,
            0,
        )
        yield intro + proposition + "，" + proof, 2, 1
        yield intro + doubt + "，" + uncertain + proposition, 0, 0
        yield intro + uncertain + proposition + "，" + doubt, 0, 0
        yield (
            intro
            + pick(
                "当时没查到|之前只是猜|昨天没看见|前面那句撤回|先前不肯定|原来我也不知道|我刚才弄错了|之前以为在"
                + alt
            )
            + "，"
            + proof
            + "，"
            + proposition,
            2,
            1,
        )
        yield (
            intro
            + proposition
            + after
            + cancel
            + "，"
            + pick("应该是|实际在|我后来找到它了，在|刚看到它在|确认是放在")
            + alt,
            2,
            1,
        )
        yield (
            intro
            + pick(
                "说着玩呢，|比如说|如果|我没说|造个句子：|读一下这段：|假设|你以为|请把这句译一下：|这只是一种可能："
            )
            + proposition
            + "。",
            0,
            0,
        )
    hobby = r.choice(HOBBIES)
    yield (
        pick("难道|凭什么|怎么|不会吧，|就因为|谁说|光凭")
        + pick("试了下|提了下|去了一回|学了一会儿|见人玩过|我说过|我聊过|我看过别人|问了两句")
        + hobby
        + pick("就能说我喜欢|就代表我喜欢|就是喜欢|等于我喜欢|能推断我爱|就成了我爱|能证明我很喜欢")
        + hobby
        + "？",
        0,
        0,
    )
    yield (
        pick("我就喜欢|我最喜欢|我的爱好是|我也很喜欢|我还是爱")
        + hobby
        + pick("。|！|啊|，那是我的爱好"),
        2,
        6,
    )


def new_batch(r):
    for pair in course(r):
        for row in pair:
            yield row[0], *labels(row)[:2]
    old = list(replay(r))
    yield from r.sample(old, min(38, len(old)))
    yield from matched(r)
    yield from contrasts(r)


def train(steps=1200, seed=568532):
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.manual_seed(seed)
    r = Random(seed)
    pt = STORE / (NAME + ".pt")
    dst = REPORT / (NAME + ".json")
    if pt.exists() or dst.exists():
        raise FileExistsError(pt)
    cfg = manifest(PARENT)
    if digest(STORE / (PARENT + ".pt")) != cfg["sha256"]:
        raise ValueError("changed parent")
    old = torch.load(STORE / (PARENT + ".pt"), weights_only=True, map_location="cpu")
    for f, h in cfg["sources"].items():
        if digest(ROOT / f) != h:
            raise ValueError(f)
    tok, reader, _ = base(PhaseTrace)
    reader.load_state_dict(old["net"])
    reader.requires_grad_(False)
    status = Status(reader)
    status.load_state_dict(old["status"])
    ban = {fingerprint(t) for t in protected_texts()}
    ban.update(exclusions(manifest("native_trace_probe_v5")))
    contrast = {fingerprint(s) for _, a, b in assertions() for s in (a, b)}
    if contrast.intersection(old["inputs"]):
        raise RuntimeError("overlap with parent training data")
    inputs = set(old["inputs"])
    seen = set()
    start = monotonic()
    opt = torch.optim.AdamW(status.parameters(), lr=0.000195, weight_decay=0.006, foreach=False)
    decay = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=0.000021)
    counts = Counter()
    logs = []
    for step in range(1, steps + 1):
        rows = [
            (text, kind, topic)
            for text, kind, topic in new_batch(r)
            if len(text) < CAP and fingerprint(text) not in ban
        ]
        seen.update(fingerprint(t) for t, _, _ in rows)
        text, acts, fields = zip(*rows, strict=True)
        loss, exact, correct = supervise(
            status, batch(tok, text), torch.tensor(acts), torch.tensor(fields)
        )
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(status.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        decay.step()
        counts.update(status=len(rows), status_exact=int(exact), role_exact=int(correct))
        if step in (1, steps) or step % 300 == 0:
            x = dict(step=step, seconds=round(monotonic() - start, 2), **counts)
            print(x, flush=True)
            logs.append(x)
    if seen & ban:
        raise RuntimeError("training overlap")
    sources = {
        **cfg["sources"],
        **{
            k: digest(ROOT / k)
            for k in (
                "native_telling_fit.py",
                "native_telling_probe.py",
                "native_assertion_fit.py",
                "native_assertion_cases.py",
                "native_telling_external.py",
                "native_clause_data.py",
                "native_discourse_data.py",
                "native_binding_lessons.py",
                "native_alignment_data.py",
                "native_balance_fit.py",
            )
        },
    }
    meta = dict(steps=steps, seed=seed, sources=sources, parents=cfg["parents"], continued=cfg["sha256"])
    with pt.open("xb") as f:
        torch.save(
            dict(net=old["net"], status=status.state_dict(), **meta, inputs=sorted(inputs | seen)), f
        )
    write_report(
        dst,
        dict(
            **meta,
            sha256=digest(pt),
            params=sum(p.numel() for p in status.parameters()),
            history=logs,
            training_counts=dict(counts),
            added=len(seen - inputs),
            blocked=len(ban),
            scope="Status only. Balanced replay with positive and retracted facts, rhetorical questions, guesses and later confirmations. The pointer, positions and native generator stay frozen.",
        ),
    )


if __name__ == "__main__":
    train()
