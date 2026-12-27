"""Paired idiomatic and literal reports, with late reversals of outcome."""

import argparse
import json
import math
from collections import Counter
from hashlib import sha256
from random import Random
from time import monotonic

import torch

from .concept_train import ROOT
from .continual import digest
from .listening import Listener
from .listening_course import Example, norm, pick
from .listening_eval import audit, cases, natural, score
from .listening_fit import NAME
from .listening_joint import load
from .listening_joint_eval import cohort_args, timing
from .listening_joint_fit import (
    FILES,
    JOINT,
    PARENT,
    SharedEncoder,
    archive,
    compute,
    stream,
    update,
)

# The two sides are aligned by subject, not by positive or negative words.
ALTERNATIVES = (
    (
        "stood_up",
        "showed_up",
        "放我鸽子了|爽约了|没赴约|让我干等到散场|让我扑了个空|又把我鸽了|让我白等一趟|全程没露面|到点也不见人影|连个影子也没有|人都没出现|没来赴约|说来却没来|让人等了个寂寞|没来跟我碰头|把约定抛到脑后了",
        "没放我鸽子|没鸽我|守约了|准时赴约|赶来见我了|没爽约|踩着点到了|来跟我碰头了|没让我白等|照约定出现了|如约现身|竟然来了|露面了|准点来找我了|真的到了|赶过来了",
    ),
    (
        "lost",
        "won",
        "又落榜了|没捞到名额|榜上无名|止步复试|没被选中|这回出局了|没能拿到资格|又陪跑了|没过初选|被刷了|与名额擦肩而过|没拿到入场券|铩羽而归|被淘汰了|连初试都没过",
        "过关啦|脱颖而出|拿下了那张入场券|过线了|上岸了|没被刷掉|总算榜上有名|选上了|进决赛了|得到了这次机会|拿到名额啦|中选了|没有落榜|进入了下一轮|顺利晋级",
    ),
    (
        "dismissed",
        "heard",
        "觉得我在无病呻吟|说是我自己爱瞎想|只说我矫情|笑我玻璃心|拿我的心事开涮|让我别想太多|只当笑话听|直接说我小题大做|说我太敏感了|嫌我多愁善感",
        "把我的心事当回事了|听我说到了最后|没把我的话当笑话|耐心听我说完|理解了我的苦衷|接住了我的情绪|没有觉得我矫情|说懂我的心情|没有笑我玻璃心|听完还抱了我一下",
    ),
    (
        "stolen",
        "credited",
        "把功劳往自己身上揽|拿我的活去邀功|把我的名字摘了|冒领了我的成果|抢走了我的功劳|把功劳全吞了|署名时漏了我|完全没提我的贡献|把我的成绩算在他名下",
        "替我正了名|当众夸了我做的那部分|公开承认我的贡献|把功劳算在我头上|特意把我的名字加上了|专门说是我的功劳|给我署上了名|提到了我的付出|没忘了肯定我的工作",
    ),
    (
        "replaced",
        "used",
        "没用我的那版|临时调包了我的作品|把我的版本换掉了|没打招呼就改用别人的|没有采用我的原稿|临时撤下了我的设计|悄悄换成了另一版|把我的方案扔一边了",
        "选用了我的方案|最终保留了我的原稿|把我的版本留到了最后|用的还是我的那版|按我那套来的|照原样用了我的设计|没有换掉我的版本|采纳了我原来的设计",
    ),
    (
        "alone",
        "invited",
        "出去玩把我落下了|聚餐唯独没喊我|把我排除在外|忘了约我|把我晾在一边|约了一圈就剩我|没带我一起玩|唯独没给我发邀请",
        "特意叫上了我|没有把我落下|喊我也去|专门约了我|还给我留了位子|没忘了带上我|特意来请我参加|主动问我要不要一起去",
    ),
)


def sayings(r):
    def p(s):
        return pick(r, s)

    left, right, lhs, rhs = r.choice(ALTERNATIVES)
    who = (
        p("她|他|那位朋友|那个人|约好的人|我的同学|对面|对方|这人|那家伙")
        if left == "stood_up"
        else p("我|我这次|我跟搭档|我们|我本人|我们组|我俩")
        if left == "lost"
        else p("他们|她|同事|他们几个|主办方|那边的人|同伴|对面|人家")
    )
    neg, pos = p(lhs), p(rhs)
    a, b = (neg, pos) if r.random() < 0.5 else (pos, neg)
    first, last = (left, right) if a == neg else (right, left)
    sep = p("，|。|……| |，结果|，到头来|，最后|，但其实|，没想到")
    start = p(
        "||||就这么着，|唉，|说到最后，|然后|后来|不过|没想到|你猜怎么着，|结果|哎，|笑死，|关键是|最新情况，"
    )
    end = p("|||||。|！|……|啊|啊啊|诶|呀|，就这样|呢|哎")
    mod = p("||真|竟然|这次|居然|真的|最后|到头来|这回|最后还是|反而|这一次|就这么|结果还是")
    repeat = p(
        "不是|等等我说错了|不对我刚说反了|前面搞错了|更正下|刚才说的不对|哎我记岔了|说反了|我前面弄错了|我得改口"
    )
    other = p("我猜|我还以为|最初我以为|我一度觉得|一开始听说|起先我以为|刚开始据说")
    statement = who + mod + a
    yield start + statement + end, first
    yield start + who + mod + b + end, last
    yield repeat + sep + statement + end, first
    yield other + who + a + sep + who + b + end, last
    yield other + who + b + sep + who + a + end, first
    if left == "stood_up":
        yield (
            start
            + who
            + p("又|还是||居然|果然|真的|竟然")
            + p(
                "放了我一次鸽子|又放了次鸽子|又一次放我鸽子|放了我两回鸽子|把我给鸽了|放了我俩鸽子|放了我们鸽子|放了我的鸽子"
            )
            + end,
            left,
        )
        yield (
            start
            + who
            + p("差点|并没有|并没|这次没有|这回没|可没")
            + p("放我鸽子|放了我鸽子|鸽我|把我鸽了")
            + p("，人还是来了|，按时到了|，准时来了|，赶上了"),
            right,
        )
    if left == "lost":
        yield (
            start
            + p("评委|他们|考官|评审组|老师|负责人")
            + p("把这个名额留给了|把这个机会留给了|把最后一个名额给了|把晋级资格给了|把机会交给了")
            + p("我|我们组|我俩|我们")
            + end,
            right,
        )
    what = p(
        "我上面讲的那件事|我说的那个故事|我刚说的事|我说的那段|方才那一段|我那段经历|刚说的整件事|之前那个故事|前面那件事|那件事情|我刚告诉你的经历"
    )
    undo = p("收回|要撤回|想撤回|撤销|要收回|撤回|全部撤回|决定收回")
    yield (
        "我"
        + undo
        + what
        + sep
        + p(
            "那全是我编的|那是我瞎说的|我随便编了一段|刚才说的不是真的|那纯属虚构|我其实是在开玩笑|我没经历过|全是假的"
        )
        + end,
        "cancel",
    )
    yield (
        p("她|他|朋友|对方|那位同事") + p("说|对我说|发消息说|当时就说") + "‘我" + undo + what + "’",
        "other",
    )


def blocks(seed, width, samples, reserved):
    rng = Random(seed + 936)

    def local():
        while True:
            yield from sayings(rng)

    fresh = local()
    for block in stream(seed, width, samples, reserved):
        extra = []
        while len(extra) < width // 5:
            text, k = next(fresh)
            if 0 < len(text) <= 94 and norm(text) not in reserved:
                extra.append((Example(text, k, supervise=False), "ordinary"))
        rows = block[: width - len(extra)] + extra
        rng.shuffle(rows)
        yield rows


FILES_USED = (*FILES, "listening_spoken.py", "listening_eval.py", "listening_joint_eval.py")


def fit(tag, stop, through, steps, seed=751983, width=48):
    if not tag.isalnum() or steps < 1:
        raise ValueError("bad training options")
    name = NAME + tag
    path = ROOT / "adapters" / (name + ".pt")
    log = ROOT / "results" / ("train_" + name + ".json")
    if path.exists() or log.exists():
        raise FileExistsError(name)
    sources = {p: digest(ROOT / p) for p in FILES_USED}
    parent = ROOT / "adapters" / (PARENT + ".pt")
    before = digest(parent)
    torch.manual_seed(seed)
    base = Listener.load(PARENT)
    model = SharedEncoder.extend(base.reader).train()
    model.words.requires_grad_(False)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=0.0005, weight_decay=0.008)
    samples, reserved, cohort = archive(24, stop, 936021, through)
    print("archive", cohort, flush=True)
    ds = blocks(seed, width, samples, reserved)
    h = sha256()
    counts = Counter()
    begin = monotonic()
    history = []
    for i in range(1, steps + 1):
        batch = next(ds)
        update(h, batch)
        counts.update(x.label for x, k in batch)
        opt.param_groups[0]["lr"] = (0.000045 + 0.00027 * (1 + math.cos(math.pi * i / steps))) * min(
            1.0, 0.35 + i / 95
        )
        opt.zero_grad(set_to_none=True)
        loss = compute(model, batch)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
        opt.step()
        if i % 400 == 0 or i == steps:
            history.append(
                dict(step=i, loss=round(float(loss.detach()), 5), seconds=round(monotonic() - begin, 2))
            )
            print(name, history[-1], flush=True)
    if digest(parent) != before or any(digest(ROOT / k) != v for k, v in sources.items()):
        raise ValueError("source drift")
    with path.open("xb") as f:
        torch.save(
            dict(
                schema=JOINT,
                reader=model.state_dict(),
                link=base.link.state_dict(),
                history_sha256=h.hexdigest(),
            ),
            f,
        )
    result = dict(
        checkpoint=path.name,
        sha256=digest(path),
        seed=seed,
        steps=steps,
        width=width,
        teacher=cohort,
        parent=PARENT,
        parent_sha256=before,
        parameters=sum(p.numel() for p in params),
        sources=sources,
        row_sha256=h.hexdigest(),
        history=history,
        counts=counts,
    )
    with log.open("x", encoding="utf8") as f:
        json.dump(result, f, indent=2)
        f.write("\n")


def evaluate(tag, sealed):
    if not tag.isalnum():
        raise ValueError("bad name")
    name = NAME + tag
    meta = json.loads((ROOT / "results" / ("train_" + name + ".json")).read_text("utf8"))
    if meta["sha256"] != digest(ROOT / "adapters" / (name + ".pt")) or any(
        digest(ROOT / k) != v for k, v in meta["sources"].items()
    ):
        raise ValueError("changed snapshot")
    cohort = meta["teacher"]
    samples, reserved, info = archive(*cohort_args(cohort))
    if info != cohort:
        raise ValueError("teacher snapshot drift")
    model = load(name)
    probe = set()
    result = score(model, list(cases()), probe)
    parent = audit(PARENT[len(NAME) :], probe | reserved)
    if parent["sha256"] != meta["parent_sha256"]:
        raise ValueError("wrong parent")
    ds = blocks(meta["seed"], meta["width"], samples, reserved)
    h = sha256()
    overlap = set()
    for i in range(meta["steps"]):
        batch = next(ds)
        update(h, batch)
        surfaces = {norm(x.text) for x, k in batch}
        if surfaces & reserved:
            raise ValueError("held-out training text")
        overlap.update(surfaces & probe)
    if h.hexdigest() != meta["row_sha256"]:
        raise ValueError("unreproducible teaching")
    partition = 0 if sealed else 1
    result.update(
        sha256=meta["sha256"],
        sealed=sealed,
        snapshot=cohort["sha256"],
        history=h.hexdigest(),
        regression_overlap=len(overlap),
        prior=parent,
        probe_size=len(probe),
        natural=natural(model, cohort, partition),
        timing=timing(model, cohort, partition),
        scope="Same-provider synthetic review, scoring category, request and source only. Shared neutral phrases in the earlier procedural parent are audited over the combined protected pool. No dialogue quality score.",
    )
    with (
        ROOT / "results" / ("listening_spoken_" + tag + ("_test" if sealed else "_dev") + ".json")
    ).open("x", encoding="utf8") as f:
        json.dump(result, f, indent=2)
        f.write("\n")
    print("natural", result["natural"], flush=True)
    print(
        "checks",
        {k: (r["passed"], r["total"], r["both"]) for k, r in result["groups"].items()},
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("tag")
    p.add_argument("--stop", type=int)
    p.add_argument("--through", type=int)
    p.add_argument("--steps", type=int, default=5600)
    p.add_argument("--evaluate", action="store_true")
    p.add_argument("--sealed", action="store_true")
    a = p.parse_args()
    torch.set_num_threads(1)
    if not a.evaluate:
        if a.sealed or not a.stop or not a.through:
            p.error("supply a training cut and keep the test partition closed")
        fit(a.tag, a.stop, a.through, a.steps)
    evaluate(a.tag, a.sealed)
