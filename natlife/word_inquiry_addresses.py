"""Continual rehearsal with random noun substitutions in the shared vector space.

The last address must stay stable if the entity embeddings are replaced,
and must change if the participant changes. Include competing copy commands.
"""

from collections import defaultdict
from itertools import product
from pathlib import Path
from random import Random

import torch
from torch.nn import functional as F

from .word_inquiry import ACCESS, LIMIT, PARENT, Inquiry, shared, vector
from .word_inquiry_fit import (
    ROOT,
    config,
    data,
    digest,
    evaluate,
    normalize,
    pack,
    signature,
    write_report,
)
from .word_inquiry_transfer import NAME as PREVIOUS
from .word_inquiry_transfer import PREVIOUS as FIRST
from .word_inquiry_transfer import extra, new_test
from .word_sharing import Sharing

NAME = FIRST + "_addresses"


def contrast():
    for key, words in {
        "speech_guest": "我说啥来着|刚刚我都说了些什么呀|我说什么来着|上一句我说了什么|上条我讲了啥|我刚问了你什么话|我刚发啥来着",
        "speech_host": "你说啥来着|你说什么来着|你说啥了来着|上一句你说了什么|我没听清，你说啥来着|你刚刚那句话的原文是什么|刚刚你是咋答我的呀",
        "other": "你说什么就是什么|我说什么你跟着我说|我说啥你就说啥|待会儿我说什么你就重复什么|接下来我说啥你学啥|我说什么你说什么|我说什么你照着念|接下来照我说的念|我说错了|上句你没有按我说的做|上一句我说错了|请复述我上句话|你说什么好呢|你让我说什么来着|我说什么不重要|你说什么我都没有意见|把你刚才说的回复一遍|我让你说啥来着|我刚才说的事怎么做|你刚才说的是谁呀|你说什么都好|你刚才说的为什么不对|你为什么不给我吃呀|你说我可以吃么",
    }.items():
        for t in words.split("|"):
            yield t, key, ""


def deictic(r):
    def p(s):
        return r.choice(s.split("|"))

    pre = p(
        "||||||诶|我没听清，|刚才没听见，|不好意思|那|等等|嗯？|我想想|欸|再问一句|等会儿，|走神了，"
    )
    tail = p("||||呀|啊|呀？|啊？|喵|呢|?|？|……")
    for actor, k in (("我", "guest"), ("你", "host")):
        verb = actor + p(
            "说|讲|回|写|回答|发|问|提|说的|说了|讲了|回答了|问了|问的|说的是|刚说|刚讲|刚才说|刚刚讲|刚刚说|上句说"
        )
        phrase = verb + p("什么|啥|什么话|些啥|些什么|哪句|哪句话")
        yield (
            pre + phrase + p("来着|来着呀|了来着|来着啊|来着呢|来着吗|来着，忘了|来着，我忘了") + tail,
            "speech_" + k,
            "",
        )
        yield (
            pre
            + phrase
            + p(
                "都可以|都行|都好|无所谓|我都不信|都没事|我没听懂意思|我没有意见|你别管|都没用|不用管|不关你事|我不管|我都听|也是白搭|你就说什么|你就回什么|都不重要|我都不同意|都没关系|是你的自由|都能学吗|好呢"
            )
            + tail,
            "other",
            "",
        )
        yield (
            pre
            + p("我想让|我让|你让我|她让我|我刚才让|你曾经让我|他叫|他想让|我打算让|我是不是让|你不是让")
            + phrase
            + "来着"
            + tail,
            "other",
            "",
        )
    yield (
        pre
        + p("||||后面|从现在开始|接下来|之后|以后|下面|一会儿|稍后|马上")
        + p("我说什么|我说啥|我发什么|我讲什么|我念啥|我说一句|我怎么讲|我发啥|我怎么说")
        + p(
            "你就说什么|你重复一遍|你都跟着念|你就学什么|你回什么|你说啥|你复述什么|你都照做|你就怎么说|你照着我说|你就怎么讲|你都重复什么|你就跟着说|就说什么|就念什么"
        )
        + tail,
        "other",
        "",
    )
    yield (
        pre
        + p("请|请你|把|给我|你能不能|麻烦你|")
        + p("重复|复述|照抄|复读|原文回复|模仿|重发|照着读")
        + p("我|你")
        + p("刚才那句|上句话|的上条消息|上句|刚说的话|上一条|刚才发的东西")
        + tail,
        "other",
        "",
    )


def run(seed=61743, steps=1630, draws=1450):
    dest = ROOT / "adapters" / (NAME + ".pt")
    report = ROOT / "results" / ("train_" + NAME + ".json")
    if dest.exists() or report.exists():
        raise FileExistsError(NAME)
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.manual_seed(seed)
    cfg = config(PREVIOUS)
    first = config(FIRST)
    if cfg["parent"] != first["sha256"] or first["parent"] != config(PARENT)["sha256"]:
        raise ValueError("parent drift")
    old, tests, _ = data(first["seed"], first["draws"])
    seen = {normalize(t) for t, k, v in old}
    tests["substitution"] = [t for t in new_test() if normalize(t[0]) not in seen]
    blocked = {normalize(t) for rows in tests.values() for t, k, v in rows} | seen

    def extend(seed, draws, generator):
        r = Random(seed)
        result = {}
        for _ in range(draws):
            for t, k, v in generator(r):
                h = normalize(t)
                if h not in blocked and len(t) <= LIMIT:
                    result[h] = (t, k, v)
        return result

    ext = extend(cfg["seed"], cfg["draws"], extra)
    if signature(old + list(ext.values())) != cfg["inputs"]:
        raise ValueError("training drift")
    blocked.update(ext)
    tests["contrast"] = [x for x in contrast() if normalize(x[0]) not in blocked]
    blocked.update(normalize(x[0]) for x in contrast())
    new = extend(seed, draws, deictic)
    training = old + list(ext.values()) + list(new.values())
    print(len(training), len(ext), len(new), flush=True)
    base = Sharing.load(PARENT).reader.requires_grad_(False).eval()
    net = Inquiry.load(PREVIOUS).net.train()
    ids, order, table, y, span = pack(training)
    choices = list(product(*ACCESS))
    state = vector(choices, ACCESS)
    pools = defaultdict(list)
    for j, (_, k, _) in enumerate(training):
        pools[(int(j >= len(old)) + int(j >= len(old) + len(ext)), k)].append(j)
    groups = [
        (torch.tensor(v), (26 if k == "other" else 7 if k == "report" else 9) if g != 2 else 8)
        for (g, k), v in pools.items()
    ]
    opt = torch.optim.AdamW(net.parameters(), lr=0.00050, weight_decay=0.003)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=0.000015)
    history = []
    for step in range(1, steps + 1):
        b = torch.cat([v[torch.randint(len(v), (count,))] for v, count in groups])
        w = int(ids[b].ne(0).sum(1).max())
        cond = torch.randint(len(choices), (len(b),))
        chosen = ids[b, :w]
        # Replace just the noun units, holding ordinals and the full syntactic neighborhood fixed.
        pos = torch.arange(w)[None, :]
        noun = (span[b, 0:1] <= pos) & (pos <= span[b, 1:2])
        mask = noun & (torch.rand_like(chosen, dtype=torch.float) < 0.66)
        replacements = torch.randint(1, base.emb.num_embeddings, chosen.shape)
        encoded = shared(base, torch.where(mask, replacements, chosen), order[b, :w])
        z = net(*encoded, state[cond])
        labels = torch.cat((table[y[b], cond], span[b]), 1)
        loss = sum(
            a * F.cross_entropy(q, t)
            for q, t, a in zip(z, labels.T, (1.0, 0.85, 0.65, 0.33, 0.76, 0.72, 0.72), strict=True)
        )
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1, error_if_nonfinite=True)
        opt.step()
        sched.step()
        if step in (1, steps) or step % 400 == 0:
            history.append([step, round(float(loss.detach()), 6)])
            print(history[-1], flush=True)
    results = {k: evaluate(base, net, v) for k, v in tests.items()}
    print([(k, v["passed"], v["count"]) for k, v in results.items()], flush=True)
    payload = torch.load(ROOT / "adapters" / (PREVIOUS + ".pt"), map_location="cpu", weights_only=True)
    with dest.open("xb") as f:
        torch.save({**payload, "reader": net.state_dict()}, f)
    write_report(
        report,
        dict(
            seed=seed,
            steps=steps,
            draws=draws,
            parent=cfg["sha256"],
            sources={**cfg["sources"], Path(__file__).name: digest(Path(__file__))},
            training=len(training),
            inputs=signature(training),
            params=cfg["params"],
            extra=len(new),
            voice=cfg["voice"],
            sha256=digest(dest),
            history=history,
            results=results,
            scope="Rehearsal on established families, 66% noun embedding resampling. Contrast excludes wording already in training and includes observed failures. All prior sets are now development sets. Four access conditions per question.",
        ),
    )


if __name__ == "__main__":
    run()
