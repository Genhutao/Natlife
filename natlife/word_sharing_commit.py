"""Balance short reactions, complaint fragments and conditional read-backs after transfer."""

from collections import Counter
from pathlib import Path
from random import Random

import torch
from torch.nn import functional as F

from .word_sharing_fit import pack
from .word_sharing_merge import (
    EMPTY,
    KNOWN,
    LATER,
    ROOT,
    Sharing,
    actors,
    calibration,
    checks,
    contrasts,
    controls,
    digest,
    evaluate,
    holdout,
    normalize,
    rebuild,
    signature,
    source,
    write_report,
)
from .word_sharing_merge import NAME as PARENT
from .word_sharing_merge import PARENT as FIRST

NAME = "n1_word_sharing_commit"


def replay(seed, n):
    r = Random(seed)

    def p(t):
        return r.choice(t.split("|"))

    for _ in range(n):
        for k, bank in (
            (
                "ask",
                "想吃|我也要吃一点|我想吃吃|我想吃|也想吃|我想尝一下|我也想尝|想尝一口|我也吃吃|我要吃吃|俺想吃|我也要吃点|我也想要吃|给我吃|想要吃|我想尝尝看|俺也想吃|那我也要吃|我也想吃一点|我也想吃吃|我也好想吃|分我吃点|我也馋了，给我分一口|我也要吃一口|我也要来点吃的|让我尝尝|我要吃一点|让我蹭一口|能蹭一口不|我想蹭个吃的|我也嘴馋了给我吃点|一人一半，我也想吃|我也想吃，能分我点吗|给我也尝一尝|给我也匀一口|让我也吃一小口|你也分我一点|咱们平分吧我也要吃|别吃独食也让我尝尝|让我也尝一尝行不行",
            ),
            (
                "decline",
                "拿走不要了|不吃啦|你拿回去我不要|我不想吃|还给你不想吃|收起来吧|不吃了谢谢|这份收回吧|我不想要了|收回吧，我不吃啦|都收回去吧|不要了，拿走|给你拿回去|我不要还是你吃|你把它拿走|把它收起来吧|收回去吧我不吃|不用了我不吃|不要你分了|收回吧|算了拿回去|留着自己吃就行|收回去，我不要|我不吃了，你拿回去吧|拿回去吧我不吃了|不用喂我了|你收回去吧|不吃啦还给你|我不吃了还给你|我不吃，拿回去|放回去我不吃了|我不想吃了收起来",
            ),
            (
                "receive",
                "我这就接住|我接过来了|接了接了|接到啦|我伸手接过|（接过来）|嘿接到了|我接过来了啊|我刚接了|我赶紧接过来|我就接过来了|我接过去|我现在接过来|我已经接过来啦|我接下了|我马上接过来|我伸手接过来|我接过|我这就拿过来|我马上接住|我就接过来|我把它接过来|我用手接过来|我这就接|接过来啦|接过来|收到了哦|我拿到了|接到手里了|我刚刚拿到了|吃到了哦|吃到了喵|拿到手里啦|我收下了，谢谢",
            ),
            (
                "history",
                "我说我拿到了吗|我亲口说过我吃到了吗|我有说过吃到了么|我说过已经拿到了吗|我刚才讲我收下了吗|我刚说收到没|我有说过我拿到吗|我说了收到了吗|你记得我说过收到吗|我是不是真拿到啦|我到底收到没|你送过来了没|你真的有分我吗|是谁给谁递东西|刚才谁把吃的递给了谁|你还记得是你喂我还是我喂你吗|哪个喂了哪个|刚刚是谁给对方吃的|刚才是谁递吃的|刚才是谁把食物给了谁",
            ),
            (
                "other",
                "你前天吃的什么|你昨天吃了什么|你最近吃什么|你这两天吃了什么|你之前吃过哪些零食|你上周吃过啥|最近都吃什么|我该吃什么|猫能吃吗|为什么你不能吃|我想吃药|我也要吃饭了|我想吃什么来着|你想吃啥|我可以吃那个吗|我想不吃|我不要听你讲话|你好可爱|你在说什么|我也要摸摸|我也想摸|我也想吃东西怎么办|我接到了电话|我已经收到了快递|我收到消息|我正在吃饭|我不会吃|你接过来|我拿到什么了|我也要|你也要吃嘛|我想要|你要吃吗|我也想|给我留点消息|我之前有没有说过我喜欢吃什么|我喜欢吃什么|我吃啥|我昨天想吃什么|我今天吃到了什么|昨晚你吃了啥|我吃饭了|我吃了解药|我想吃掉你|小猫真可爱|我是小猫|你之前怎么说的|你好|我爱你",
            ),
        ):
            q = (
                p(
                    "|||||好|我说|那|哦|我说，|来，|欸|喵|诶|嘿，|嗯嗯|呀，|好吧|小猫|啊，|好的，|这个，|那好|好呀|来吧"
                )
                + p(bank)
                + p(
                    "||||||呀|哦|！|喵|唔|！！|啦|！喵|啊|啊！|嘿嘿|了|哎|呗|吧|~|呢|喔|嘛|喵！|吖|呀！|谢谢"
                )
            )
            st = r.choice(KNOWN + ([EMPTY] * 8 if k in ("ask", "other") else []))
            yield q, st, k, "", False


def run(seed=291467, n=3780, steps=1000):
    path = ROOT / "adapters" / (NAME + ".pt")
    dst = ROOT / "results" / ("train_" + NAME + ".json")
    if path.exists() or dst.exists():
        raise FileExistsError(NAME)
    torch.set_num_threads(2)
    torch.manual_seed(seed)
    before, ck = source(PARENT)
    cfg, _ = source(FIRST)
    post, _ = source(LATER)
    train, val = rebuild(cfg)
    seen = {normalize(t) for t, *_ in train}
    tests = dict(
        previous=val,
        replay=[x for x in checks() if normalize(x[0]) not in seen],
        controls=list(controls()),
        transfer=list(holdout()),
    )
    keys = {normalize(t) for rs in tests.values() for t, *_ in rs}
    data = {}
    r = Random(post["seed"])
    for i in range(post["draws"]):
        for s, k in contrasts(r):
            u = normalize(s)
            if u in seen or u in keys:
                continue
            c = r.choice(KNOWN + ([EMPTY] * 6 if k in ("other", "ask", "protest", "sad") else []))
            data[u] = (s, c, "protest" if k == "sad" else k, "", k == "sad")
    hold = set(r.sample(sorted(data), 1500))
    old = [x for k, x in data.items() if k not in hold]
    assert signature(old) == post["inputs"]
    tests["holdout"] = [x for k, x in data.items() if k in hold]
    tests["narrator"] = list(actors())
    dev = list(calibration(seen | keys | set(data)))
    assert signature(dev) == before["calibration"]
    blocked = seen | keys | set(data) | {normalize(t) for t, *_ in dev}
    added = {normalize(x[0]): x for x in replay(seed, n) if normalize(x[0]) not in blocked}
    reserved = set(r.sample(sorted(added), 780))
    tests["short"] = [x for k, x in added.items() if k in reserved]
    short = [x for k, x in added.items() if k not in reserved]
    print(len(short), Counter(x[2] for x in short), flush=True)
    rows = train + old + short
    net = Sharing.load(PARENT).reader
    x, o, c, y = pack(rows)
    opt = torch.optim.AdamW(net.parameters(), lr=0.00021, weight_decay=0.004)
    anneal = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=0.000015)
    log = []
    for step in range(1, steps + 1):
        b = torch.cat(
            [
                torch.randint(len(train), (86,)),
                torch.randint(len(train), len(train) + len(old), (30,)),
                torch.randint(len(train) + len(old), len(rows), (31,)),
            ]
        )
        w = int(x[b].ne(0).sum(1).max())
        net.train()
        z = net(x[b, :w], o[b, :w], c[b])
        loss = 0
        for logits, t, weight in zip(
            z, y[b].T, (1, 0.35, 0.67, 0.47, 0.64, 0.38, 0.3, 0.3), strict=True
        ):
            valid = t.ne(-100)
            if valid.any():
                loss = loss + weight * F.cross_entropy(logits[valid], t[valid])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1, error_if_nonfinite=True)
        opt.step()
        anneal.step()
        if step % 250 == 0 or step in (1, steps):
            log.append([step, round(float(loss.detach()), 5)])
            print(log[-1], flush=True)
    results = {k: evaluate(net, v) for k, v in tests.items()}
    print([(k, x["passed"], x["count"]) for k, x in results.items()], flush=True)
    with path.open("xb") as f:
        torch.save({**ck, "reader": net.state_dict()}, f)
    sources = {
        **before["sources"],
        **{k: digest(ROOT / k) for k in ("word_sharing_merge.py", Path(__file__).name)},
    }
    write_report(
        dst,
        dict(
            seed=seed,
            n=n,
            steps=steps,
            parent=before["sha256"],
            sha256=digest(path),
            sources=sources,
            inputs=signature(short),
            additional=len(short),
            training=len(rows),
            history=log,
            results=results,
            scope="Mixed short reactions with replay of both longer courses. Earlier evaluations inform family design. Short split holds out strings, not lesson families. No physical transfer.",
        ),
    )


if __name__ == "__main__":
    run()
