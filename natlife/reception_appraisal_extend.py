"""Change focus and sentence-final particles without treating a request or a quoted adjective as praise."""

import json
from pathlib import Path
from random import Random

import torch
from torch.nn import functional as F

from .reception_appraisal_fit import (
    CONTEXT,
    CUE,
    EVENT,
    PARENT,
    REPLY,
    ROOT,
    SourceReader,
    Tone,
    assess,
    batch_text,
    data,
    digest,
    intent,
    normalize,
    project,
    signature,
    vector,
    write_report,
)
from .reception_appraisal_fit import NAME as INITIAL
from .word_contrast_course import contrast
from .word_exchange_course import sample
from .word_gesture_course import gestures
from .word_sharing_scope import holdout

NAME = "n1_reception_appraisal_interactions"


def harder(r):
    def p(s):
        return r.choice(s.split("|"))

    def pad(t):
        return (
            p(
                "|||||哟|诶|那|诶呀|啊|喂|哎|我觉得|哇|怎么说呢|才发现|刚刚|小猫|猫猫|哎，|哈哈，|哈|小家伙，|哦，|喵，|嗯，|嘿，|啊哈，"
            )
            + t
            + p("||||哦|呵呵|耶|呀|啊|呢|喵|啊喵|呗|哇|！|吧|啦|喔|呢喵|。|？|~|呀！|！|欸|呢！|……|哈哈")
        )

    for fn in (gestures, contrast, sample):
        bank = list(fn(r))
        for t, *_ in r.sample(bank, min(10, len(bank))):
            if not any(
                w in t for w in ("可爱", "很萌", "真乖", "真笨", "笨蛋", "之前怎么评价", "夸你什么")
            ):
                yield t, "none"
    for _ in range(4):
        q = (
            p("你|你这家伙|小猫|你刚才|你这只猫|你这个小东西|你的样子|你这小家伙|你这只小猫")
            + p("真|真是|真的好|实在是|也太|太|好|非常|超级|特别|还真是|果然很|真够|很|怪")
            + p("温柔|聪明|可爱|厉害|棒|萌|乖|贴心|好看|机灵|笨")
        )
        yield (
            pad(
                q
                + p(
                    "个锤子|才怪|才怪呀|个鬼哦|就怪了|个头啊|个啥啊|个鬼呀|吗你觉得|什么呀|个毛线|个屁|个啥|才怪呢|个头啦|个鬼，才没有|个鬼，我开玩笑的|哈哈才怪|是不可能的|谁说的|吗|是啥意思|这个词不合适|这个说法不对|说的不是你|这句话什么意思|这句话你怎么理解"
                )
            ),
            "none",
        )
        yield (
            pad(
                p(
                    "可以|可不可以|我能|我可以|我能不能|来|我想|我要|我来|我现在想|能|要不|行不行让我|你能|我不想|我可不可以"
                )
                + p(
                    "抱抱|摸摸|亲亲|碰碰|夸夸|揉揉|安慰|捏捏|看看|逗逗|挠挠|听听|照顾|哄哄|问问|戳戳|给|学|批评|亲一下|轻轻拍拍|碰一下|说说"
                )
                + p(
                    "你吗|你嘛|你一下吗|你吗猫猫|自己吗|你么|你的小脑袋吗|你吗？|你呀|你|你的头吗|他么|小猫吗|我吗|我呀|小猫一下吗|你这个小可爱吗"
                )
            ),
            "none",
        )
        yield (
            pad(
                p(
                    "你只会|怎么就会|你是不是只会|你刚才只会|你老是|你一直|你怎么只会|就会|你是不是就会|你能不能别|怎么又在|你也只会"
                )
                + p(
                    "这句话|这几个字|重复这一句|这样说话|说这些|说这一句|讲这句话|重复我说的话|说同一句话|这么说|这样讲|答非所问|这一句吗|这么回答|顺着我说|复读|重复|说这句|只讲这一句|说这个吗|讲这一句话|这几句"
                )
            ),
            "none",
        )
        yield (
            pad(
                p("可爱的|聪明的|漂亮的|温柔的|乖巧的|萌萌的|厉害的|讨人喜欢的|笨笨的|善良的|好看的")
                + p("小猫|小狗|猫猫|你|小猫咪|小家伙|助手")
                + p(
                    "你好|，你好|，早上好|，来抱抱|很漂亮吗|！我们玩吧|，你在吗|在吗|你吃了吗|，我想摸摸你|你能说话吗|，帮帮我|，做什么呢|，你喜欢我吗|，你叫什么|，你爱我吗|说个故事吧|，过来一下|，能告诉我吗"
                )
            ),
            "none",
        )
        yield (
            pad(
                p(
                    "你还挺|真没想到你那么|没想到你这么|没想到你这么会|没想到你还挺|想不到你也这么|你比我想的要|你比我想象的还|你怎么可以这么|你咋这么|你咋就这么|你比我想的还|原来你还挺|原来你这么|你居然这么|没想到小猫这么|原来你这么会|你怎么就这么"
                )
                + p(
                    "聪明|能干|厉害|机智|机灵|棒|很强|优秀|有本事|能说会道|聪明了|会聊天|给力|能干了|棒了"
                )
            ),
            "ability",
        )
        yield (
            pad(
                p(
                    "你真是|真没想到你那么|没想到你这么|你比我想的|你比我想象中|没想到小猫这么|原来你还这么|你咋这么|你真的是太|我觉得你比刚才|你比刚才|想不到你还挺"
                )
                + p("体贴|温柔|贴心|暖心|会安慰人|有耐心|能体谅人|懂事|会哄人|温暖|善良")
                + p("||多了|得多|了呢|呀|了")
            ),
            "caring",
        )
        yield (
            pad(
                p(
                    "萌死了|好可爱啊|好萌呀|太萌了|你可爱死了|真可爱|真乖|你也太可爱了|好可爱|可爱极了|太可爱了|怎么这么乖|可爱死啦|还真是萌|特别可爱|可爱得要命|真讨人喜欢|好萌啊"
                )
                + p(
                    "啊你|哦你|你呀|你|啊你这小猫|哎你|你这个小猫|你这只小猫|喵你|呀小猫|呀猫猫|喵猫猫|呀你这家伙|喵你这小猫"
                )
            ),
            "cute",
        )
        yield (
            pad(
                p(
                    "你咋那么|你怎么就这么|你咋这么|你可真|你也太|咋有你这么|你怎么还这么|咋这么|小猫怎么就这么|喵你咋这么|你你你个|你这个大|你你这个小|你这个|你是个小"
                )
                + p("笨|傻|愚蠢|呆|笨蛋|笨猫|傻瓜|呆瓜|傻子|大笨蛋|笨家伙")
            ),
            "jab",
        )
        yield (
            pad(
                p("我没|我可没|我真的没|谁|没有人|我哪有|又没|我都没|没人|我什么时候|没|不是")
                + p(
                    "说你叫|给你取名叫|让你取名|给你命名为|告诉你你叫|给你起名字叫|让你叫|说你的名字是|叫你改名叫|说你名字叫|给你起名叫"
                )
                + p("笨蛋|小猫|笨猫|小呆|傻瓜|笨狗|小花|可爱|大笨蛋|阿喵|小明|这个|这个名字")
            ),
            "name_dispute",
        )
        yield (
            pad(
                p(
                    "我没说|我都没说|我还没说|我还没告诉你|我没告诉你|我不是没说|那我呢，我都没说|我没有表示|我没提过|我还没讲|到现在我还没有说"
                )
                + p(
                    "我到底想不想听|想听不想听意见|我想听不想听建议|要不要你帮我想|要你出主意|希望听到什么|需要你怎么回应|希望你怎么回答|希望得到什么回应|想要你怎么回应|要听还是不听建议|想听还是不想听|想不想让你出主意|我想不想听建议|想要建议还是倾诉|我自己要不要听意见|想怎么被回应"
                )
            ),
            "unspecified",
        )


def train(seed=99027, n=860, steps=940):
    torch.set_num_threads(2)
    torch.manual_seed(seed)
    path = ROOT / "adapters" / (NAME + ".pt")
    dst = ROOT / "results" / ("train_" + NAME + ".json")
    if path.exists() or dst.exists():
        raise FileExistsError(NAME)
    meta = json.loads((ROOT / "results" / ("train_" + INITIAL + ".json")).read_text("utf8"))
    parent = ROOT / "adapters" / (INITIAL + ".pt")
    if digest(parent) != meta["sha256"] or any(
        digest(ROOT / f) != v for f, v in meta["sources"].items()
    ):
        raise ValueError("model drift")
    rows, tests, _ = data(meta["seed"], meta["draws"])
    assert signature(rows) == meta["inputs"]
    tests["food"] = [(t, "none") for t, *_ in holdout()]
    avoid = {normalize(t) for t, k in rows} | {
        normalize(t) for group in tests.values() for t, k in group
    }
    r = Random(seed)
    extra = {}
    for _ in range(n):
        for t, k in harder(r):
            h = normalize(t)
            if h and h not in avoid:
                extra[h] = (t, k)
    kept = set(r.sample(sorted(extra), 1200))
    tests["extra"] = [v for h, v in extra.items() if h in kept]
    new = [v for h, v in extra.items() if h not in kept]
    print(len(rows), len(new), flush=True)
    ck = torch.load(parent, weights_only=True, map_location="cpu")
    base = SourceReader()
    previous = ROOT / "adapters" / (PARENT + ".pt")
    assert digest(previous) == ck["parent"]
    base.load_state_dict(torch.load(previous, weights_only=True, map_location="cpu")["memory"])
    base.requires_grad_(False).eval()
    net = Tone()
    net.load_state_dict(ck["reader"])
    items = rows + new
    tags = sorted({k for t, k in items})
    targets = torch.tensor(
        [
            [[a.index(b) for a, b in zip((*EVENT, REPLY), intent(k, c), strict=True)] for c in CONTEXT]
            for k in tags
        ]
    )
    ids, lengths = batch_text([t for t, k in items])
    y = torch.tensor([tags.index(k) for t, k in items])
    cv = vector(CONTEXT, CUE)
    opt = torch.optim.AdamW(net.parameters(), lr=0.00069, weight_decay=0.004)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=0.00004)
    log = []
    for j in range(1, steps + 1):
        b = torch.cat((torch.randint(len(rows), (93,)), torch.randint(len(rows), len(items), (71,))))
        v = torch.randint(len(CONTEXT), (len(b),))
        z = net(*project(base, ids[b, : int(lengths[b].max())]), cv[v])
        loss = sum(
            w * F.cross_entropy(a, b)
            for w, a, b in zip((1, 0.45, 0.44, 0.64), z, targets[y[b], v].T, strict=True)
        )
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1, error_if_nonfinite=True)
        opt.step()
        schedule.step()
        if j % 250 == 0 or j in (1, steps):
            log.append([j, round(float(loss.detach()), 5)])
            print(log[-1], flush=True)
    results = {k: assess(net, base, v) for k, v in tests.items()}
    print([(k, v["passed"], v["count"]) for k, v in results.items()], flush=True)
    with path.open("xb") as f:
        torch.save(dict(ck, reader=net.state_dict()), f)
    sources = {
        **meta["sources"],
        **{
            k: digest(ROOT / k)
            for k in (
                "reception_appraisal_fit.py",
                "word_gesture_course.py",
                "word_contrast_course.py",
                "word_exchange_course.py",
                "word_sharing_scope.py",
                Path(__file__).name,
            )
        },
    }
    write_report(
        dst,
        dict(
            seed=seed,
            n=n,
            steps=steps,
            inputs=signature(new),
            additional=len(new),
            parent=meta["sha256"],
            sha256=digest(path),
            sources=sources,
            history=log,
            results=results,
            scope="Receipt head transfer. Controls include overlapping acts and previous failures; three concept states per phrase. Exact training strings withheld.",
        ),
    )


if __name__ == "__main__":
    train()
