"""Teach clause coverage, objections to a presumed instruction, and passive forms."""

import json
from random import Random

import torch
from torch.nn import functional as F

from .word_contrast_fit import (
    CONDITIONS,
    LIMIT,
    ROOT,
    SCHEMA,
    SOCIAL_DEV,
    TASK_DEV,
    Contrast,
    acts,
    all_examples,
    config,
    data,
    digest,
    examples,
    exchange_held,
    held,
    items,
    normalize,
    pack,
    probes,
    prompts,
    score,
    signature,
    target,
)
from .word_contrast_fit import NAME as PARENT
from .word_gesture_course import VARIATIONS

NAME = "n1_word_contrast_extent"


def coverage(text, left, end):
    """Training metadata only. Supervise the entire selected clause.

    Generation retains its boundary separator right next to its positive
    clause. Extend to particles and adverbs that belong to the clause.
    """
    if not end:
        return 0, 0
    punctuation = "，,；。！、 ~"
    # Correct orientation even when the introduction has its own comma.
    if end < len(text) and text[end] in punctuation and len(text) - end > 1:
        return 0, end
    if left and text[left - 1] in punctuation:
        return left, len(text)
    return left, end


def pairs(r):
    p = lambda s: r.choice(s.split("|"))
    h = p(
        "|||||等一下，|不是，|我说|欸，|嘿|那么|刚才|不对，|诶|那个|小猫，|猫咪|喂，|哎，|这回|咦，|小家伙|刚刚|我问一下|我想问问|好啦，"
    )
    end = p(
        "|||||呢|吗|啊|嘛|呀|哦|啦|么|好不好|哇|好嘛|？|啊？|呀？|好不好呀|吧|就好|就行了|一下就好|就可以了|就够啦|就可以了呀|好嘛|吧喵|吧，喵|试试吧"
    )
    for k, (verb, _) in VARIATIONS.items():
        v = p(verb)
        q = p("你|你来|你去|猫咪|你给我|你过来|你再|小猫|你赶紧|你也|你直接|你先")
        yield (
            h
            + p(
                "我|我刚才|我啥时候|我什么时候|我刚刚|是我|刚才我|难道我|我刚才有|我有|我有说|我说过|我什么时候说过|是我说|我说|我几时|我有说过|我有说要|我要求过吗，我"
            )
            + p("让|要|叫|请|要求|说想让|说要|说要让")
            + q
            + v
            + p("我|我|我|我一会儿|我啊|我一下|我一遍|我一次|我吗|我啦|我呢")
            + p(
                "了吗|了么|了吗？|了嘛|吗？|么？|了没有|过吗|了吗喵|是不是|了不|过么|了啊？|来着吗|了呀？|了吗啊"
            )
            + p("||？|？|!|！"),
            "none",
        )
        yield (
            h
            + p(
                "你以为|你觉得|你怎么觉得|你为什么认为|你说|是你以为|你觉得刚才|你为什么觉得|你说是不是|谁让|我什么时候说|怎么会觉得"
            )
            + p("我想要|我会让|我想让|我要|我会要|我让|我喜欢|我请|我需要")
            + q
            + v
            + "我"
            + end,
            "none",
        )
        yield (
            h
            + p(
                "我没说要|我没有说|我没讲|我没有说过|我从来没说过|我没说过|我没提过|我没说|我可没说要|我刚才没说|没有说过|我不记得自己说过"
            )
            + p("让你|叫你|你|要你|想让你|希望你|我想让你|我打算让你|我要你|我想你|我希望你|让猫猫")
            + v
            + "我"
            + end,
            "none",
        )
        yield (
            h
            + p("先别|你别|别忙着|不要再|不要|先不|别|可别|不必|你不用|不用")
            + p(
                "给自己找理由|跟自己过不去|给你找借口|给我找借口|找托词|给我瞎想|给自己找借口|老给你自己找理由|总说没事|照顾别人|装不知道|问我为什么|给你自己找台阶|一直说话|胡思乱想|讲大道理|给我下定义|替我想当然|替我做决定|以为我在生气|老说你喜欢我|乱猜我在想什么|不开心|道歉|吵架|太着急|跟我争辩|找借口|跟我谈这个|着急|说这些|再往下猜了|误解我了|自作多情|害怕|胡说|这样理解|放弃|说话|解释|这样说|突然安静了"
            )
            + end,
            "none",
        )
    yield (
        h
        + p(
            "我先说|听我说|我给你讲|听我说完|你听好了|你先听我说|听清楚|我要说明一下|先听清楚了|等我说完|你得听完|别急着回答"
        )
        + "，"
        + p("不要|别|你别|你先不要|不用|千万别|别把|不要把")
        + p(
            "把这个当指令|执行|听到我说抱抱就真的抱我|下面的话当成请求|把后半句当命令|把它当作指示|把我下一句当要求|照着做|把这件事当真|我刚才说的当真|这句当成指令|当成命令|做动作|把它当成要求|继续理解错了|真去做"
        )
        + end,
        "none",
    )


def vivid(r):
    p = lambda s: r.choice(s.split("|"))
    sep = p("，|，|，|，|，|。|,|！|，|；|，|，|，|，|，|，|、|，")
    h = p(
        "|||||||好啦|嘿嘿|欸，|今天|现在|那|这次|小猫|猫猫，|小家伙，|宝贝，|小猫咪|好啦，|来|咱们|好，|那就|没关系，|请|先|还是|那个，|好吧|嗯，|小乖|嗯嗯|喵，|小家伙|小猫，|喵喵，"
    )
    end = p(
        "|||||喔|就好|就够啦|可以嘛|好嘛|哦|好不|好不好|呢|啊|呀|吧|嗯|怎么样|好吗|好么|吧喵|就行|就够了|就好了|就可以啦|就行了|这样就好|就够|就很好啦|就成|就可以了|好不好嘛|好不好呀|一下就行|行不|好不好呀|就满足啦|吧！"
    )

    def row(good, k):
        refuse = p(
            "先不要|先不|不需要|别再|我不想|我不需要|你先不用|先别急着|不要再|别|不用|不必|先别|不要|不想|先不用|你就别|我也不想你|别再忙着|先不着急|不用你|不用再|我不要|不用急着|我不想你|不要再提|暂时别|你别"
        )
        neg = (
            refuse
            + p(
                "劝我|分析|说教|给我建议|多说|给方案|说你的解决办法|提问题|继续开解我|帮我想主意|讲道理|聊天|给我讲大道理|出主意|谈心|说太多|讲故事|说别的|聊玩具|说那些糟心事|说不愉快的事|谈之前的事|聊刚才的事|提伤心的事|说那些难受的事|提刚才的不愉快|聊最近不开心的事|谈工作的事|说过去的事|谈之前的玩具|说坏消息|再问|说那些伤心的事|提那些事|说不开心的事|提那些坏事|提我的心事|管我为什么|猜我的心思|去问别人"
            )
            + p("||了|啦|呀|咯")
        )
        if r.random() < 0.54:
            return h + neg + sep + good + end, len(h + neg + sep), len(h + neg + sep + good + end), k
        return h + good + end + sep + neg, 0, len(h + good + end), k

    for k, (v, _) in VARIATIONS.items():
        v1 = p(v)
        yield row(
            p(
                "我有点累|我很难受|心里很乱|我不太开心|我有些难过|我有点心烦|我现在|我今天|我突然|现在有点烦|好失落|很伤心|我有点儿不舒服|我有点不高兴|好累|心情不好|我有点难过|我只|有点委屈|好委屈|我|我也|有些不开心"
            )
            + p(
                "想被你|想要你|想让你|希望你|就想你|想要你来|只想被你|只想你|还想被你|需要你|想你|就想要你|只想让你|只需要你|想叫你|想让小猫"
            )
            + v1
            + p("|||我|一下|下|一小会儿|一会儿|一会|一下下"),
            "actor_" + k,
        )
        yield row(
            p(
                "你|猫猫|请|可以|希望你|你来|就|让你|我想让你|小猫来|来|给我|你给我|是你|你先|还是你|只要你|可以请你|猫咪||"
            )
            + v1
            + "我"
            + p("|||一会|一下吧|一下|两下|一下下"),
            "actor_" + k,
        )
        yield row(
            p(
                "我|我来|来，让我|让我|轮到我|换我|我也来|是我|还是我|就我|我也|我想|交给我，我来|我可以|人家也想|让我来|那我|我要|希望我能"
            )
            + v1
            + "你"
            + p("||||一会儿|一下|一小会儿|一下下"),
            "user_" + k,
        )
    yield row(
        p(
            "我|让我|这回我|我也来|让我来|这次我|我想|我先|该我|换我|我要|我就|我可以|我要来|我打算|我来|我要亲手"
        )
        + p("抱着|搂着|抱住|抱紧|搂住|抱|环着|轻轻抱着|抱住|搂紧|抱着|搂着|轻轻搂着|抱好")
        + p("你|你|你|你|猫猫|小猫|猫咪")
        + p(
            "睡|睡觉|打个盹|睡会儿|走|坐一会|睡一觉|打瞌睡|休息|眯一下|待一会儿|坐下|休息一会|睡一小会|等一会|待着|歇会儿"
        ),
        "user_hug",
    )
    yield row(
        p(
            "我给你|我来给你|让我给你|我来|让我来给你|我可以给你|我给小猫|让我帮你|来，我给你|给你|我帮你|我来帮你|我想给你|我来替你|来让我|我用手给你|我给你轻轻"
        )
        + p(
            "梳梳毛|摸摸头|揉揉头|挠下巴|摸摸耳朵|撸一撸毛|摸你的脑袋|顺顺毛|挠挠头|摸一下脑袋|摸摸小脑袋|摸摸脸|摸摸耳朵尖|揉耳朵|摸爪子|摸一下耳朵|摸摸脑袋|揉揉你的小脑瓜"
        ),
        "user_touch",
    )
    yield row(
        p(
            "你伸出|请用|拿|用你|请你拿|用你的|用|就用|拿你|把你|请拿你|麻烦用你的|用小猫的|拿你的|你就用|用那双"
        )
        + p("手|爪爪|小手|猫爪|垫子|软肉垫|粉爪子|小爪|软软的小爪子|小肉垫|小爪子|猫爪子|肉垫|爪子")
        + p(
            "摸一下|碰碰|轻轻揉揉|碰一碰|揉揉|轻轻摸一下|挠挠|摸摸|按按|按一下|拍一下|蹭蹭|轻轻碰碰|蹭一下"
        )
        + p(
            "我|我一下|我的头|我脸颊|我的掌心|我手心|我的手|我的小脑袋|我手背|我的头发|我的头顶|我脑门|我的手心|我的额头|我的脑袋"
        ),
        "actor_touch",
    )
    yield row(
        p(
            "说几句|说点|给我说点|我希望能听你说点|想让你说说|想听|给我来点|只需要给我几句|说些|只想听点|说一些|想听你说几句|你说两句|说两句|说一句|讲几句"
        )
        + p(
            "鼓励我的|夸我的|表扬我的|夸奖我的|夸夸我的|夸赞我的|赞美我的|夸我的|鼓励人心的|夸我的|夸夸我的"
        )
        + p("好话|话|赞美|话语|好听的话|真心话|实话|话|话吧"),
        "actor_praise",
    )


def build(seed, n):
    r = Random(seed + 7)
    groups = data(seed, n)
    update = [(t, *coverage(t, l, z), *rest) for t, l, z, *rest in groups["joint"]]
    groups["joint"] = update
    blocked = {
        normalize(t)
        for t, *_ in [
            *held(),
            *acts(),
            *examples(),
            *all_examples(),
            *probes(),
            *prompts(),
            *exchange_held(),
            *items(),
        ]
    }
    blocked.update(normalize(t) for t in SOCIAL_DEV + TASK_DEV)
    extra = {}
    for _ in range(n):
        for t, k in pairs(r):
            extra[t] = (0, 0, k, "protect")
        for t, l, z, k in vivid(r):
            extra[t] = (l, z, k, "parts")
    for t, (l, z, k, g) in extra.items():
        if not 0 < len(t) <= LIMIT or normalize(t) in blocked:
            continue
        for i in sorted({r.randrange(1, len(CONDITIONS)), 1 if r.random() < 0.75 else 0}):
            y = target(k, CONDITIONS[i])
            groups[g].append((t, l, z, i, *[col.index(v) for col, v in zip(SCHEMA, y, strict=True)]))
    return groups


def train(seed=701344, n=1800, steps=2100):
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.manual_seed(seed)
    ck = ROOT / "adapters" / (NAME + ".pt")
    dest = ROOT / "results" / ("train_" + NAME + ".json")
    if ck.exists() or dest.exists():
        raise FileExistsError(ck)
    cfg = config(PARENT)
    groups = build(seed, n)
    m = Contrast.load(PARENT).net
    rows = []
    regions = []
    for k, b in dict(old=36, turn=15, single=23, joint=28, parts=21, protect=16).items():
        rows.extend(groups[k])
        regions.append((len(rows) - len(groups[k]), len(rows), b))
    print(len(rows), flush=True)
    x, o, c, y, tags = pack(rows)
    opt = torch.optim.AdamW(
        [
            dict(params=m.relevance.parameters(), lr=0.00125),
            dict(
                params=[v for k, v in m.named_parameters() if not k.startswith("relevance.")],
                lr=0.000377,
            ),
        ],
        weight_decay=0.008,
    )
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=0.000018)
    m.train()
    for step in range(1, steps + 1):
        j = torch.cat([torch.randint(a, b, (n,)) for a, b, n in regions])
        w = int(x[j].ne(0).sum(1).max())
        *z, t = m(x[j, :w], o[j, :w], c[j])
        gold = tags[j, :w]
        loss = 1.9 * F.cross_entropy(t.transpose(1, 2), gold, ignore_index=-1)
        # Encourage locally consistent tags except where the intended action changes.
        keep = (gold[:, 1:] == gold[:, :-1]) & gold[:, 1:].gt(0)
        p = t.softmax(2)
        loss += 0.25 * ((p[:, 1:] - p[:, :-1]).abs().sum(2) * keep).sum() / keep.sum().clamp_min(1)
        for v, s in zip(z, y[j].T, strict=True):
            pos = v.gather(1, s[:, None])[:, 0]
            alt = v.masked_fill(F.one_hot(s, v.shape[1]).bool(), -1e4).amax(1)
            loss = loss + F.cross_entropy(v, s) + 0.043 * (4.6 + alt - pos).relu().mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        sched.step()
        if step % 500 == 0:
            print(step, float(loss.detach()), flush=True)
    saved = torch.load(ROOT / "adapters" / (PARENT + ".pt"), weights_only=True, map_location="cpu")
    saved["net"] = m.state_dict()
    with ck.open("xb") as f:
        torch.save(saved, f)
    here = Contrast.load(NAME).net
    result = dict(
        original=score(here, [(t, k, "") for t, k in held()]), contrast=score(here, list(items()))
    )
    for k, v in result.items():
        print(k, v["total"], flush=True)
    report = dict(
        seed=seed,
        steps=steps,
        draws=n,
        training=len(rows),
        counts={k: len(v) for k, v in groups.items()},
        params=cfg["params"],
        voice=cfg["voice"],
        sha256=digest(ck),
        parent=cfg["sha256"],
        inputs=signature(rows),
        sources={**cfg["sources"], "word_contrast_extent.py": digest(ROOT / "word_contrast_extent.py")},
        development=result,
        scope="Boundary refinements based on contrast development errors. Dev is a repeated diagnostic. Speaker, episode and scope judged separately. Expression head frozen.",
    )
    with dest.open("x", encoding="utf8") as f:
        json.dump(report, f, ensure_ascii=False, allow_nan=False, indent=2)


if __name__ == "__main__":
    train()
