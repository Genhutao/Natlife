"""Rehearse compact bidirectional pairs together with scope contrasts."""

import json
from random import Random

import torch
from torch.nn import functional as F

from .word_contrast_course import NOUN
from .word_contrast_extent import (
    CONDITIONS,
    LIMIT,
    ROOT,
    SCHEMA,
    SOCIAL_DEV,
    TASK_DEV,
    Contrast,
    acts,
    all_examples,
    build,
    config,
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
from .word_contrast_extent import NAME as PARENT
from .word_gesture_course import VARIATIONS

NAME = "n1_word_contrast_replay"


def crisp(r):
    p = lambda s: r.choice(s.split("|"))
    h = p(
        "||||||哦，|好|嗯|欸|猫猫|猫咪|乖|那|小猫，|那你|那么|好吧，|现在|宝贝|啊|你先|小家伙，|麻烦|接下来|要不|哎，|请|那就|你|我说|你看|好啦，|对了，"
    )
    e = p(
        "||||||啊|诶|啊？|吗|么|啦|呢|吧|呀|呀？|啊喵|啦喵|好不|好不好|行吗|喵|喔|好嘛|呗|吧喵|呢喵|呀喵|哦|了|啦！|啦？|～|来着"
    )
    for k, (verbs, past) in VARIATIONS.items():
        v = p(verbs)
        v1 = p(
            dict(
                hug="抱|搂|抱抱|抱着|抱紧",
                comfort="哄|安慰|哄哄|安抚",
                touch="蹭|摸|碰|挠|拍|蹭|揉|贴|挠挠",
                praise="夸|夸我|夸奖|表扬|鼓励",
            )[k]
        )
        yield (
            h
            + p(
                "别|先别|不要再|不要|先不要|别再|不要老|别老|别一直|不许|不要总|不用|别|别|不准再|别继续|别总"
            )
            + v1
            + p("啦|了|了|了|我|了啦|我啦|我了|啦|了吧|啦喵|了啊|了呀|||了嘛")
            + e,
            "stop",
        )
        a, b = r.choice([("你", "我"), ("我", "你")])
        lead = p(
            "||||||||刚才|之前|前面|你说|我问你|刚刚|刚才咱俩|你记得|到底|那刚刚|究竟|上回|这次|是|刚刚是|难道是|真的是"
        )
        if r.random() < 0.6:
            v2 = p(past)
            yield (
                h
                + lead
                + p("是|是|是|是|是|到底是|究竟是|还是||")
                + a
                + v2
                + b
                + p("还是|还是|了还是|，还是|还是|还是说|呢还是|吗还是|呀还是|或者是|又或是")
                + b
                + v2
                + a
                + e,
                "recall_" + k,
            )
        else:
            yield (
                h
                + lead
                + p("是谁|谁在|谁|谁|谁先|是哪个先|没听清谁|到底谁|谁刚才|是谁在")
                + p(past)
                + p("谁呀|谁|谁|谁的|谁了|谁来着|谁呢|谁嘛|谁先")
                + e,
                "recall_" + k,
            )
        yield (
            h
            + p("刚才|之前|先前|刚刚|刚才到底|刚才有|还记得|我问你刚才|刚刚是|我想问刚刚|我只问刚才")
            + a
            + p("有没有|是不是|有没|真有|是不是先|有|刚才有没有|是怎么|还记得怎么")
            + p(past)
            + b
            + e,
            "recall_" + k,
        )
        yield (
            h
            + lead
            + p("谁|谁在|是谁|谁先|上次是谁|你|我|你刚刚|是谁要|她|刚才谁")
            + v
            + p(
                "他|她|小吴|我妈|我爸|他俩|青青|林林|妮妮|弟弟|阿飞|诸葛亮|小雪|陆晓|刘明|小狗|小白|小新|小李|自己|爸爸|朋友|我朋友|哥哥|他们|那个人|别人|我妹妹"
            )
            + e,
            "none",
        )
        yield (
            h
            + p(
                "咱们|我们|我想|那就|来|能不能|现在|还是|我想我们|继续|那就还是|接着|我们再来|咱们还是|不如|我们继续"
            )
            + p("说说|聊聊|说回|聊回|回到|重提|回顾|谈谈|讨论一下")
            + p(
                "上次|之前|前面|刚才|刚刚|上回|这次|那会儿|之前那个|刚才那个|刚才那次|上回的|刚刚那次|前面的|刚才那回的|刚才的"
            )
            + p(NOUN[k])
            + p(
                "||吧|的事儿|的事情|那个话题|这件事|那一回|那件事|的事|这事|的那个话题|这个话题|这个事吧"
            )
            + e,
            "refocus_" + k,
        )
    yield (
        h
        + p(
            "我抱起|我把你抱起来|抱起你|轻轻抱起小猫|把小猫抱过来|我靠近你|我蹲下来|我俯下身|我俯身|给你|帮你|我给你|先搂住你|抱着你|我摸一下你|我轻轻|我帮你|抱起|我把你抱在怀里|伸手|我伸出手|我一边抱你一边|我来给你|来给你|抱起猫猫|我走过来"
        )
        + p(
            "|||猫咪|小猫|猫猫|小猫咪|，|然后|，然后|轻轻地|轻轻|伸手|，轻轻|小猫，|小猫咪，|轻轻地|接着"
        )
        + p(
            "摸摸|挠一挠|揉了揉|拍拍|摸|摸摸看|揉揉|轻轻摸摸|摸一下|摸一摸|摸了摸|挠挠|摸摸|摸了摸|碰碰|搔搔|捏捏"
        )
        + p(
            "头|你的头|耳朵|下巴|小耳朵|猫耳朵|头发|脸|鼻子|脑袋|小脑袋|小爪子|小肉垫|猫爪|头顶|脑门|耳朵尖|肚子|脑瓜"
        )
        + e,
        "user_touch",
    )
    yield (
        h
        + p("我给你|我要给你|我来|让我给你|我来给你|给你|给你|给你|我给你轻轻|给你稍微|我也想给你")
        + p("摸摸|揉一下|摸一摸|摸|碰碰|摸一下|揉揉|挠挠|轻轻摸摸|挠|挠一下|搓一搓|揉一揉")
        + p("脑袋|耳朵|耳朵|头|手|小爪子|爪子|爪爪|下巴|脑袋|额头|背|小脑袋|肚皮|小耳朵|耳朵尖")
        + e,
        "user_touch",
    )
    yield (
        h
        + p(
            "不要|不用|别|别再|不用再|先别|别急着|不需要|别光|不要再|别一直|请不要|别总|你不用|别打算|你先别"
        )
        + p(
            "跟我说应该怎么办|让我应该怎么做|告诉我该怎么解决|建议我做事|教我应该怎么做|试着替我想办法|教我该怎么办|告诉我怎么解决问题|让我去做这做那|给我出主意|给我提建议|帮我做决定|跟我讲道理|帮我分析|想办法|说那么多|管我应该怎么办|说我该怎么做|劝我冷静一点|想这么多|跟我说大道理|跟我讲那些|告诉我答案|给我出谋划策|教我怎么办|重复建议|指挥我|评价我|说教|再抱我了|哄我了|再安慰我|抱着我了|摸我了|摸了"
        )
        + p("，|。|，|，|，|！")
        + p(
            "先|我只想让你|我希望你|就|只要|你就|只需要|不如|请你|先静静地|你只要|好好|静静|安静地|安静|你能不能|就先|就安静地|默默|默默地|静静地|安安静静|安安静静地|你先|在旁边|在我身边|||"
        )
        + p(
            "听着|听我说|陪在身边|陪我|陪着我|陪着|待在旁边|听我说话|当个听众|陪我待一会|陪我坐着|陪我待着|待一会儿|陪会儿|守着我|听我说完|让我自己说|听我念叨|听我吐槽|听我讲完|让我说话|让我说完|陪一下我"
        )
        + p(
            "就好啦|就行了|就很好了|就可以了|就好|就好|就行|好吗|行不|够啦|就够啦|就好吧|就够了|就够了呀|好嘛|就行唷"
        )
        + e,
        "listen",
    )
    yield (
        h
        + p("你|你就|你先|先|好好|你只要|你只需要|就|只要|想让你|你只用||")
        + p("陪着|陪着我|听着|听我讲|听我说|听我说完|听我说说|陪我一会儿|听我讲完|安静听着|陪我坐坐")
        + p("，|，|。|！")
        + p("先别|不需要|不用|不要|别|不必|不用再|先不用|暂时不需要|先不要|别急着")
        + p(
            "给建议|提意见|插话|教我|出主意|开导我|给主意|拥抱|打断|指导|分析|劝我|提建议|说教|表扬我|讲道理|给思路|给答案|出声|回答|给方案|说怎么办|建议|打断我|评价|做什么|发表观点|发表看法"
        )
        + e,
        "listen",
    )


def teaching(seed, n):
    groups = build(seed, n)
    r = Random(seed * 2)
    exclude = {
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
    exclude.update(normalize(t) for t in SOCIAL_DEV + TASK_DEV)
    extra = {}
    for _ in range(1536):
        for t, k in crisp(r):
            h = normalize(t)
            if h in exclude or not h or len(t) > LIMIT:
                continue
            if h in extra and extra[h][1] != k:
                del extra[h]
                exclude.add(h)
                continue
            extra[h] = (t, k)
    for t, k in extra.values():
        for j in sorted({r.randrange(1, len(CONDITIONS)), r.randrange(len(CONDITIONS)), 1}):
            y = target(k, CONDITIONS[j])
            groups["crisp"].append(
                (t, 0, 0, j, *[col.index(v) for col, v in zip(SCHEMA, y, strict=True)])
            )
    return groups


def train(seed=512890, n=1260, steps=1210):
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.manual_seed(seed)
    ck = ROOT / "adapters" / (NAME + ".pt")
    dest = ROOT / "results" / ("train_" + NAME + ".json")
    if ck.exists() or dest.exists():
        raise FileExistsError(ck)
    cfg = config(PARENT)
    groups = teaching(seed, n)
    m = Contrast.load(PARENT).net
    rows = []
    regions = []
    for k, b in dict(old=26, turn=14, single=16, joint=20, parts=13, protect=13, crisp=37).items():
        rows.extend(groups[k])
        regions.append((len(rows) - len(groups[k]), len(rows), b))
    print(len(rows), flush=True)
    x, o, c, y, tags = pack(rows)
    opt = torch.optim.AdamW(
        [
            dict(params=m.relevance.parameters(), lr=0.00052),
            dict(
                params=[v for k, v in m.named_parameters() if not k.startswith("relevance.")],
                lr=0.000241,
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
        loss = 0.70 * F.cross_entropy(t.transpose(1, 2), gold, ignore_index=-1)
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
        sources={**cfg["sources"], "word_contrast_replay.py": digest(ROOT / "word_contrast_replay.py")},
        development=result,
        scope="Mix brief interactions, third-party questions and listening with prior clause contrast. Dev is a repeated diagnostic. Speaker, episode and scope judged separately. Expression head frozen.",
    )
    with dest.open("x", encoding="utf8") as f:
        json.dump(report, f, ensure_ascii=False, allow_nan=False, indent=2)


if __name__ == "__main__":
    train()
