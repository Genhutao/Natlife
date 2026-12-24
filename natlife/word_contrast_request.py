"""Minimal pairs: a directive, a question about the directive, and a denial.
With equal action vocabulary, request status must be predicted from scope.
"""

import json
from random import Random

import torch
import torch.nn.functional as F

from .word_contrast_replay import (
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
    teaching,
)
from .word_contrast_replay import NAME as PARENT
from .word_gesture_course import VARIATIONS

NAME = "n1_word_contrast_request"


def without(r):
    p = lambda s: r.choice(s.split("|"))
    h = p(
        "|||||||喂|诶|嗯|那个|小猫|小家伙|猫猫|猫咪|请问|喵，|你说|所以|我问问|刚才|刚刚|那|然后|那请问|好吧|欸|不对，|真的|等一下，|啊？|好，|现在|我想知道|我说"
    )
    end = p("||||||嘛|喵|呢|来着|啦|啊|呀|啊？|啊！|么|喔|？|！|吗|呀喵")
    for k, (verbs, past) in VARIATIONS.items():
        verb = p(verbs)
        prev = p(past)
        # A short question disputes a request. It does not enact its contents.
        yield (
            h
            + p(
                "我|我|我有|我刚才|我先前|我刚刚|是我|我之前|难道我|我什么时候|我几时|我啥时候|我哪有|我什么时候说过"
            )
            + p("要|叫|让|求|请|要求|有说让|让|有让|让|说要|说过让")
            + p("你|你|你|你|你来|你再|小猫|你先|猫咪|你去")
            + verb
            + p("我|我|我|我一下|我一会儿")
            + p("了吗|了么|了吗|了嘛|了没有|了没|了啊？|了吧？|了吗？|过吗|了吗啊|了么？|了吗喵|没有")
            + end,
            "none",
        )
        yield (
            h
            + p(
                "我让你|请你|你|给我|你先|你来|那你|我想你|我想让你|可以请你|换你|我叫你|我希望你|由你|要你|你能来|你过来|请你来|我想要你|我想你来|想让你|我希望你能|"
                + "||"
            )
            + verb
            + "我"
            + p("||||呗|啊|嘛|吧|一下|好不好|好吗|行不行|好么|可以不|可以吗|好了|一下吧|试试|来着|好嘛"),
            "actor_" + k,
        )
        a, b = r.choice([("你", "我"), ("我", "你")])
        yield (
            p(
                "之前|刚才|前面|上回|刚刚|我问刚才|刚刚到底|刚才咱俩|刚才这下|刚才这回|是|刚刚是|之前是|前面那次|上次|刚才是|我问你刚才"
            )
            + a
            + p("有没|有没有|是否|是不是|到底有没有|真的|是不是在")
            + prev
            + b
            + end,
            "recall_" + k,
        )
        verb0 = p(
            dict(touch="摸|蹭|揉|碰|拍", hug="抱|搂", praise="夸|表扬|鼓励", comfort="哄|安慰|安抚")[k]
        )
        yield (
            h
            + p(
                "刚才|刚刚|前边|上次|刚才到底|前面|刚刚是|刚才这回|上一回|之前|刚才我们两个|之前是|你说刚才|方才|上回"
            )
            + a
            + verb0
            + "没"
            + verb0
            + p("|过|到|着")
            + b
            + end,
            "recall_" + k,
        )
        yield (
            p(
                "我没说|她说，|他问|我没说过|你没说|别说我|你觉得|他说|如果|假如|复述|重复|她问我|小马刚才说|我只是问|我只是开玩笑说|这句话是|我不是在说|翻译这句话：|别人说|我从没说过"
            )
            + p("让你|我让你|要你|我想你|你|我叫你|请你|你要|想让你|我希望你")
            + verb
            + "我"
            + end,
            "none",
        )
    yield (
        h
        + p(
            "先别|不要|不许|别|别再|你先别|先不要|不要再|不用|别总|不要总|先不要再|你别|请不要|你不用|不可以再"
        )
        + p("蹭|摸|拍|碰|抱|蹭我|碰我|蹭了|哄|夸|夸我|摸我|蹭蹭|揉|挠|抱抱|安慰|搂|蹭|摸摸|蹭蹭我|抱我")
        + p("了|了|了|啦|我了|了啊|了呀|啦喵|我啦|下去了|了哦|了吧|啦啦|了呀喵|今天了")
        + end,
        "stop",
    )
    yield (
        h
        + p(
            "刚才|上次|刚刚|先别说话，刚才|先不说玩具，刚刚|别提别的，我问你刚才|我在问刚才|上回|前面|之前|刚才到底|我想问你，刚才|我就想知道刚才|先不聊别的，刚才|刚才咱俩"
        )
        + p("谁|谁在|是谁|谁先|到底是谁|你|我|刚刚谁")
        + p("搂着|抱着|哄|摸|安慰|夸奖|奖励|夸|抱|拍了拍|夸了|摸了|安慰了|哄过|抱的|抱了|鼓励了")
        + p(
            "她|他|小宇|阿珊|叔叔|米米|露露|小玲|阿布|小陈|小马|小狗|我哥哥|你朋友|罐头|那个孩子|小芳|豆豆|我妹妹|小禾|她们|妈妈|哥哥|我姐|小花|乐乐|弟弟|你自己|她自己|朋友|我同学"
        )
        + end,
        "none",
    )


def course(seed, n):
    groups = teaching(seed, n)
    r = Random(110 + seed)
    blocks = {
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
    blocks.update(normalize(t) for t in SOCIAL_DEV + TASK_DEV)
    seen = set()
    for _ in range(1680):
        for t, k in without(r):
            z = normalize(t)
            if z in blocks or z in seen or not z or len(t) > LIMIT:
                continue
            seen.add(z)
            for j in sorted({r.randrange(1, len(CONDITIONS)), r.randrange(len(CONDITIONS)), 1}):
                y = target(k, CONDITIONS[j])
                groups["request"].append(
                    (t, 0, 0, j, *[col.index(v) for col, v in zip(SCHEMA, y, strict=True)])
                )
    return groups


def train(seed=615753, n=1300, steps=975):
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.manual_seed(seed)
    ck = ROOT / "adapters" / (NAME + ".pt")
    dest = ROOT / "results" / ("train_" + NAME + ".json")
    if ck.exists() or dest.exists():
        raise FileExistsError(ck)
    cfg = config(PARENT)
    groups = course(seed, n)
    m = Contrast.load(PARENT).net
    rows = []
    regions = []
    for k, b in dict(
        old=26, turn=14, single=16, joint=20, parts=13, protect=13, crisp=18, request=21
    ).items():
        rows.extend(groups[k])
        regions.append((len(rows) - len(groups[k]), len(rows), b))
    print(len(rows), flush=True)
    x, o, c, y, tags = pack(rows)
    opt = torch.optim.AdamW(
        [
            dict(params=m.relevance.parameters(), lr=0.00038),
            dict(
                params=[v for k, v in m.named_parameters() if not k.startswith("relevance.")],
                lr=0.000188,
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
        sources={
            **cfg["sources"],
            "word_contrast_request.py": digest(ROOT / "word_contrast_request.py"),
        },
        development=result,
        scope="Distinguish a directive from asking whether one was given. Keep old labels even for contested examples. Dev is a repeated diagnostic. Speaker, episode and scope judged separately. Expression head frozen.",
    )
    with dest.open("x", encoding="utf8") as f:
        json.dump(report, f, ensure_ascii=False, allow_nan=False, indent=2)


if __name__ == "__main__":
    train()
