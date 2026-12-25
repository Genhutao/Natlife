"""Distinguish reports, alternatives and questions by jointly learning both boundaries.

Only the attribution-specific weights are updated. Rehearse original speakers and
reject changes to previously fitted support, emotion and expression networks.
"""

import json
from pathlib import Path
from random import Random

import torch
from torch.nn import functional as F

from .reception_people import named
from .reception_source_fit import (
    CUES,
    ROOT,
    SourceReader,
    batch_text,
    dataset,
    digest,
    evaluate,
    gold,
    normalize,
    preserve,
    signature,
    write_report,
)
from .reception_source_fit import NAME as PARENT
from .reception_source_fit import PARENT as BASE

NAME = "n1_affective_reception_questions"


def details(r):
    def p(s):
        return r.choice(s.split("|"))

    def wrap(t):
        return (
            p(
                "||||||对了，|你说|现在|刚才|我想知道|那|所以|你还记得|那你觉得|你记得|你知道|对了|我问一下，|我问的是|说说看，|刚刚|记得|能不能说说|我想问，"
            )
            + t
            + p("||||？|?|呢|呀|吗|啊|喵|呢？|来着|啊？|呀？|吧|呢喵|吧？|对不对")
        )

    def nickname():
        if r.random() < 0.6:
            return p("小|老|阿|大|小小") + r.choice(
                "赵钱孙李周吴郑王冯陈褚卫蒋沈韩杨张孔曹严方周袁徐雷兰林王云丹阳月花宁玲七志玉安黄欣宜红白君小秋雯光利刘星杰文晨翔哲明松崔丁冉颜栀汐唐苗熊咪舟菁米毛蕾仪心平青易轩凡朵珊晓露晴然飞叶彤山佑江燕英亮俊灵西北琪伟"
            )
        return named(r)

    for _ in range(3):
        label = nickname()
        who = p("他|她|对方|那个人|朋友") if r.random() < 0.22 else label
        owner = label if who == label else ""
        need = p("意见|建议|主意|办法|解决办法|看法|指导|安慰|帮助|想法|建议|建议|对策|好主意")
        subject = p("你|我|别人|有人|我们|我也|大家|人|我去|我来|他人")
        for bank in (
            f"想不想听{need}|要不要听一下{need}|喜不喜欢听{need}|愿不愿意听{need}|需不需要{need}|到底想不想要{need}|想不想听取{need}|到底要不要我的{need}|需要不需要{need}|要不要{need}|是想听{need}还是想倾诉|想不想要人给{need}|想不想听点{need}|想听不想听{need}|是不是想听{need}|需不需要我给{need}|想不想让我出个主意|愿意不愿意听{need}|不想听{need}吗",
            f"想听{need}吗|想听听我的{need}吗|需要我给{need}么|希望有{need}吗|要{subject}出主意吗|说想听{need}了吗|想听{subject}提{need}吗|是要{subject}听着吗|需要{subject}给点{need}吗|想让{subject}给{need}吗|需要{subject}提{need}吗|需要{subject}给{need}吗|现在需要{need}吗|说过不想听{need}吗|想听{need}么|愿意听{need}吗|希望听{need}吗|喜欢我提{need}吗",
            "希望我怎么回应|现在想让我怎么回应|需要什么回应|想要什么样的回应|需要我支招吗|希望我提意见吗|要我听着还是要我提意见|说了想让我怎么办嘛|是想倾诉还是听意见|刚刚想不想听意见|需要我给建议嘛|想要建议吗|是想让我听听还是分析一下|想让我怎么帮忙|想不想听办法|要的是倾听还是建议|想不想倾诉|想要哪种回应|需要怎样的陪伴|想得到怎样的回应|想听我出主意吗|要我给出建议吗|刚是不是说不需要办法|是需要我出个主意吗|想要我怎么回应|是不是需要我给点建议",
        ):
            yield wrap(who + p("|||呢，|到底|现在|刚才|刚刚|这次|之前说") + p(bank)), "qp", owner, "pass"
        for sign in ("-", "+"):
            verb = (
                p(
                    "不想听|没想听|不需要|不要|用不着|不希望听见|暂时不想要|不打算听|不想听到|没想要|不想让我给|不想要"
                )
                if sign == "-"
                else p(
                    "喜欢听|想听|想听听|想要|希望听到|需要我给|想让我给|要我给|现在要|想要我给|想听你给点|希望我给点"
                )
            )
            pron = p("他|她|自己|他自己|她自己||")
            simple = p(
                f"{verb}建议|{verb}意见|{verb}想法|{verb}解决方案|{verb}主意|{verb}处理建议|{verb}办法"
            )
            statement = (
                who
                + p(
                    "说|却说|跟我说|刚才和我说|说过|告诉我|给我说|提过|现在跟我讲|对我说|说过，|刚才讲|刚才告诉我|刚才说|刚说|刚讲|是说|亲口说|的意思是|跟我讲"
                )
                + pron
                + p("|||根本|也|就|暂时|这次|今天|现在")
                + simple
            )
            yield (
                p("||||我朋友|今天|嗯|那个|刚刚|我同事|刚才|对了，")
                + statement
                + p("||||。|啊|了|呀|吧|呢|啦|哦|喵|。"),
                "p" + sign,
                owner,
                "pass",
            )
            yield (
                who
                + p("|||现在|其实|就|也|还|这回|这次|暂时|今天|本人|目前|好像|却|倒是|说自己")
                + simple
                + p("||||。|啦|哟|呢|的|哦|了|呀|呢|啊|！"),
                "p" + sign,
                owner,
                "pass",
            )
            yield (
                wrap(
                    who
                    + p("真的|现在|刚才|是不是|也|说过|有没有说|有没有告诉过我|刚才说")
                    + simple
                    + p(
                        "吗|么|了吗|对吧|对不对|是不是|没有|吗？|说过吗|对吗|是吧|是不是这样|来着吗|是吗|么？"
                    )
                ),
                "qp",
                owner,
                "pass",
            )
        yield (
            wrap(
                who
                + p(
                    "想听我唱歌吗|想吃哪样|怎么那么可爱|去哪里了|为什么不喜欢我|是我室友|明天要上学|叫啥|想听故事吗|想不想听笑话|喜欢听什么歌|要不要听段相声|喜欢我吗|喜欢小狗吗|是我的朋友|想听我讲话吗|在做什么|叫我好好休息|好像有点伤心|喜欢吃什么|我刚刚说你可爱了吗|爱自己吗|是不是在夸我|要不要听一首歌|刚去公园|想听歌|帮我提意见|给我出了个主意|给我提了什么建议|今天有点委屈|刚才想了解模型|喜欢别人夸自己吗|想听谁的歌|想听我解释吗|答应了我什么|好不好看|你真好看"
                )
            ),
            "o",
            "",
            "pass",
        )


def fresh():
    for name, bank in [
        ("小雨", "小雨需要人给建议嘛|小雨打算听建议吗|是不是小雨想听听我的建议|小雨不想听我的意见吗"),
        ("阿珍", "阿珍到底需要我出主意不|阿珍刚说希望得到哪种回应|阿珍希望我给个办法吗"),
        ("小罗", "小罗要不要我说说看法|刚刚小罗有没有说不想听建议|小罗想要我当个听众吗"),
        ("小廖", "小廖想听不想听我的建议|小廖有没有说需要我想个办法|那小廖想让我帮她分析吗"),
        ("室友", "我室友想要我直接给主意吗|室友是不是希望听建议|室友要听我给点想法吗"),
        ("", "他刚才有说需要我给建议吗|对方想不想听我的主意|那她是想听还是不想听我的意见"),
    ]:
        for t in bank.split("|"):
            yield t, "qp", name
    for name in ("阿蓉", "小佑", "小崔", "堂妹", "小轩", "小光"):
        yield name + "跟我提过她不想听什么建议", "p-", name
        yield name + "刚刚说想听一听我给的意见", "p+", name
        yield name + "觉得我的主意不错", "o", ""
    for t in (
        "她说她喜欢我",
        "她刚才提出的建议是什么",
        "她问我要不要去听讲座",
        "老师说我不该迟到",
        "我的同事昨天还很难过",
        "你有没有什么建议",
        "他建议我早点睡",
        "她在问我有没有去听歌",
    ):
        yield t, "o", ""


def run(seed=527891, n=1393, steps=1380):
    torch.set_num_threads(2)
    torch.manual_seed(seed)
    path = ROOT / "adapters" / (NAME + ".pt")
    dst = ROOT / "results" / ("train_" + NAME + ".json")
    if path.exists() or dst.exists():
        raise FileExistsError(NAME)

    def old(k):
        return json.loads((ROOT / "results" / ("train_" + k + ".json")).read_text("utf8"))

    cfg = old(PARENT)
    parent = ROOT / "adapters" / (PARENT + ".pt")
    if digest(parent) != cfg["weights"] or any(digest(ROOT / f) != v for f, v in cfg["sources"].items()):
        raise ValueError("parent drift")
    rows, test, retained, _, _ = dataset(Random(cfg["seed"]), cfg["draws"], old(BASE))
    assert signature(rows) == cfg["inputs"]
    test["questions"] = list(fresh())
    test["replay"] = [
        ("阿兰告诉我她不想听建议", "p-", "阿兰"),
        ("小张说他想听建议", "p+", "小张"),
        ("阿兰需要我给建议吗", "qp", "阿兰"),
        ("小张想不想听意见", "qp", "小张"),
    ]
    seen = {normalize(q) for q, *_ in rows}
    avoid = {normalize(t) for group in [*test.values(), *retained.values()] for t, *_ in group} | seen
    r = Random(seed)
    new = {}
    for _ in range(n):
        for row in details(r):
            u = normalize(row[0])
            if u not in avoid:
                new[u] = row
    hold = set(r.sample(sorted(new), 1400))
    test["generated_named"] = [v[:3] for h, v in new.items() if h in hold]
    added = [v for h, v in new.items() if h not in hold]
    print(len(rows), len(added), len(seen & {normalize(t) for t, *_ in test["questions"]}), flush=True)
    ck = torch.load(parent, weights_only=True, map_location="cpu")
    net = SourceReader()
    net.load_state_dict(ck["memory"])
    net.eval().requires_grad_(False)
    for layer in (net.tokens, net.relations, net.position, net.pool, net.span, net.join, net.rule):
        layer.train().requires_grad_(True)
    idx = [p for p in net.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(idx, lr=0.00075, weight_decay=0.005)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=0.000023)
    allrows = rows + added
    ids, lengths = batch_text([t for t, *_ in allrows])
    y = torch.tensor([gold(row)[:6] for row in allrows])
    log = []
    for j in range(1, steps + 1):
        b = torch.cat([torch.randint(len(rows), (79,)), torch.randint(len(rows), len(allrows), (65,))])
        z = net(ids[b, : int(lengths[b].max())], torch.zeros(len(b), len(CUES)))[:6]
        loss = sum(
            w * F.cross_entropy(d, t)
            for w, d, t in zip((1, 0.44, 0.68, 0.64, 0.57, 0.57), z, y[b].T, strict=True)
        )
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(idx, 0.92, error_if_nonfinite=True)
        opt.step()
        sch.step()
        if j % 400 == 0 or j in (1, steps):
            log.append((j, round(float(loss.detach()), 5)))
            print(log[-1], flush=True)
    net.eval()
    for k, w in net.named_parameters():
        if not w.requires_grad and not torch.equal(ck["memory"][k], w):
            raise ValueError("changed prior heads")
    results = {k: evaluate(net, rs) for k, rs in test.items()}
    previous = {k: preserve(net, rs) for k, rs in retained.items()}
    print([(k, x["joint"], x["total"]) for k, x in results.items()], flush=True)
    with path.open("xb") as f:
        torch.save(dict(ck, memory=net.state_dict()), f)
    src = {
        **cfg["sources"],
        **{k: digest(ROOT / k) for k in ("reception_source_fit.py", Path(__file__).name)},
    }
    write_report(
        dst,
        dict(
            seed=seed,
            draws=n,
            steps=steps,
            parent=cfg["weights"],
            weights=digest(path),
            sources=src,
            additional=len(added),
            inputs=signature(added),
            parameters=sum(p.numel() for p in idx),
            prior_overlap={k: sum(normalize(t) in seen for t, *_ in rs) for k, rs in test.items()},
            results=results,
            prior_heads=previous,
            history=log,
            scope="Attribution-only update. Previous support and event outputs frozen. Questions are not writes. Name boundaries and needs must both match for joint score.",
        ),
    )


if __name__ == "__main__":
    run()
