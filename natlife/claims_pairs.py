"""Train near-neighbour events with an identical core and different evidence.

Neither the reader nor its contrastive loss receives entity dictionaries or
an answer. The training batch groups different speech acts for the same
proposition. Legitimate checks and bare facts compete with proposals and hearsay.
"""

import json
import random
from pathlib import Path

import torch
from torch.nn import functional as F

from .claims import ACTIONS, FACT, SCHEMA, ClaimReader
from .claims_lessons import ASK, LABEL, VERBS, item, literal, pick, render
from .claims_train import batch
from .claims_wide import EVENTS, FIRST, TYPES, date, noun, sample
from .concept_train import ROOT
from .continual import digest
from .statement_source_course import site
from .statement_source_spans import entity


def contrast(r):
    p = lambda s: pick(r, s)
    rel = p("venue|venue|venue|venue|birthday|birthday|date|time|price|length|colour|name")
    x = item(r, rel)
    v = literal(r, rel)
    if rel in ("venue", "date", "time", "length"):
        x = (
            p(
                "大型|今年的|区里|第三届|青年|跨校|年度|露天|校园|慈善|新生|临时|户外|夏日|城郊|夜间|小组|市级|周日|周末|朋友的|||||||||||"
            )
            + r.choice(FIRST)
            + r.choice(EVENTS)
        )
    actor = entity(r, noun)
    if rel == "venue":
        v = r.choice((v, site(r), noun(r) + r.choice(TYPES), entity(r, site, (2, 3, 4))))
    elif rel == "birthday":
        x = entity(r, noun)
    if rel in ("birthday", "date"):
        v = date(r)
    label = "X" + p("的||的|的|的") + p(LABEL[rel])
    subject = label + p("是|定为|为|已经定在|就在|就是|是|定在|现在是|在|是|是") + "V"
    if r.random() < 0.53:
        subject = p(VERBS[rel][0])
    lead = p("想起来了，|等一下。|昨天，|有件事，|刚才，|对了，|说一下，|对，|哦，|||||||||||||")
    tail = p("。|。|！|，我刚知道|，记着这件事吧|，跟你说一下|哦|呀||||")
    if rel == "venue" and r.random() < 0.64:
        subject = (
            "X"
            + p("就在|在|将会在|安排在|是到|最终在|定于|会在|预定在|准备在|在")
            + "V"
            + p("办|举行|开场|举办|碰面|办的|举行的|开|举办的|进行|开始|举行|举办")
        )
    if rel == "birthday" and r.random() < 0.28:
        subject = "X" + p("过生日是|的生日落在|的出生日期是|生日是在|的生日在") + "V"
    reported = p(
        "听说|我听说|我听说啊，|听人说|听别人说，|听讲|据说|有传闻称|好像有人提到|外面都在说|听到风声说|有消息说|据传|传言说|据说啊，|传闻里说|听来的消息是|我只听人讲|大家都说|消息说|听人提起|P说|P说，|P刚说|P告诉我，|P跟我说|P说过|P在聊天时说|P表示|据P透露，|P和我讲过|P说是|我听P说|有人说，|P曾对我说|P在群里说，|P昨天提到|P发消息说"
    )
    check = p(
        "是我亲自查的，|已核对，|核查了档案，|刚和当事人对过，|经过核实，|我已经亲自确认|我查证了，|我查过记录，|我向办事处确认过，|本人核对过，|我找本人核实了，|正式公布，|我对照了记录，|看了资料才知道，|经主办方核实，|我向本人确认，|核实结果显示，|看完公告才知道，|翻了一下档案，|我在名单上查到了，"
    )
    pretend = (
        p(
            "假定|假设|姑且当|倘若|我们举个例子，|如果|暂时假设|仅作假设，|不妨设想|打个比方，|我说如果|先设定|比方说|暂时当成"
        )
        + subject
        + p(
            "，那就好办了|，能行吗|，到时候再说|，咱先不着急|，只是设想而已|，就按这个做准备|，咱们可以计划一下||"
        )
    )
    amended = p(
        "需要改一下，|修正一下，|我现在更正，|我重新说，|刚才弄错了，|刚说错了，|原来的消息有误，|更正为，|我改口，|更新下消息，|纠正刚刚的话，"
    )
    question = p(
        "X"
        + p("又|呢，|那边|这回|到底|现在|最终|究竟|具体||")
        + p(VERBS[rel][1]).removeprefix("X")
        + "|"
        + label
        + p(
            "确定了没|能明确吗|你知道了没|现在你知道吗|你能肯定了吗|能说了吗|你还记得不|能说一下不|是不是定了|你现在能说出来了吗|这次你知道了吗|还记得吗|现在定下来了没|你能确认吗|定在哪儿了|我有给你讲过吗|有结论了吗|能确定下来了吗"
        )
        + "|"
        + label
        + p("是|最终定在|换成|现在是|究竟是|到底是")
        + p(ASK[rel])
    )
    if rel == "venue" and r.random() < 0.55:
        question = p(
            "X在哪里举办|X到底在哪儿举行|X去哪里参加|X要在啥地方开|X应该到哪参加|X的场地最后定在什么地方|X场地定哪了|X准备上哪办|X的地点是在什么地方|X的举办地你能确定吗|X是在哪儿开的|X在何处举办|X定在哪个会场|X的地点你知道了么|X地点确认没|X要在哪里举行|X最后办在哪儿|X定下来要在哪办|X到哪儿办|X定在哪里了"
        )
    if rel == "birthday" and r.random() < 0.56:
        question = p(
            "X又是哪天过的生日|X的生日呢，能说出来吗|X呢，什么时候过生日|X又什么时候过生日|X生日的日子记得不|X生日在什么时候来着|X过生日那天是几号|X的生日是几月几日呀|X的生日你能给个准话不|X出生的日子你知道了吗|X生日的日期你还记得吗|X具体几号过生日|X究竟哪天过生日|X这边呢，生日是几号|X生日定下来是哪天了"
        )
    request = (
        p(
            "我来问下|所以，|那么|提示一下，|你现在知道|我想问一下|再问你一遍，|那|那你跟我说说|顺带问一句，|换个人，|我说的是|这回你知道|打岔问下，|说说看|我再确认一遍，||||||"
        )
        + question
        + p("？|啊|呢|呀|来着？|，说给我听听|，按现在为准|，能不能回答|，说出具体的|？")
    )
    if rel == "venue" and r.random() < 0.65:
        replacement = label + p("换到|换成|调整到|变为|改到|已经换到|改为|调整为|这回改成|改在") + "V"
    else:
        replacement = subject
    core = (
        ("report", reported + subject),
        ("conditional", pretend),
        ("verified", check + subject),
        r.choice((("statement", subject), ("corrected", amended + replacement))),
    )
    lessons = [render(lead + s + tail, op, rel, "individual", x, v, actor) for op, s in core]
    lessons.append(render(request, "ask", rel, "individual", x))
    return lessons


def run(steps=3800, seed=904078):
    parent = "n1_claims_v4"
    name = "n1_claims_pairs"
    path = ROOT / "adapters" / (name + ".pt")
    report = ROOT / "results" / ("train_" + name + ".json")
    if path.exists() or report.exists():
        raise FileExistsError(path)
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    r = random.Random(seed)
    model = ClaimReader.load(parent).train()
    model.emb.requires_grad_(False)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=0.00048, weight_decay=0.006)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=0.00005)
    hist = []
    direct = [ACTIONS.index(x) for x in FACT]
    seen = right = 0
    for i in range(1, steps + 1):
        rows = [v for _ in range(3) for v in contrast(r)] + [sample(r) for _ in range(17)]
        x, y = batch(rows)
        out = model(*x)
        scores = sum(
            F.cross_entropy(z, v, label_smoothing=0.007) for z, v in zip(out[:3], y[:3], strict=True)
        )
        ptr = F.cross_entropy(out[-1].flatten(0, 1), y[-1].flatten(), reduction="none")
        p = out[0][:15].softmax(-1)[:, direct].sum(-1).view(-1, 5)
        separation = F.relu(0.92 + p[:, :2] - p[:, 2:4]).mean()
        loss = scores + 2 * (ptr * torch.where(y[-1].flatten() > 0, 2.0, 0.5)).mean() + 0.7 * separation
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
        opt.step()
        sched.step()
        with torch.no_grad():
            seen += len(rows)
            right += int(
                torch.stack(
                    [
                        (z.argmax(-1) == v).view(len(rows), -1).all(-1)
                        for z, v in zip(out, y, strict=True)
                    ]
                )
                .all(0)
                .sum()
            )
        if i % 200 == 0 or i == steps:
            hist.append(dict(step=i, count=seen, correct=right))
            print(hist[-1], flush=True)
            seen = right = 0
    torch.save(dict(model=model.state_dict(), schema=SCHEMA), path)
    report.write_text(
        json.dumps(
            dict(
                seed=seed,
                steps=steps,
                items=steps * 32,
                groups=steps * 3,
                progress=hist,
                parent=digest(ROOT / "adapters" / (parent + ".pt")),
                source=digest(Path(__file__)),
                sha256=digest(path),
                scope="Paired synthetic propositions. Reported and direct speech held apart. Counts during training only.",
            ),
            indent=2,
        )
        + "\n",
        encoding="utf8",
    )


if __name__ == "__main__":
    run()
