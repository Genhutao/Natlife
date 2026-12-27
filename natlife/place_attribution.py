"""Learn which position evidence a follow-up is asking for.

Keep the existing question model, memory and confidence thresholds. Match
place and person contrasts to the same entities across adjacent examples.
"""

import json
import random
from hashlib import sha256
from pathlib import Path

import torch
from torch.nn import functional as F

from .claims_train import batch
from .concept_train import ROOT
from .continual import digest
from .place_view import SCHEMA, Lens
from .place_view_ellipsis import sample as replay
from .place_view_lessons import Phrase
from .statement_source_course import item, name, pick, site
from .statement_source_spans import entity


def group(r):
    def p(s):
        return pick(r, s)

    obj = entity(r, item, (1, 2, 2, 3, 3, 4, 5))
    loc = entity(r, site, (1, 2, 2, 3, 3, 4))
    who = entity(r, name)
    intro = p(
        "|||||||那|对了，|等一下，|刚才|你说说，|我想知道|再问一下，|麻烦说一下，|刚刚|你还记得|这个，|我想问一下|可我想知道|关于刚才的说法，|说具体些，|请问|所以|据你的记录，"
    )
    end = p("|||？|?|？|呀|啊|呢|来着|吗|呀？|啊？|，你记得吗|，能说清吗|呢？|来着？")
    middle = p("在|还在|被放在|落在|搁在|就在|就放在|放在|藏在|摆在")
    prop = "X" + middle + loc
    what = p("关于X的消息|X的位置|X的事|X这件事|X这个消息|X的下落|X在那儿的说法")
    place = p("好像|果真|到底|可以肯定|确实|其实|真的|当真|真|真就|现在|确定|还|仍然|肯定|一直|目前|")
    target = p(
        "这件事|这条消息|这个结论|这个说法|这句话|消息|这个事|这个信息|那一条|这件事的消息|这个传闻|这条线索"
    )
    q = r.choice(
        (
            p(
                "谁说|是谁说|哪位说|谁讲|谁提过|谁告诉你|谁说过|你听谁说|你从谁那儿听说|听哪个人说|你说谁说过|是谁先说的，|谁说的，|哪个人说|据谁说|谁告诉你的，"
            )
            + prop,
            prop
            + p(
                "是谁说的|是谁告诉你的|这话是听谁讲的|哪位说过|，是谁讲的|，从谁那儿听来的|是听哪位说的|，话是谁说的|，消息哪来的|这个说法哪来的|最早是谁传的|你是听谁讲的|的消息是谁传的|这是谁说的|，这是谁告诉你的|这话出自谁|，原话是谁的"
            ),
            what
            + p(
                "是听谁说的|原来是谁说的|是谁说的|是谁先提出来的|听谁讲的|最早由谁提起|哪来的|，有出处吗|最早出自谁"
            ),
            p(
                "谁最早说|谁说过|你听谁说过|是哪个人说的|谁说的|谁是源头|最开始谁说的|原本是谁告诉你的|一开始谁说的|谁是最初的知情人|谁是原话的主人|谁先提的|谁把话传出来的|你听谁讲的|哪一个人最先说的|原话出自谁|消息是谁给的|源头那个人叫什么|信息来源是哪一位"
            ),
            target
            + p(
                "是谁最早说的|最初哪里来的|最初的出处是谁|的来源是哪个人|是哪儿听来的|是听谁讲的|最开始是谁讲的|最初谁在传|的原始来源是谁|的源头是哪位|来自谁|是谁提供的|源自谁的说法|哪里来的"
            ),
            p("谁是|请说说谁是|能告诉我谁是|谁才是")
            + target
            + p("的源头|的原始来源|的最初来源|的来源|的第一位发布者|最早的讲述者"),
        )
    )
    truth = r.choice(
        (
            "X" + place + middle + loc,
            place + prop,
            p(
                "可以确定|是不是真的|你确定|你能确认|能确认|会不会|有没有证据证明|怎么知道|你有把握|是否确定|是不是真有这回事，"
            )
            + prop,
            prop
            + p(
                "是真的吗|有证据吗|这个说法准不准|有没有根据|的说法属实吗|已经核实过了吗|这件事能确定吗|靠不靠谱"
            ),
            "X"
            + p(
                "实际在哪里|真实的位置是哪里|真的还在那吗|现在确切在哪|最后确认放哪儿了|到底在哪边|在什么位置来着"
            ),
        )
    )
    other = r.choice(
        (
            (
                "agent",
                p("谁确认过|谁核对过|谁亲眼看见|谁亲自证实了|谁去核实过|谁证实|谁查过|谁去确认了")
                + prop,
            ),
            ("agent", what + p("是谁确认的|谁核实过|由谁核查|找谁核对过|谁亲自去看过")),
            (
                "outer",
                what
                + p("最后是谁转告你的|是谁直接转述给你的|最外面是谁传的话|最后一层是谁|谁最后告诉你的"),
            ),
            ("holder", p("谁猜|谁以为|谁误以为|谁觉得|谁自己认为|谁相信|谁曾误会|谁心里想着") + prop),
            (
                "skip",
                p(
                    "是谁让你这么想的|谁说我难过了|上次的食物是谁给的|你是不是在解释自己的感受|是谁告诉你我在演戏|你说的是哪一种|到底谁先说的喜欢|你怎么会以为我不高兴|在这里工作的有谁|谁说我不爱了|你确定要下班吗|谁说自己不开心|你最近很忙是真的吗|你现在是在想什么|最后到底谁赢了|谁拿着X|X原来是谁的|谁把X带走了|谁把X拿走了|谁带着X|谁搬走了X|你在哪|你是谁"
                ),
            ),
            ("assert", who + p("说|说过|告诉我|提到|传话说|跟我讲|告诉大家，|跟我说，|当时说") + prop),
        )
    )
    result = []
    for act, form in (("nearest", q), ("truth", truth), other):
        text = intro + form.replace("X", obj) + end
        if len(text) > 94:
            continue
        if act in ("skip", "assert") or "X" not in form:
            result.append(Phrase(text, act))
        else:
            start = len(intro) + form.index("X")
            result.append(Phrase(text, act, (start + 1, start + len(obj), 0, 0, 0, 0)))
    return result


def examples(r):
    rows = []
    for _ in range(5):
        rows.extend(group(r))
    rows.extend(replay(r) for _ in range(32 - len(rows)))
    r.shuffle(rows)
    return rows


def train(name="n1_place_view_attribution", seed=935027, steps=3400):
    src = random.Random(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    path = ROOT / "adapters" / (name + ".pt")
    report = ROOT / "results" / ("train_" + name + ".json")
    if path.exists() or report.exists():
        raise FileExistsError(name)
    parent = "n1_place_view_ellipsis"
    fingerprint = sha256()
    model = Lens.load(parent).train()
    model.emb.requires_grad_(False)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=0.00048, weight_decay=0.006)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=0.00007)
    history = []
    total = good = 0
    for i in range(1, steps + 1):
        rows = examples(src)
        for row in rows:
            fingerprint.update(
                (json.dumps((row.text, row.intent, row.slots), ensure_ascii=False) + "\n").encode()
            )
        x, y = batch(rows)
        pred = model(*x)
        loss = sum(
            F.cross_entropy(z, k, label_smoothing=0.007) for z, k in zip(pred[:3], y[:3], strict=True)
        )
        loss += (
            2
            * (
                F.cross_entropy(pred[-1].flatten(0, 1), y[-1].flatten(), reduction="none")
                * torch.where(y[-1].flatten() > 0, 3.0, 0.38)
            ).mean()
        )
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
        opt.step()
        sched.step()
        with torch.no_grad():
            good += int(
                torch.stack(
                    [
                        (z.argmax(-1) == target).view(32, -1).all(-1)
                        for z, target in zip(pred, y, strict=True)
                    ]
                )
                .all(0)
                .sum()
            )
        total += 32
        if i % 200 == 0 or i == steps:
            history.append(dict(step=i, correct=good, count=total))
            print(history[-1], flush=True)
            good = total = 0
    torch.save(dict(model=model.state_dict(), schema=SCHEMA), path)
    report.write_text(
        json.dumps(
            dict(
                seed=seed,
                steps=steps,
                items=steps * 32,
                trainable=sum(p.numel() for p in params),
                source=digest(Path(__file__)),
                parent=digest(ROOT / "adapters" / (parent + ".pt")),
                sha256=digest(path),
                train=history,
                training_sha256=fingerprint.hexdigest(),
                scope="Synthetic examples. Development feedback informed the curriculum. Counts here are in training.",
            ),
            indent=2,
        )
        + "\n",
        encoding="utf8",
    )


if __name__ == "__main__":
    train()
