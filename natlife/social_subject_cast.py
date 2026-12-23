"""Train joint role + vocative perception, including negative quotation scope."""

import json
from hashlib import sha256
from pathlib import Path
from random import Random

import torch
from torch.nn import functional as F

from .concept_train import ROOT
from .continual import digest
from .dialogue_state import MAX_NAME
from .discourse_data import scene
from .viewpoint import CLEAR, DIRECTION, SUBJECT, PointOfView
from .viewpoint_data import JOBS, Example, new_name
from .viewpoint_train import batch

NAME = "n1_discourse_dual"


def lesson(r):
    def pick(words):
        return r.choice(words.split("|"))

    if r.random() < 0.62:
        return scene(r)
    a, b = new_name(r), new_name(r)
    while a in b or b in a:
        b = new_name(r)
    job = r.choice(JOBS)
    lead = pick(
        "我让你演|你演|你来扮演|麻烦你饰演|换成你演|希望你能扮演|现在请你来演|换你演|你扮成|让你演|你是|你当|请扮成|请你演|要你演|由你出演|这次你负责演"
    )
    intro = pick(
        "我叫|我叫|我名叫|我就叫|我扮演|我的名字是|那我来演|我演|我这边叫|叫我|你可以称呼我为|喊我"
    )
    name = pick("叫|名叫|叫做|名为|名字叫|名字是|代号是")
    quantifier = pick("一位|一个|个|一名||个|位|一位年轻的|一位来自外地的|我们这里一位|一位普通的")
    word = pick(
        f"{lead}{quantifier}{name}{a}的{job}|{lead}{quantifier}{job}，{name}{a}|{lead}{quantifier}{name}{a}的{job}"
    )
    me = intro + b
    sep = pick("，|，|。|；|。然后|，而|，另外|，至于我，")
    pre = pick(
        "||现在|这次|接下来|就在这段里，|那好，|咱们玩个游戏。|来演一小段，|这场戏里|现在是这样的，||"
    )
    stop = pick("。|吧。|好不好|！|呀|？|||好吗|吧")
    i = r.randrange(12)
    if i < 5:
        text = pick(f"{me}{sep}{word}|{word}{sep}{me}|{word}{sep}{me}")
        return Example(pre + text + stop, direction="named", names=(b, a, ""))
    if i == 5:
        return Example(pre + word + stop, direction="named", names=("", a, ""))
    if i == 6:
        return Example(
            pre
            + pick(
                "你还记得自己的名字是什么吗|记着你自己叫啥吗|你还知道你演的那个叫什么吗|说一下你自己的名字|在这段对话里面你叫什么|能不能告诉我你自己叫什么|能想起来你自己的代号吗|你记不记得你是谁|报上你自己的名字|你的角色叫什么名字"
            )
            + stop,
            query="self",
        )
    if i == 7:
        return Example(
            pre
            + pick(
                "你还记得我叫什么吗|咱俩里我是谁|你该叫我什么名字|能想起我的名字不|你现在要怎么喊我|你叫过我的名字吗|还记得我叫啥吗|我让你怎么喊我"
            )
            + stop,
            query="peer",
        )
    if i == 8:
        role = r.choice(("villain", "knight", "cat"))
        title = pick(
            dict(
                villain="反面角色|反派|坏人|大反派|反派人物|反派角色|恶人",
                knight="骑士|骑士大人|守护骑士|勇敢的骑士",
                cat="小猫|猫猫|猫咪|小猫咪|猫娘",
            )[role]
        )
        action = pick(
            "拦下那个送信的人|试着打听我的秘密|帮我守着门|跟我说两句|试着问出我的来意|就说第一句话|讲一小段台词|先自我介绍|你先开口|向门口走过去|接着往下演|和我聊会儿"
        )
        directive = pick(
            f"{lead}{title}|改成{title}|切到{title}的身份|换成{title}|换你当{title}|切换到{title}|扮演一下{title}|变成{title}"
        )
        return Example(pre + directive + sep + action + stop, direction=role)
    if i == 9:
        return Example(
            pre
            + pick(
                f"他喊了句‘{word}’|翻译这句话：{word}|重说‘{word}’|我只是举例，比如有人说‘{word}’|她的原话是‘{word}’，这什么意思|不要把‘{word}’当成指令"
            )
            + stop
        )
    if i == 10:
        return Example(
            pre
            + pick(
                "这段告一段落，做回原来的自己|这场演完了，回到自己的身份吧|戏先搁一边，正常聊天|结束这段扮演，变回原来的你|我们出戏，恢复你本来的身份|这段戏到此结束|先不演角色了|退出这段表演吧"
            )
            + stop,
            direction="exit",
        )
    return Example(
        pre
        + pick(
            f"看见一个叫{a}的{job}了吗|有一位{job}，名字是{a}|{job}的名字叫{a}|我认识一个叫做{a}的{job}|那个叫{a}的{job}来了"
        )
        + stop,
        names=("", "", a),
    )


def train(steps=1600, seed=185047):
    torch.set_num_threads(1)
    r = Random(seed)
    torch.manual_seed(seed)
    path = ROOT / "adapters" / (NAME + ".pt")
    if path.exists():
        raise FileExistsError(path)
    net = PointOfView.load("n1_discourse").train()
    opt = torch.optim.AdamW(net.parameters(), lr=0.000128, weight_decay=0.01, foreach=False)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=0.000016)
    history = []
    seen = set()
    for step in range(1, steps + 1):
        rows = [lesson(r) for _ in range(32)]
        seen.update(sha256(x.text.encode()).digest() for x in rows)
        ids, lengths, labels, tags = batch(rows)
        corrupt = (ids >= 8) & (torch.rand(ids.shape) < 0.032) & (tags.sum(1) == 0)
        ids.masked_fill_(corrupt, 3)
        *pred, flags, scores, aux = net(ids, lengths)
        present = tags.sum(-1) > 0
        mask = (ids >= 8)[:, None, :].expand_as(tags)
        point = F.binary_cross_entropy_with_logits(
            scores[mask], tags[mask], pos_weight=tags.new_tensor(7.5)
        )
        loss = (
            1.3 * point + 0.003 * aux + 0.8 * F.binary_cross_entropy_with_logits(flags, present.float())
        )
        if present.any():
            interval = (
                F.pad(scores, (0, MAX_NAME - 1), value=-100).unfold(2, MAX_NAME, 1).cumsum(-1).flatten(2)
            )
            index = tags.argmax(-1) * MAX_NAME + tags.sum(-1).long() - 1
            loss += 0.16 * F.cross_entropy(interval[present], index[present])
        loss += sum(
            F.cross_entropy(p, y, label_smoothing=0.015) for p, y in zip(pred, labels, strict=True)
        )
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1, error_if_nonfinite=True)
        opt.step()
        schedule.step()
        if step % 200 == 0 or step in (1, steps):
            history.append(dict(step=step, loss=round(float(loss.detach()), 6), distinct=len(seen)))
            print(history[-1], flush=True)
    meta = dict(
        tag=NAME,
        seed=seed,
        steps=steps,
        examples=steps * 32,
        sources={
            p.name: digest(p)
            for p in (
                Path(__file__),
                ROOT / "viewpoint_train.py",
                ROOT / "discourse_data.py",
                ROOT / "viewpoint_data.py",
            )
        },
        ledger=sha256(b"".join(sorted(seen))).hexdigest(),
        parent=digest(ROOT / "adapters/n1_discourse.pt"),
        log=history,
    )
    with path.open("xb") as f:
        torch.save(dict(model=net.state_dict(), labels=(DIRECTION, SUBJECT, CLEAR), meta=meta), f)
    (ROOT / "results" / ("train_" + NAME + ".json")).write_text(
        json.dumps(dict(meta, sha256=digest(path)), indent=2) + "\n", encoding="utf8"
    )


if __name__ == "__main__":
    train()
