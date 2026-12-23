"""Keep very short numeric continuations separate from an object or change of subject."""

import json
from pathlib import Path
from random import Random

import torch
from torch.nn import functional as F

from .action_cue_fit import lessons
from .concept_train import ROOT
from .continual import digest
from .expression import LIMIT, encode
from .expression_ellipsis_fit import short
from .response_attitude import ACTS, Attitude
from .response_attitude_fit import sample
from .response_scope_fit import VERSION as NAME
from .response_scope_fit import examples

VERSION = "n1_response_attitude_ellipsis"


def run(seed=19645, steps=1100):
    torch.set_num_threads(2)
    torch.manual_seed(seed)
    r = Random(seed)
    dst = ROOT / "adapters" / (VERSION + ".pt")
    report = ROOT / "results" / ("train_" + VERSION + ".json")
    if dst.exists() or report.exists():
        raise FileExistsError(dst)
    rows = dict(sample(r) for _ in range(23000))
    for _ in range(21000):
        s, act, _, _ = short(r)
        rows[s] = "unrelated" if act == "other" else "plain"
    for _ in range(2600):
        x = r.choice(("我", "你", "你看", "请你", "我只", "我就", "他就", ""))
        y = r.choice(
            (
                "看不看得懂",
                "我说的是什么",
                "什么意思",
                "是不是看懂了",
                "能理解我的意图",
                "理解这个算式就好",
                "只要你听懂",
                "理解就行",
                "只讲题意",
                "这是要干什么",
                "要你做什么",
                "能听懂问题吗",
                "大概说什么",
                "理解就行了",
                "你理解了没有",
                "弄懂了吗",
            )
        )
        z = (
            str(r.randrange(320))
            + r.choice(("+", "−", "*", "加", "乘", "减", "÷"))
            + str(r.randrange(130))
        )
        words = (
            x
            + r.choice(
                (
                    "想知道你",
                    "只想知道你",
                    "想听听你",
                    "想看你",
                    "想确认你",
                    "只需要你",
                    "只要你",
                    "只看你",
                )
            )
            + y
        )
        rows[r.choice((z + "，" + words, words + "，" + z))] = "describe"
        rows[
            r.choice(("再", "又", "继续", "接着", "先", ""))
            + r.choice(
                (
                    "来一个",
                    "唱一首歌",
                    "加点盐",
                    "加只猫",
                    "给我讲个故事",
                    "加个好友",
                    "来一件",
                    "吃一个",
                    "多一碗",
                    "加我一个",
                    "加把劲",
                    "我也想参加",
                    "说几句",
                    "嗨",
                    "再见",
                    "再减一点糖",
                    "加个鸡蛋",
                )
            )
        ] = "unrelated"
    for _ in range(810):
        for (s, _), (act, _, _) in lessons(r):
            if act in ("curious", "self", "tell", "guess", "meow", "known"):
                rows[s] = "unrelated"
    for _ in range(1500):
        rows.update(examples(r))
    data = [(s, k) for s, k in rows.items() if 0 < len(s) <= LIMIT]
    r.shuffle(data)
    test = data[:1536]
    train = sorted(data[1536:], key=lambda k: len(k[0]))
    x = encode([s for s, k in train])
    y = torch.tensor([ACTS.index(k) for s, k in train])
    v = encode([s for s, k in test])
    target = torch.tensor([ACTS.index(k) for s, k in test])
    m = Attitude.load(NAME).train()
    opt = torch.optim.AdamW(m.parameters(), lr=0.00074)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=0.00012)
    stats = []
    for i in range(1, steps + 1):
        lo = r.randint(0, len(train) - 700)
        idx = lo + torch.randint(700, (80,))
        n = len(train[lo + 699][0])
        loss = F.cross_entropy(m(x[idx, :n]), y[idx])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step()
        schedule.step()
        if i % 275 == 0:
            with torch.no_grad():
                m.eval()
                pred = torch.cat([m(g) for g in v.split(256)]).argmax(-1)
                stats.append(int((pred == target).sum()))
                print(i, stats[-1], flush=True)
                m.train()
    with dst.open("xb") as f:
        torch.save(dict(model=m.state_dict(), schema=ACTS), f)
    report.write_text(
        json.dumps(
            dict(
                steps=steps,
                seed=seed,
                training=len(train),
                valid=len(test),
                correct=stats,
                params=sum(p.numel() for p in m.parameters()),
                sha256=digest(dst),
                source=digest(Path(__file__)),
                parent=digest(ROOT / "adapters" / (NAME + ".pt")),
            ),
            indent=2,
        )
        + "\n",
        encoding="utf8",
    )


if __name__ == "__main__":
    run()
