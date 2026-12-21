"""Fit a follow-up request head from verified offsets and independent synthetic utterances.

No user transcript or test suite is loaded. Split entire contrast scenes before
sampling. Keep out any repeated normalized utterance whose label has changed.
"""

import json
import sqlite3
from pathlib import Path
from random import Random
from time import monotonic

import torch
from torch.nn import functional as F

from .attribution import Attributor
from .attribution_train import sample
from .concept_train import ROOT
from .continual import digest
from .paraphrase import labeled
from .studio import OBJECTS, SCENES, SPEAKERS
from .studio_collect import HOME
from .timeline import batch_text


class Citation(Attributor):
    def cue(self, ids):
        valid = ids > 0
        x = self.tok(ids).transpose(1, 2) * valid[:, None, :]
        for layer in self.local:
            x = layer(x) * valid[:, None, :]
        f = torch.cat(
            (x.masked_fill(~valid[:, None, :], -1e4).amax(2), x.sum(2) / valid.sum(1, keepdim=True)),
            dim=1,
        )
        return self.read(f)[:, 0]


def pick(r, s):
    return r.choice(s.split("|"))


def synthetic(r):
    if r.random() < 0.46:
        return sample(r)
    label = int(r.random() < 0.56)
    site = r.choice(SCENES)
    person = r.choice(SPEAKERS)
    thing = r.choice(OBJECTS)
    if label:
        base = r.choice(
            [
                pick(
                    r,
                    "咋|怎么|如何|凭什么|怎样|从哪儿|啥时候|是怎么|哪个时候|你又是咋|你靠什么|你拿什么|你从哪儿|你按什么|你是凭啥|咋个|你依靠什么|什么让你",
                )
                + pick(
                    r,
                    "知道|得知|确定|算出|推出|猜出|判断|觉得|认定|猜到|看出|想到|推论出|发现|推测出|推理出|推导出",
                )
                + pick(
                    r,
                    "T在L|P拿着T|T交给了P|得去L|T在P手里|在L|会是L|要找P|到了L|那东西在L|结果的|这一点的|这件事的|是那儿|的|这话的|这个的",
                ),
                pick(
                    r,
                    "有啥|拿出|有没有|你参考了啥|是啥|能给我看看|有几条|需要哪些|有什么|说清楚|咋没见到|能列举几条|你用到了哪些|能说出哪些|给我讲一下|哪来的|起到作用的",
                )
                + pick(
                    r,
                    "证据|理由|根据|依据|原话|线索|细节|信息|前提|提示|线索和依据|相关记录|事实|有关系的内容",
                ),
                pick(
                    r,
                    "这个判断|刚才那句话|这个说法|这个推断|刚说的位置|判断地点|那句话|那个结论|这里|这个位置|这结果|你说在L这件事|前边那个结果",
                )
                + pick(
                    r,
                    "怎么得来的|是怎么得出的|凭啥下的结论|凭什么说的|你从哪儿看出来的|靠什么推出来的|怎么想出来的|怎么来的|依据在哪儿|怎么证明|有根据么|怎么推理出来的|你咋晓得的|能解释下么|你能说一下由来不",
                ),
                pick(
                    r,
                    "说下|怎么|怎样|能不能|麻烦你|你可以|说清楚你怎么|你咋把|你再把|我想知道你如何|你是怎么把|帮我把|你怎么将",
                )
                + pick(
                    r,
                    "这两个信息|中间的步骤|这个推论|刚才的发现|之前说的东西|之前我说的内容|这中间几步|那几句话|这些东西|那几个线索|T跟L|P和L|前面的内容|那几句话和这些结论|我给的信息",
                )
                + pick(
                    r,
                    "连接到一起|对起来|联系起来|关联起来的|串成一块|串起来的|推出来的|一一列出来|讲出来的|解释给我听|都说清楚|列一下|说明白|展开讲|连到一起的|说详尽一点",
                ),
                pick(r, "哪几句|哪一条|哪两个细节|是不是我哪句话|哪些地方|有哪些线索|什么信息")
                + pick(r, "能看出|说明了|证明|可以确定|表明|告诉你|让你明白")
                + pick(r, "T在L|要找P|应该去那儿|这个|你说的对|在L|T的下落"),
                pick(
                    r,
                    "凭啥啊|咋说呢|我问你为什么这么觉得|你何出此言|有何根据|何以见得|有什么证据吗|说明一下你的依据和理由吧|中间是咋推的啊|你是瞎猜的么|这咋推的|为什么会觉得是这样|能给我讲讲这中间的步骤吗|哪一轮说的|这话有凭有据吗|因为啥呀|咋个推出来的|你凭什么这样说|从哪几步推出来的|哪儿提过|说说你的思路|你凭什么这么讲啊|这又是从哪儿得到的",
                ),
            ]
        )
    else:
        base = r.choice(
            [
                pick(
                    r,
                    "为什么|为啥|我想知道为什么|怎么|原因是啥|说说看为什么|请说明|讲讲|解释下|什么原因让|告诉我|凭什么",
                )
                + pick(
                    r,
                    "下雪|下雨|天会黑|会有光|会打雷|春天会下雨|你这么可爱|人生这么苦|要学习|人需要睡觉|你叫这个名字|你不喜欢我|这么贵|不回答我的问题|我不能去L|去L的人不多|云是白的|月球不会掉下来|树叶会变黄|P没来|P没空|你会说话|你老是重复|你在扮演小猫|你要换话题|你一直问我|我说的你没听懂|飞机飞得起来|花会开",
                ),
                pick(
                    r, "你知道|有人知道|你能说说|我想问问|直接说|那你说下|那我问一下|能不能告诉我|说说看"
                )
                + pick(
                    r,
                    "P是谁|L有什么好玩的|我在哪儿|你喜欢什么|T在哪里|我现在应该去哪个地方|你是谁|你怎么看我|什么叫依据|什么叫推理|位置的意思|T在谁那儿|L的开放时间|怎么走|P是什么人|P拿着什么|L是哪|T最后在哪里|该在哪里找T",
                ),
                pick(
                    r,
                    "不用说理由|我没问为什么|你不需要解释|这件事已经很明白了|你的理由我不接受|理由不充分|随口一说|别再给我找理由|谁问你依据了|我对推理小说有兴趣|我想知道理由这个词的英文|请讲一个推理故事|我不是在问依据|下一个问题|别重复我说的话|凭什么要我去找啊|你是个什么样的AI|为什么不能陪我说话|这太神奇了|好好好|那你重复一下",
                ),
            ]
        )
    first = pick(
        r,
        "|我很好奇，|等等，|没跟上，|你是说T在L，我想知道|能不能先回答我，|那我再问一句，|你刚才说「去L」，|刚才你说的是L，|||||||",
    )
    end = pick(r, "？|。|呀|呢？|么|啊|，能说清楚不|？可以举个例子吗|，我没明白|，能具体点吗|呢||")
    return (first + base + end).replace("T", thing).replace("P", person).replace("L", site), label


def write_snapshot(path):
    if path.exists():
        return json.loads(path.read_text(encoding="utf8"))
    db = sqlite3.connect((HOME / "usage.sqlite3").resolve().as_uri() + "?mode=ro", uri=True)
    try:
        rows = list(labeled(db))
    finally:
        db.close()
    data = {"train": [], "holdout": []}
    for text, y, i in rows:
        data["holdout" if i % 11 == 3 else "train"].append((text, y))
    if len(data["train"]) < 200 or len(data["holdout"]) < 30:
        raise ValueError("not enough independent contrasts")
    with path.open("x", encoding="utf8") as f:
        json.dump(data, f, ensure_ascii=False)
    return data


def evaluate(model, rows):
    with torch.inference_mode():
        gold = torch.tensor([y for _, y in rows]).bool()
        s = torch.cat(
            [
                model.cue(batch_text([x for x, _ in rows[i : i + 32]])[0]).sigmoid()
                for i in range(0, len(rows), 32)
            ]
        )
        pred = s >= 0.85
        return dict(
            count=len(gold),
            positives=int(gold.sum()),
            false=int((pred & ~gold).sum()),
            missed=int((~pred & gold).sum()),
            correct=int((gold == pred).sum()),
        )


def train(name="n1_citation", parent="n1_attribution", steps=2800, seed=913422):
    r = Random(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    file = HOME / (name + ".pairs.json")
    data = write_snapshot(file)
    model = Citation.load(parent)
    report = dict(
        rows=len(data["train"]),
        seed=seed,
        steps=steps,
        snapshot=digest(file),
        source=digest(Path(__file__)),
        parent=digest(ROOT / "adapters" / (parent + ".pt")),
        before=evaluate(model, data["holdout"]),
    )
    opt = torch.optim.AdamW(model.parameters(), lr=0.00135)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=0.00007)
    t = monotonic()
    print(report, flush=True)
    for i in range(1, steps + 1):
        batch = [r.choice(data["train"]) if r.random() < 0.35 else synthetic(r) for _ in range(36)]
        s, y = zip(*batch, strict=True)
        logits = model.cue(batch_text(s)[0])
        loss = F.binary_cross_entropy_with_logits(logits, torch.tensor(y, dtype=torch.float))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1, error_if_nonfinite=True)
        opt.step()
        sched.step()
        if i % 400 == 0 or i == 1:
            print(i, round(monotonic() - t, 1), round(loss.item(), 5), flush=True)
    dst = ROOT / "adapters" / (name + ".pt")
    torch.save(dict(alphabet=model.alphabet, model=model.state_dict()), dst)
    report.update(after=evaluate(model, data["holdout"]), sha256=digest(dst))
    print(report["after"], flush=True)
    (ROOT / "results" / ("train_" + name + ".json")).write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf8"
    )


if __name__ == "__main__":
    train()
