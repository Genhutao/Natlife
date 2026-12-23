"""Cross-task speech and contrasts for changing the target of a short focus."""

import json
from collections import Counter
from hashlib import sha256
from random import Random
from time import monotonic

import torch
from torch.nn import functional as F

from . import (
    affective_data,
    participant_frame_lessons,
    role_continuity_lessons,
    social_subject_lessons,
    stance_lessons,
    theatre_data,
)
from .concept_train import ROOT
from .continual import digest
from .neural_dialogue import restore
from .occasion_aspect import ASPECT
from .occasion_model import OccasionReader
from .occasion_pivot import ACTIONS, NAME, Pivot
from .occasion_variants import example, pick
from .reading_replay import norm
from .timeline import batch_text

QUESTIONS = {
    "person": "我和谁一起|谁陪我|我跟哪个人去|还有谁|有谁跟着|和谁一块儿|同伴叫什么|我约的谁|跟谁一块吃的|同行的有谁|还有谁到场|谁和我一起去的|跟哪个朋友吃的|是和谁去的|身边有谁|谁和我一块|谁也去了|碰到了谁|谁陪着我吃饭|都有些什么人|跟谁见的面",
    "place": "我去了哪里|我在哪|地点在哪儿|在什么地方|去哪儿了|我在哪儿吃饭|去的哪家店|在哪吃饭|在哪儿吃|去哪玩的|是在哪里吃的|在哪碰面的|地点呢|在哪个地方见面|目的地呢|在哪儿见的|去哪里了|吃饭的地方呢|我去的是哪|是在什么地方",
    "food": "我吃啥了|我们吃了什么|吃的啥|我吃的什么东西|吃了点啥|饭菜是什么|我点的啥|我都吃些什么|吃的是啥|点了哪道菜|我吃了啥饭|我吃了什么菜",
    "activity": "我做了啥|我在忙什么|我们干嘛去了|去做了什么|我们玩什么了|干的啥|主要干什么|做了点什么事|我干啥去了|具体活动呢",
    "feeling": "我心情咋样|我心情如何|我的情绪呢|我感觉怎么样|我什么心情|我当时的感受呢|我的心情怎么样|感受是什么|我有什么感觉",
    "weather": "天气咋样|天怎么样|天气如何|天气是什么样的|什么天气|天气呢|天气怎么样",
    "period": "大概哪个时段|是白天还是晚上|早上还是中午|是几点左右|在一天里的什么时候|什么时段|什么时间段",
    "day": "是哪天|哪一日|具体日期呢|距今几天了|是哪一天|几天前来着|哪天去的|是哪一回|几天之前的事|哪天发生的",
}


def sample(r):
    a = r.random()
    if a < 0.44:
        (s, labels, _), _ = example(r)
        return s, int(labels[0] != 0)
    if a < 0.73:
        key = r.choice(tuple(QUESTIONS))
        s = (
            pick(
                r, "|对了，|对，|那|嗯，|再想想，|说起来，|你能想起来|你还记得|所以|我还想问一下|还有，"
            )
            + pick(
                r,
                "当时|那一次|那天|那次|那回|那会儿|那一回|那时候|那顿饭|当天|那趟|就刚才说的那次|刚才那次|当时|那天|那一趟|那一顿|那时候|那次|那个时候|那天的事",
            )
            + "，" * int(r.random() < 0.3)
            + pick(r, QUESTIONS[key])
            + pick(r, "？|来着|来着？|啊|呢？|呀|吗|嘛|？||呀？")
        )
        return s, ACTIONS.index(key)
    j = r.randrange(9)
    if j == 0:
        return affective_data.sample(r)[0], 0
    if j == 1:
        return stance_lessons.sample(r).text, 0
    if j == 2:
        return role_continuity_lessons.sample(r).text, 0
    if j == 3:
        return participant_frame_lessons.sample(r).text, 0
    if j == 4:
        return social_subject_lessons.event(r)[0], 0
    if j == 5:
        return theatre_data.sample(r).utterance, 0
    role = pick(
        r,
        "猎人|护士|老巫师|侠客|小王子|法师|外星人|恶魔|诗人|店长|厨师|男友|邻居|猫|大夫|消防员|松鼠|爱人|小狗|老师|神仙|警长|作家",
    )
    lead = pick(
        r,
        "来演|去扮演|请扮演|你来演|你演|你现在是|你扮|假装你是|你当|能当|让你演|改演|我演|你能扮|你能演|我们玩角色扮演，你是",
    )
    return lead + pick(r, "||一位|一个|叫小高的|名叫左丘的|那个|个|那位") + role + pick(
        r,
        "吧|好嘛|，我来演大树|，我叫阿洋|，我演骑手|，我当导演|，我们要去拯救世界了|，和我一起吃饭|。|可以不|怎么样|可以吗|。从你先开口开始",
    ), 0


def train(seed=752511, steps=11200, batch=48):
    torch.set_num_threads(2)
    torch.manual_seed(seed)
    rng = Random(seed)
    parent = restore(ASPECT)
    paths = (
        *parent["meta"]["sources"],
        "occasion_aspect.py",
        "occasion_pivot.py",
        "occasion_pivot_fit.py",
        "affective_data.py",
        "stance_lessons.py",
        "role_continuity_lessons.py",
        "participant_frame_lessons.py",
        "social_subject_lessons.py",
        "theatre_data.py",
    )
    refs = {k: digest(ROOT / k) for k in paths}
    dst = ROOT / "adapters" / (NAME + ".pt")
    result = ROOT / "results" / ("train_" + NAME + ".json")
    if dst.exists() or result.exists():
        raise FileExistsError(dst)
    net = Pivot(OccasionReader.load(ASPECT)).train()
    seen = set(parent["examples"])
    opt = torch.optim.AdamW(net.parameters(), lr=0.00057, weight_decay=0.009)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=0.00003)
    start = monotonic()
    log = []
    counter = Counter()
    for i in range(1, steps + 1):
        seq = []
        while len(seq) < batch:
            s, k = sample(rng)
            if s and len(s) <= 80:
                seq.append((s, k))
        sentences, classes = zip(*seq, strict=True)
        seen.update(sha256(norm(s).encode()).hexdigest() for s in sentences)
        ids = batch_text(sentences)[0]
        mask = (ids >= 8) & (torch.rand(ids.shape) < 0.012)
        y = torch.tensor(classes)
        logits = net(ids.masked_fill(mask, 3))
        loss = F.cross_entropy(logits, y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        sched.step()
        pred = logits.detach().argmax(-1)
        counter.update(
            n=batch,
            correct=int(pred.eq(y).sum()),
            irrelevant=int((y == 0).sum()),
            false_target=int(((y == 0) & (pred != 0)).sum()),
            referent=int((y > 1).sum()),
            referent_correct=int(((y > 1) & (y == pred)).sum()),
        )
        if i == 1 or i % 400 == 0 or i == steps:
            row = dict(
                step=i,
                elapsed=round(monotonic() - start, 3),
                loss=round(float(loss.detach()), 5),
                **counter,
            )
            log.append(row)
            print(row, flush=True)
            counter.clear()
    if refs != {k: digest(ROOT / k) for k in paths}:
        raise ValueError("course changed")
    info = dict(
        name=NAME,
        parent=digest(ROOT / "adapters" / (ASPECT + ".pt")),
        seed=seed,
        steps=steps,
        batch=batch,
        trainable=sum(p.numel() for p in net.parameters()),
        seen=len(seen),
        ledger=sha256("".join(sorted(seen)).encode()).hexdigest(),
        sources=refs,
        log=log,
    )
    with dst.open("xb") as f:
        torch.save(dict(model=net.state_dict(), meta=info, actions=ACTIONS, examples=sorted(seen)), f)
    result.write_text(json.dumps(dict(info, sha256=digest(dst)), indent=2) + "\n", encoding="utf8")


if __name__ == "__main__":
    train()
