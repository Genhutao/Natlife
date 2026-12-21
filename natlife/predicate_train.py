"""Additional contrast training for incomplete actions, owner and relational subphrases."""

import json
import time
from random import Random

import torch
from torch.nn import functional as F

from .concept_train import ROOT
from .continual import digest
from .orientation import REFERENTS
from .preference_model import KINDS, Preference
from .preference_training import ACTIONS, END, HEAD, choose, lesson
from .timeline import batch_text

VERBS = ("吃", "吃", "喝", "听", "看", "读", "做", "干", "玩", "养")
CATEGORIES = (
    "food",
    "food",
    "drink",
    "music",
    "books",
    "books",
    "interests",
    "interests",
    "interests",
    "pets",
)
OBJECTS = ("饭", "美食", "饮料", "歌", "书", "小说", "事情", "事", "游戏", "宠物")


def contrast(rng):
    pick = lambda x: choose(rng, x)
    if rng.random() < 0.52:
        text, name, ref = lesson(rng)
        # Earlier non-social background samples included questions about taste.
        if "你喜欢吃什么" in text and name == "pass":
            return contrast(rng)
        return text, name, ref
    if rng.random() < 0.10:
        label = rng.choice(("pass", "warmth", "compliment", "affection"))
        text = pick(
            {
                "pass": "这是什么字|你会吃东西吗|爱吃醋是什么意思|这是什么菜|这家店的东西很好吃|爱好是什么东西|你爱吃鱼吗|我没有说过|想知道你爱不爱吃甜食|你会干嘛|爱吃饭的孩子|你知道我喜欢吃面吗|为什么他喜欢吃荔枝|你觉得我爱你吗|我没有说你喜欢我|我喜欢吃葡萄|你可以陪我吃饭吗|你有没有吃过|我喜欢你写的东西|我爱吃面|你喜欢她吗|他们爱吃什么|我家猫吃什么|小美特别喜欢你|我能给你吃什么|你刚才吃了什么|我想买点吃的|我爱这个名字|你吃了吗|你知道我喜欢听什么歌吗",
                "warmth": "好喜欢你啊|我喜欢你|我超喜欢你|很喜欢你|我挺喜欢你|我很喜欢你呀|我爱你|喜欢你呀|我好喜欢你哦|我特别喜欢你",
                "compliment": "我觉得你好可爱|你真可爱呀|你咋这么招人喜欢|这个小家伙真可爱|你还挺讨人喜欢的|你特别可爱|你太招人喜欢啦|你很可爱",
                "affection": "你喜欢我嘛|爱不爱我|你心里喜欢我么|你爱我不|那你喜欢我吗|你对我感觉怎样|你会爱上我吗",
            }[label]
        )
        return pick(HEAD) + text + pick(END), label, "explicit"
    speaker = pick(
        "你|你|你|你|你自己|小猫|那你|请问你|你本人|你一般|你平常|你通常|你平时|你呢，你|如果是你，你|你这个小家伙|您|你们|你|我|我|我自己|我平常|他|她|我妹妹|我朋友|小白"
    )
    side = (
        "me"
        if speaker in ("我", "我自己", "我平常")
        else "third"
        if speaker in ("他", "她", "我妹妹", "我朋友", "小白")
        else "assistant"
    )
    interest = pick(
        "爱|爱|喜欢|喜欢|更爱|最爱|最喜欢|比较喜欢|偏爱|会想|想|一般喜欢|平时爱|平时喜欢|比较爱|偏好|更喜欢|会喜欢|最想"
    )
    k = rng.randrange(len(VERBS))
    verb = VERBS[k]
    target = CATEGORIES[k]
    obj = OBJECTS[k]
    word = pick("什么|啥|什么样的|哪种|哪类|什么类型的|哪一类|什么|什么|什么|哪些")
    if rng.random() < 0.35:
        tail = pick(ACTIONS[target])
    elif rng.random() < 0.27:
        tail = verb + "的" + obj + pick("是什么|是啥|是哪种|有哪些")
    elif rng.random() < 0.57 and k < 3:
        tail = verb + pick("什么|啥|什么|啥|些什么|点啥|什么呀|什么呢|点什么")
    else:
        tail = verb + word + obj
    text = pick(HEAD) + speaker + interest + tail + pick(END)
    # The two original user turns are retained for testing only.
    if text in ("你爱吃什么", "你喜欢干什么"):
        return contrast(rng)
    return (
        text,
        target
        if side == "assistant"
        else "food_memory"
        if side == "me" and target == "food"
        else "pass",
        "explicit",
    )


def train(steps=5700):
    torch.set_num_threads(2)
    seed = 232433
    torch.manual_seed(seed)
    rng = Random(seed)
    net = Preference.load().train()
    opt = torch.optim.AdamW(net.parameters(), lr=0.00029, weight_decay=0.012)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, 0.000025)
    path = ROOT / "adapters/n1_predicate.pt"
    stats = dict(
        seed=seed,
        steps=steps,
        batch=32,
        parent=digest(ROOT / "adapters/n1_preference.pt"),
        source=digest(ROOT / "predicate_train.py"),
        log=[],
    )
    start = time.monotonic()
    for i in range(1, steps + 1):
        lines, a, b = zip(*(contrast(rng) for _ in range(32)), strict=True)
        ids, lens = batch_text(lines)
        x, y, aux = net(ids, lens)
        gold = torch.tensor([KINDS.index(z) for z in a])
        ref = torch.tensor([REFERENTS.index(z) for z in b])
        loss = (
            F.cross_entropy(x, gold, label_smoothing=0.018)
            + 0.7 * F.cross_entropy(y, ref, label_smoothing=0.012)
            + 0.002 * aux
        )
        opt.zero_grad(set_to_none=True)
        loss.backward()
        if i == 1:
            stats["connected"] = sum(v.numel() for v in net.parameters() if v.grad is not None)
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.2, error_if_nonfinite=True)
        opt.step()
        sch.step()
        if i % 300 == 0 or i in (1, steps):
            row = dict(
                step=i,
                seconds=round(time.monotonic() - start, 1),
                loss=round(float(loss.detach()), 6),
                labels=int((x.argmax(1) == gold).sum()),
            )
            stats["log"].append(row)
            print(row, flush=True)
    torch.save(dict(model=net.state_dict(), labels=(KINDS, REFERENTS)), path)
    stats["sha256"] = digest(path)
    (ROOT / "results/train_n1_predicate.json").write_text(json.dumps(stats, indent=2), encoding="utf8")


if __name__ == "__main__":
    train()
