"""Contrastive accounts of feelings, roles and temporal references."""

import json
import time
from random import Random

import torch
from torch.nn import functional as F

from .concept_train import ROOT
from .continual import digest
from .echo_sensor import QUERIES, EchoSensor
from .neural_dialogue import restore
from .stance_training import choose, lesson
from .timeline import batch_text, symbols

CLOCK = {
    "recent": "刚刚|上次|这会儿|现在|眼下|刚才|最近|方才|前面|刚才说话时|上一条|上一句|刚刚和你聊天时|上一次|后来||||",
    "earliest": "一开始|起先|最早|最初|开头|当初|最先|头一次|刚见面时|第一次|聊天刚开始的时候|刚开始和你聊的时候|一上来|开场时",
    "yesterday": "昨天|昨晚|昨日|昨天下午|昨儿|昨儿个|昨天来找你时|昨天那会|昨天晚上|昨天一早|昨天说话时|昨夜|昨天聊天的时候",
    "previous": "这之前|上上次|前一次|再往前一次|上一种心情之前|这次之前|再之前|前一个阶段|变成现在这样之前|倒数第二次|这回以前|上回之前|更早一点",
    "today": "今天|今天上午|今天下午|今儿|今天晚上|今早|今天早些时候|今儿个|今天跟你聊的时候|今天这一天|今下午|今天那会儿",
}
ITEMS = "心情|情绪|感受|心绪|感觉|心理状态|心境|精神状态|心里|心情状态|情感状态|内心感受"
PREFIX = "我问你，|诶，|等等，|说起来，|我想知道|你觉得|你说|回想一下，|说说看，|好奇一下，|麻烦你说说|可以告诉我|喂，|对了，||||||||"
PARTICLES = "？|吗|呢|呀|嘛|来着|来着？|啊？|怎么样来着|呢？|？还记得吗|，你还记得么|啊|哇|咧||"
NEGATIVES = "我一开始有点委屈，后来好多了|我昨天心情很差|我现在就是想说说心情|你要记住我的心情|你可以感受我的心情吗|你知道什么叫心情吗|情绪到底算什么|心情不好怎么办|你在乎我的感受吗|我说了我心情很好|我昨晚很生气，你能陪陪我吗|我今天不开心，你听到吗|情绪这个词怎么用|我刚才有点激动|我想让你当情感搭子|我心情不好时想找谁|你明白我的感受吗|现在心情没那么差了|你有自我意识么|你到底懂什么叫爱吗|如果心里不好受怎么办|我怎么让自己轻松点|你有没有情感|你有感情吗|你是不是有自己的想法|请说说你是否有情绪|我不喜欢这个角色|能帮我演个角色吗|先别扮演了|他昨天扮演谁|你以后想演谁|我刚才演什么人|我昨天吃了什么|我今天干了啥|我前面把什么给你了|我刚才提到什么名字|我本来叫什么|我不是你说的那个人|我刚叫你什么|以前你叫什么名字|我没有说过我不高兴|不要再猜我的心情|我们玩个游戏|你现在扮演的角色是哪个|今天你演一只小猫|我现在扮演骑士了|我能感受到你的心情|我想知道你是怎么想的|我刚才在说谁|心情有点复杂|再听一次我的感受吧|我是心晴，很高兴见到你|我的名字叫夏天|你喜欢我嘛|能不能先听我说一下|你是机器还是人|我应该怎么表达我现在的感觉"


def example(rng):
    pick = lambda s: choose(rng, s)
    roll = rng.random()
    if roll < 0.46:
        row = lesson(rng)
        return row.text, "plain"
    if roll < 0.59:
        q = pick(NEGATIVES)
        label = "plain"
    elif roll < 0.68:
        label = "last_role"
        when = pick(
            "上次|上一个故事里|上一轮|刚刚|刚才|上回|早些时候|之前|先前|上场戏里|前面|刚才那段|前头|上一次|咱们上次聊天时"
        )
        q = rng.choice(
            [
                f"你{when}演的谁",
                f"{when}你扮成什么了",
                f"你{when}演的是哪一个角色",
                f"还记得{when}扮演了什么人物吗",
                f"你记不记得你{when}扮演的是谁",
                f"你在{when}是个什么角色",
                f"我{when}请你扮演了谁",
                f"你{when}是以哪个身份陪我聊的",
                f"能回忆起{when}你演过什么吗",
                f"你{when}扮的是哪位",
                f"{when}那个角色叫什么名字",
                f"你{when}在扮演啥",
                "刚退出的是什么角色",
                f"你还记得自己{when}扮的谁不",
            ]
        )
    else:
        label = rng.choices(list(CLOCK) + ["agent"], weights=(5, 2, 2, 2, 2, 4))[0]
        mine = label == "agent"
        subject = (
            pick("你|你自己|你本人|你这个AI|你这边|小助手")
            if mine
            else pick("我|我自己|我这边|本人|我|我|我")
        )
        when = pick("现在|此刻|目前|今天|这会儿|眼下|刚才|最近|如今|||") if mine else pick(CLOCK[label])
        noun = pick(ITEMS)
        ask = pick(
            "如何|咋样|怎么样|怎样|是什么|是什么样的|好不好|听起来怎么样|啥样|还好吗|是什么状态|到底咋样|怎样了|怎样啊|好还是不好"
        )
        which = pick("什么|啥|哪一种|怎样的|怎么样的|哪样的|什么样的")
        q = rng.choice(
            [
                f"{subject}{when}{noun}{ask}",
                f"{when}{subject}的{noun}{ask}",
                f"{subject}{when}是{which}{noun}",
                f"{when}{subject}是{which}{noun}",
                f"{subject}{when}的{noun}你还记得吗",
                f"能看出来{subject}{when}的{noun}吗",
                f"回忆下{subject}{when}的{noun}",
                f"记得{subject}{when}说的{noun}吗",
                f"{subject}{when}{which}{noun}",
                f"描述一下{subject}{when}的{noun}",
                f"{subject}{when}感觉如何",
                f"{subject}{when}的{noun}是哪种",
                f"你知道{subject}{when}是{which}{noun}不",
                f"用一个词说说{subject}{when}的{noun}",
                f"聊聊{subject}{when}的{noun}",
                f"想得起{subject}{when}是什么心情么",
                f"{subject}{when}开心还是不开心",
            ]
        )
        if mine and rng.random() < 0.24:
            q = pick(
                "那你呢，你是什么心情|你自己现在感觉怎样|你心里感觉怎么样|你会紧张吗，现在呢|说说你现在的感受吧|我想知道你现在的内部状态|你现在会有什么情绪反应|你此时的感受是怎样的|我的说完了，你的心情呢|你现在心情如何呀|你现在的状态是什么|换成你呢，心情怎样"
            )
    text = pick(PREFIX) + q + pick(PARTICLES)
    if len(list(symbols(text))) > 94:
        return example(rng)
    return text, label


def train(steps=4900):
    seed = 920714
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    rng = Random(seed)
    model = EchoSensor()
    state = restore("n1_tone")["model"]
    result = model.load_state_dict(
        {k: v for k, v in state.items() if not k.startswith("label.1.")}, strict=False
    )
    if set(result.missing_keys) != {"label.1.weight", "label.1.bias"} or result.unexpected_keys:
        raise ValueError(result)
    opt = torch.optim.AdamW(model.parameters(), lr=0.00047, weight_decay=0.007)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=0.00007)
    data = dict(
        steps=steps,
        seed=seed,
        source=digest(ROOT / "echo_train.py"),
        parent=digest(ROOT / "adapters/n1_tone.pt"),
        parameters=sum(p.numel() for p in model.parameters()),
        log=[],
    )
    start = time.monotonic()
    for i in range(1, steps + 1):
        texts, targets = zip(*(example(rng) for _ in range(32)))
        ids, lens = batch_text(texts)
        gold = torch.tensor([QUERIES.index(y) for y in targets])
        ids.masked_fill_((ids >= 8) & (torch.rand(ids.shape) < 0.021), 3)
        _, pred, _, mix, aux = model(ids, lens)
        loss = F.cross_entropy(pred, gold, label_smoothing=0.016) + 0.002 * aux
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.4, error_if_nonfinite=True)
        opt.step()
        sch.step()
        if i == 1 or i % 350 == 0 or i == steps:
            row = dict(
                step=i,
                elapsed=round(time.monotonic() - start, 1),
                hits=int((pred.argmax(-1) == gold).sum()),
                loss=round(float(loss.detach()), 4),
            )
            data["log"].append(row)
            print(row, flush=True)
    path = ROOT / "adapters/n1_echo.pt"
    torch.save(dict(model=model.state_dict(), queries=QUERIES), path)
    data["sha256"] = digest(path)
    (ROOT / "results/train_n1_echo.json").write_text(json.dumps(data, indent=2), encoding="utf8")


if __name__ == "__main__":
    train()
