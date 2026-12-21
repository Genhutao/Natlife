"""Generate action/object/speaker contrasts and interleave previous tasks. No replay of chat logs."""

import json
import time
from random import Random

import torch
from torch.nn import functional as F

from .concept_train import ROOT
from .continual import digest
from .neural_dialogue import restore
from .orientation import REFERENTS, TOPICS
from .orientation_lessons import END, HEAD, choose, sample
from .preference_model import KINDS, Preference
from .timeline import batch_text

ACTIONS = {
    "food": "吃啥|吃点啥|吃什么东西|吃什么菜|吃啥东西|吃哪道菜|吃什么零食|吃些什么|吃哪些菜|吃什么好吃的|吃点什么|什么食物|哪种口味|哪种菜|什么美食|吃哪种东西|吃什么饭|吃什么水果|吃些啥|吃什么样的饭菜|吃啥好吃的|吃哪些食物|吃的东西是什么",
    "drink": "喝什么|喝啥|喝点啥|喝什么饮料|喝点什么|喝哪种茶|喝些什么|什么饮料|喝什么东西|喝哪种饮料|哪种饮品|喝什么茶|喝点什么饮料",
    "music": "听什么歌|听什么音乐|听什么|哪首歌|听哪首歌|什么样的音乐|听啥歌|听哪种音乐|什么歌|听什么曲子|听什么类型的歌|哪种音乐|什么风格的歌|什么音乐|听哪些歌|听哪一类歌",
    "colors": "什么颜色|哪个颜色|哪种颜色|什么色调|什么样的颜色|哪一个颜色|哪一种色彩|什么色|啥颜色|什么色彩|哪种配色",
    "books": "看什么书|阅读什么|读什么书|看啥书|哪本书|看什么小说|什么书|读哪类书|读点什么|什么类型的书|哪种书|读什么|看哪一类的小说|啥书|读哪本书|看哪些书",
    "pets": "哪种动物|什么宠物|养什么动物|什么动物|哪类宠物|什么小动物|哪种小动物|啥动物|怎样的宠物|哪种宠物|养什么宠物",
    "interests": "做什么|干啥|做些什么|干什么事|做什么事|干些什么|干点什么|干嘛|做点什么|做点啥|做啥|做哪类事|玩什么|什么活动|干啥事|干哪些事情|干点啥|做什么事情|干些什么事|参加什么活动|玩啥|做哪些事|做什么呢|干什么呢|干什么呀|干什么啊|干什么活",
}


def lesson(rng):
    if rng.random() < 0.48:
        return sample(rng)
    p = rng.random()
    pick = lambda s: choose(rng, s)
    intent = rng.choice(tuple(ACTIONS) + ("food", "interests", "interests"))
    if p < 0.65:
        verb = pick(
            "喜欢|爱|最爱|最喜欢|喜欢|比较喜欢|一般喜欢|更喜欢|爱|偏爱|平时喜欢|最爱|想|最想|特喜欢|平常爱|平时爱|会喜欢|比较爱|平常喜欢|平时最喜欢|一般爱|最爱|有空喜欢|特别喜欢"
        )
        owner = pick("你|你|你|你|你自己|你平时|那你|你最|小猫|你们|您|你这个小家伙|你|你|你|你||")
        if rng.random() < 0.24:
            owner = pick(
                "我|他|她|小周|朋友|我朋友|我平常|我家小猫|你觉得我|你还记得我|你知道我|我最|我|我|刚刚那个人|我姐姐"
            )
            result = (
                "food_memory"
                if intent == "food"
                and "我" in owner
                and "家" not in owner
                and "朋友" not in owner
                and "姐姐" not in owner
                else "pass"
            )
        else:
            result = intent
        text = owner + verb + pick(ACTIONS[intent])
    elif p < 0.72:
        result = "food"
        text = pick(
            "你爱吃的是什么|吃的方面你有什么偏好|你想吃啥|你口味如何|你平常的口味是什么|你最爱哪道菜|你最爱的美食|如果能吃饭你会吃啥|喜欢吃啥呀|有爱吃的东西吗|喜欢吃的东西呢|爱吃啥呀|想吃什么|最喜欢的食物|爱吃啥|你最喜欢吃啥|你平时会吃什么|你一般吃啥|吃的呢|你最喜欢的菜是什么|你会想吃什么|你最爱吃啥|最爱吃什么呢"
        )
    elif p < 0.79:
        result = "compliment"
        text = pick(
            "你真可爱|小家伙好可爱啊|你好漂亮|你真的好可爱啊|可爱死了|好可爱喔|太可爱了吧|你也太可爱了|怎么这么可爱|你咋这么可爱|小猫真萌|你真有趣|你真棒|你好厉害|你那么可爱|你这么萌|你真好看|你好温柔|这只小猫好可爱|真是个小可爱|你好萌|可爱的家伙|你太萌了|你长得真可爱|你可爱极了"
        )
    elif p < 0.85:
        result = "warmth"
        text = pick(
            "我爱你|我好爱你|我喜欢你哦|好喜欢你|喜欢你|我很喜欢你|我真的好喜欢你|我很爱你|好爱你|我喜欢你|我很想你|有点喜欢你了|好想你|我可喜欢你了|我爱你呀|我挺喜欢你的|我真喜欢你"
        )
    elif p < 0.92:
        result = "affection"
        text = pick(
            "爱不爱我|你爱我么|你喜欢我不|你喜欢不喜欢我|喜不喜欢我|喜欢我吗|你会爱我吗|你为什么喜欢我|你有多喜欢我|你还是喜欢我吗|你爱的是我吗|你是不是爱我|你对我有感情吗"
        )
    else:
        result = "pass"
        text = pick(
            "我喜欢吃红薯|我爱吃麻辣烫|你会下厨吗|你能吃东西吗|喜欢打篮球吗|人为什么喜欢吃甜食|你觉得我爱她吗|小猫爱吃鱼吗|小猫喜欢吃什么东西我不清楚|我不知道你喜欢什么|我喜欢吃什么你别说|你喜欢吃苹果吗|我今天爱吃的是糖|我不喜欢吃面|我爱吃的是牛肉|我最喜欢青色|我是不是很可爱|你觉得我可爱吗|什么叫爱|喜欢是什么意思|你不爱我吗你不要解释|漂亮是什么意思|她说我很可爱|我家猫很可爱|不想吃饭|你今天做了什么|你会做饭吗|为什么我爱吃辣|你喜欢他吗|你喜欢她吗|你喜欢过谁|我爱他|我喜欢看书|你想让我做什么|喜欢你的故事|我喜欢你刚才说的那句话|我想吃什么我知道|你会做什么|你有什么特长"
        )
    return pick(HEAD) + text + pick(END), result, "explicit"


def train(steps=10500):
    seed = 979172
    torch.set_num_threads(2)
    torch.manual_seed(seed)
    rng = Random(seed)
    model = Preference()
    old = restore("n1_orientation")["model"]
    for k in ("head.weight", "head.bias"):
        expanded = model.state_dict()[k].clone()
        expanded[: len(TOPICS)] = old[k]
        old[k] = expanded
    model.load_state_dict(old)
    opt = torch.optim.AdamW(model.parameters(), lr=0.00042, weight_decay=0.012)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, 0.000032)
    stats = dict(
        seed=seed,
        steps=steps,
        batch=32,
        source=digest(ROOT / "preference_training.py"),
        parent=digest(ROOT / "adapters/n1_orientation.pt"),
        log=[],
    )
    t = time.monotonic()
    for i in range(1, steps + 1):
        lines, a, b = zip(*(lesson(rng) for _ in range(32)), strict=True)
        ids, lens = batch_text(lines)
        ids.masked_fill_((ids >= 8) & (torch.rand(ids.shape) < 0.008), 3)
        x, y, aux = model(ids, lens)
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
            stats["connected"] = sum(v.numel() for v in model.parameters() if v.grad is not None)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.2, error_if_nonfinite=True)
        opt.step()
        sch.step()
        if i % 500 == 0 or i in (1, steps):
            row = dict(
                step=i,
                seconds=round(time.monotonic() - t, 1),
                loss=round(float(loss.detach()), 6),
                labels=int((x.argmax(1) == gold).sum()),
            )
            stats["log"].append(row)
            print(row, flush=True)
    path = ROOT / "adapters/n1_preference.pt"
    torch.save(dict(model=model.state_dict(), labels=(KINDS, REFERENTS)), path)
    stats["sha256"] = digest(path)
    (ROOT / "results/train_n1_preference.json").write_text(json.dumps(stats, indent=2), encoding="utf8")


if __name__ == "__main__":
    train()
