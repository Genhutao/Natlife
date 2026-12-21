"""Learn source-time and the distinction between asserting, quoting, asking and retracting."""

import json
import time
from random import Random

import torch
from torch.nn import functional as F

from .concept_train import ROOT
from .continual import digest
from .echo_sensor import QUERIES
from .echo_train import CLOCK, PREFIX
from .echo_train import example as base
from .neural_dialogue import restore
from .recall_sensor import EVENTS, ReportSensor
from .stance_training import AFFECT, KIN, ROLE, choose, lesson
from .timeline import batch_text, symbols


def sample(rng):
    u = rng.random()
    if u < 0.49:
        return base(rng)
    if u < 0.57:
        x = lesson(rng)
        return x.text, "plain"
    pick = lambda a: choose(rng, a)
    label = rng.choice(tuple(CLOCK))
    when = pick(CLOCK[label])
    yesterday = pick(CLOCK["yesterday"])
    feeling = pick(rng.choice(tuple(AFFECT.values())))
    power = pick("有点|很|特别|相当|挺|那么|有些|||")
    if u < 0.68:
        s = rng.choice(
            [
                f"我{yesterday}{power}{feeling}",
                f"{yesterday}我{power}{feeling}",
                f"说到{yesterday}，我那会{power}{feeling}",
                f"其实我{yesterday}真是{power}{feeling}",
                f"我跟你说啊，{yesterday}那会儿心里{power}{feeling}",
                f"我{yesterday}一直都{power}{feeling}",
            ]
        )
        label = "past_report"
    elif u < 0.75:
        s = rng.choice(
            [
                f"我没说我{feeling}",
                f"怎么就认定我{feeling}",
                f"你把我的感受搞错了，我没{feeling}",
                f"你别记错了，我可没有{feeling}",
                f"刚才那句{feeling}是我搞错了",
                f"我没有{feeling}啊",
                f"我可没说过我{feeling}",
                f"谁说我{feeling}了",
                f"我并不{feeling}",
                f"我现在一点都不{feeling}",
                f"更正一下，我谈不上{feeling}",
            ]
        )
        label = "retract"
    elif u < 0.80:
        s = rng.choice(
            [
                f"假设我会{feeling}呢",
                f"如果我{power}{feeling}，你会怎么做",
                f"我万一{feeling}呢",
                f"要是我{feeling}，你还喜欢我吗",
                f"假如明天我{power}{feeling}怎么办",
                f"会不会有一天我很{feeling}",
                f"你想象一下我{feeling}的样子",
            ]
        )
        label = "hypothetical"
    elif u < 0.90:
        s = rng.choice(
            [
                f"我{when}{feeling}吗",
                f"{when}我是不是{power}{feeling}",
                f"我{when}有没有{feeling}",
                f"你记得{when}我是{feeling}还是{pick(rng.choice(tuple(AFFECT.values())))}",
                f"说说{when}我是什么状态",
                f"{when}我过得如何",
                f"你觉得{when}我高不高兴",
                f"我的情绪在{when}是怎样的",
                f"能不能形容下我{when}的心情",
            ]
        )
    else:
        owner = rng.choice(KIN + ROLE)
        s = rng.choice(
            [
                f"我现在{power}{feeling}",
                f"读完{yesterday}那本书，我现在{feeling}",
                f"{owner}说我{feeling}",
                f"{owner}{yesterday}{power}{feeling}",
                f"你还记得{yesterday}那件事吗",
                f"我{when}见到{owner}了",
                f"{yesterday}中午我吃的啥",
                f"我真的{power}{feeling}，你知道吗",
                f"{yesterday}和你聊天了，我那会说啥了",
                f"{owner}说：我{yesterday}{feeling}",
                f"{owner}{yesterday}是不是{feeling}",
                f"我{yesterday}出去买衣服了",
                f"{yesterday}你说的话还记得吗",
            ]
        )
        label = "plain"
    text = pick(PREFIX) + s + pick("啊|呀|呢|呐|！|嘛|来着|。|||")
    return sample(rng) if len(list(symbols(text))) > 94 else (text, label)


def train(steps=6300, chronology=False):
    seed = 14608
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    rng = Random(seed)
    if chronology:
        from .chronology import ACTIONS, Chronology
        from .chronology_data import sample as example

        target_name, source_name = "n1_chronology", "n1_reports"
        model = Chronology()
        before, after = EVENTS, ACTIONS
    else:
        model = ReportSensor()
        example = sample
        target_name, source_name = "n1_reports", "n1_echo"
        before, after = QUERIES, EVENTS
    state = restore(source_name)["model"]
    start = model.state_dict()
    for k, v in state.items():
        if k.startswith("label.1."):
            start[k][: len(before)].copy_(v)
        else:
            start[k].copy_(v)
    model.load_state_dict(start)
    opt = torch.optim.AdamW(model.parameters(), lr=0.00035, weight_decay=0.009)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=0.000045)
    clock = time.monotonic()
    stats = dict(
        seed=seed,
        steps=steps,
        source=digest(ROOT / "report_train.py"),
        parent=digest(ROOT / f"adapters/{source_name}.pt"),
        parameters=sum(p.numel() for p in model.parameters()),
        log=[],
    )
    for step in range(1, steps + 1):
        pairs = [example(rng) for _ in range(32)]
        ids, lengths = batch_text([p[0] for p in pairs])
        target = torch.tensor([after.index(p[1]) for p in pairs])
        ids.masked_fill_((ids >= 8) & (torch.rand(ids.shape) < 0.019), 3)
        _, p, _, _, aux = model(ids, lengths)
        loss = F.cross_entropy(p, target, label_smoothing=0.012) + 0.002 * aux
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.5, error_if_nonfinite=True)
        opt.step()
        schedule.step()
        if step % 350 == 0 or step == 1:
            row = dict(
                step=step,
                loss=round(float(loss.detach()), 4),
                hits=int((p.argmax(-1) == target).sum()),
                elapsed=round(time.monotonic() - clock, 1),
            )
            stats["log"].append(row)
            print(row, flush=True)
    if chronology:
        stats["course"] = digest(ROOT / "chronology_data.py")
    path = ROOT / f"adapters/{target_name}.pt"
    torch.save(dict(model=model.state_dict(), queries=after), path)
    stats["sha256"] = digest(path)
    (ROOT / f"results/train_{target_name}.json").write_text(json.dumps(stats, indent=2), encoding="utf8")


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("--chronology", action="store_true")
    args = p.parse_args()
    train(10400 if args.chronology else 6300, args.chronology)
