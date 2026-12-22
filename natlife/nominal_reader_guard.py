"""A separate follow-on reader trained with reported, hypothetical and rejected questions."""

import argparse
import importlib

import torch

from . import nominal_reader as first
from .concept_train import ROOT
from .sprout_train import train


NAME = "n1_sprout_nominal_guard"
ASKS = (
    "X在哪儿", "我把X放在哪里", "X跑到哪儿去了", "X我收哪儿了",
    "我把X搁哪儿了", "X在哪里放着", "去哪里找X", "X到底搁哪了",
    "X给谁拿着", "X放进了哪个盒子", "X以前在哪儿", "X一开始放哪",
)
EMBED = (
    "没人在乎{}", "他在问{}", "我也不清楚{}", "我还真说不好{}", "不许问{}",
    "我可没有问你{}", "请不要再问我{}", "别管{}", "我已经弄清楚{}了", "她很清楚{}",
    "谁也不知道{}", "我没告诉过别人{}", "我不记得自己问过{}", "我只是在复述「{}」",
    "他以前问过我{}", "我又不是要问{}", "不需要回答{}", "他老问我{}，我都烦了",
    "我没有想打听{}", "别纠结{}", "我知道{}，不用找了", "他只是担心{}",
    "我没忘记{}", "我正在教他怎么问{}", "我自己能想起{}", "我当然知道{}",
)
NON_QUERY = (
    "X在Z对吗", "X真的放在Z吗", "X没有搁在Z", "X不在Z吧", "X怎么可能在Z",
    "我要是把X放到Z呢", "我打算把X拿去Z", "你觉得X放在Z合适不合适",
    "把X拿到Z去", "请你将X收起来", "我没把X搁在Z", "要不要把X放在Z",
    "我在Z买了X", "有人说X好像在Z", "如果X不在Z怎么办", "我想把X带到Z",
    "是不是你拿走了X", "我不喜欢X", "X怎么坏掉了", "X放哪儿都行", "X哪儿也没去",
    "X是在哪买的", "X是在哪做的", "X哪里出了问题", "X哪里能买",
    "X花了多少钱", "我能借X吗", "X修好了没有", "X是你的吗", "X可不是我的",
    "不要挪我的X", "为什么要把X拿走", "你在哪看过X", "你还认识X吗",
)
DIRECT = (
    "请帮我回想，{}", "我现在想知道{}", "忘了，{}", "能说说{}吗", "顺口问一句，{}",
    "我想请教一下，{}", "对了你还记得{}吗", "刚才说到{}来着", "你知道{}不",
)


def contrast(r):
    x, modifier = first._name(r)
    if "手表" in x or not 0 < first._token_count(x) <= first.WIDTH:
        return contrast(r)
    z = r.choice("天台 花房 后门 房间 隔壁 客厅 床边 走廊里".split())
    label = "plain"
    p = r.random()
    if p < 0.38:
        sentence = r.choice(EMBED).format(r.choice(ASKS))
    elif p < 0.74:
        sentence = r.choice(NON_QUERY)
    else:
        # Similar framing may contain a genuine direct request.
        sentence = r.choice(DIRECT).format(r.choice(ASKS[:8]))
        label = "where"
    sentence += first._pick(r, "。|！|？|啊|") if label == "plain" else first._pick(r, "？|呢？|呀？|")
    return first._fill(sentence, x, "", modifier, z, act=label)


def sample(r):
    return contrast(r) if r.random() < 0.24 else first.sample(r)


def run(*, steps=640, seed=113779, name=NAME):
    if (ROOT / "adapters" / (name + ".pt")).exists():
        raise FileExistsError("use a fresh n1_sprout checkpoint name")
    train(
        steps=steps, seed=seed, base=first.NAME, name=name, rate=0.000087,
        stable_addresses=True, data=importlib.import_module("natlife.nominal_reader_guard"),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", default=NAME)
    parser.add_argument("--steps", type=int, default=640)
    parser.add_argument("--seed", type=int, default=113779)
    torch.set_num_interop_threads(1)
    run(**vars(parser.parse_args()))

