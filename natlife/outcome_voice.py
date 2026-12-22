"""Slot realization for experience reports and decisions, trained on a closed inventory."""

import json
from pathlib import Path

import torch
from torch.nn import functional as F

from .claims_voice import FIELDS, Voice
from .concept_train import ROOT
from .continual import digest

FORM = {
    "pleasant": "V",
    "unpleasant": "V",
    "improved": "V",
    "cost": "V",
    "noted": "V",
    "duplicate": "V",
    "conflict": "V",
    "time": "V",
    "effort": "V",
    "mood": "V",
    "overall": "V",
    "basis": "VSK",
    "unknown": "K",
    "incomplete": "K",
    "early": "K",
    "weak": "K",
    "close": "K",
    "disputed": "K",
}


class OutcomeVoice(Voice):
    kinds = FORM
    schema = (FIELDS, FORM)


def train():
    examples = {
        "pleasant": ("看来V让你心里舒服了些。", "V能让你放松一点，真好。", "这次V的感受还不错。"),
        "unpleasant": (
            "V让你不好受了。想说的话，我听着。",
            "这次V的滋味不好受啊。",
            "听起来V让你挺难受的。",
        ),
        "improved": ("看来V对你挺管用。", "这回V的体验不错。", "这次V有帮助。"),
        "cost": ("这次V不太顺利。", "这回V的结果不太理想。", "听起来V这次没达到你的预期。"),
        "noted": (
            "又多了一次V的实际体验。",
            "这次V的结果也记下了。",
            "以后再考虑V，我会参考这次的结果。",
        ),
        "duplicate": (
            "今天V的体验已经算过一次了。",
            "V这次的情况不重复计入。",
            "我把今天V的经历合在一起看。",
        ),
        "conflict": (
            "这次V和之前的感受有出入，先不下结论。",
            "对V的反馈变了，我会先搁置以前的判断。",
            "V的效果有变化，还要看后面的体验。",
        ),
        "time": (
            "赶时间的话，我建议V。你之前这么做比较快。",
            "你在意速度，我会优先选V，之前比较省时。",
            "按你前几次用时的反馈，V比较合适。",
        ),
        "effort": ("想省力的话，我建议V。", "按你之前的体验，V会轻松些。", "考虑到体力，我更推荐V。"),
        "mood": (
            "我会选V。之前你这么做，心情往往好一些。",
            "想让自己舒服点，可以试试V。",
            "按你前几次的感受，我会优先考虑V。",
        ),
        "overall": (
            "从你前几次的效果看，我建议V。",
            "按你试过的结果，我更倾向于V。",
            "你可以考虑V。过去的体验更支持这个选择。",
        ),
        "basis": (
            "你在S天里试过V。按K这点看，它的反馈比较好。",
            "我参考了你在S天里对V的反馈，主要考虑K。",
            "我是按K选的。你分S天提过V的实际效果。",
        ),
        "unknown": (
            "手头没有足够的K信息。你试过哪些办法？",
            "我还不了解你之前的K情况。",
            "你试过之后，K方面感觉怎么样？",
        ),
        "incomplete": (
            "两种办法的K反馈还没收全，暂时不好比较。",
            "按K来选，我还缺其中一种办法的反馈。",
            "我只知道一边的K表现，还比不了。",
        ),
        "early": (
            "关于K，试过的次数还少，先别当成规律。",
            "K方面的体验还不够多，暂时看不出哪种更适合。",
            "我还想多了解几次你在K方面的体验再判断。",
        ),
        "weak": (
            "按K来看，我还没有把握推荐哪一种。",
            "从K来看，还没找到能放心推荐的办法。",
            "你最近试过吗？我对K方面的判断把握不大。",
        ),
        "close": (
            "按K来看，两个办法差不多。还有别的考虑吗？",
            "两种办法在K方面差距不明显。",
            "只看K还分不出高下，你更看重什么？",
        ),
        "disputed": (
            "K方面最近出现了相反的反馈，我想再确认一下。",
            "K方面的体验有出入。最近一次怎么样？",
            "你对K的反馈变了，我先不沿用原来的推荐。",
        ),
    }
    dest = ROOT / "adapters/n1_outcome_voice.pt"
    if dest.exists():
        raise FileExistsError(dest)
    torch.set_num_threads(1)
    torch.manual_seed(96113)
    rows = [(i, j, text) for i, key in enumerate(FORM) for j, text in enumerate(examples[key])]
    alphabet = "\0" + "".join(sorted(set("".join(x[2] for x in rows))))
    width = max(len(x[2]) for x in rows) + 1
    net = OutcomeVoice(alphabet, width)
    op = F.one_hot(torch.tensor([i for i, _, _ in rows]), len(FORM)).float()
    variants = F.one_hot(torch.tensor([j for _, j, _ in rows]), 3).float()
    target = torch.tensor([[alphabet.index(c) for c in s] + [0] * (width - len(s)) for _, _, s in rows])
    opt = torch.optim.AdamW(net.parameters(), lr=0.005)
    for step in range(1, 651):
        loss = F.cross_entropy(net(op, variants).transpose(1, 2), target)
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step > 100 and float(loss.detach()) < 0.0015:
            break
    for i, j, text in rows:
        key = tuple(FORM)[i]
        if net.utter(key, j, **{k: k for k in FORM[key]}) != text:
            raise ValueError("voice mismatch")
    torch.save(dict(schema=net.schema, alphabet=alphabet, width=width, model=net.state_dict()), dest)
    stats = dict(
        source=digest(Path(__file__)),
        sha256=digest(dest),
        steps=step,
        programs=len(rows),
        seed=96113,
        parameters=sum(p.numel() for p in net.parameters()),
        scope="Exact reconstruction of a closed set of training phrasings only.",
    )
    (ROOT / "results/train_n1_outcome_voice.json").write_text(
        json.dumps(stats, indent=2) + "\n", encoding="utf8"
    )
    print(stats)


if __name__ == "__main__":
    train()
