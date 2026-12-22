"""Offline language for communicating evidence status, without private text."""

import argparse
import json
from pathlib import Path

import torch
from torch.nn import functional as F

from .claims_voice import Voice
from .concept_train import ROOT
from .continual import digest

COURSE = {
    "missing": (
        "我还不知道T。你没给过确切信息。",
        "T还不清楚。我不想凭空猜一个。",
        "目前没法确认T。还缺一条明确的记录。",
    ),
    "missing_reason": (
        "你还没有明确告诉我T，我手头也没有能核实它的记录。",
        "要确定T，得有你明确说过或核实过的信息。目前还没有。",
        "我还不知道T。现在的信息不足以得出结论。",
    ),
    "seek": ("能补充一下T吗？", "我还不确定T，你知道确切情况吗？", "关于T，你有确认过的消息吗？"),
    "not_enough": (
        "现有信息还不能确定T。",
        "我还没找到关于T的确切依据。",
        "还需要核实T，暂时不能下结论。",
    ),
    "need_target": (
        "有几件事都对得上，你问的是哪一件？",
        "你指的是谁的那一项？",
        "这几条记录指向不同的人或事。你想问哪一个？",
    ),
    "put": ("记下了，你说T是V。", "好，按你的说法，T是V。", "嗯，T是V。"),
    "checked": (
        "好，你已经核实过，T是V。",
        "这次有了确认的消息，T是V。",
        "明白了。按你核实过的结果，T是V。",
    ),
    "change": ("好，我按这次更正，T是V。", "明白，T改为V。", "我更新一下，T是V。"),
    "change_from": (
        "明白，T从W改为V。",
        "好，T按V记，之前的W作废。",
        "我按你的更正来。T是V，原来的W不再采用。",
    ),
    "removed": (
        "好，之前关于T的记录撤回了。",
        "明白，原先的T先不作数了。",
        "我不再把之前的T当成已知信息了。",
    ),
    "known": ("你说过，T是V。", "按前面的记录，T是V。", "我记得你说的是V，指的是T。"),
    "basis_user": (
        "你之前明确说过T是V。我能确认的是你这样告诉过我。",
        "T是V，依据是你先前的直接陈述。我没有另外核实。",
        "我引用的是你说过的那条信息，T是V。",
    ),
    "basis_checked": (
        "你说自己已经核实过，T是V。",
        "按你给出的核实结果，T是V。",
        "你后来确认了T是V。我依据的是那次确认。",
    ),
    "supported": ("你几次提到的T都是V。", "前面的几条记录一致，T是V。", "你不止一次说过T是V。"),
    "conflict": (
        "关于T，我听到了V和W两个说法。以哪个为准？",
        "T有两种说法，V和W。能帮我核对一下吗？",
        "你前后说过V和W，我还不确定T该按哪个记。",
    ),
    "unconfirmed": (
        "T还没有确定。V只是一种说法。",
        "V还没得到核实，暂时不能拿它来确定T。",
        "关于T，目前只有V这个未确认的说法。",
    ),
    "hypothesis": (
        "还不能确定T。V只是假设，需要另外确认。",
        "你把T假设成了V，实际情况还没说。",
        "T暂时未知。V只是讨论时设的条件。",
    ),
    "rumor": (
        "听来的说法是T为V，还没有核实。",
        "T有个说法是V，先别当作定论。",
        "V是转述来的，T还需要核实。",
    ),
    "named_rumor": (
        "K说T是V，实际情况还需要核实。",
        "关于T，V这个说法来自K，尚未证实。",
        "按K的说法，T是V。我们还缺独立确认。",
    ),
    "guess": ("你猜T是V，还需要确认。", "V是对T的推测，暂时还不能确定。", "目前只是猜测T为V。"),
    "previous_hypothesis": (
        "按刚才的设想，T是V。",
        "之前假定的T是V。",
        "你问的是设想里的情况，T暂按V。",
    ),
    "no_guess": ("你还没给过关于T的假设。", "之前没提到T的假设值。", "我没找到关于T的设想。"),
    "denied": (
        "目前只排除了T是V，还不知道确切答案。",
        "你否定了V，但还没有确定T。",
        "V已经排除了。T还需要确认。",
    ),
    "who": ("这个说法来自K。", "是K说的。", "你提到的消息来源是K。"),
    "test_yes": ("对，按已有记录，T是V。", "是的，你之前明确说过T是V。", "对得上，T是V。"),
    "test_no": (
        "和之前的信息不一致。你说过T是V，这次问的是W。",
        "你之前说T是V，和W对不上。",
        "我记得T是V。你问的W跟记录不一样。",
    ),
    "unverified_test": (
        "还不能确定T是V，需要一条明确的记录。",
        "你问的V还没得到证实，T暂时未知。",
        "现有线索不足以确认T是V。",
    ),
    "rumor_only": (
        "T目前只有转述的说法，没法核实。",
        "我没有能确认T的记录。",
        "关于T，现有消息都还没证实。",
    ),
    "context": (
        "之前你把T假设为W，后来明确给出的结果是V。",
        "T按V记。W只是当时的设想。",
        "现在知道T是V。之前提过的W是一个假设。",
    ),
    "same_guess": (
        "一开始只是设想，后来你确认了T是V。",
        "T是V，先前的假设已经得到你的确认。",
        "你后来给出了明确消息，T是V。",
    ),
    "different": (
        "你明确说过T是V，W只是另一个未核实的说法。",
        "另有W的说法，但你先前给出的T是V。",
        "T按你明确说过的V记。W还缺少确认。",
    ),
    "belief": (
        "K以为T在V，实际位置还要核实。",
        "按你说的，K原先认为T在V，真实情况还不清楚。",
        "K的看法是T在V。这还不能确定实际位置。",
    ),
    "holder": ("K。", "是K。", "说的是K。"),
    "relay": (
        "这句话经S转述，持有这个想法的是K。",
        "转述人依次是S，最后说到的是K的看法。",
        "S负责传话，K才是持有这个想法的人。",
    ),
    "who_believes": ("K。", "这么想的是K。", "是K。"),
    "believed_value": ("K原先以为在V。", "按K当时的想法，是V。", "K相信的位置是V。"),
    "reported_value": ("按K的说法是V。", "K提到的是V。", "是K说的V。"),
    "disputed": (
        "你还提过W，但后来核实T是V。",
        "T以你核实的V为准，另一个说法是W。",
        "之前听说的是W，核实后的T是V。",
    ),
    "belief_now": (
        "K原以为T在W，后来核实是在V。",
        "T实际在V，K先前以为在W。",
        "按核实结果，T在V。W是K原来的看法。",
    ),
    "no_source": (
        "关于T，你没有提到具体是谁传的消息。",
        "我没找到T这条消息的具体传话人。",
        "没有记录说明是谁转述了T。",
    ),
    "no_belief": (
        "你没提过谁对T有那样的看法。",
        "没有记录表明谁对T持有这种看法。",
        "关于T，我还不知道说的是谁的想法。",
    ),
}


def train(name, place=False):
    cls = Voice
    course = COURSE
    if place:
        from .place_voice import PlaceVoice
        from .place_voice_lessons import COURSE as place_course

        cls, course = PlaceVoice, place_course
    intents = tuple(cls.kinds)
    if not name.startswith("n1_claims_voice") or not name.replace("_", "").isalnum():
        raise ValueError(name)
    dest = ROOT / "adapters" / (name + ".pt")
    if dest.exists():
        raise FileExistsError(name)
    torch.set_num_threads(1)
    torch.manual_seed(70086)
    assert set(course) == set(intents)
    rows = [(i, k, t) for i, v in enumerate(intents) for k, t in enumerate(course[v])]
    alphabet = "\0" + "".join(sorted(set("".join(s for _, _, s in rows))))
    width = max(len(t) for _, _, t in rows) + 1
    labels = F.one_hot(torch.tensor([i for i, k, t in rows]), len(intents)).float()
    variants = F.one_hot(torch.tensor([k for i, k, t in rows]), 3).float()
    truth = torch.tensor([[alphabet.index(c) for c in t] + [0] * (width - len(t)) for i, k, t in rows])
    net = cls(alphabet, width)
    opt = torch.optim.AdamW(net.parameters(), lr=0.004)
    for i in range(800):
        logits = net(labels, variants)
        loss = F.cross_entropy(logits.transpose(1, 2), truth)
        opt.zero_grad()
        loss.backward()
        opt.step()
        if (
            i > 100
            and i % 25 == 0
            and torch.equal(logits.argmax(2), truth)
            and float(loss.detach()) < 0.002
        ):
            break
    for j, k, t in rows:
        actual = net.utter(intents[j], k, **{x: x for x in cls.kinds[intents[j]]})
        assert t == actual, (t, actual)
    torch.save(dict(schema=cls.schema, alphabet=alphabet, width=width, model=net.state_dict()), dest)
    report = dict(
        steps=i + 1,
        seed=70086,
        parameters=sum(p.numel() for p in net.parameters()),
        programs=len(rows),
        sha256=digest(dest),
        source=digest(Path(__file__)),
        place_lesson=digest(ROOT / "place_voice_lessons.py") if place else None,
        scope="Language rendering of learned typed projections. Slot round-trip on training phrases, not independent language quality.",
    )
    (ROOT / "results" / ("train_" + name + ".json")).write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf8"
    )
    print(report, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--name", default="n1_claims_voice")
    p.add_argument("--place", action="store_true")
    train(**vars(p.parse_args()))
