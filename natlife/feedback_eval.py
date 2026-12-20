"""Apply labelled mistakes once and examine retention, limited transfer and interference."""

import argparse
import json

import torch

from .concept_train import ROOT
from .continual import digest
from .dialogue_holdout import CHAINS, HOLDOUT
from .dialogue_state import SIGNALS
from .neural_dialogue import NeuralDialogue
from .online_correction import Adaptation
from .timeline import batch_text
from .turn_overlap import overlaps

# Fresh session-local shorthand. The two extra expressions are not used for updates.
SHORTHAND = [
    ("listen", "给我一个树洞", "我想要一个树洞", "今天能不能给我一个树洞呀"),
    ("lonely", "想和你拼个桌", "想跟你拼个桌", "今天也想和你拼个桌"),
    ("anxious", "胃里有群蝴蝶", "我胃里有一群蝴蝶", "今天胃里又有群蝴蝶了"),
    ("happy", "今天有彩虹", "今天有道彩虹", "今天的天空里有彩虹"),
    ("sad", "又下灰色雨了", "下灰色雨了", "好像又下起灰色雨了"),
    ("relieved", "警报解除了", "警报解除", "现在警报总算解除了"),
    ("advice", "帮我当参谋", "能帮我当参谋吗", "我想请你来当个参谋"),
    ("role_keep", "别摘面具", "可别摘面具", "这时候就别摘面具啦"),
    ("role_exit", "收起面具", "把面具收起来", "现在咱们收起面具吧"),
    ("silence", "亮红灯", "亮起红灯", "我这里要亮红灯了"),
    ("deny", "这帽子太大", "这帽子可太大了", "你给的这顶帽子太大了"),
    ("reason", "从哪看出来的", "你从哪儿看出来的", "你倒是讲讲从哪看出来的"),
]


def summarize(z, y, adapter, keys):
    before = z.argmax(1)
    after = adapter.apply(keys, z).argmax(1)
    return dict(
        n=len(y),
        before=int((before == y).sum()),
        after=int((after == y).sum()),
        gained=int(((before != y) & (after == y)).sum()),
        lost=int(((before == y) & (after != y)).sum()),
        changed=int((before != after).sum()),
    )


@torch.inference_mode()
def evaluate(version):
    torch.set_num_threads(2)
    encoder = NeuralDialogue.load(version).encoder

    def vectors(rows):
        z, _, keys = encoder.sense(*batch_text([q for q, label in rows]), features=True)
        y = torch.tensor([SIGNALS.index(label) for q, label in rows])
        return z, y, keys

    def measure(rows, adapter):
        z, y, x = vectors(rows)
        return summarize(z, y, adapter, x)

    def adapt(rows):
        adapter = Adaptation.empty(encoder)
        z, y, x = vectors(rows)
        edits = 0
        for j, (_, label) in enumerate(rows):
            if adapter.apply(x[j : j + 1], z[j : j + 1]).argmax() != y[j]:
                adapter = adapter.update(x[j : j + 1], z[j : j + 1], label)
                edits += 1
        return adapter, dict(
            edits=edits,
            units=adapter.rank,
            parameters=adapter.parameters,
            repeated=summarize(z, y, adapter, x),
        )

    held = [(s, k) for k, items in HOLDOUT.items() for s in items]
    probes = [row for chain in CHAINS for row in chain]
    _, near, _ = overlaps(version, [q for q, _ in held + probes])
    held = [row for row in held if row[0] not in near]
    probes = [row for row in probes if row[0] not in near]
    if {q for q, _ in held} & {q for q, _ in probes}:
        raise AssertionError("control set overlaps feedback")
    correction, first = adapt(held)
    first["other_turns"] = measure(probes, correction)
    aliases = [(q, k) for k, q, _, _ in SHORTHAND]
    adapter, second = adapt(aliases)
    second["rephrased"] = measure([(q, k) for k, _, a, b in SHORTHAND for q in (a, b)], adapter)
    second["other_turns"] = measure(held + probes, adapter)
    report = dict(sha256=digest(ROOT / "adapters" / (version + ".pt")), mistakes=first, shorthand=second)
    print(report)
    (ROOT / "results" / ("feedback_" + version + ".json")).write_text(
        json.dumps(report, indent=2), encoding="utf8"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("version", nargs="?", default="n1_resonance")
    evaluate(**vars(parser.parse_args()))
