"""Assess the second repair head, and unseen nested language after training."""

import argparse
import json
from hashlib import sha256

import torch

from .continual import digest
from .neural_dialogue import restore
from .occasion_link import load
from .trace_context import TraceBank
from .trace_context_audit import ROOT, output, save
from .trace_context_dialogue import hear as existing
from .trace_context_repair import attach
from .trace_context_repair import hear as proposed
from .trace_context_repair_eval import isolated, open_dialogue, regress
from .trace_context_repair_transfer import Example, cases, judge
from .trace_context_report import report
from .trace_context_revision_fit import excluded, materials


def freeze(reader, edits):
    sources = report(
        reader,
        "trace_context_open",
        "trace_context_revision_eval",
        "trace_context_repair_eval",
        "trace_context_repair_transfer",
        "trace_context_repair",
    )
    net = restore(edits)
    path = ROOT / "results" / ("train_" + edits + ".json")
    manifest = json.loads(path.read_text(encoding="utf8"))
    sha = digest(ROOT / "adapters" / (edits + ".pt"))
    raw = net["hashes"].numpy()
    reserved = excluded()
    if (
        manifest["sha256"] != sha
        or manifest["sources"] != materials()
        or sha256(raw).hexdigest() != manifest["ledger"]
        or len(raw) != manifest["unique"]
        or any(v.tobytes() in reserved for v in raw)
    ):
        raise ValueError("changed training source or ledger contamination")
    sources["checkpoints"][edits] = sha
    sources["edit_manifest"] = digest(path)
    sources["ledger"] = {"unique": len(raw), "reserved": len(reserved), "intersections": 0}
    return sources


def fresh():
    for field, old, alt, new, phrase in (
        ("food", "蒸饼", "菌菇煲", "玫瑰豌豆黄", "我点的那份甜点"),
        ("place", "月华街", "蕙风桥", "翠微苑", "当时会合的地方"),
        ("person", "赵思", "钟珺", "罗阳", "一同去的人"),
        ("feeling", "心酸", "愉快", "稍微紧张", "我那阵子的实际感受"),
    ):
        for before, opposite in ((old, alt), (alt, old)):
            for line in (
                f"不好意思，刚才说颠倒了。{phrase}该是{new}。",
                f"我上面记混了，{phrase}明明是{new}啊。",
                f"纠正下，{phrase}得是{new}，可不是{before}哦。",
                f"不对不对，{phrase}不是{before}，是{new}才对。",
            ):
                yield Example("edit", line, field, before, new)
            for line in (
                f"纠正下，{phrase}得是{new}，可不是{opposite}哦。",
                f"不对不对，{phrase}不是{opposite}，是{new}才对。",
            ):
                yield Example("different_prior", line, field, before)
            for line in (
                f"别信剧里的我说的‘记错了，{phrase}是{new}’。",
                f"我刚才弄错了，{phrase}应该是{new}。这句话做例句通顺吗？",
                f"我上面记反了，{phrase}得是{new}。请保留原句并标出动词。",
                f"今天学了一个句式，比如刚才说错了，{phrase}其实是{new}。",
                f"他猜我说反了，{phrase}也许是{new}，可他不清楚。",
                f"“讲错了，{phrase}是{new}。”这是我朋友要我转述给别人听的。",
                f"帮我断句我上句写错了{phrase}是{new}才对",
            ):
                yield Example("nested", line, field, before)
            for line in (
                f"我会不会搞混了呢？{phrase}真是{new}吗？",
                f"要是我讲反了呢？{phrase}该是{new}，这样是不是也说得通？",
                f"没弄错，我从没讲过{phrase}是{new}。",
                f"我上面记反了，{phrase}得是{new}，等等，我又没把握了，先不要改。",
                f"我刚才说错了，可{phrase}也不一定是{new}。",
                f"是我搞混了还是你搞混了？{phrase}到底是{new}还是{before}？",
                f"我没有要更正{phrase}是{new}的意思。",
            ):
                yield Example("uncertain", line, field, before)
            for line in (
                f"说的是另外一趟啊，我上周说错了，{phrase}实际是{new}。",
                f"群里的小田又说自己记错了，{phrase}其实是{new}。",
                f"我上个月提过的那回我表述有误，{phrase}是{new}。和刚才那条无关。",
                f"别人的事我就知道这些。他说搞错了，{phrase}是{new}。",
                f"那位旁观者觉得我弄错了，{phrase}应当是{new}。",
                f"她刚才让你转告我她记岔了，{phrase}是{new}。",
            ):
                yield Example("owner_or_date", line, field, before)


@torch.inference_mode()
def run(tag, reader, edits):
    path = output(tag)
    start = freeze(reader, edits)
    base = load(capacity=72, verify=True)
    main = TraceBank.from_bank(base, reader=reader)
    variant = attach(TraceBank.from_bank(base, reader=reader), edits)
    ledger = {h.tobytes() for h in restore(edits)["hashes"].numpy()}
    tests = tuple(fresh())
    arms = {}
    for label, model, callback in (("standard", main, existing), ("edit", variant, proposed)):
        probes = judge(model, callback, tests, ledger)
        if any(c["seen"] for c in probes["counts"].values()):
            raise ValueError("fresh probe seen by edit model")
        arms[label] = {"new": probes}
        print(label, probes["counts"], flush=True)
    prior = {
        "controls": isolated(variant, proposed),
        "open": open_dialogue(variant, proposed, ledger),
        "transfer": judge(variant, proposed, tuple(cases()), ledger),
    }
    for key, value in prior.items():
        print(key, value["counts"], flush=True)
    regression = regress(main, variant)
    if start != freeze(reader, edits):
        raise ValueError("changed assessment")
    print("regression changes", len(regression["changes"]), flush=True)
    save(
        path,
        {
            "provenance": start,
            "arms": arms,
            "diagnostics": prior,
            "regression": regression,
            "scope": (
                "Second reader tuned after seeing only the first transfer error patterns. The earlier transfer "
                "is diagnostic. All of those lines were excluded from training. The new set consists of "
                "typed histories and spoken questions. Cases checking speaker, tense, old witness and uncertainty "
                "are deliberately overrepresented and cannot estimate rates in actual conversations."
            ),
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("tag")
    parser.add_argument("--reader", required=True)
    parser.add_argument("--edits", required=True)
    torch.set_num_threads(1)
    run(**vars(parser.parse_args()))
