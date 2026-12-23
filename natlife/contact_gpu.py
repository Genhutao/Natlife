"""DirectML comparisons for cue selection, social history and neural decoding."""

import json
from importlib.metadata import version
from pathlib import Path

import torch
from torch.nn import functional as F

from .action_cue import STATES, ActionCue
from .action_voice import ANGLES, ActionVoice
from .concept_train import ROOT
from .concern_context import Continuity
from .concern_fit import samples
from .contact import Contact
from .continual import digest
from .dialogue_state import MAX_NAME, MOODS, ROLES
from .dialogue_voice import VARIANTS
from .impulse_gpu import Decoder
from .invite_voice import MEANINGS, Tell
from .occasion_hint import HintReader
from .path_gpu import compare
from .reverie import encode


def jobs():
    batch = 48

    def one(n):
        return F.one_hot(torch.arange(batch) % n, n).float()

    from itertools import product

    from .expression import Reader
    from .expression import encode as expression_ids
    from .quantity_machine import ROWS, VIEWS, Machine
    from .request_voice import KINDS, SLOTS, Words
    from .request_voice import VARIANTS as word_variants
    from .response_attitude import Attitude
    from .willingness import Willingness
    from .willingness_carry_fit import batch as policy_examples

    q = expression_ids(
        [
            "十二加五等于几",
            "先不求值，43×8，你明白什么意思吗",
            "小猫，听我讲",
            "上一题我让你算什么来着",
            "复述：8+4",
            "他让你做什么",
            "再减去五",
            "你想算就算，21×(14+2)",
        ]
        * 6
    )
    for name, typ in (("n1_expression_ellipsis", Reader), ("n1_response_attitude_tone", Attitude)):
        yield name, typ.load(name), (q,)
    yield "n1_willingness_carry", Willingness.load("n1_willingness_carry"), policy_examples(288)[0]
    views = torch.tensor(list(product(range(len(ROLES)), range(len(SLOTS)), range(word_variants))))
    yield "n1_request_voice", Words.load(), (views, torch.arange(len(KINDS)))
    yield (
        "n1_quantity_machine",
        Machine.load(),
        (torch.tensor(ROWS), torch.tensor(list(product(range(len(VIEWS)), range(3))))),
    )
    prompt = encode(
        [
            "你为什么跟着我念？",
            "还记得我为什么这么问吗",
            "轮到你来起个头了",
            "我想跟你说几句话。",
            "在哪里听过歌？",
            "之前是谁和我一起吃面？",
            "你有话想和我说吗",
            "想看看你会不会照着读。",
        ]
        * 6
    )
    for name, typ in [
        ("n1_contact_transfer_roles", Contact),
        ("n1_occasion_hint_clauses", HintReader),
    ]:
        yield name, typ.load(name), (prompt,)
    from .lexical_reader import lookup
    from .occasion_aspect import AspectReader
    from .occasion_link import NAMES, pivot
    from .timeline import batch_text

    ids = batch_text(
        [
            "大雪那天我跟小晴在秋园吃了苹果。",
            "我跟谁喝的果汁？",
            "我吃了啥来着",
            "那杯茶是谁和我一起喝的？",
            "昨天我跟小风在湖畔听音乐。",
            "前天中午我在南山吃了凉粉。",
        ]
        * 8
    )[0]
    for key in ("occasions", "occasion_clause", "pivot"):
        name = NAMES[key]
        net = pivot() if key == "pivot" else AspectReader.load(name)
        yield name, net, (ids, lookup(net.lexicon, ids))
    name = "n1_action_direction"
    yield name, ActionCue.load(name), (prompt, one(len(STATES)))
    yield "n1_social_return", Continuity.load(), samples(192)[0]
    for name, typ, n in [
        ("n1_invite_contact", Tell, len(MEANINGS)),
        ("n1_action_voice", ActionVoice, len(ANGLES)),
    ]:
        net = Decoder(typ)
        yield (
            name,
            net,
            (
                one(n),
                torch.zeros(batch, len(ROLES)),
                one(len(MOODS)),
                one(VARIANTS),
                (torch.rand(batch, MAX_NAME) > 0.7).float(),
                torch.randint(1, len(net.reader.alphabet), (batch, 13)),
            ),
        )


def run():
    import torch_directml as dml

    torch.manual_seed(214563)
    torch.set_num_threads(1)
    dev = dml.device()
    if dev.type != "privateuseone":
        raise RuntimeError("no hardware device")
    results = {}
    for name, net, inputs in jobs():
        path = ROOT / "adapters" / (name + ".pt")
        h = digest(path)
        row = compare(net, inputs, dev)
        if digest(path) != h:
            raise RuntimeError("changed weight")
        results[name] = dict(sha256=h, parameters=sum(p.numel() for p in net.parameters()), **row)
        print(name, row, flush=True)
    report = dict(
        source=digest(Path(__file__)),
        compare=digest(ROOT / "path_gpu.py"),
        torch=str(torch.__version__),
        directml=version("torch-directml"),
        device=dml.device_name(0).strip(chr(0)),
        scope="Trained forward tensors on DirectML vs CPU. Voice includes condition and 13 decoder steps. Input encoding, history and final selection on host. CPU fallback warnings fail.",
        results=results,
        passed=all(row["passed"] for row in results.values()),
    )
    (ROOT / "results" / "gpu_contact.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf8"
    )
    if not report["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    run()
