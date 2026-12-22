"""Generalize entity boundaries without access to post-training evaluations.

Exact spans, including the start and end of every unquoted person's name,
are supervision. Adjacent roles can draw from the same character pool.
"""

import json
import random
import time
from pathlib import Path

import torch

from .statement_source import ROOT, StatementReader
from .statement_source_composed import compose
from .statement_source_course import MAX_DEPTH, QUOTES, Example, pick, site
from .statement_source_refine import _speaker, extra
from .statement_source_train import digest, objective, save
from .statement_source_transfer import thing

PARENT = ROOT / "adapters" / "statement_source_refined.pt"
OUT = PARENT.with_name("statement_source_spans.pt")
RESERVED = set(
    "在的说是告诉我她他你们这有应该到未后实核查放认猜想里上到边当过没曾之来前从哪会得原来先亲自去以为拿真假很要却个谁经最初信而向也给一了都下把让请"
)


def entity(r, base, lengths=(1, 2, 2, 2, 3, 3, 4)):
    # Sample full or partial unfamiliar names in every role. No test name list.
    name = base(r)
    if r.random() < 0.40:
        return name
    size = r.choice(lengths)
    buf = []
    for _ in range(size):
        char = r.choice(name) if name and r.random() < 0.38 else chr(r.randrange(0x4E00, 0x9DEF))
        while char in RESERVED:
            char = chr(r.randrange(0x4E00, 0x9DEF))
        buf.append(char)
    return "".join(buf)


def original(r):
    draw = r.random()
    if draw < 0.23:
        return extra(r)
    if draw < 0.43:
        return compose(r)
    ex = Example()
    person = lambda: entity(r, _speaker)
    obj = entity(r, thing, (1, 2, 2, 3, 3, 4, 4, 5, 6))
    place = lambda: entity(r, site, (1, 2, 2, 3, 4, 4, 5, 6))
    actor = person()
    if draw < 0.50:
        q = pick(
            r,
            "R之前说O在L吗|R是在想我吗|R说过什么|你相信R吗|你觉得O在L吗|你记得O在哪么|R说要去L买O|R猜O不值钱|R以为这次赢了|R提到O了吗|R问O是不是在L|R打算把O带到L|O在等你|R觉得O挺好|R说O好看|O在L边上卖得好吗|R说我一直都很难过|O在哪我不想说",
        )
        ex.add(q.replace("O", obj).replace("R", actor).replace("L", place()) + pick(r, "|？|。"))
        return ex
    ex.add(pick(r, "刚刚，|其实，|说起来，|起初，|刚才|昨天，|不过，|最后，||||||||||||"))
    kind = r.choices(
        ("belief", "verified", "correction", "hearsay", "hypothetical", "rejected", "fact"),
        (41, 15, 8, 17, 7, 5, 7),
    )[0]
    if kind == "belief":
        ends = []
        for _ in range(r.choice((0, 0, 0, 1, 1, 1, 2, 2, 3, MAX_DEPTH))):
            left, right = r.choice(QUOTES) if r.random() < 0.52 else ("", "")
            ex.mark("source", person())
            ex.add(
                pick(
                    r,
                    "表示|说|说过|曾说|告诉我|跟我说|讲|在便条里写|传话说|提起|提到|说的是|刚说|跟我讲|向我提起|对我说|听人说",
                )
                + pick(r, "：|，||||")
                + left
            )
            ends.append(right)
        form = (
            "H"
            + pick(r, "那会儿|前阵子|起初|本来|始终|一直|原先|此前|曾经|仍然|还|最初|当初|现在||||||||")
            + pick(r, "以为|以为|误以为|觉得|认为|认定|相信|坚信|猜|猜想|想当然地以为")
            + pick(r, "，|||||")
            + "X"
            + pick(r, "在|就在|还在|放在|装在|仍在|留在|藏在|被放在|搁在|现在在|一直在")
            + "P"
        )
        prior = ex.emit(kind, form, h=actor, x=obj, p=place())
        for right in reversed(ends):
            if right:
                ex.close(right)
            else:
                ex.stack.pop()
        if r.random() < 0.32:
            ex.separate(pick(r, "。|，但|。不过，|，可|，实际上|；后来|。然而，"), reset=True)
            ex.emit(
                "verified",
                pick(
                    r,
                    "A确认X在P|A核实后发现，X在P|A查了，X在P|A查证后确认它在P|A查过，原来在P|A核查过了，X在P|A检查后发现X在P|A查实了，X在P",
                ),
                x=obj,
                a=person(),
                p=place(),
                prior=prior,
            )
    else:
        form = pick(
            r,
            dict(
                verified="A核查后发现X在P|A核对后，X在P|A查实后，X确实在P|A检查后发现X在P|A亲自确认过X在P|A已经核实过了，X在P|A去看了，X在P|查了一下，X其实在P|A一查才知道X在P|确认了，X现在在P|A核验后发现X在P|查清了，X在P|实地查过，X在P",
                hearsay="S说X在P|S告诉我X在P|S提到X在P|S说，X在P|S说过X现在在P|S来信说X在P|据S讲，X就在P|S对我说X还在P|S表示X在P|S说过，X在P|S跟我讲，X在P|H听说X在P|H听说X还在P|H听说X可能在P|据说X在P|听说X放在P",
                hypothetical="假如X在P|要是X在P的话|假设X放在P|如果X被留在P|就当X还在P|要是X在P呢|假设X在P，这只是猜测",
                rejected="X不在P|X根本没在P|X并不在P|X压根不在P|X已经不在P",
                fact="X在P|X就放在P|X还在P|X放在P|X留在P|X现在搁在P|X在P那儿|X在P这里",
                correction="更正一下，X在P|A改口，X在P|A纠正说X在P|刚才说错了，X在P|X改放在P|纠正一下，X现在在P",
            )[kind],
        )
        ex.emit(kind, form, h=actor, a=actor, source=actor, x=obj, p=place())
    ex.add(pick(r, "。|。|。||！|哦。|呢。|。就这样。"))
    return ex


def train(seed=832497, steps=3200, size=20):
    report = ROOT / "results" / (OUT.stem + "_train.json")
    if OUT.exists() or report.exists():
        raise FileExistsError(OUT)
    meta = json.loads((ROOT / "results" / (PARENT.stem + "_train.json")).read_text(encoding="utf8"))
    if digest(PARENT) != meta["sha256"] or not all(
        digest(ROOT / p) == h for p, h in meta["sources"].items()
    ):
        raise ValueError("unexpected parent")
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    rng = random.Random(seed)
    model = StatementReader.load(PARENT).model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=0.0006, weight_decay=0.008)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=0.00008)
    start = time.monotonic()
    history = []
    for i in range(1, steps + 1):
        cases = [original(rng) for _ in range(size)]
        if any(len(c.chain) > MAX_DEPTH for row in cases for c in row.claims):
            raise ValueError("depth")
        opt.zero_grad(set_to_none=True)
        loss, _, _ = objective(model, cases, replace=0.09)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.5, error_if_nonfinite=True)
        opt.step()
        schedule.step()
        if i % 200 == 0 or i == 1:
            mark = dict(
                step=i,
                batch_loss=round(float(loss.detach()), 6),
                seconds=round(time.monotonic() - start, 2),
            )
            print(mark, flush=True)
            history.append(mark)
    save(model, OUT, meta["threshold"])
    meta["span_transfer"] = dict(
        seed=seed, steps=steps, batch=size, parent_sha256=meta["sha256"], progress=history
    )
    meta["sources"].update(
        {p.name: digest(p) for p in (Path(__file__), ROOT / "statement_source_composed.py")}
    )
    meta["sha256"] = digest(OUT)
    report.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf8")


if __name__ == "__main__":
    torch.set_num_interop_threads(1)
    train()
