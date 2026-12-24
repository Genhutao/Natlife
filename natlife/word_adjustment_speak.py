"""Train feedback and recall expression on the same scalar representations."""

import json
from pathlib import Path

import torch
from torch.nn import functional as F

from .role_goal_plan import Speller, vector
from .word_adjustment import FORMS, NAME, SCHEMA, VOICE, Adjustment
from .word_adjustment_continue import (
    AUDIT,
    ROOT,
    TUNED,
    digest,
    signature,
    write_report,
)
from .word_adjustment_voice import corpus, recall


def pronounce(rows):
    rows = list(rows)
    features, lines = zip(*rows, strict=True)
    vocab = ("", *sorted(set("".join(lines))))
    n = 1 + max(map(len, lines))
    x = vector(features, VOICE)
    y = torch.tensor([[vocab.index(c) for c in s] + [0] * (n - len(s)) for s in lines])
    model = Speller(VOICE, n, vocab)
    opt = torch.optim.AdamW(model.parameters(), lr=0.005, weight_decay=0.002)
    for step in range(1000):
        logits = model(x)
        loss = F.cross_entropy(logits.transpose(1, 2), y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if step % 25 == 0 and float(loss.detach()) < 0.001 and logits.argmax(-1).eq(y).all():
            break
    model.eval()
    true = sum(model.spell(k) == line for k, line in rows)
    print(len(rows), step, true, float(loss.detach()), flush=True)
    if true != len(rows):
        raise ValueError("voice convergence")
    return (
        model,
        (n, vocab),
        dict(
            count=len(rows),
            steps=step + 1,
            exact=true,
            inputs=signature(rows),
            params=sum(p.numel() for p in model.parameters()),
        ),
    )


def train(seed=571012):
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.manual_seed(seed)
    pt = ROOT / "adapters" / (NAME + ".pt")
    path = ROOT / "results" / ("train_" + NAME + ".json")
    if pt.exists() or path.exists():
        raise FileExistsError(pt)
    cfg = json.loads(AUDIT.read_text("utf8"))
    if digest(TUNED) != cfg["sha256"] or any(digest(ROOT / k) != v for k, v in cfg["sources"].items()):
        raise ValueError("feedback reader drift")
    d = torch.load(TUNED, weights_only=True, map_location="cpu")
    if d["schema"] != SCHEMA or d["forms"] != FORMS:
        raise ValueError("semantic drift")
    voice, words, v = pronounce(corpus())
    memory, letters, m = pronounce(recall())
    with pt.open("xb") as f:
        torch.save(
            dict(
                schema=(SCHEMA, FORMS, VOICE),
                reader=d["reader"],
                voice=voice.state_dict(),
                dictionary=words,
                recall=memory.state_dict(),
                recall_dictionary=letters,
            ),
            f,
        )
    rt = Adjustment.load()
    if any(not torch.equal(w, d["reader"][k]) for k, w in rt.reader.state_dict().items()):
        raise ValueError("changed reader")
    sources = {
        **cfg["sources"],
        **{k: digest(ROOT / k) for k in [Path(__file__).name, "word_adjustment_voice.py"]},
    }
    write_report(
        path,
        dict(
            seed=seed,
            sources=sources,
            sha256=digest(pt),
            parent=cfg["sha256"],
            params=cfg["params"],
            voice=v,
            recall=m,
            scope="Check reconstruction of supervised expression on known semantic codes. No open-ended generation score.",
        ),
    )
    print("done", flush=True)


if __name__ == "__main__":
    train()
