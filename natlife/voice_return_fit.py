"""Single-thread CPU fitting, with optional exclusive checkpoint export."""

import argparse
import json
import re
from collections import Counter
from dataclasses import replace
from random import Random
from time import monotonic

import torch
from torch.nn import functional as F

from .concept_train import ROOT
from .continual import digest
from .turntaking import D, load_floor
from .verbatim import encode
from .voice_return import (
    CUES,
    FLOOR,
    INVITATIONS,
    NAME,
    RESUME,
    SCHEMA,
    TIMING,
    VoiceReturn,
)
from .voice_return_data import PREFIXES, synthetic
from .voice_return_eval import assess, history, reserved_texts
from .voice_scope_course import normalize


def train(steps, batch, seed, save):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.manual_seed(seed)
    rng = Random(seed)
    start = monotonic()
    base, resume = load_floor(FLOOR), load_floor(RESUME)
    base.requires_grad_(False)
    resume.requires_grad_(False)
    exclude = {normalize(x) for x in reserved_texts()}
    contexts = []
    for words in PREFIXES:
        if any(t is not None and normalize(t) in exclude for t in words):
            continue
        previous = history(base, resume, words)
        contexts.extend((previous, replace(previous, performing=True)))
    features = torch.stack([x.vector() for x in contexts])
    rows = []
    while len(rows) < steps * batch:
        at = rng.randrange(len(contexts))
        text, cue, invite = synthetic(rng, contexts[at])
        if not (0 < len(text) <= 94 and normalize(text) not in exclude):
            continue
        rows.append((text, at, CUES.index(cue), INVITATIONS.index(invite)))
    vocab = sorted(set(encode(["".join(sorted(set("".join(t for t, *_ in rows))))])[0].tolist()))
    model = VoiceReturn(vocab)
    with torch.no_grad():
        original = base.encoder.tok_emb.weight[vocab] * 10
        model.words.weight[2:].copy_(original)
        model.words.weight[1].copy_(original.mean(0))
    opt = torch.optim.AdamW(model.parameters(), lr=0.0021, weight_decay=0.007)
    anneal = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=0.00012)
    for i in range(steps):
        ids, at, goal, extra = zip(*rows[i * batch : (i + 1) * batch], strict=True)
        data = encode(ids)
        data[(torch.rand(data.shape) < 0.016) & data.ne(0)] = 1
        x = features[list(at)]
        a, b = model(data, x)
        targets, invite = torch.tensor(goal), torch.tensor(extra)
        # Learn cue semantics and the action the old GRU would take after this prefix.
        valid = targets.ne(0)
        state = x[valid, -D:][None].contiguous()
        choices = F.pad(a[valid, 1:].softmax(1), (0, 1))
        expected = F.one_hot(targets[valid] - 1, len(base.cues)).float()
        gold = base(expected[:, None], state)[0][:, 0].argmax(1)
        prior = base(choices[:, None], state)[0][:, 0]
        loss = (
            F.cross_entropy(a, targets, label_smoothing=0.003)
            + 0.7 * F.cross_entropy(b, invite, label_smoothing=0.003)
            + 0.18 * F.cross_entropy(prior, gold)
        )
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.3, error_if_nonfinite=True)
        opt.step()
        anneal.step()
        if i == 0 or (i + 1) % 400 == 0 or i == steps - 1:
            print(i + 1, round(float(loss.detach()), 4), round(monotonic() - start, 1), flush=True)
    model.eval()
    seen = {normalize(t) for t, *_ in rows}
    summary = dict(
        seed=seed,
        batch=batch,
        steps=steps,
        source=FLOOR,
        threads=1,
        contexts=len(contexts),
        parameters=sum(p.numel() for p in model.parameters()),
        unique=len(seen),
        overlap=len(seen & exclude),
        cues=Counter(CUES[a] for _, _, a, _ in rows),
        digests={s: digest(ROOT / "adapters" / (s + ".pt")) for s in (FLOOR, RESUME, TIMING)},
        **assess(model, base, resume),
    )
    print(json.dumps(summary, ensure_ascii=False), flush=True)
    if save:
        if not re.fullmatch(NAME + r"(?:_[a-z0-9]+)*", save):
            raise ValueError(save)
        checkpoint = ROOT / "adapters" / (save + ".pt")
        report = ROOT / "results" / ("train_" + save + ".json")
        if checkpoint.exists() or report.exists():
            raise FileExistsError(save)
        with checkpoint.open("xb") as stream:
            torch.save(dict(schema=SCHEMA, vocab=vocab, model=model.state_dict()), stream)
        probe = VoiceReturn.load(save)
        if any(not torch.equal(v, probe.state_dict()[k]) for k, v in model.state_dict().items()):
            raise RuntimeError("voice return weights differ after load")
        with report.open("x", encoding="utf-8") as stream:
            json.dump(summary, stream, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=2100)
    parser.add_argument("--batch", type=int, default=36)
    parser.add_argument("--seed", type=int, default=94271)
    parser.add_argument("--save", default="")
    args = parser.parse_args()
    train(args.steps, args.batch, args.seed, args.save)
