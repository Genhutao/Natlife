"""Teach a new text encoder how the trained writer reads a question.

The writer has learned useful syntax but previously relied on the spelling
of variables. The text encoder receives only references to first mentions
for mixed Chinese questions. It learns to reproduce the *representation*
of a frozen full-text teacher on the original verified training stream.
Both teacher and student share a frozen output decoder. No new program is
added to the training set and no teacher answer is executed.
"""

import copy
import json
import math
import time
from random import Random

import torch
from torch.nn import functional as F

from .concept_train import ROOT
from .continual import digest
from .induction_codec import Codec, make_lexicon, pack
from .induction_rank import read_writer
from .induction_sections import canonical_intent
from .induction_train import corpus, example, save, score, transform
from .program_provenance import fingerprint


class Referents(Codec):
    def question(self, text):
        return super().question(canonical_intent(text))


def apprentice(teacher, lexicon, questions):
    vocab = make_lexicon(canonical_intent(q) for q in questions)
    reader = Referents(lexicon.words, lexicon.passes, vocab)
    model = copy.deepcopy(teacher).eval()
    model.requires_grad_(False)
    table = torch.nn.EmbeddingBag(
        len(vocab) + 2, teacher.spelling.embedding_dim, mode="sum", padding_idx=0
    )
    with torch.no_grad():
        # New mention-address features begin neutral. Copy only learned
        # character patterns shared by the teacher and the new input stream.
        table.weight.zero_()
        table.weight[1].copy_(teacher.spelling.weight[1])
        for term, index in vocab.items():
            if term in lexicon.inputs:
                table.weight[index].copy_(teacher.spelling.weight[lexicon.inputs[term]])
    model.spelling = table
    modules = (
        model.spelling,
        model.inp,
        model.position,
        model.local,
        model.balance,
        model.focus,
        model.state,
        model.ctx,
        model.arity,
        model.roles,
        model.presence,
        model.control,
    )
    for module in modules:
        module.requires_grad_(True)
    return model, reader


def targets(teacher, codec, questions):
    latent = []
    for start in range(0, len(questions), 64):
        group = questions[start : start + 64]
        with torch.inference_mode():
            mem = teacher.read(*pack([codec.question(t) for t in group]))
            latent.append([v for v in sketch(mem)])
    return [torch.cat(items) for items in zip(*latent, strict=True)]


def sketch(memory):
    plan, key, value, mask, presence, arity, roles = memory
    weight = (mask.float() / mask.sum(1, keepdim=True)).unsqueeze(-1)
    return plan, (weight * key).sum(1), (weight * value).sum(1), presence, arity, roles


def imitate(memory, goal):
    pred = sketch(memory)
    match = [
        ((x - y).square().mean(1) / y.square().mean(1).clamp_min(0.1)).mean()
        for x, y in zip(pred, goal, strict=True)
    ]
    # Calibrate dense predictions in latent space as well as sparse
    # positive hints about the lexical choices the decoder needs.
    hint = F.binary_cross_entropy_with_logits(
        pred[3], goal[3].sigmoid(), pos_weight=pred[3].new_tensor(6.0)
    )
    arity = F.kl_div(pred[4].log_softmax(1), goal[4].softmax(1), reduction="batchmean")
    return 2 * match[0] + 0.45 * (match[1] + match[2]) + 0.2 * sum(match[3:]) + 0.4 * hint + 0.06 * arity


def train(steps=3600):
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    start = time.monotonic()
    seed = 783177
    torch.manual_seed(seed)
    rng = Random(seed)
    teacher, lexicon, stats = read_writer("writer")
    train, held = corpus()
    stream = fingerprint(json.dumps([(p.source, p.statements) for p in train], ensure_ascii=False))
    if stream != stats["training"]:
        raise ValueError("teacher stream changed")
    questions = [q for p in train for q in p.statements]
    model, reader = apprentice(teacher, lexicon, questions)
    active = [p for p in model.parameters() if p.requires_grad]
    records = transform(train, reader)
    encoded = [reader.question(t) for t in questions]
    label = targets(teacher, lexicon, questions)
    meta = dict(
        training=stream,
        teacher=stats["sha256"],
        train_programs=len(train),
        held_programs=len(held),
        train_questions=len(questions),
        seed=seed,
        threads=2,
        steps=steps,
        inputs=len(reader.inputs),
        parameters=sum(p.numel() for p in model.parameters()),
        updated_parameters=sum(p.numel() for p in active),
        log=[],
        source={
            n: digest(ROOT / n)
            for n in (
                "induction_model.py",
                "induction_codec.py",
                "induction_transfer.py",
                "induction_sections.py",
                "induction_train.py",
                "induction_interface.py",
            )
        },
    )
    print("initialised", meta, flush=True)
    optimizer = torch.optim.AdamW(active, lr=0.0018, weight_decay=0.002, foreach=False)
    error = 0.0
    for step in range(1, steps + 1):
        sample = rng.sample(range(len(questions)), 36)
        group = pack([encoded[i] for i in sample])
        truth = [row[sample] for row in label]
        # No dropout during latent imitation. The output decoder is
        # frozen throughout, including direct language supervision.
        model.eval()
        loss = imitate(model.read(*group), truth)
        if step % 12 == 0:
            model.train()
            supervised, _, _ = model.loss(*example(records, rng, 8))
            loss = loss + supervised * 0.4
        optimizer.param_groups[0]["lr"] = (
            0.0018 * min(1.0, step / 55) * (0.08 + 0.92 * (1 + math.cos(math.pi * step / steps)) * 0.5)
        )
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(active, 1.0, error_if_nonfinite=True)
        optimizer.step()
        error += loss.item()
        if step % 300 == 0 or step == steps:
            row = dict(
                step=step,
                loss=round(error / (step % 300 or 300), 6),
                elapsed=round(time.monotonic() - start, 2),
            )
            if step == steps:
                row["independent"] = score(model, reader, held)
            print(row, flush=True)
            meta["log"].append(row)
            error = 0.0
    for name, value in model.named_parameters():
        if not value.requires_grad and not torch.equal(teacher.get_parameter(name), value):
            raise ValueError("decoder changed")
    meta["decoder_unchanged"] = True
    # Keep the input transform explicit. read_transfer always reconstructs
    # a Referents reader rather than using the untransformed teacher reader.
    save("transfer", model, reader, meta)


def read_transfer():
    model, base, stats = read_writer("transfer")
    if (
        stats["teacher"] != digest(ROOT / "adapters/induction_writer.pt")
        or not stats["decoder_unchanged"]
    ):
        raise ValueError("untrusted teacher")
    return model, Referents(**base.dump()), stats


if __name__ == "__main__":
    train()
