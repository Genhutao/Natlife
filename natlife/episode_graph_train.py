"""Reproduce the local CPU checkpoint. No conversation files are opened."""

import argparse
import hashlib
from random import Random
from time import perf_counter

import torch
from torch.nn import functional as F

from .episode_graph_alias import train_names
from .episode_graph_course import extended_vocabulary, extra_sample, sample, vocabulary
from .episode_graph_reader import MODEL, OPS, REFS, SCHEMA, Reader


def train(steps=3800, batch=48, seed=39317):
    if MODEL.exists():
        raise FileExistsError("existing episode weights must not be replaced")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.manual_seed(seed)
    rng = Random(seed)
    digest = hashlib.sha256()
    start = perf_counter()
    network = Reader(vocabulary()).cpu()
    opt = torch.optim.AdamW(network.parameters(), lr=0.003)
    schedule = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=0.003, total_steps=steps, pct_start=0.07)
    extra_steps = 720
    for step in range(1, steps + extra_steps + 1):
        if step == steps + 1:
            base_hash = digest.hexdigest()
            digest = hashlib.sha256()
            rng = Random(seed + 1)
            torch.manual_seed(seed + 1)
            expanded = Reader(extended_vocabulary())
            params = network.state_dict()
            with torch.no_grad():
                table = expanded.embed.weight
                table[: len(network.embed.weight)].copy_(network.embed.weight)
                params["embed.weight"] = table
            expanded.load_state_dict(params)
            network = expanded
            opt = torch.optim.AdamW(network.parameters(), lr=0.0007)
            schedule = torch.optim.lr_scheduler.OneCycleLR(
                opt, max_lr=0.0007, total_steps=extra_steps, pct_start=0.1
            )
        draw = extra_sample if step > steps else sample
        examples = [draw(rng) for _ in range(batch)]
        for ex in examples:
            digest.update((repr(ex) + "\n").encode("utf-8"))
        ids = network.encode([ex.text for ex in examples])
        spans = torch.tensor([ex.spans for ex in examples])
        starts = spans[:, ::2]
        ops = torch.tensor([OPS.index(ex.op) for ex in examples])
        ref = torch.tensor([[REFS.index(k) for k in ex.refs] for ex in examples])
        event, ptr, roles = network(ids, starts)
        event_loss = F.cross_entropy(event, ops)
        ptr_loss = F.cross_entropy(ptr.flatten(0, 1), spans.flatten())
        ref_loss = F.cross_entropy(roles[starts != 0], ref[starts != 0]) if starts.any() else 0
        loss = event_loss + 2.8 * ptr_loss + 0.4 * ref_loss
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(network.parameters(), 2.0)
        opt.step()
        schedule.step()
        if step % 300 == 0 or step == steps:
            print(
                step,
                f"{perf_counter() - start:.1f}s",
                "loss",
                round(float(loss.detach()), 4),
                flush=True,
            )
    alias = train_names()
    params = dict(
        steps=steps,
        batch=batch,
        seed=seed,
        examples=steps * batch,
        extra_steps=extra_steps,
        extra_examples=extra_steps * batch,
        extra_max_lr=0.0007,
        extra_seed=seed + 1,
        device="cpu",
        threads=1,
        max_lr=0.003,
        optimizer="AdamW",
        schedule="OneCycleLR",
    )
    record = dict(
        schema=SCHEMA,
        vocab=network.vocab,
        model=network.state_dict(),
        endings=alias.endings,
        alias=alias.state_dict(),
        training=params,
        corpus_sha256=base_hash,
        extra_sha256=digest.hexdigest(),
    )
    MODEL.parent.mkdir(exist_ok=True)
    with MODEL.open("xb") as out:
        torch.save(record, out)
    print(MODEL, MODEL.stat().st_size, record["corpus_sha256"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=3800)
    parser.add_argument("--batch", type=int, default=48)
    parser.add_argument("--seed", type=int, default=39317)
    train(**vars(parser.parse_args()))
