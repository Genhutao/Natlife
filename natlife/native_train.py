"""Train Adhara through its native differentiable W1/W2 recall episodes.

Each pair changes the support, never the question. One sibling is released
before the other is run, keeping peak memory independent of the pair count.
Teacher targets only enter the causal answer suffix and the loss.
"""

import argparse
import hashlib
import json
from collections import Counter
from dataclasses import asdict
from pathlib import Path
from random import Random
from time import monotonic

import torch
from torch.nn import functional as F

from .adhara_lora import save_lora
from .choice_train import PARENTS, read
from .concept_train import ROOT
from .continual import answer_loss, digest, grow_from
from .distill import messages_to_prompt_ids
from .native_encounter import pair
from .native_isolation import audit_base, compatible
from .reading_replay import norm
from .studio_collect import HOME

STORE = ROOT / "adapters"
PARENT = STORE / "studio176.pt"
RANK = 192
SEED = 362471
BASIS = (*PARENTS, "studio176")


def prompt(tok, text):
    return messages_to_prompt_ids(tok, [{"role": "user", "content": text}])


def encode(tok, sibling):
    from neural.tokenizer import EOS_ID

    return (
        tuple(prompt(tok, s) for s in sibling.events),
        prompt(tok, sibling.question),
        tok.encode(sibling.answer, allow_special=False) + [EOS_ID],
    )


def first(a, b):
    return next(i for i, (x, y) in enumerate(zip(a, b)) if x != y)


def episodic_loss(model, data, rival):
    events, query, target = data
    offset = first(target, rival)
    ids = torch.tensor([query + target[:-1]])
    hook = model.lm_head.register_forward_pre_hook(lambda _, args: (args[0][0, len(query) - 1 :],))
    try:
        out = model(ids, recall_writes=tuple(torch.tensor([e]) for e in events), use_live_memory=False)
    finally:
        hook.remove()
    logits = out["logits"]
    margin = logits[offset, target[offset]] - logits[offset, rival[offset]]
    loss = F.cross_entropy(logits, torch.tensor(target))
    # Larger weight on memory-mediated comparisons. The second sibling
    # reverses the sign. Question-only bias cannot satisfy both constraints.
    return loss + 0.55 * F.softplus(1 - margin), float(margin.detach())


def example(enc):
    messages = []
    for event in enc.events:
        messages.extend((dict(role="user", content=event), dict(role="assistant", content="")))
    messages.append(dict(role="user", content=enc.question))
    return messages, enc.answer


def replay(rng, count, blocked):
    pools = {}
    for name in ("studio144", "studio160", "studio176"):
        rows = [
            r
            for r in read(HOME / (name + ".train.jsonl"))
            if r["n"] <= 300 and norm(r["messages"][0]["content"]) not in blocked
        ]
        pools[name] = rng.sample(rows, count)
    return [r for records in pools.values() for r in records]


def course(count, replay_size, seed=SEED):
    rng = Random(seed)
    held = {
        norm(r["messages"][0]["content"]) for tag in BASIS for r in read(HOME / (tag + ".holdout.jsonl"))
    }
    used = set(held)
    pairs = []
    for index in range(count * 10):
        siblings = pair(index, seed)
        assert siblings[0].question == siblings[1].question and siblings[0].answer != siblings[1].answer
        events = {norm(s.events[0]) for s in siblings}
        if len(events) != 2 or used & events:
            continue
        pairs.append(siblings)
        used |= events
        if len(pairs) == count:
            break
    if len(pairs) != count:
        raise ValueError("not enough unique pairs")
    old = replay(rng, replay_size, held)
    material = ([list(map(asdict, p)) for p in pairs], old)
    desc = dict(
        samples=count,
        replays=len(old),
        peer_hash=hashlib.sha256(
            json.dumps(material, sort_keys=True, ensure_ascii=False).encode()
        ).hexdigest(),
        families=dict(Counter(p[0].category for p in pairs)),
        prior_held_openings=len(held),
        sources=dict(Counter(r["meta"]["source"] for r in old)),
    )
    return pairs, old, desc


def schedule(tok, stories, old, seed):
    from neural.tokenizer import EOS_ID

    rng = Random(seed)
    batches = []
    for twins in stories:
        batches.append(("weights", tuple(encode(tok, t) for t in twins)))
        if rng.random() < 0.72:
            teaching = [
                (
                    messages_to_prompt_ids(tok, example(t)[0]),
                    tok.encode(t.answer, allow_special=False) + [EOS_ID],
                )
                for t in twins
            ]
            batches.append(("text", teaching))
    normal = [
        (
            messages_to_prompt_ids(tok, r["messages"]),
            tok.encode(r["target"], allow_special=False) + [EOS_ID],
        )
        for r in old
    ]
    rng.shuffle(normal)
    normal.sort(key=lambda t: (len(t[0]) + len(t[1])) // 32)
    batches.extend(("replay", normal[i : i + 2]) for i in range(0, len(normal), 2))
    rng.shuffle(batches)
    return batches


def groups_for(model):
    g = {"write": [], "read": [], "general": []}
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if ".memory.k_proj." in name or ".memory.v_proj." in name:
            group = "write"
        elif ".memory." in name:
            group = "read"
        else:
            group = "general"
        g[group].append(p)
    if not all(g.values()):
        raise ValueError("adapter group missing")
    return g


def train(tag="studio192", count=1392, replay_size=1060, threads=4):
    from fusion.frozen import FrozenAdhara

    if not tag.isalnum() or min(count, replay_size, threads) < 1:
        raise ValueError(tag)
    dst = STORE / (tag + ".pt")
    report = ROOT / "results" / ("train_" + tag + ".json")
    if dst.exists() or report.exists():
        raise FileExistsError(tag)
    torch.manual_seed(SEED)
    fw = FrozenAdhara(threads=threads).load()
    from neural.tokenizer import PAD_ID

    params = grow_from(fw.model, PARENT, RANK, RANK * 2)
    before = audit_base(fw)
    fw.model.gradient_checkpointing = False
    # Disable dropout on both histories so branch differences measure memory.
    fw.model.eval()
    all_groups = groups_for(fw.model)
    rates = {"write": 0.00048, "read": 0.000036, "general": 0.0000075}
    optim = torch.optim.AdamW(
        [dict(params=v, lr=rates[k]) for k, v in all_groups.items()], foreach=False
    )
    stories, old, desc = course(count, replay_size)
    sequence = schedule(fw.tokenizer, stories, old, SEED)
    spec = dict(
        tag=tag,
        rank=RANK,
        alpha=RANK * 2,
        parent=PARENT.name,
        parent_sha256=digest(PARENT),
        base=fw.digest_before,
        threads=threads,
        rates=rates,
        seed=SEED,
        steps=dict(Counter(k for k, _ in sequence)),
        trainable=sum(p.numel() for p in params),
        parameters={k: sum(p.numel() for p in v) for k, v in all_groups.items()},
        modules=len(params) // 2,
        data=desc,
        training_source={
            p.name: digest(p)
            for p in (
                Path(__file__),
                ROOT / "native_encounter.py",
                ROOT / "native_isolation.py",
                ROOT / "continual.py",
                ROOT / "adhara_lora.py",
                ROOT.parent / "external/Adhara2/neural/model.py",
                ROOT.parent / "external/Adhara2/neural/memory_layer.py",
            )
        },
    )
    print("training", tag, len(sequence), spec, flush=True)
    state = dst.with_suffix(".recovery.pt")
    rows = []
    resumed = None
    elapsed = 0
    if state.exists():
        ck = torch.load(state, map_location="cpu", weights_only=True)
        if not compatible(ck["spec"], spec, __file__):
            raise ValueError("incompatible training run")
        with torch.no_grad():
            for p, x in zip(params, ck["params"], strict=True):
                if p.shape != x.shape:
                    raise ValueError("wrong recovery shape")
                p.copy_(x)
        optim.load_state_dict(ck["optim"])
        torch.set_rng_state(ck["rng"])
        rows = ck["rows"]
        resumed = dict(cursor=len(rows), source=ck["spec"]["training_source"]["native_train.py"])
        elapsed = ck["elapsed"]
        del ck
        if not 0 < len(rows) < len(sequence):
            raise ValueError("cursor")
        print("resuming", len(rows), flush=True)
    start = monotonic()
    for step, (kind, data) in enumerate(sequence[len(rows) :], len(rows) + 1):
        optim.zero_grad(set_to_none=True)
        margins = []
        if kind == "weights":
            value = 0
            for j, side in enumerate(data):
                loss, margin = episodic_loss(fw.model, side, data[1 - j][2])
                value += float(loss.detach()) / 2
                (loss / 2).backward()
                margins.append(margin)
                del loss
        else:
            loss = answer_loss(fw.model, data, PAD_ID, contrast=0.36 if kind == "text" else 0.0)
            value = float(loss.detach())
            loss.backward()
            del loss
        norms = {
            k: float(torch.nn.utils.clip_grad_norm_(ps, 1.0, error_if_nonfinite=True))
            for k, ps in all_groups.items()
        }
        optim.step()
        ngrad = sum(p.numel() for p in params if p.grad is not None)
        rows.append(dict(kind=kind, loss=value, margin=margins, gradient=norms, n=ngrad))
        seconds = elapsed + monotonic() - start
        if step <= 3 or step % 10 == 0:
            m = [r["margin"] for r in rows[-100:] if r["margin"]]
            print(
                step,
                len(sequence),
                kind,
                round(value, 5),
                round(seconds, 1),
                "both",
                sum(min(z) > 0 for z in m),
                len(m),
                "write gradient",
                norms["write"],
                flush=True,
            )
        if step % 125 == 0 and step < len(sequence):
            temp = state.with_suffix(".writing")
            torch.save(
                dict(
                    spec=spec,
                    optim=optim.state_dict(),
                    params=[p.detach() for p in params],
                    rng=torch.get_rng_state(),
                    rows=rows,
                    elapsed=seconds,
                ),
                temp,
            )
            temp.replace(state)
    metrics = {}
    for k in spec["steps"]:
        part = [r for r in rows if r["kind"] == k]
        metrics[k] = dict(
            steps=len(part),
            mean_loss=sum(r["loss"] for r in part) / len(part),
            with_gradient=max(r["n"] for r in part),
            write_nonzero=sum(r["gradient"]["write"] > 0 for r in part),
        )
    pairs = [r["margin"] for r in rows if r["margin"]]
    metrics["weights"].update(
        first_100=sum(min(m) > 0 for m in pairs[:100]),
        last_100=sum(min(m) > 0 for m in pairs[-100:]),
        window=min(100, len(pairs)),
    )
    spec.update(elapsed=round(seconds, 1), in_training=metrics)
    after = audit_base(fw)
    if before != after:
        raise ValueError("episode leaked into live state")
    spec["audit"] = dict(before=before, after=after, recovery=resumed)
    tmp = dst.with_suffix(".partial")
    save_lora(fw.model, tmp, r=RANK, alpha=2 * RANK, meta=spec)
    tmp.replace(dst)
    report.write_text(
        json.dumps(dict(spec, sha256=digest(dst)), indent=2, ensure_ascii=False) + "\n", encoding="utf8"
    )
    print("trained", tag, spec["in_training"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--tag", default="studio192")
    parser.add_argument("--count", type=int, default=1392)
    parser.add_argument("--replay-size", type=int, default=1060)
    parser.add_argument("--threads", type=int, default=4)
    train(**vars(parser.parse_args()))
