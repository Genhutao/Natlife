"""Distil reviewed, synthetic acknowledgement surfaces into N1's parallel decoder."""

import argparse
import collections
import hashlib
import json
import random
import re
import sqlite3

import torch
from torch.nn import functional as F

from .day_release import accepted as releases
from .day_voice import FIELDS, MOVES, ROOT, SCHEMA, SLOTS, STEPS, TONES, digest
from .resonance_teacher import accepted, condition
from .role_goal_plan import Speller, vector
from .studio_collect import HOME


def eligible(row, action):
    # Corpus filter only, never called at inference. Quoting a withdrawn
    # fact back as advice counts as a bad reply even if the judge missed it.
    if re.search(
        r"第一次|下次一定|果然|既然|数据库|转述|接话|那就多|之前我|记录|下回就|原来是我|记性|我上次|我可|听说|肯定|我说错|替我|\d|你上次|不会忘|永远|绝对|啥情况|别再|我收回|你放心|我撤回",
        row,
    ):
        return False
    if action == 3:
        return bool(
            re.search(
                "不再|不算|不当|不.*提|作废|算了|忘|没说过|放下|不.*记|不作|不做数|翻篇|略过|划掉|不.*想|不.*管|不.*算",
                row,
            )
        )
    if action == 2:
        return bool(
            re.search("原来|之前|这次|这回|弄清|更正|明白|改|现在|原先|记错|之前|搞清|这样|重新", row)
        )
    if action == 1:
        return bool(re.search("又|依旧|还是|上次|常|依然|每次|之前|总是|老是|一如|不止|上回", row))
    return not re.search("又|一直|每次|上次|常常|以后|回回|总是|依旧|以前|果然|习惯", row)


def source_rows(db, seed, limit, release_seed=713959, release_limit=81):
    by = collections.defaultdict(list)
    for i, _, reply in accepted(db, seed, limit):
        k, other, m, tone = condition(i)
        if m == 3:
            continue  # Prompt v1 required repeating the withdrawn claim.
        text = reply
        for sym, tgt in zip("人物甲", SLOTS, strict=True):
            text = text.replace("【" + sym + "】", tgt)
        key = (FIELDS[k], bool(other), MOVES[m], TONES[tone])
        if not 5 <= len(text) < STEPS or not eligible(reply, m):
            continue
        if other and ("你" in text or "我在" in text):
            continue
        if text not in by[key]:
            by[key].append(text)
    for i, reply in releases(db, release_seed, release_limit):
        k, other, m, tone = condition(i)
        key = (FIELDS[k], bool(other), MOVES[m], TONES[tone])
        if not eligible(reply, 3) or len(reply) >= STEPS or reply in by[key]:
            continue
        by[key].append(reply)
    return by


def style_set(data):
    rows = []
    counts = {}
    for key, phrases in sorted(data.items()):
        options = []
        # Prefer compact, different surface forms. Keep unselected
        # generations outside the reconstruction metric.
        for text in sorted(phrases, key=lambda t: (abs(len(t) - 17), len(t), t)):
            if any(len(set(text) & set(p)) > 0.64 * len(set(text) | set(p)) for p in options):
                continue
            options.append(text)
            if len(options) >= 3:
                break
        counts[key] = len(options)
        rows.extend([((*key, i), t) for i, t in enumerate(options)])
    return rows, counts


def fit(tag, limit=324, source=933722, seed=930074, steps=4200):
    if not tag.isalnum() or min(limit, steps) < 1:
        raise ValueError("invalid voice training")
    dest = ROOT / "adapters" / f"day_voice_{tag}.pt"
    report = ROOT / "results" / f"day_voice_{tag}.json"
    if dest.exists() or report.exists():
        raise FileExistsError(tag)
    db = sqlite3.connect((HOME / "usage.sqlite3").resolve().as_uri() + "?mode=ro", uri=True)
    try:
        data = source_rows(db, source, limit)
    finally:
        db.close()
    rows, counts = style_set(data)
    print("voicing", len(data), len(rows), flush=True)
    if len({key[:3] for key in counts}) != 36:
        raise ValueError("missing semantic action in the reviewed corpus")
    if len(rows) < 120:
        raise ValueError("insufficiently diverse surfaces")
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    rng = random.Random(seed)
    vocab = ("", *sorted(set("".join(t for _, t in rows))))
    net = Speller(SCHEMA, STEPS, vocab)
    x = vector([key for key, t in rows], SCHEMA)
    index = {c: i for i, c in enumerate(vocab)}
    y = torch.tensor([[index[c] for c in t] + [0] + [-100] * (STEPS - 1 - len(t)) for _, t in rows])
    opt = torch.optim.AdamW(net.parameters(), lr=0.0023)
    for step in range(1, steps + 1):
        ix = rng.sample(range(len(rows)), min(32, len(rows)))
        pred = net(x[ix])
        loss = F.cross_entropy(pred.flatten(0, 1), y[ix].flatten())
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        if step % 100 == 0 or step == steps:
            with torch.inference_mode():
                full = sum(net.spell(key) == t for key, t in rows)
                print(step, full, len(rows), flush=True)
                if full == len(rows):
                    break
    if full != len(rows):
        raise ValueError("non-verbatim surface")
    with dest.open("xb") as f:
        torch.save(dict(coverage=counts, schema=SCHEMA, vocabulary=vocab, state=net.state_dict()), f)
    meta = dict(
        tag=tag,
        source_seed=source,
        source_limit=limit,
        release_seed=713959,
        release_limit=81,
        seed=seed,
        steps=step,
        max_steps=steps,
        reviewed_after_filter=sum(map(len, data.values())),
        conditions=len(data),
        possible=108,
        targets=len(rows),
        reconstructed=full,
        coverage=collections.Counter(key[2] for key, _ in rows),
        parameters=sum(p.numel() for p in net.parameters()),
        training_digest=hashlib.sha256(json.dumps(rows, ensure_ascii=False).encode()).hexdigest(),
        sources={
            f: digest(ROOT / f)
            for f in (
                "day_voice.py",
                "day_voice_fit.py",
                "resonance_teacher.py",
                "role_goal_plan.py",
                "day_release.py",
            )
        },
        sha256=digest(dest),
        scope="Reconstruction of a bounded, judged synthetic vocabulary. Not a blind language test, not evidence for personal recall.",
    )
    with report.open("x", encoding="utf8", newline="\n") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
        f.write("\n")


if __name__ == "__main__":
    args = argparse.ArgumentParser()
    args.add_argument("--tag", required=True)
    args.add_argument("--limit", type=int, default=324)
    args.add_argument("--steps", type=int, default=4200)
    fit(**vars(args.parse_args()))
