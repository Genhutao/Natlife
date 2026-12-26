"""Learn to align recurring cues from reworded single utterances.

The decoder is never given these labels. A training group shares a real slot
assignment across questions and two authored statements. A hard negative has
the *same surface* with only the person or object changed. Question type,
date, soft span and contrastive objectives update the existing shared reader.
"""

import argparse
from collections import Counter
from hashlib import sha256
from random import Random

import torch
from torch.nn import functional as F

from .native_pattern_archive import read
from .native_pattern_data import ITEMS, KINDS, OPTIONS, SPEAKERS, build, excluded
from .native_pattern_fit import loss_fn
from .native_pattern_narrative import PEOPLE, THINGS, VALUES
from .native_pattern_runtime import components
from .native_pattern_transfer import name, transfer
from .native_phase import PhaseTrace
from .native_trace import CAP, batch
from .native_trace_fit import (
    REPORT,
    ROOT,
    STORE,
    base,
    digest,
    fingerprint,
    write_report,
)

LABELS = {"【人】": "P", "【甲】": "A", "【乙】": "B", "【物】": "X"}
DATES = (
    "M月D日，",
    "M月D日，",
    "M月D号，",
    "M月D日，",
    "M月的D号，",
    "M月D日晚上，",
    "M月D号那天，",
    "在M月D号，",
    "M月D日：",
    "M月D号，",
)
SURNAMES = "赵钱孙李周吴郑王冯陈宋黄朱秦许何吕张孔曹胡殷马顾孟贺钱苏郭丁戴廖钟程张万傅温赵杨洪方虞梁"
GIVEN = "哲飞岚玉叶晖佳英嘉安源荣瑞凡龙凤羽凡洋林红明风笛梧桐一然杰雪冰宇晨依心丹芳梅青黛健扬阳博宽城君悦静文夏冬晓欢星月涵言梦辰杰白沙秀草云"
VERBS = "写 读 拿 画 听 看 做 想 做 唱 练 养 喝 吃 捏 晒 叠 翻 玩 摆 学 想 跳 买 送 寻 逛 摘 捡".split()
NOUNS = "车 球 盘 纸 花 瓦 手 卡 书 床 瓶 门 水 车 表 桌 袋 印 钟 竹 竹 画 盆 冰 糕 茶 音 歌 树 铃 厅 房 线 架 楼 窗 墙 笔".split()


def identity(r):
    if r.random() < 0.25:
        return r.choice(PEOPLE + SPEAKERS)
    prefix = r.choice(SURNAMES) if r.random() < 0.88 else r.choice("小阿老")
    return prefix + "".join(r.choices(GIVEN, k=1 if r.random() < 0.75 else 2))


def word(r, k):
    if k == 4:
        return identity(r)
    if r.random() < 0.13:
        return name(r) if k not in (0, 2) else r.choice(VERBS) + r.choice(NOUNS)
    return r.choice(VALUES[k].split() + OPTIONS[k].split())


def fill(r, k):
    a = word(r, k)
    b = word(r, k)
    while a == b:
        b = word(r, k)
    return dict(
        P=identity(r),
        A=a,
        B=b,
        X=r.choice(ITEMS + THINGS) if r.random() < 0.8 else name(r),
        M=str(r.randint(1, 12)),
        D=str(r.randint(1, 28)),
    )


def bind(text, k, mode, slots, date=""):
    for tok, symbol in LABELS.items():
        text = text.replace(tok, symbol)
    return build(mode, max(k, 0), date + text, slots)


def lesson(r, data, k, mode, slots=None, *, stem=None, date=None):
    if slots is None:
        slots = fill(r, max(k, 0))
    if stem is None:
        stem = r.choice(data[k, mode])
    if date is None:
        date = r.choice(DATES) if mode in ("event", "skip") else ""
    return bind(stem, k, mode, slots, date)


def group(r, data, k):
    # Positive statements use different dates and wording. An interfering
    # statement preserves everything except who or what the event concerns.
    slots = fill(r, k)
    lines = data[k, "event"]
    first, second = r.sample(lines, 2) if len(lines) > 1 else (lines[0], lines[0])
    newday = dict(slots, D=str(int(slots["D"]) % 28 + 1))
    q = r.choice(("habit", "latest"))
    a = lesson(r, data, k, "event", slots, stem=first)
    b = lesson(r, data, k, "event", newday, stem=second)
    question = lesson(r, data, k, q, slots)
    if k == 4:
        wrong = lesson(r, data, r.randrange(4), "event")
    else:
        key = "X" if k == 3 and r.random() < 0.55 else "P"
        distractor = dict(slots)
        while distractor[key] == slots[key]:
            distractor[key] = fill(r, k)[key]
        wrong = lesson(r, data, k, "event", distractor, stem=first)
    return [a, b, question, wrong]


def matches(cues, groups):
    # Directly optimize the address used by the downstream memory read, not
    # just token boundaries. Same-day similarity is supervised independently.
    a, b, q, other = cues[: 4 * groups, 0].reshape(groups, 4, -1).unbind(1)
    positive = torch.stack([(a * q).sum(-1), (b * q).sum(-1), (a * b).sum(-1)], -1)
    negative = torch.stack([(a * other).sum(-1), (q * other).sum(-1)], -1)
    return (1 - positive).mean() + F.relu(negative - 0.22).square().mean()


def draw(r, data, protected, width):
    rows = []
    groups = width // 8
    while len(rows) < 4 * groups:
        pack = group(r, data, r.randrange(5))
        if all(len(x.text) < CAP and fingerprint(x.text) not in protected for x in pack):
            rows.extend(pack)
    while len(rows) < width:
        prob = r.random()
        if prob < 0.36:
            case = transfer(r)
        elif prob < 0.75:
            case = lesson(r, data, -1, "skip")
        else:
            case = lesson(r, data, r.randrange(5), r.choice(("latest", "habit", "event")))
        if len(case.text) < CAP and fingerprint(case.text) not in protected:
            rows.append(case)
    return rows, groups


@torch.no_grad()
def validate(tok, net, rows):
    counts = Counter()
    training = net.training
    net.eval()
    for start in range(0, len(rows), 48):
        part = rows[start : start + 48]
        out = net(batch(tok, [t.text for t in part]))
        modes = out.role.argmax(-1).tolist()
        spans = out.spans.flatten(1, 2).argmax(-1).tolist()
        fields = out.field.argmax(-1).tolist()
        for row, mode, span, field in zip(part, modes, spans, fields, strict=True):
            role = KINDS[mode] == row.intent
            binding = all(tuple(a) == b for a, b in zip(span, row.spans, strict=True))
            exact = role and tuple(field) == row.fields and binding
            counts["rows"] += 1
            counts["mode"] += role
            counts["full"] += exact
            counts[row.intent] += 1
            counts[row.intent + "_full"] += exact
            if row.intent == "skip":
                counts["false_event"] += KINDS[mode] in ("event", "replace", "withdraw")
    net.train(training)
    return dict(counts)


def train(
    tag,
    archive,
    steps,
    width,
    parent,
    seed,
    contrast=False,
    rehearse=False,
    dialogue=False,
    mixed=False,
    corrections=False,
    temporal=False,
    anchor=None,
    invariant=False,
    scoped=False,
):
    sampler = draw
    if contrast:
        from .native_pattern_contrast import paired_draw

        sampler = paired_draw
    if rehearse:
        from .native_pattern_rehearse import draw_rehearsal, rehearsal

        if not contrast:
            raise ValueError("rehearsal requires the contrast curriculum")
        sampler = draw_rehearsal
    if dialogue:
        from .day_lessons import sample_dialogue

        if not rehearse:
            raise ValueError("dialogue requires rehearsal")
        sampler = sample_dialogue
    if mixed:
        from .day_lessons import mixed_dialogue

        if not dialogue:
            raise ValueError("mixed mode needs dialogue")
        sampler = mixed_dialogue
    if corrections:
        from .day_corrections import draw as corrective_draw

        if not mixed:
            raise ValueError("correction contrast requires the mixed lessons")
        sampler = corrective_draw
    if temporal:
        from .day_corrections import temporal_draw

        if not corrections:
            raise ValueError("date contrast requires corrections")
        sampler = temporal_draw
    if anchor:
        from .day_rehearsal import distill, replay

        if not temporal:
            raise ValueError("anchored updates require date contrast")
        sampler = replay
    if invariant:
        from .day_invariance import geometry, invariant_draw

        if not anchor:
            raise ValueError("invariant lessons require teacher replay")
        sampler = invariant_draw
    if scoped:
        from .day_scope import draw as scoped_draw

        if not invariant:
            raise ValueError("scoped pairs require invariant replay")
        sampler = scoped_draw
    if not tag.isalnum() or steps < 1 or width < 8:
        raise ValueError("invalid fit")
    target = STORE / f"pattern_{tag}.pt"
    report = REPORT / f"pattern_fit_{tag}.json"
    if target.exists() or report.exists():
        raise FileExistsError(tag)
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    r = Random(seed)
    buckets, meta = read(archive)
    data = buckets["training"]
    for key in [(-1, "skip")] + [(k, m) for k in range(5) for m in ("habit", "latest", "event")]:
        if not data.get(key):
            raise ValueError(f"missing training family {key}")
    tok, net, _ = base(PhaseTrace)
    net, _, info, ledger = components(net, parent, "d1")
    if anchor:
        from copy import deepcopy

        teacher, _, anchor_info, prior_ids = components(deepcopy(net), anchor, "d1")
        if not prior_ids.issubset(ledger):
            raise ValueError("anchor is outside this training history")
        del prior_ids
    inherited = len(ledger)
    protected = excluded()
    from .pattern_blind import cases

    protected.update(fingerprint(s) for c in cases() for s in (*c["events"], c["question"]))
    if rehearse:
        from .native_pattern_compete import contrasts

        protected.update(
            fingerprint(v) for _, _, _, q, arms in contrasts() for lines, _ in arms for v in (*lines, q)
        )
    if ledger & protected:
        raise ValueError("reader parent saw a reserved sentence")
    check = Random(81609)
    valid = []
    for (k, mode), stems in sorted(buckets["validation"].items()):
        for s in stems:
            x = lesson(check, data, k, mode, stem=s)
            key = fingerprint(x.text)
            if key not in ledger and key not in protected and len(x.text) < CAP:
                protected.add(key)
                valid.append(x)
    if dialogue:
        from .role_description_eval import held

        protected.update(fingerprint(text) for text in held() if fingerprint(text) not in ledger)
    before = validate(tok, net, valid)
    print("before", before, flush=True)
    net.train()
    for name_, p in net.named_parameters():
        p.requires_grad_(
            name_.split(".")[0]
            not in {"frame_gain", "shift", "relations", "cue_gain", "sensitivity", "empty"}
        )
    opt = torch.optim.AdamW(
        [p for p in net.parameters() if p.requires_grad],
        lr=0.00013 if anchor else 0.00031,
        weight_decay=0.005,
    )
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=0.000018)
    counts = Counter()
    history = []
    exact = n = 0
    total = 0.0
    for step in range(1, steps + 1):
        rows, ng = sampler(r, data, protected, width)
        counts.update(x.intent for x in rows)
        ledger.update(fingerprint(x.text) for x in rows)
        item = batch(tok, [x.text for x in rows])
        out = net(item)
        primary, correct = loss_fn(out, rows)
        loss = primary + 0.15 * matches(out.cue, ng)
        if anchor:
            loss = loss + 0.52 * distill(teacher, item, out, rows)
        if invariant:
            loss = loss + 0.65 * geometry(net, item, out, rows)
        if rehearse:
            loss = loss + 0.16 * rehearsal(net, item, out, rows)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        sched.step()
        exact += correct
        n += 1
        total += float(loss.detach())
        if step == 1 or step % 200 == 0 or step == steps:
            log = dict(step=step, loss=round(total / n, 6), training=round(exact / (n * width), 6))
            history.append(log)
            print(log, flush=True)
            total = 0.0
            exact = n = 0
    after = validate(tok, net, valid)
    if ledger & protected:
        raise ValueError("overlap")
    files = (
        "native_pattern_learn.py",
        "native_pattern_archive.py",
        "native_pattern_narrative.py",
        "native_pattern_transfer.py",
        "native_pattern_data.py",
        "native_pattern_runtime.py",
        "native_pattern_fit.py",
        "native_phase.py",
        "native_trace.py",
        "pattern_blind.py",
    )
    if contrast:
        files += ("native_pattern_contrast.py",)
    if rehearse:
        files += ("native_pattern_rehearse.py", "native_plastic.py", "native_pattern_compete.py")
    if dialogue:
        files += (
            "day_lessons.py",
            "role_description_data.py",
            "role_description_eval.py",
            "role_entry_intent.py",
        )
    if corrections:
        files += ("day_corrections.py",)
    if anchor:
        files += ("day_rehearsal.py",)
    if invariant:
        files += ("day_invariance.py",)
    if scoped:
        files += ("day_scope.py",)
    saved = dict(
        scoped=scoped,
        invariant=invariant,
        anchor=anchor,
        anchor_sha256=anchor_info["reader"] if anchor else None,
        corrections=corrections,
        temporal=temporal,
        dialogue=dialogue,
        mixed=mixed,
        rehearse=rehearse,
        contrast=contrast,
        tag=tag,
        steps=steps,
        width=width,
        seed=seed,
        parent=info["reader"],
        source=parent,
        archive=archive,
        archive_sha256=meta["sha256"],
        counts=dict(counts),
        distinct=len(ledger),
        inherited=inherited,
        before=before,
        after=after,
        parameters=sum(p.numel() for p in net.parameters() if p.requires_grad),
        sources={f: digest(ROOT / f) for f in files},
        ledger=sha256("".join(sorted(ledger)).encode()).hexdigest(),
        log=history,
        scope="Single-sentence recognition with paired alignment. Validation freezes normalized surfaces outside this training split. Existing history probes are regressions, not new blind tests. These numbers are not language generation scores.",
    )
    with target.open("xb") as stream:
        torch.save(dict(info=saved, state=net.state_dict(), ledger=sorted(ledger)), stream)
    write_report(report, dict(**saved, sha256=digest(target)))
    print("done", tag, after, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--tag", required=True)
    cli.add_argument("--archive", required=True)
    cli.add_argument("--parent", default="days2")
    cli.add_argument("--steps", type=int, default=3200)
    cli.add_argument("--width", type=int, default=32)
    cli.add_argument("--seed", type=int, default=946521)
    cli.add_argument("--contrast", action="store_true")
    cli.add_argument("--rehearse", action="store_true")
    cli.add_argument("--dialogue", action="store_true")
    cli.add_argument("--mixed", action="store_true")
    cli.add_argument("--corrections", action="store_true")
    cli.add_argument("--temporal", action="store_true")
    cli.add_argument("--anchor")
    cli.add_argument("--invariant", action="store_true")
    cli.add_argument("--scoped", action="store_true")
    train(**vars(cli.parse_args()))
