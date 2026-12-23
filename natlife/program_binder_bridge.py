"""Teach separated definitions, conditions and objectives within the existing split.

No task solver, executable labels, development prompts or prior judgments enter
this training module. It only fine-tunes C's factor reader. Choice of curriculum
was motivated by the aggregate failure on long-form development wordings.
"""

from __future__ import annotations

import argparse
import json
from random import Random
from time import monotonic

import torch
from torch.nn import functional as F

from .continual import digest
from .induction_eval import commit
from .order_concepts import ConceptReader, chunks, targets
from .order_concepts_fit import condition
from .order_course import WORD, corpus, held, quantity
from .order_program import FOLDS
from .order_reader import SLOTS
from .order_variety import decorate
from .program_actions_run import hashed
from .program_binder import pad
from .program_binder_fit import RESULTS, ROOT, path, peak_mb, save_new, teaching
from .program_binder_surface import encode_data, inventory, verify

SEED = 864139
CONTEXT = (
    ("观测站", "气温", "测量"),
    ("生态实验室", "浓度变化", "采样"),
    ("供电部门", "电量偏差", "抄表"),
    ("园区", "客流的变化", "调查"),
    ("车队", "油耗差额", "行程"),
    ("合作社", "盈亏", "结算"),
    ("音频工作室", "振幅", "记录"),
    ("图书馆", "借还差", "盘点"),
    ("气象台", "风速差值", "检测"),
    ("电梯", "载重变化", "停靠"),
)


def formula(plan, data, first, last, rng):
    if plan.measure == "sum":
        return rng.choice(("子数组元素之和", "连续记录求和", "这段时间的累计数值"))
    x, y = f"{data}[{first}]", f"{data}[{last}]"
    if rng.randrange(4) == 0:
        x, y = rng.choice((("前值", "后值"), ("首次的数值", "第二次的数值"), ("较早记录", "较晚记录")))
    return quantity(plan.measure, x, y, rng)


def restriction(plan, lo, hi, scalar, rng):
    if plan.where == "between":
        alternatives = (f"在{lo}与{hi}之间，边界也允许", f"满足{lo}≤{scalar}≤{hi}")
    elif plan.where == "inside":
        alternatives = (f"在{lo}与{hi}之间，不能等于边界", f"满足{lo}<{scalar}<{hi}")
    elif plan.where == "left_closed":
        alternatives = (f"大于等于{lo}且小于{hi}", f"满足{lo}≤{scalar}<{hi}")
    elif plan.where == "right_closed":
        alternatives = (f"大于{lo}且小于等于{hi}", f"满足{lo}<{scalar}≤{hi}")
    else:
        alternatives = (WORD[plan.where][0].format(u=lo, v=hi),)
    return rng.choice((
        condition(plan.where, lo, hi, rng),
        rng.choice(WORD[plan.where]).format(u=lo, v=hi),
        rng.choice(alternatives),
    ))


def separated(plan, rng):
    site, reading, unit = rng.choice(CONTEXT)
    data = rng.choice(("arr", "observations", "data", "temperature", "nums", "readings", "x"))
    first, last = rng.choice((("i", "j"), ("i", "j"), ("s", "t"), ("u", "v")))
    low, high = rng.choice((("L", "R"), ("lower", "upper"), ("lo", "hi")))
    if plan.arity == 2:
        low = rng.choice(("K", "bound", "limit", "cut", "threshold", "cap"))
    quantity_name = rng.choice(("本次指标", "分值", "评估值", "该结果", "score", "f", "z", "这个值"))
    params = [data, low, high][:plan.arity]
    shape = ", ".join(params)
    start = rng.choice((
        f"请完成 solve({shape})。",
        f"函数名 solve，按顺序传入{shape}。",
        f"接口是 solve({shape})，直接给出返回值。",
        f"函数参数为({shape})，其中第一个为整型数组，其他参数如有则为整数。",
    ))
    background = rng.choice((
        f"{site}把连续多次{unit}的{reading}按时间先后存为数组{data}，每项为整数。",
        f"在{site}有一系列{unit}。每次用一个整数记录{reading}，从早到晚组成{data}。",
        f"{data}保存了{site}历次{unit}的{reading}（整数，可以重复）。",
    ))
    if plan.arity == 3:
        background += f"保证{low}≤{high}。"
    if plan.view == "pair":
        scope = rng.choice((
            f"选出两次{unit}，较早者的编号为{first}，较晚者为{last}，{first}<{last}。",
            f"考虑全部位置对{first}<{last}，两次{unit}不要求相邻。",
            f"从中挑两项，第一个位置{first}在第二个位置{last}之前。",
            f"选择不同位置{first}和{last}，约定按{first}<{last}的顺序计算。",
        ))
        item = rng.choice(("位置对", "组合", "下标对", "选法", "配对"))
        diff = f"{last}-{first}"
        measure = rng.choice((diff, f"相隔的步数（{diff}）", "编号之差", f"距离{diff}", "间隔"))
    else:
        scope = rng.choice(("截取连续非空的一段。", "只考虑连续的记录，长度至少为一。", "取所有的非空连续子数组。"))
        item = rng.choice(("连续段", "区间", "子数组"))
        measure = rng.choice(("长度", "段长", "包含的记录数"))
    value = formula(plan, data, first, last, rng)
    definition = rng.choice((
        f"定义{quantity_name}={value}。",
        f"对每种{item}计算{value}，称它为{quantity_name}。",
        f"把{value}记为{quantity_name}。",
        f"每种{item}各有一个{quantity_name}，它的值为{value}。",
    ))
    cond = restriction(plan, low, high, quantity_name, rng)
    test = rng.choice((
        f"仅当{quantity_name}{cond}才保留。",
        f"我们要求{quantity_name}{cond}，未达标者舍去。",
        f"凡是{quantity_name}{cond}的{item}都有效。",
        f"只统计{quantity_name}{cond}的情形。",
    ))
    if plan.reduce == "number":
        ask = rng.choice((f"有多少个有效的{item}？", f"请统计保留的{item}总数。", "只需给出达标的个数。"))
    elif plan.reduce == "gap_total":
        ask = rng.choice((
            f"把所有达标{item}的{measure}加起来。",
            f"每个有效{item}按{measure}计分，返回累计得分。",
            f"返回符合要求的{item}的{measure}之和。",
        ))
    else:
        word = "最大" if plan.reduce == "longest" else "最小"
        ask = rng.choice((
            f"在所有有效{item}中，{measure}{word}是多少？",
            f"输出有效{item}中{word}的{measure}。",
            f"求所有达标{item}的{measure}的{word}值。",
        ))
        ask += rng.choice(("无解返回", "如果不存在则给出", "未找到时答")) + str(plan.empty) + "。"
    if plan.mod:
        ask += rng.choice(("结果对{}取模。", "最后对{}取余。", "答案模{}。")).format(plan.mod)
    note = rng.choice((
        "数据可能为空，数值有正有负。",
        "即使记录值一致，只要位置有区别，也视作不同选法。",
        "相同的数可能重复多次。",
        "注意数据很多，希望避免二次时间。",
        "请考虑数量为零和边界相等的情况。",
        "",
    ))
    intro = rng.choice((start + background, background + start))
    description = rng.choice((scope + note + definition + test + ask,
                              scope + definition + test + ask + note,
                              scope + definition + ask + test + note))
    text = intro + description
    return decorate(text, rng) if rng.randrange(4) == 0 else text


def examples(train, rng, repeats):
    baseline, _ = inventory(train)
    replay = [x for x in baseline if rng.random() < (0.24 if x[1].get("support") != 0 else 0.42)]
    plans = sorted({p for _, p in corpus()[0] if p.view in ("pair", "span") and p.reduce in FOLDS})
    verify(all(not held(p) for p in plans), "held operation in bridge training")
    additional = {}
    for p in plans:
        for _ in range(repeats):
            q = separated(p, rng)
            verify(additional.setdefault(q, p) == p, "ambiguous augmented training text")
    data = replay + [(q, targets(p)) for q, p in additional.items()]
    return data, dict(replay=len(replay), added=len(additional), plans=len(plans))


def fit(tag, epochs, batch, repeats):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.manual_seed(SEED)
    rng = Random(SEED)
    t0 = monotonic()
    checkpoint = path(tag, ".pt")
    log_file = path(tag + "_epochs", ".json")
    report_file = path(tag + "_training", ".json", RESULTS)
    exposure = path(tag + "_exposure", ".json")
    for f in (checkpoint, report_file, log_file, exposure):
        if f.exists():
            raise FileExistsError(f)
    parent = path("c", ".pt")
    saved = torch.load(parent, map_location="cpu", weights_only=True)
    prior = saved.pop("report")
    old = json.loads(path("c_training", ".json", RESULTS).read_text(encoding="utf8"))
    verify(dict(prior, sha256=digest(parent)) == old, "parent mismatch")
    extra = dict(prior["extra_sources"], **{"program_binder_bridge.py": digest(ROOT / "program_binder_bridge.py")})
    train, manifest, _ = teaching()
    verify(manifest == prior["manifest"], "fit drift")
    records, sizes = examples(train, rng, repeats)
    fields, x, y, masks, coverage = encode_data(records, saved["vocab"], prior["auxiliary"]["labels"])
    data_digest = hashed([(q, sorted(a.items())) for q, a in records])
    expected = path("c_exposure", ".json")
    verify(digest(expected) == prior["auxiliary"]["exposure"], "prior exposure drift")
    old_hashes = json.loads(expected.read_text(encoding="utf8"))
    hashes = {key: sorted(set(old_hashes[key]).union(row[i] for row in masks))
              for i, key in enumerate(("raw", "canonical", "encoded_text"))}
    del old_hashes, masks, records
    net = ConceptReader(len(saved["vocab"]) + 2, fields)
    original = saved["weights"]
    net.load_state_dict({k.removeprefix("reader."): v for k, v in original.items() if k.startswith("reader.")})
    n = sum(p.numel() for p in net.parameters())
    opt = torch.optim.AdamW(net.parameters(), lr=0.00155, weight_decay=0.005, foreach=False)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs, eta_min=0.00018)
    log = []
    print("course", sizes, "chars", coverage, "memory", peak_mb(), flush=True)
    for epoch in range(1, epochs + 1):
        hit = total = cost = 0
        before = monotonic()
        for ids in chunks(x, rng, batch):
            text = pad([x[i] for i in ids])
            rate = rng.choice((0, 0.008, 0.02))
            if rate:
                text.masked_fill_((torch.rand(text.shape) < rate) & text.ne(0), 1)
            scores = net(text)
            truth = y[ids]
            exact = torch.ones(len(ids), dtype=torch.bool)
            loss = 0
            for i, z in enumerate(scores):
                label = truth[:, i]
                scale = 0.35 if i >= len(SLOTS) else 1.0
                loss += scale * F.cross_entropy(z, label, reduction="sum") / label.ne(-100).sum().clamp(min=1)
                exact &= label.eq(-100) | z.argmax(-1).eq(label)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()
            hit += int(exact.sum())
            total += len(ids)
            cost += float(loss.detach()) * len(ids)
        schedule.step()
        log.append(dict(epoch=epoch, examples=total, exact=hit, loss=round(cost / total, 6),
                        elapsed=round(monotonic() - t0, 2), seconds=round(monotonic() - before, 2), peak_mb=peak_mb()))
        print(log[-1], flush=True)
        commit(log_file, log)
    updates = []
    for key, value in net.state_dict().items():
        k = "reader." + key
        if not torch.equal(original[k], value):
            updates.append(k)
        original[k] = value
    verify(updates and all(digest(ROOT / p) == h for p, h in extra.items()), "changed training source")
    verify(digest(parent) == old["sha256"], "parent drift")
    base = torch.load(path("b", ".pt"), weights_only=True, map_location="cpu")
    verify(all(k.startswith("reader.") or torch.equal(v, base["weights"][k]) for k, v in original.items()),
           "program generator changed")
    report = dict(
        tag=tag, seed=SEED, architecture="factored", epochs=epochs, batch=batch, repeats=repeats,
        train_rate=0.00155, manifest=manifest, training=prior["training"], parameters=prior["parameters"],
        gradient_connected=n, changed_tensors=updates, fixed_parameters=prior["parameters"] - n,
        parent=digest(parent), factor_widths=prior["factor_widths"], extra_sources=extra,
        cpu_threads=1, torch=str(torch.__version__), peak_mb=peak_mb(), steps=log,
        auxiliary=dict(stream=data_digest, sizes=sizes, labels=prior["auxiliary"]["labels"],
                       exposure=commit(exposure, hashes), vocabulary_coverage=list(coverage)),
        scope="Additional cross-sentence definition and condition exercise on training plans. "
              "Repeated wording development motivated this intervention. No graph or assignment training.",
    )
    save_new(dict(**saved, report=report), checkpoint)
    commit(report_file, dict(**report, sha256=digest(checkpoint)))
    print("trained", digest(checkpoint), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("tag")
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch", type=int, default=144)
    parser.add_argument("--repeats", type=int, default=22)
    fit(**vars(parser.parse_args()))

