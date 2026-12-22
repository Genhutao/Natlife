"""Typed action model fitted exclusively on the verified curriculum.

A low-rank subspace of local transition co-occurrence provides a coherence
signal. Regression maps words and masked argument mentions to activations.
The compressed subspace has neither a source-program axis nor family labels.
"""

import math
import re
from collections import Counter

import torch
from torch.nn import functional as F

from . import program_actions_model as base
from .construct_projection import matrix, normalize, phrases
from .induction_codec import ARGS, DIM
from .induction_interface import NORMALIZE, VARIABLE, view
from .program_actions import Invalid, encode, require
from .typed_actions import ANY, fit_penalty, signature_examples, signature_syntax
from .typed_actions_course import evidence, family_examples

ORDER = base.ORDERS
LEXICON = 3072
RANK = 112
DECLARATION = re.compile(
    r"\bsolve\s*\(([A-Za-z_]\w*(?:\s*,\s*[A-Za-z_]\w*)*)\)", flags=re.ASCII
)
# These are language and arithmetic equivalences, independent of programs.
COMMON = (
    (r"大于等于|不小于|不低于|至少为?|不少于|>=", "≥"),
    (r"小于等于|不大于|不高于|不超过|至多为?|最多为?|不能超过|<=", "≤"),
    (r"不等于|不同于|!=", "≠"),
    (r"等于|==", "="),
    (r"大于|高于|超过", ">"),
    (r"小于|低于", "<"),
    (r"最高|极大|最大", "最大"),
    (r"最低|极小|最小", "最小"),
    (r"整型|整数", "整数"),
    (r"向量|列表|数列|整数表|数组", "数组"),
    (r"字符序列|字符串", "字符串"),
    (r"片段|子段|子区间", "区间"),
    (r"相连|相邻的", "连续"),
    (r"求出|返回|输出", "求"),
    (r"有多少|数量|总数|计数", "个数"),
    (r"总计|合计|之和|累加", "总和"),
    (r"所有|各个|全部", "所有"),
    (r"零", "0"),
    (r"时间为?线性|线性时间|O\(n\)", "线性"),
)


def declaration(text):
    match = DECLARATION.search(text.translate(NORMALIZE))
    if not match:
        return ()
    labels = tuple(w.strip() for w in match.group(1).split(","))
    return (
        labels if 1 <= len(labels) <= ARGS and len(labels) == len(set(labels)) else ()
    )


def semantic(text):
    text = text.translate(NORMALIZE)
    for pattern, word in COMMON:
        text = re.sub(pattern, word, text)
    clean = DECLARATION.sub("", text)
    masked = VARIABLE.sub("§", clean)
    bag = phrases(masked)
    # Add word-level terms for variable equality and local mention position.
    keys, bags, meta = view(clean)
    bag["n/" + str(min(len(keys), ARGS))] = 1
    for i, (codes, stats) in enumerate(zip(bags[1:], meta[1:], strict=True)):
        if i < ARGS:
            for code in codes:
                bag[f"@{i}/{code}"] = 1
            bag[f"pos/{i}/{int(stats[1] * 5)}"] = 1
    for formula in re.findall(
        r"[a-zA-Z_]\w*|\d+|[≤≥<>±−≠=+\-*/%]", clean, flags=re.ASCII
    ):
        bag["symbol/" + formula] = 1
    return bag


def human_map(programs, targets):
    df = Counter()
    for _, _, questions in programs:
        df.update(sorted({w for q in questions for w in semantic(q)}))
    words = [w for w, n in df.most_common() if n >= 2]
    mention = [w for w in words if w.startswith(("@", "pos/", "symbol/"))][
        : LEXICON // 5
    ]
    names = list(dict.fromkeys(mention + words))[:LEXICON]
    vocab = {w: i for i, w in enumerate(names)}
    scale = torch.tensor(
        [math.sqrt(math.log((len(programs) + 1) / (df[w] + 1)) + 0.1) for w in names]
    )
    gram = torch.zeros((len(names), len(names)))
    grouped = torch.zeros((len(names), len(programs)))
    pairs = [(i, q) for i, (_, _, questions) in enumerate(programs) for q in questions]
    for start in range(0, len(pairs), 256):
        subset = pairs[start : start + 256]
        x = matrix([semantic(q) for _, q in subset], vocab)
        x = normalize(x.gt(0).float(), scale)
        gram.addmm_(x.T, x)
        grouped.index_add_(1, torch.tensor([i for i, _ in subset]), x.T)
    gram.diagonal().add_(0.13)
    weight = torch.cholesky_solve(grouped, torch.linalg.cholesky(gram)) @ targets
    require(torch.isfinite(weight).all().item(), "nonfinite semantic head")
    return {"vocab": vocab, "weight": weight, "scale": scale}


def shapes(rows, programs):
    verified = {}
    for raw, examples in family_examples(rows):
        try:
            canonical = encode(raw)[0]
        except Invalid:
            continue
        verified[canonical] = signature_examples(examples)
    targets = []
    classes = {ANY}
    for source, _, _ in programs:
        sig = verified.get(source)
        if sig is None:
            sig = signature_syntax(source)
        args, ret = sig
        targets.append((*args, *([ANY] * (ARGS - len(args))), ret))
        classes.update(targets[-1])
    classes = sorted(classes, key=repr)
    labels = torch.zeros((len(targets), ARGS + 1, len(classes)))
    for i, values in enumerate(targets):
        for j, shape in enumerate(values):
            if shape != ANY:
                labels[i, j, classes.index(shape)] = 1
    return labels.flatten(1), classes, len(verified)


def basis(targets):
    scale = targets.amax(0).clamp_min(1.0)
    x = F.normalize(targets / scale)
    values, vectors = torch.linalg.eigh(x @ x.T)
    select = min(int((values > 1e-4).sum()), RANK)
    require(select > 0, "empty subspace")
    modes = vectors[:, -select:].T / values[-select:].sqrt()[:, None]
    basis = modes @ x
    require(torch.isfinite(basis).all().item(), "invalid numeric basis")
    return scale, basis


def train(rows, calibration):
    records, problems = evidence(calibration)
    penalty, calibration_stats = fit_penalty(records, problems)
    print("interventions", calibration_stats, flush=True)
    programs, stats = base.normalize_rows(rows)
    tokens, table, targets = base.train_events(programs, ORDER)
    print("local transitions", len(tokens), len(table), flush=True)
    shape_labels, classes, concrete = shapes(rows, programs)
    print("shape supervision", concrete, len(classes), flush=True)
    extended = torch.cat((targets, shape_labels), dim=1)
    scale, modes = basis(extended)
    print("coherence", tuple(modes.shape), flush=True)
    mapping = base.regress(programs, targets, base.CAPACITY)
    semantic_head = human_map(programs, extended)
    model = {
        "tokens": tokens,
        "table": table,
        "mapping": mapping,
        "orders": list(ORDER),
        "semantic": semantic_head,
        "classes": classes,
        "scale": scale,
        "basis": modes,
        "action_width": targets.shape[1],
        "penalty": penalty,
    }
    stats.update(
        action_types=len(tokens),
        contexts=len(table),
        events=sum(map(len, table.values())),
        verified_shape_programs=concrete,
        shape_types=len(classes),
        subspace=modes.shape[0],
        minimum_support=base.MIN_SUPPORT,
        lexical_coefficients=mapping["coeff"].numel(),
        semantic_coefficients=semantic_head["weight"].numel(),
        interventions=calibration_stats,
    )
    return model, stats


def sharpen(raw, model, iterations=3):
    """Move toward mutually compatible local events, retaining lexical evidence."""
    target = raw / model["scale"]
    current = target.clamp(min=0, max=1.5)
    for _ in range(iterations):
        voted = (current.square() @ model["basis"].T) @ model["basis"]
        amplitude = (
            voted.topk(min(8, voted.size(-1)), dim=-1)
            .values.mean(-1, keepdim=True)
            .clamp_min(1e-4)
        )
        current = (0.18 * target + 0.82 * voted / amplitude).clamp(min=0, max=1.4)
    return current * model["scale"]


def estimate(model, questions):
    n = model["action_width"]
    lexical = torch.tensor(base.predict(model, questions))
    head = model["semantic"]
    x = matrix([semantic(q) for q in questions], head["vocab"])
    human = normalize(x.gt(0).float(), head["scale"]) @ head["weight"]
    strength = (
        human[:, n - ARGS - DIM : n - DIM]
        .sum(-1, keepdim=True)
        .clamp(min=0.17, max=1.3)
    )
    human = human / strength
    initial = human.clone()
    initial[:, :n] = 0.55 * lexical + 0.45 * human[:, :n]
    coherent = sharpen(initial, model)
    semantic_only = sharpen(human, model)
    for i, q in enumerate(questions):
        arities = initial[i, n - ARGS - DIM : n - DIM]
        explicit = declaration(q)
        narg = len(explicit) or int(arities.argmax()) + 1
        response = 0.7 * initial[i, n:] + 0.3 * coherent[i, n:]
        ranking = response.view(ARGS + 1, -1)
        kinds = [
            model["classes"][int(v.argmax())] if float(v.max()) > 0.16 else ANY
            for v in ranking
        ]
        arguments = tuple(kinds[:narg])
        yield {
            "raw": lexical[i].tolist(),
            "human": human[i, :n].tolist(),
            "joint": initial[i, :n].tolist(),
            "coherent": coherent[i, :n].tolist(),
            "semantic": semantic_only[i, :n].tolist(),
            "args": arguments,
            "result": kinds[-1],
            "explicit": bool(explicit),
            "arity_confidence": round(float(arities.max()), 4),
        }
