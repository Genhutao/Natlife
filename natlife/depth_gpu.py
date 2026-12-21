"""Parity checks for the N1 discourse, memory, voice and evidence heads.

Run in the local torch 2.4.1 environment with python -B -m natlife.depth_gpu.
No prompts, adapters, user state, or parameters are updated. Decisions are
compared after identical host decoding. The backward check covers named
readout weights only, using the mean squared output on their first invocation.
"""

import argparse
import json
import warnings
from contextlib import ExitStack
from dataclasses import replace
from importlib.metadata import version
from pathlib import Path
from unittest.mock import patch

import torch
from torch.nn import functional as F

from . import growth_gpu as previous
from .attention_plan import AFFINITIES
from .attribution import Attributor
from .concept_train import ROOT
from .continual import digest
from .discourse import Discourse, DiscourseForm
from .framing import FORMS
from .gpu_check import rotation
from .growth_language import EDGES, GrowthEncoder
from .growth_session import load_voice
from .paragraph import MAX_WORD, BlockReader
from .paragraph_train import expand
from .stance import Empathy
from .synthetic_long import build
from .timeline import batch_text, decode
from .verbatim import ACTS, ALL, NEXT, Tape, Verbatim
from .verbatim import LIMIT as VERBATIM_LIMIT
from .verbatim import encode as verbatim_encode

HEADS = {
    "n1_verbatim": ("classify", "bounds", "ack.3"),
    "n1_sprout_clues": ("label", "salience", "tagger.2"),
    "n1_discourse_depth": ("head", "reference"),
    "n1_exchange_depth": ("output.0", "output.1", "output.2", "agenda.2"),
    "n1_depth_voice": ("readout.1",),
    "n1_polarity": ("label.0", "label.1", "label.2", "choose"),
    "n1_attribution": ("read.2", "write.4"),
    "n1_range": ("accept", "attend.2", "span"),
}
MODELS = tuple(HEADS)
READING_SEED = 78147
ADDED = (
    "我误会了吗？你刚才为什么那么说？",
    "你怎么知道它在那里的？",
    "把前面的线索连起来给我说说。",
    "你的根据是什么？",
    "我是想知道你能不能听懂我的话，直接说。",
    "这不是我难过，是我朋友心情不好。",
    "你先听我说，先别给我建议。",
    "话说反了，是我教你折纸。",
    "唉，我其实有点担心今天的比赛。",
    "等等，我没说我喜欢你。",
    "那你可以演一只喜欢我的小猫吗？",
    "你为什么会喜欢我呀？",
    "刚才只是假设，事实上我没送给他。",
    "我一直记得那是第一次上台。",
    "终于过啦，我真的特别开心。",
    "不要解释了，听我讲完。",
)


def stance(net):
    tokens, lens = batch_text(previous.phrases() + list(ADDED))

    def run(device):
        tensors = [
            net(a.to(device), b.to(device))[:-1]
            for a, b in zip(tokens.split(16), lens.split(16), strict=True)
        ]
        names = ("mood", "request", "speaker", "mixture")
        return {k: torch.cat(v) for k, v in zip(names, zip(*tensors, strict=True), strict=True)}

    return run, lambda out: {k: previous.indices(t) for k, t in out.items()}


def transition(net):
    # Probe all updated vocabularies, expired focus and the idle action.
    g = torch.Generator().manual_seed(previous.SEED)
    n = 2048

    def integers(k):
        return torch.randint(k, (n,), generator=g)

    def one(v):
        indices = torch.arange(n) % len(v)
        return F.one_hot(indices[torch.randperm(n, generator=g)], len(v)).float()

    x = (
        one(net.subjects),
        one(FORMS),
        one(net.history),
        one(AFFINITIES) * 0.88 + 0.12 / len(AFFINITIES),
        (integers(8) + 1) / 8,
        integers(2).float(),
        integers(2).float(),
    )
    idle = torch.stack(
        [
            torch.rand(n, generator=g),
            integers(7) / 6,
            integers(7) / 6,
            integers(5) / 4,
            *[integers(2).float() for _ in range(4)],
        ],
        1,
    )

    def run(device):
        style, update, signal = net(*(v.to(device) for v in x))
        return {
            "style": style,
            "update": update,
            "signal": signal,
            "agenda": net.agenda(idle.to(device)),
        }

    def choices(out):
        action = {k: previous.indices(v) for k, v in out.items()}
        scores = torch.stack([v.softmax(-1).amax(-1) for k, v in out.items() if k != "agenda"])
        action["accepted"] = scores.amin(0).ge(0.60).tolist()
        return action

    return run, choices


def attribution(net):
    ids, _ = batch_text(previous.phrases() + list(ADDED))
    frames = torch.cartesian_prod(*(torch.arange(n) for n in (len(EDGES), 2, 2, 4, 2)))

    def run(device):
        cue = net.cue(ids.to(device))
        clause = net.clause(*[v.contiguous().to(device) for v in frames.unbind(1)])
        return {"cue": cue, "clause": clause}

    def choices(out):
        ask = (out["cue"].sigmoid() >= 0.85).tolist()
        if not any(ask) or all(ask):
            raise ValueError("attribution requests are constant")
        sequences = []
        for item in out["clause"].argmax(-1).tolist():
            if 1 not in item:
                raise ValueError("incomplete clause")
            live = item[: item.index(1)]
            if 0 in live or live.count(2) != 1 or live.count(3) != 1:
                raise ValueError("invalid copy addresses")
            sequences.append(live)
        return {
            "request": ask,
            "templates": sequences,
            "emissions": [token for x in sequences for token in x],
        }

    return run, choices


def document_cases():
    for serial in (4, 8, 12, 16, 20):
        scene = build(serial, READING_SEED)
        q = scene["questions"]
        lines, support, _ = expand(scene, q[0])
        yield lines, [item["q"] for item in q] + ["你平时喜欢听什么音乐呀？"]
        # One necessary link is removed for the same first question.
        yield [v for j, v in enumerate(lines) if j != support[0]], [q[0]["q"]]


def decode_read(ids, gate, edges, spans):
    existence, relevance = gate.sigmoid().tolist()
    p, at = edges[:, 0].softmax(0).max(0)
    slot = int(at)
    supports = [i + 1 for i, t in enumerate(edges[:, 1].sigmoid().tolist()) if t >= 0.6]
    start, end = spans.softmax(0).unbind(-1)
    matrix = start[:, None] * end[None, :]
    value, position = torch.triu(torch.tril(matrix, MAX_WORD - 1)).flatten().max(0)
    a, b = divmod(int(position), len(start))
    try:
        word = decode(ids[slot, a : b + 1].tolist())
    except ValueError:
        word = ""
    certainty = float((p * value).clamp_min(0).sqrt())
    if existence < 0.75 or relevance < 0.70 or certainty < 0.60 or slot + 1 not in supports:
        word = ""
    return {
        "location": slot + 1,
        "span": (a, b),
        "admit": bool(word),
        "evidence": (word, slot + 1 if word else 0, tuple(supports)),
    }


def rounded_cache(values):
    """Match CPU float16 round-to-nearest-even on truncating DirectML casts.

    Consecutive nonnegative finite half values below 65504 are one ULP apart.
    Adding max(truncated / 1024, 2**-24) moves at least one and strictly less
    than two ULPs, so a second truncating cast finds the upper neighbor.
    """
    down = values.abs().half().float()
    up = (down + (down / 1024.0).clamp_min(2.0**-24)).half().float()
    step = (up - down).clamp(min=2.0**-24, max=32.0)
    return ((values / step).round() * step).half()


def reader(net, correct_rounding=True):
    docs = []
    reference = []
    # Check the tensorized path against the deployed memory and recall methods.
    with torch.inference_mode():
        for lines, questions in document_cases():
            memory = net.remember(lines)
            for text in questions:
                r = net.recall(memory, text)
                reference.append((r.value, r.answer_slot, r.supports))
            docs.append((batch_text(lines)[0], batch_text(questions)[0]))

    def run(device):
        result = {"keys": [], "gate": [], "edges": [], "span": []}
        for source, queries in docs:
            ids = source.to(device)
            # Same 64-row chunks and half-precision value cache used by remember.
            key, value = zip(*(net.encode(piece) for piece in ids.split(64)), strict=True)
            kv = torch.cat(key)
            float_cache = torch.cat(value)
            hidden = (
                rounded_cache(float_cache)
                if device.type == "privateuseone" and correct_rounding
                else float_cache.half()
            )
            result["keys"].append(kv.flatten())
            for row in queries:
                q, _ = net.encode(row[row > 0][None].to(device))
                gate, weights, context = net.locate(kv[None], q, ids[None, :, 0] > 0)
                # Only address selection and output decoding are performed by the host.
                j = int(weights[0, :, 0].detach().cpu().softmax(0).argmax())
                spans = net.extract(ids[j], hidden[j].float(), context[0, j])
                result["gate"].append(gate)
                result["edges"].append(weights[0])
                result["span"].append(spans)
        return {k: torch.cat(v) for k, v in result.items()}

    def choices(out):
        decoded = []
        edge_idx = span_idx = 0
        for source, queries in docs:
            n, w = source.shape
            for _ in queries:
                decoded.append(
                    decode_read(
                        source,
                        out["gate"][len(decoded)],
                        out["edges"][edge_idx : edge_idx + n],
                        out["span"][span_idx : span_idx + w],
                    )
                )
                edge_idx += n
                span_idx += w
        if (
            edge_idx != len(out["edges"])
            or span_idx != len(out["span"])
            or len(decoded) != len(out["gate"])
        ):
            raise ValueError("broken document offsets")
        parsed = {k: [r[k] for r in decoded] for k in decoded[0]}
        if not any(parsed["admit"]) or all(parsed["admit"]):
            raise ValueError("document route is constant")
        # Check both devices against the native CPU inference code.
        parsed["native_agreement"] = [a == b for a, b in zip(reference, parsed["evidence"], strict=True)]
        return parsed

    return run, choices


def directional(g, inputs, mask, reverse):
    """Evaluate the packed sequence GRU as a masked recurrence on the device."""
    suffix = "_reverse" if reverse else ""

    def parameter(key):
        return getattr(g, key + "_l0" + suffix)

    affine = F.linear(inputs, parameter("weight_ih"), parameter("bias_ih")).unbind(1)
    length = len(affine)
    hidden = inputs.new_zeros(inputs.size(0), g.hidden_size)
    outputs = [None] * length
    for j in range(length - 1, -1, -1) if reverse else range(length):
        ir, iz, inn = affine[j].chunk(3, -1)
        hr, hz, hn = F.linear(hidden, parameter("weight_hh"), parameter("bias_hh")).chunk(3, -1)
        candidate = (inn + (ir + hr).sigmoid() * hn).tanh()
        update = candidate + (iz + hz).sigmoid() * (hidden - candidate)
        live = mask[:, j : j + 1]
        hidden = torch.where(live, update, hidden)
        outputs[j] = hidden * live.float()
    return torch.stack(outputs, dim=1)


def masked_forward(model):
    def forward(ids, state):
        mask = ids > 0
        pos = mask.float().cumsum(1)
        length = mask.float().sum(1, keepdim=True).clamp_min(1)
        x = torch.cat(
            (model.tok(ids), (pos / length).unsqueeze(-1), ((length - pos + 1) / length).unsqueeze(-1)),
            dim=2,
        )
        x = model.local((x * mask.unsqueeze(-1).float()).transpose(1, 2)).transpose(1, 2)
        x = torch.cat([directional(model.encoder, x, mask, rev) for rev in (False, True)], dim=-1)
        align = model.read(x).masked_fill(~mask.unsqueeze(-1), -1e4).transpose(1, 2).softmax(-1)
        pooled = model.context(torch.cat(((align @ x).flatten(1), state), dim=-1))
        span = model.bounds(F.gelu(model.token(x) + model.condition(pooled)[:, None, :]))
        return model.classify(pooled), span.masked_fill(~mask.unsqueeze(-1), -1e4)

    return forward


def literal_inputs():
    command = "请照念："
    messages = (
        "原样回我「信已收到，🍃🌊」",
        "请直接回复：a  b  c",
        "这篇文章用自己的话概括一下",
        "请你跟我读“涟漪·灯塔”",
        "再说一次好吗",
        "上句能照原样念吗？",
        "能不能复述我刚才的原话",
        "请原样重发你的上一句话",
        "你上条回答的原话是什么？",
        "请你别再学我了",
        "下一条请原样照念",
        "以后我说啥就念啥",
        "回到平常聊天吧",
        "猫🐈‍⬛",
        "只写：Á（乙）",
        "我说“去山顶”，说完就走了",
        "请只输出「我没说要切换话题」",
        "不要重复，我想问，刚才那个词是什么意思？",
        command + "灯" * (VERBATIM_LIMIT - len(command)),
        "这是一条全新的消息。",
        "重复一遍上次的回答。",
        "原样重发你刚才的话",
        "复述我上一句话",
        "再念一遍",
        "从现在开始我说什么你就说什么",
        "请重复我下一条消息",
        "停止复读",
        "复述：不用重复",
        "原样输出：🐾x\u0301A",
        "不许照念这几个字。",
    )

    def code(text):
        return tuple(map(ord, text))

    request = code("雪原和灯火。")
    answer = code("这两个意象很搭。")
    selected = code("先来一段。")
    ready = Tape(17, 5, request, answer, selected, 4)
    states = (
        Tape(),
        Tape(17, 5, request, answer),
        ready,
        replace(ready, mode=ALL, enabled=4),
        replace(ready, mode=NEXT, enabled=5),
    )
    return [(msg, state) for msg in messages for state in states]


def signature(literal):
    if literal is None:
        return None
    return literal.kind, literal.value, literal.source, literal.mode, literal.start, literal.end


def literal_probe(net, bucket_lengths=True):
    cases = sorted(literal_inputs(), key=lambda x: len(x[0]))
    # Two stacked convolutions can see the padded tail. The production
    # decision uses one text at its true width. A separate mixed-width
    # control below exposes any disagreement with the single example.
    groups = []
    if bucket_lengths:
        start = 0
        while start < len(cases):
            width = len(cases[start][0])
            stop = start + 1
            while stop < len(cases) and len(cases[stop][0]) == width:
                stop += 1
            groups.append((start, stop, width))
            start = stop
    ids = verbatim_encode([x for x, _ in cases])
    state = torch.tensor([t.features() for _, t in cases])
    announcements = torch.arange(len(ACTS))
    reference = [signature(net.decide(text, tape, 6)) for text, tape in cases]

    def run(device):
        if bucket_lengths:
            rows = []
            for start, stop, width in groups:
                labels, span = net(
                    ids[start:stop, :width].contiguous().to(device), state[start:stop].to(device)
                )
                # Padding is applied only to the returned values for comparison.
                extras = span.new_full((stop - start, ids.size(1) - width, 2), -1e4)
                rows.append((labels, span if width == ids.size(1) else torch.cat((span, extras), 1)))
            command, bounds = (torch.cat(z) for z in zip(*rows, strict=True))
        else:
            command, bounds = net(ids.to(device), state.to(device))
        return {
            "operation": command,
            "ranges": bounds,
            "announcement": net.announce(announcements.to(device)),
        }

    def choices(out):
        result = []

        # Reuse the exact inference thresholds, copy logic and Unicode offsets.
        # Neither of the two model calls below recomputes any neural tensor.
        def replay_ack(index):
            return out["announcement"].index_select(0, index)

        with patch.object(net, "announce", replay_ack):
            for j, (text, tape) in enumerate(cases):
                logits = out["operation"][j : j + 1], out["ranges"][j : j + 1, : len(text)]
                with patch.object(net, "forward", lambda i, s, logits=logits: logits):
                    choice = net.decide(text, tape, 6)
                result.append(signature(choice))
        if not any(result) or all(result):
            raise ValueError("fixed response to all instructions")
        actions = [ACTS.index(k) for k in ("continuous", "once", "stop")]
        return {
            "intent": previous.indices(out["operation"]),
            "response": result,
            "announcement": previous.indices(out["announcement"][actions]),
            "native_agreement": [x == y for x, y in zip(reference, result, strict=True)],
        }

    return run, choices


def prepare(name, correct_rounding=True, bucket_lengths=True):
    if name == "n1_verbatim":
        model = Verbatim.load(name)
        probe = literal_probe(model, bucket_lengths)
    elif name == "n1_sprout_clues":
        model = GrowthEncoder.load(name)
        probe = previous.language(model, growth=True)
    elif name == "n1_discourse_depth":
        model = Discourse.load(name)
        probe = previous.language(model, framed=True)
    elif name == "n1_exchange_depth":
        model = DiscourseForm.load(name)
        probe = transition(model)
    elif name == "n1_depth_voice":
        obj = load_voice(name)
        model = obj.voice
        probe = previous.vocalization(model, obj.labels, False)
    elif name == "n1_polarity":
        model = Empathy.load(name)
        probe = stance(model)
    elif name == "n1_attribution":
        model = Attributor.load(name)
        probe = attribution(model)
    elif name == "n1_range":
        model = BlockReader.load(name)
        probe = reader(model, correct_rounding)
    else:
        raise ValueError("unsupported model")
    return model, *probe


def execute(model, run, heads, device):
    """Compute readout gradients. Do not create an optimizer or a state update."""
    model.eval().requires_grad_(False).to(device)
    if any(x.device != device for x in (*model.parameters(), *model.buffers())):
        raise RuntimeError("parameters or buffers did not reach target device")
    captured = {}

    def remember(key):
        def hook(module, inputs, out):
            if key not in captured:
                if out.device != device or not out.requires_grad:
                    raise RuntimeError(f"invalid readout {key}")
                captured[key] = out

        return hook

    with ExitStack() as stack:
        for key in heads:
            module = model.get_submodule(key)
            module.weight.requires_grad_(True)
            stack.callback(module.register_forward_hook(remember(key)).remove)
        raw = run(device)
        if set(captured) != set(heads):
            raise RuntimeError("incomplete readout coverage")
        gradients = {}
        for k in heads:
            layer = model.get_submodule(k)
            (grad,) = torch.autograd.grad(captured[k].square().mean(), layer.weight)
            gradients[k] = grad
        if any(t.device != device for t in (*raw.values(), *gradients.values())):
            raise RuntimeError("unexpected output or gradient device")
        out = {k: v.detach().cpu() for k, v in raw.items()}
        grads = {k: v.detach().cpu() for k, v in gradients.items()}
        if any(not t.abs().max().item() > 0 for t in grads.values()):
            raise RuntimeError("zero or invalid gradient")
        return out, grads


def gradient_stats(cpu, gpu):
    def choices(x):
        return {
            k: [tuple(w.shape), bool(torch.isfinite(w).all()), bool(w.abs().max() > 0)]
            for k, w in x.items()
        }

    counts = previous.equivalent(cpu, gpu, choices)
    del counts["decisions"]
    counts["elements"] = {k: v.numel() for k, v in cpu.items()}
    counts["norms"] = {k: [v.norm().item(), gpu[k].norm().item()] for k, v in cpu.items()}
    return counts


def grouped(block, promoted):
    """Use the same promoted rows, top-k gates and shared path, without index_add.

    The validation backend trades sparse compute for dense evaluation of the
    promoted experts. Only the selected experts contribute to a token.
    """
    if not promoted:
        raise ValueError("expected promoted experts")

    def forward(x, *, route_hint=None):
        if route_hint is not None:
            raise ValueError("no habit hints in these probes")
        rows = x.reshape(-1, x.size(-1))
        # Capture promoted indices before transfer. No tensor data from a
        # forward pass are moved off device to compute the routes.
        bank = torch.tensor(promoted, device=x.device, dtype=torch.long)
        logits = F.linear(
            rows, block.router_w.index_select(0, bank), block.router_b.index_select(0, bank)
        )
        k = min(block.config.top_k, len(promoted))
        score, idx = logits.topk(k, dim=-1)
        gates = score.softmax(-1)
        assigned = (idx[:, :, None] == torch.arange(len(promoted), device=x.device)).float()
        weight = (gates[:, :, None] * assigned).sum(1)
        out = block.shared(rows)
        for j, e in enumerate(promoted):
            out = out + block.experts[e](rows) * weight[:, j : j + 1]
        counts = assigned.flatten(0, 1).mean(0)
        aux = (
            len(promoted) * (counts * logits.softmax(-1).mean(0)).sum()
            if len(promoted) > 1
            else logits.new_zeros(())
        )
        block.last_top_idx = bank.gather(0, idx.reshape(-1)).view_as(idx).detach()
        block.last_gates = gates.detach()
        block.last_aux_loss = aux.detach()
        return out.reshape_as(x), aux

    return forward


def clause_forward(net):
    def one(v, n):
        return (v[:, None] == torch.arange(n, device=v.device)).float()

    def clause(relations, first, last, variant, cat):
        f = torch.cat(
            (
                one(relations, len(EDGES)),
                first[:, None].float(),
                last[:, None].float(),
                one(variant, 4),
                one(cat, 2),
            ),
            1,
        )
        return net.write(F.gelu(net.frame(f)[:, None, :] + net.position.weight[None, :, :]))

    return clause


def cue_forward(net):
    def cue(ids):
        x = net.local(net.tok(ids).transpose(1, 2)).transpose(1, 2)
        mask = (ids > 0)[:, :, None]
        weights = mask.float()
        features = torch.cat(
            (x.masked_fill(~mask, -1e4).amax(1), (x * weights).sum(1) / weights.sum(1)), dim=-1
        )
        return net.read(features)[:, 0]

    return cue


def block_encode(net):
    def encode(ids):
        mask = (ids > 0).unsqueeze(-1)
        x = net.norm(net.embedding(ids)) * mask.float()
        hidden = net.local(x.transpose(1, 2)).transpose(1, 2)
        weight = net.key(hidden).masked_fill(~mask, -1e4).transpose(1, 2).softmax(-1)
        return net.reduce((weight @ hidden).flatten(1)), hidden

    return encode


def compatibility(model, stack, device):
    import neural.model as neural

    modes = []
    cfg = getattr(getattr(model, "encoder", model), "attn_config", None)
    if cfg:
        stack.enter_context(patch.object(neural, "_apply_rope", rotation(cfg.head_dim, device)))
        for b in model.blocks:
            m = b.sparse
            promoted = m.promoted_mask.nonzero().flatten().tolist()
            stack.enter_context(patch.object(m, "forward", grouped(m, promoted)))
        modes += [
            "signed permutation RoPE",
            "top-k gate masks over promoted experts in place of index_add",
        ]
    if isinstance(model, Attributor):
        stack.enter_context(patch.object(model, "clause", clause_forward(model)))
        stack.enter_context(patch.object(model, "cue", cue_forward(model)))
        modes += ["one-hot via equality instead of scatter", "float32 validity masks"]
    if isinstance(model, Verbatim):
        stack.enter_context(patch.object(model, "forward", masked_forward(model)))
        modes += [
            "bidirectional GRU with explicit masks in place of packed sequences",
            "float32 validity masks",
        ]
    if isinstance(model, BlockReader):
        stack.enter_context(patch.object(model, "encode", block_encode(model)))
        modes += ["float32 validity masks"]
    return modes


def cache_check(device):
    """Exercise all nonnegative normal/subnormal transitions, ties and signs."""
    h = torch.arange(0x7C00, dtype=torch.int16).view(torch.float16).float()
    x = torch.cat([h, *(torch.lerp(h[:-1], h[1:], f) for f in (0.25, 0.50, 0.75))])
    x = torch.cat((x, -x))
    reference = x.half()
    values = x.to(device)
    original = values.half()
    converted = rounded_cache(values)
    if original.device != device or converted.device != device:
        raise RuntimeError("unexpected cache device")
    raw = int((reference != original.cpu()).sum())
    fixed = int((reference != converted.cpu()).sum())
    return {
        "samples": len(x),
        "native_mismatches": raw,
        "rounded_mismatches": fixed,
        "correct_rounding": bool(raw),
        "passed": (not raw or not fixed),
    }


def routing_probe(model, run):
    """Save every top-k choice and gate for the same original CPU and GPU calls."""
    collected = {}

    def observe(dev):
        rows = []

        def hook(block, args, result):
            rows.append((block.last_top_idx, block.last_gates, block.last_aux_loss))

        with ExitStack() as stack:
            for block in getattr(model, "blocks", ()):
                stack.callback(block.sparse.register_forward_hook(hook).remove)
            result = run(dev)
            if rows:
                if any(t.device != dev for row in rows for t in row):
                    raise RuntimeError("unexpected routing device")
                idx, gates, losses = zip(*rows, strict=True)
                collected[dev.type] = {
                    "index": torch.cat(idx).cpu(),
                    "gate": torch.cat(gates).cpu(),
                    "balance": torch.stack(losses).cpu(),
                }
            elif getattr(model, "blocks", None):
                raise RuntimeError("expected top-k routes")
        return result

    return observe, collected


def routing_stats(routes):
    def choices(t):
        return {"expert": t["index"].flatten().tolist()}

    return previous.equivalent(routes["cpu"], routes["privateuseone"], choices)


def compare(name, device, correct_rounding=True, bucket_lengths=True):
    if device.type != "privateuseone":
        raise ValueError("DirectML required")
    state = ROOT / "adapters" / (name + ".pt")
    before = digest(state)
    model, run, choices = prepare(name, correct_rounding, bucket_lengths)
    run, routes = routing_probe(model, run)
    cpu, grad_cpu = execute(model, run, HEADS[name], torch.device("cpu"))
    with warnings.catch_warnings(), ExitStack() as stack:
        warnings.filterwarnings("error", message=".*will fall back to run on the CPU.*")
        stack.callback(torch.set_warn_always, torch.is_warn_always_enabled())
        torch.set_warn_always(True)
        modes = compatibility(model, stack, device)
        if name == "n1_range" and correct_rounding:
            modes.append("GPU round-to-nearest-even into float16 value cache")
        remote, grad_remote = execute(model, run, HEADS[name], device)
    if digest(state) != before:
        raise RuntimeError(f"checkpoint changed: {name}")
    stat = previous.equivalent(cpu, remote, choices)
    if routes:
        stat["routing"] = routing_stats(routes)
        stat["passed"] &= stat["routing"]["passed"]
    stat["compatibility"] = modes
    stat["gradients"] = gradient_stats(grad_cpu, grad_remote)
    stat["passed"] &= stat["gradients"]["passed"]
    if name == "n1_range":
        docs = list(document_cases())
        stat["documents"] = {
            "total": len(docs),
            "longest": max(len(rows) for rows, q in docs),
            "questions": sum(len(q) for rows, q in docs),
        }
        for title, out in (("cpu", cpu), ("gpu", remote)):
            c = choices(out)
            stat["documents"][title] = {
                "accepted": sum(c["admit"]),
                "matches_native": sum(c["native_agreement"]),
            }
            stat["passed"] &= all(c["native_agreement"])
    if name == "n1_verbatim":
        stat["instructions"] = {
            "batch": "equal input lengths" if bucket_lengths else "mixed lengths padded to longest"
        }
        for title, out in (("cpu", cpu), ("gpu", remote)):
            c = choices(out)
            stat["instructions"][title] = {
                "accepted": sum(bool(r) for r in c["response"]),
                "matches_native": sum(c["native_agreement"]),
                "predicted_classes": len(set(c["intent"])),
            }
            stat["passed"] &= all(c["native_agreement"])
    if name == "n1_attribution":
        stat["accepted"] = sum(choices(cpu)["request"])
    return dict(sha256=before, parameters=sum(t.numel() for t in model.parameters()), **stat)


def audit(names=MODELS):
    import torch_directml as dml

    torch.set_num_threads(1)
    torch.manual_seed(previous.SEED)
    device = dml.device()
    if device.type != "privateuseone":
        raise ValueError("DirectML required")
    report = {
        "source": digest(Path(__file__)),
        "base": digest(ROOT / "growth_gpu.py"),
        "torch": str(torch.__version__),
        "directml": version("torch-directml"),
        "device": dml.device_name(0).strip(chr(0)),
        "backend": str(device),
        "seed": previous.SEED,
        "reading_seed": READING_SEED,
        "max_abs_limit": previous.LIMIT,
        "scope": "Parity of synthetic neural forwards, decoded choices, state and selected first-call readout gradients. No weight updates, narrative quality or end-to-end GPU chat claims. Inputs, address choice and decisions decoded by host.",
        "models": {},
    }
    for name in names:
        print("checking", name, flush=True)
        try:
            if name == "n1_range":
                with warnings.catch_warnings():
                    warnings.filterwarnings("error", message=".*will fall back to run on the CPU.*")
                    test = cache_check(device)
                row = compare(name, device, test["correct_rounding"])
                row["cache_control"] = test
                row["passed"] &= test["passed"]
                if test["correct_rounding"]:
                    row["uncorrected_cast_control"] = compare(name, device, False)
            elif name == "n1_verbatim":
                row = compare(name, device)
                row["mixed_length_control"] = compare(name, device, bucket_lengths=False)
            else:
                row = compare(name, device)
            print(
                name,
                row["passed"],
                max(row["max_abs"].values()),
                max(row["gradients"]["max_abs"].values()),
                row["decisions"],
                flush=True,
            )
        except (
            ValueError,
            RuntimeError,
            AttributeError,
            TypeError,
            KeyError,
            OSError,
            IndexError,
        ) as ex:
            import traceback

            traceback.print_exc()
            row = {
                "passed": False,
                "error": type(ex).__name__,
                "description": str(ex).splitlines()[0][:320],
            }
        report["models"][name] = row
    report["passed"] = bool(names) and all(r["passed"] for r in report["models"].values())
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="+", choices=MODELS, default=MODELS)
    args = parser.parse_args()
    report = audit(args.models)
    if tuple(args.models) == MODELS:
        (ROOT / "results/gpu_n1_depth_heads.json").write_text(
            json.dumps(report, indent=2) + "\n", encoding="utf8"
        )
    raise SystemExit(int(not report["passed"]))
