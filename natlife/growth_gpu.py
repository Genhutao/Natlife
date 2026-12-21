"""Repeatable CPU/DirectML equivalence checks for the N1 experience and dialogue heads.

Run with the project's torch 2.4.1 environment. No network, training or user state.
All probes are synthetic. A match is device parity, not a semantic accuracy score.
"""

import argparse
import json
import warnings
from contextlib import nullcontext
from pathlib import Path
from random import Random
from unittest.mock import patch

import torch
from torch.nn import functional as F

from .attention_plan import AFFINITIES, QUESTS, TOPICS, FocusPolicy
from .concept_train import ROOT
from .continual import digest
from .dialogue_state import MOODS, ROLES
from .dialogue_voice import BOS, EOS, VARIANTS
from .framing import FORMS, SUBJECTS, Framing
from .gpu_check import rotation
from .growth_graph import Cursor, Signals, signals, unpack
from .growth_language import WIDTH, GrowthEncoder
from .growth_session import load_voice
from .neural_dialogue import entity_tensor
from .plasticity import Consolidator
from .preference_model import Preference
from .response_form import HISTORY, ResponseForm
from .spreading import Spread
from .timeline import batch_text, segment_indices
from .turntaking import load_floor

SEED = 942361
LIMIT = 0.01


def match(x, y):
    if len(x) != len(y) or len(x) == 0:
        raise ValueError("decision lengths differ or empty")
    return dict(total=len(x), same=sum(a == b for a, b in zip(x, y, strict=True)))


def equivalent(a, b, choices):
    if not a or a.keys() != b.keys():
        raise ValueError("incomplete output")
    errors = {}
    for k, x in a.items():
        y = b[k]
        if x.shape != y.shape or x.dtype != y.dtype or x.numel() == 0:
            raise ValueError(f"unexpected output dimensions or dtype for {k}")
        if not (x.isfinite().all() and y.isfinite().all()):
            raise ValueError(f"nonfinite output for {k}")
        errors[k] = float((x - y).abs().max())
    left, right = choices(a), choices(b)
    if not left or left.keys() != right.keys():
        raise ValueError("incomplete decision outputs")
    decisions = {k: match(v, right[k]) for k, v in left.items()}
    passed = all(r["same"] == r["total"] for r in decisions.values()) and max(errors.values()) < LIMIT
    return dict(max_abs=errors, decisions=decisions, passed=passed)


def indices(x):
    return x.argmax(-1).flatten().tolist()


def accepted(x, limit):
    return (x.softmax(-1).amax(-1) >= limit).flatten().tolist()


def phrases():
    rng = Random(SEED)
    patterns = (
        "初次见到{}",
        "先了解一下{}",
        "昨天我把{}塞进了书包",
        "轮到你来介绍{}了",
        "操场西边有个{}",
        "向导说{}能照明",
        "{}的特征是柔软",
        "{}归谁管",
        "上周把{}送到了展厅",
        "请你想想，{}一般藏在哪里",
        "{}是什么类型",
        "才发现{}是金属",
        "等我把{}的事讲完再回答",
        "我先说一下{}，你先听",
        "我说完了，帮我想想{}的用途",
        "再换种表达夸夸{}",
        "演一只叫{}的水鸟",
        "{}这两个字是啥意思",
        "我觉得{}很好看",
        "为什么说{}适合这个角色",
        "{}这件事我还是很难过",
        "说说{}是怎么回事",
        "别再提{}了",
        "后来说错了，其实{}在车站",
        "{}最后停在了岸边",
        "我想听你用别的方式表达对{}的思念",
        "先别说，我还在找{}",
        "我昨天送给你的{}还在吗",
        "{}的确让我有点开心",
        "请再讲讲{}",
    )
    alphabet = "晗鹭箫杉匙弧暮光袁笑露竹缎砾旷谷蛙符绳茶岭溪青鹰笔榛湖船梅茵箱"
    rows = [p.format("".join(rng.sample(alphabet, k))) for p in patterns for k in (1, 2, 3, 4, 5, 6)]
    rows += [
        "我能问个问题吧",
        "我没听明白",
        "再换种说法好吗",
        "原来如此",
        "什么呀",
        "为什么会这么想呀",
        "我还没讲完",
        "你先不要说",
        "现在来说说看",
        "你更想喝点啥",
        "我最中意的是哪本书",
        "我很喜欢和你聊天",
    ]
    rng.shuffle(rows)
    return rows


def language(net, framed=False, growth=False):
    words = phrases()
    ids, length = batch_text(words)
    labels = (
        ("relation", "spans", "salience")
        if growth
        else ("topic", "referent", "form")
        if framed
        else ("topic", "referent")
    )

    def run(device):
        chunks = [
            net(i.to(device), n.to(device))[:-1]
            for i, n in zip(ids.split(24), length.split(24), strict=True)
        ]
        return {k: torch.cat(v) for k, v in zip(labels, zip(*chunks, strict=True), strict=True)}

    def choices(outputs):
        if growth:
            spans = [segment_indices(t, WIDTH).tolist() for t in outputs["spans"].unbind(-1)]
            return dict(
                relation=indices(outputs["relation"]),
                admitted=accepted(outputs["relation"], 0.81),
                subject=spans[0],
                value=spans[1],
                salient=(outputs["salience"] >= 0).tolist(),
            )
        return {
            **{k: indices(v) for k, v in outputs.items()},
            **{k + "_confident": accepted(v, 0.72) for k, v in outputs.items()},
        }

    return run, choices


def taking(net):
    words = phrases()

    def run(device):
        scores = torch.cat([net.distribution(words[i : i + 24]) for i in range(0, len(words), 24)])
        utterance = F.pad(scores, (0, 1))
        idle = F.pad(torch.ones(len(words), 1, device=device), (scores.size(1), 0))
        mixed = torch.stack((utterance, idle, idle), 1).reshape(16, -1, idle.size(1))
        response, state = net(mixed)
        return dict(cue=scores, action=response, final=state)

    def choices(out):
        return dict(cue=indices(out["cue"]), action=indices(out["action"]))

    return run, choices


def policy(net, framed):
    g = torch.Generator().manual_seed(SEED)
    n = 2048

    def integer(high):
        return torch.randint(high, (n,), generator=g)

    def one(cols):
        return F.one_hot(integer(len(cols)), len(cols)).float()

    channels = (SUBJECTS, FORMS, HISTORY) if framed else (TOPICS, QUESTS)
    interests = one(AFFINITIES) * 0.88 + 0.12 / len(AFFINITIES)
    x = [
        *(one(t) for t in channels),
        interests,
        (1 + integer(8)) / 8,
        integer(2).float(),
        integer(2).float(),
    ]
    idle = torch.stack(
        (
            torch.rand(n, generator=g),
            integer(7) / 6,
            integer(7) / 6,
            integer(5) / 4,
            *(integer(2).float() for _ in range(4)),
        ),
        1,
    )

    def run(device):
        style, update, signal = net(*(v.to(device) for v in x))
        return dict(style=style, update=update, signal=signal, agenda=net.agenda(idle.to(device)))

    def choices(outputs):
        return {
            **{k: indices(v) for k, v in outputs.items()},
            "kept": torch.stack([v.softmax(-1).amax(-1) for k, v in outputs.items() if k != "agenda"])
            .amin(0)
            .ge(0.60)
            .tolist(),
        }

    return run, choices


def worlds(n=128, b=64):
    # Distractors, duplicate observations, superseded edges, aged clues and missing links.
    g = torch.Generator().manual_seed(SEED)
    rng = Random(SEED)
    s = torch.randint(32, 96, (b, n), generator=g)
    v = torch.randint(32, 96, (b, n), generator=g)
    k = torch.randint(6, (b, n), generator=g)
    age = torch.randint(33, (b, n), generator=g).float()
    impact = torch.rand(b, n, generator=g)
    valid = torch.rand(b, n, generator=g) > 0.10
    q = torch.arange(b) % 7
    for j, t in enumerate(q.tolist()):
        path = ((0, 0, 2, 1), (0, 0, 1), (0, 2), (3,), (3, 4), (3, 3, 5), (0,))[t]
        pivot, first, last = sorted(rng.sample(range(1, n - 2), 3))
        pos = (first, *rng.sample([i for i in range(n) if i not in (pivot, first, last)], len(path) - 1))
        for depth, i in enumerate(pos):
            s[j, i], v[j, i], k[j, i], valid[j, i] = depth, depth + 1, path[depth], True
            age[j, i] = 24 if j % 11 == 3 and depth == 0 else 1
        for i in (pivot, last):
            s[j, i], k[j, i], valid[j, i] = 0, path[0], True
            age[j, i] = 1
        v[j, pivot] = 1 if j % 2 else 19
        v[j, last] = 1 if j % 3 else 20
        if j % 5 == 0:
            valid[j, pos[-1]] = False
    x = signals(s, v, k, q, torch.zeros(b, dtype=torch.long), age, impact, valid)
    return x, (v[:, :, None] == v[:, None, :]).float()


def associations(net, spread):
    x, values = worlds()

    def run(device):
        inputs = Signals(*(p.to(device) for p in x))
        if spread:
            return dict(edges=net.classify(inputs, values.to(device)))
        return dict(trace=net(inputs, steps=8))

    def choices(out):
        if spread:
            score, label = out["edges"].softmax(-1).max(-1)
            action = label.masked_fill((score < 0.72) | ~x.valid, 0)
            return dict(edge=label.flatten().tolist(), effective=action.flatten().tolist())
        trace = out["trace"]
        return dict(
            cursor=indices(trace), paths=[(done, chain, p >= 0.7) for done, chain, p in unpack(trace)]
        )

    return run, choices


def streams(labels=6, b=96, steps=28):
    """Independent days, one-session repetition, disagreement, and late regime switches."""
    g = torch.Generator().manual_seed(SEED)
    j = torch.arange(b)[:, None]
    t = torch.arange(steps)[None]
    target = (j + ((j % 4 == 1) & (t >= 8)) + ((j % 4 == 2) & (t % 5 == 2))).remainder(labels)
    novel = torch.rand((b, steps), generator=g) > 0.34
    novel[:, 0] = True
    novel[j[:, 0] % 4 == 3, 1:] = False
    days = torch.randint(1, 5, (b, steps), generator=g) * novel
    days[:, 0] = 0
    days[j[:, 0] % 8 == 4] = 0
    gap = torch.randint(0, 50, (b, steps), generator=g)
    gap[:8] = 0
    return F.one_hot(target, labels).float(), days.float(), novel.float(), gap.float()


def updates(net):
    samples = [streams(n) for n in (1, 4, 11)]

    def run(device):
        out = {}
        for sample in samples:
            y, days, novel, inactive = (v.to(device) for v in sample)
            state = net.start(y[:, 0])
            rows = []
            for t in range(y.shape[1]):
                state = net.observe(state, y[:, t], days[:, t], novel[:, t])
                scores, conf = net.predict(state, inactive[:, t])
                rows.append((*state, scores, conf))
            for label, items in zip(
                ("weight", "exposure", "hidden", "prediction", "gate"),
                zip(*rows, strict=True),
                strict=True,
            ):
                out[str(y.shape[2]) + "_" + label] = torch.stack(items, 1)
        return out

    def choices(out):
        result = {}
        for label in (str(sample[0].size(2)) for sample in samples):
            weights = out[label + "_weight"]
            score = out[label + "_prediction"]
            confidence = out[label + "_gate"].sigmoid()
            emit = (confidence >= 0.8) & (score.amax(-1) > 0)
            result[label + "_argmax"] = indices(score)
            result[label + "_accepted"] = score.argmax(-1).masked_fill(~emit, -1).flatten().tolist()
            unchanged = weights[3, 1:] == weights[3, :1]
            if not unchanged.all() or not emit.any() or emit.all():
                raise ValueError("uninformative or duplicate-sensitive experience controls")
        return result

    return run, choices


def vocalization(net, labels, copying):
    # Exercise every role/style/variation, including pointer copies. All sequences
    # are autoregressive. No gold tokens are fed to the decoder.
    rows = torch.cartesian_prod(
        torch.arange(len(labels)), torch.arange(len(ROLES)), torch.arange(VARIANTS)
    )
    s, r, v = rows.unbind(1)
    words = ("泉", "长亭", "纸风车", "大理石门")
    entities = torch.cat(
        [
            entity_tensor(words[k] if copying and labels[i] != "unsure" else None)
            for i, _, k in rows.tolist()
        ]
    )
    args = (
        F.one_hot(s, len(labels)).float(),
        F.one_hot(r, len(ROLES)).float(),
        torch.zeros(len(s), len(MOODS)),
        F.one_hot(v, VARIANTS).float(),
        entities,
    )

    def run(device):
        style, role, mood, variant, entity = (x.to(device) for x in args)
        symbols = torch.cat((net.alphabet[None].expand(len(rows), -1), entity), 1)
        context = net.condition(style, role, mood, variant, (entity != 0).float())
        prev = torch.full((len(rows), 1), BOS, dtype=torch.long, device=device)
        state = None
        ended = torch.zeros_like(prev, dtype=torch.bool)
        choices = []
        scores = []
        for _ in range(78):
            logits, state = net(context, prev, state)
            live = logits[:, 0].masked_fill(ended, 0.0)
            scores.append(live)
            prev = logits[:, 0].masked_fill(symbols == 0, -10000).argmax(-1, keepdim=True)
            ended = ended | (prev == EOS)
            choices.append(symbols.gather(1, prev).masked_fill(ended, EOS))
            if bool(ended.cpu().all()):
                break
        return dict(context=context, tokens=torch.cat(choices, 1), logits=torch.stack(scores, 1))

    def choices(out):
        t = out["tokens"]
        if not (t[:, -1] == EOS).all() or (t[:, 0] == EOS).any():
            raise ValueError("incomplete utterance")
        return dict(utterance=t.tolist(), characters=t[t != EOS].tolist())

    return run, choices


def prepare(name):
    if name in ("n1_sprout", "n1_sprout_wide"):
        net = GrowthEncoder.load(name)
        trial = language(net, growth=True)
    elif name in ("n1_predicate", "n1_redirect"):
        framed = name != "n1_predicate"
        net = Framing.load(name) if framed else Preference.load(name)
        trial = language(net, framed=framed)
    elif name in ("n1_focus_dialogue", "n1_factorial"):
        framed = name == "n1_factorial"
        net = ResponseForm.load(name) if framed else FocusPolicy.load()
        trial = policy(net, framed)
    elif name in ("n1_listening", "n1_participation"):
        net = load_floor(name)
        trial = taking(net)
    elif name in ("n1_conflicts", "n1_spread"):
        spread = name == "n1_spread"
        net = Spread.load() if spread else Cursor.load(name)
        trial = associations(net, spread)
    elif name == "n1_plastic":
        net = Consolidator.load()
        trial = updates(net)
    elif name.endswith("_voice"):
        bundle = load_voice(name)
        net = bundle.voice
        trial = vocalization(net, bundle.labels, name == "n1_growth_voice")
    else:
        raise ValueError(name)
    return net, *trial


MODELS = (
    "n1_sprout",
    "n1_sprout_wide",
    "n1_predicate",
    "n1_redirect",
    "n1_listening",
    "n1_participation",
    "n1_focus_dialogue",
    "n1_factorial",
    "n1_conflicts",
    "n1_spread",
    "n1_plastic",
    "n1_growth_voice",
    "n1_preference_voice",
    "n1_orientation_voice",
    "n1_intention_voice",
)


@torch.inference_mode()
def compare(name, device):
    import neural.model as neural

    if device.type != "privateuseone":
        raise ValueError("DirectML required")
    path = ROOT / "adapters" / (name + ".pt")
    before = digest(path)
    net, run, choices = prepare(name)

    def execute(dev):
        net.to(dev)
        if any(x.device != dev for x in (*net.parameters(), *net.buffers())):
            raise RuntimeError(f"unexpected parameter or buffer device in {name}")
        result = run(dev)
        if any(x.device != dev for x in result.values()):
            raise RuntimeError(f"unexpected return device in {name}")
        return {k: x.cpu() for k, x in result.items()}

    local = execute(torch.device("cpu"))
    cfg = getattr(getattr(net, "encoder", net), "attn_config", None)
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message=".*will fall back to run on the CPU.*")
        rotate = (
            patch.object(neural, "_apply_rope", rotation(cfg.head_dim, device)) if cfg else nullcontext()
        )
        with rotate:
            remote = execute(device)
    if digest(path) != before:
        raise RuntimeError(f"weights changed during audit for {name}")
    stats = equivalent(local, remote, choices)
    if name == "n1_plastic":
        stats["control"] = dict(
            streams=96,
            steps=28,
            labels=[1, 4, 11],
            one_day_accepted=bool(local["4_gate"][4, -1].sigmoid() >= 0.8),
            repeat_accepted=bool(local["4_gate"][3, -1].sigmoid() >= 0.8),
            multi_day_accepted=bool(local["4_gate"][0, -1].sigmoid() >= 0.8),
            changed_from=int(local["4_weight"][1, 6].argmax()),
            changed_to=int(local["4_weight"][1, -1].argmax()),
        )
    return dict(sha256=before, parameters=sum(p.numel() for p in net.parameters()), **stats)


def audit(models=MODELS):
    from importlib.metadata import version

    import torch_directml as dml

    torch.set_num_threads(1)
    torch.manual_seed(SEED)
    dev = dml.device()
    result = dict(
        source=digest(Path(__file__)),
        torch=str(torch.__version__),
        directml=version("torch-directml"),
        device=dml.device_name(0).strip(chr(0)),
        backend=str(dev),
        seed=SEED,
        max_abs_limit=LIMIT,
        scope="Synthetic parity of neural forwards and recurrent state, not chat accuracy. Host builds inputs, decodes decisions and checks EOS.",
        models={},
    )
    for name in models:
        print("checking", name, flush=True)
        row = compare(name, dev)
        print(name, row["passed"], max(row["max_abs"].values()), row["decisions"], flush=True)
        result["models"][name] = row
    result["passed"] = bool(models) and all(x["passed"] for x in result["models"].values())
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--models",
        nargs="+",
        choices=MODELS,
        default=MODELS,
        help="Subsets are diagnostic and never overwrite the complete report.",
    )
    args = parser.parse_args()
    result = audit(args.models)
    if tuple(args.models) == MODELS:
        (ROOT / "results/gpu_n1_growth.json").write_text(
            json.dumps(result, indent=2) + "\n", encoding="utf8"
        )
    raise SystemExit(int(not result["passed"]))
