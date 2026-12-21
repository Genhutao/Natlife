"""Rank free programs by a calibrated combination of independent evidence.

Only local syntax statistics and network weights are needed at inference.
Calibration uses a fraction of the structural holdout of the verified
training stream, with a separate final internal partition. It never reads a
challenge question, a reference answer, an input vector or execution feedback.
"""

import json
import time
from random import Random

import torch
from torch.nn import functional as F

from .concept_train import ROOT
from .construct_projection import Projection
from .continual import digest
from .induction_codec import ARGS, ITEM_BITS, Codec, pack, pad, signature
from .induction_interface import InputRoles
from .induction_model import Induction
from .program_model import PAD

FEATURES = (
    "mean_likelihood",
    "sum_sqrt_likelihood",
    "worst_prediction",
    "signature",
    "mentions",
    "roles",
    "role_context",
    "result",
    "presence",
    "structural",
    "stability",
)


def checkpoint(stem):
    if not stem.isidentifier():
        raise ValueError("invalid stem")
    result = json.loads((ROOT / "results" / ("induction_" + stem + ".json")).read_text(encoding="utf8"))
    path = ROOT / "adapters" / ("induction_" + stem + ".pt")
    if digest(path) != result["sha256"]:
        raise ValueError("weight digest mismatch")
    return torch.load(path, map_location="cpu", weights_only=True), result


def read_writer(stem):
    state, report = checkpoint(stem)
    if state["architecture"] != "induction-1" or any(
        digest(ROOT / f) != h for f, h in report["source"].items()
    ):
        raise ValueError("unsupported writer")
    codec = Codec(**state["codec"])
    net = Induction(len(codec.inputs) + 2, len(codec.words))
    net.load_state_dict(state["model"])
    net.eval()
    return net, codec, report


def interface(writer_stats):
    state, meta = checkpoint("interface")
    if meta["training"] != writer_stats["training"] or meta["source"] != digest(
        ROOT / "induction_interface.py"
    ):
        raise ValueError("different training population")
    network = InputRoles()
    network.load_state_dict(state)
    return network.eval(), meta


def meter(net, codec, memory, sources):
    rows = [codec.program(source) for source in sources]
    likelihood = []
    prior = []
    for code in pad(rows).split(12):
        x = tuple(a.expand(len(code), *a.shape[1:]) for a in memory)
        target = code[:, 1:]
        valid = target.ne(PAD)
        n = valid.sum(1)
        logits = net.write_tokens(x, code[:, :-1])[0].log_softmax(-1)
        lp = logits.gather(-1, target.unsqueeze(-1)).squeeze(-1)
        lp.masked_fill_(~valid, 0)
        total = lp.sum(1)
        likelihood.append(torch.stack((total / n, total / n.sqrt(), lp.min(1).values), 1))
        topics = torch.zeros_like(x[4]).scatter_(1, target, 1.0)
        prior.append(
            (F.logsigmoid(x[4][:, 4:]) * topics[:, 4:]).sum(1) / topics[:, 4:].sum(1).clamp_min(1)
        )
    return torch.cat(likelihood), torch.cat(prior)


def shape_fit(predicted, truth):
    # Score only positive behaviour and disagreements on active attributes.
    yes = F.logsigmoid(predicted)
    no = F.logsigmoid(-predicted)
    support = (yes * truth).sum(1) / truth.sum(1).clamp_min(1)
    conflict = (no * (1 - truth)).sum(1) / (1 - truth).sum(1).clamp_min(1)
    return support + conflict


class Rater:
    def __init__(self, net, codec, pointer, projection, weights=None):
        self.net = net
        self.codec = codec
        self.pointer = pointer
        self.projection = projection
        self.weights = weights

    def read(self, texts):
        memory = self.net.read(*pack([self.codec.question(q) for q in texts]))
        seen = self.pointer.infer(texts)
        proj = self.projection.encode(texts)
        return memory, seen, proj

    def features(self, prepared, i, programs):
        full, (counts, roles, names), projection = prepared
        memory = tuple(x[i : i + 1] for x in full)
        size = len(programs)
        head, role = memory[-2:]
        args, bits = zip(*(signature(p) for p in programs), strict=True)
        address = torch.tensor(args) - 1
        features = torch.tensor(bits, dtype=torch.float)
        arity = head.log_softmax(1)[0, address]
        mentions = counts[i].log_softmax(-1)[address]
        mid = ARGS * ITEM_BITS
        confidence = shape_fit(role[:, :mid], features[:, :mid])
        independent = shape_fit(roles[i : i + 1, :mid], features[:, :mid])
        output = shape_fit((role[:, mid:] + roles[i : i + 1, mid:]) * 0.5, features[:, mid:])
        quality, presence = meter(self.net, self.codec, memory, programs)
        latent = self.projection.compare(projection[i : i + 1], programs)[0]
        # Disagreement across highly confident arity heads is uncertain.
        stable = torch.minimum(arity, mentions)
        x = torch.cat(
            (
                quality,
                torch.stack(
                    (arity, mentions, confidence, independent, output, presence, latent, stable), 1
                ),
            ),
            1,
        )
        if x.size() != (size, len(FEATURES)) or not x.isfinite().all():
            raise ValueError("invalid evidence")
        return x

    def score(self, prepared, i, programs):
        if self.weights is None:
            raise RuntimeError("uncalibrated")
        x = self.features(prepared, i, programs)
        return x @ self.weights


def fit(weights_data):
    # Learn nonnegative contributions, using one source program as the
    # unit of calibration. The queried program is always index zero.
    scale = weights_data.flatten(0, 1).std(0).clamp_min(0.05)
    scaled = weights_data / scale
    w = torch.nn.Parameter(torch.zeros(scaled.size(-1)))
    truth = torch.zeros(len(scaled), dtype=torch.long)
    optimizer = torch.optim.Adam([w], lr=0.07)
    for _ in range(600):
        coefficient = F.softplus(w)
        loss = F.cross_entropy(scaled @ coefficient, truth) + 0.0015 * coefficient.square().mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    return F.softplus(w.detach()) / scale


def evaluate(x, coeff):
    scores = x @ coeff
    return dict(
        queries=len(scores),
        choices=scores.size(1),
        correct=int(scores.argmax(1).eq(0).sum()),
        accuracy=float(scores.argmax(1).eq(0).float().mean()),
        nll=float(-scores.log_softmax(-1)[:, 0].mean()),
        projection=int(x[:, :, FEATURES.index("structural")].argmax(1).eq(0).sum()),
        writer=int(x[:, :, 0].argmax(1).eq(0).sum()),
    )


@torch.no_grad()
def observations(rater, held):
    rng = Random(6349)
    texts = [q for p in held for q in rng.sample(p.statements, min(2, len(p.statements)))]
    ids = [i for i, p in enumerate(held) for _ in range(min(2, len(p.statements)))]
    prepared = rater.read(texts)
    original = [p.form for p in held]
    relative = rater.projection.compare(prepared[-1], original)
    samples = []
    for i, target in enumerate(ids):
        neighbors = relative[i].argsort(descending=True).tolist()
        # Choose similar problems instead of easy unrelated negatives.
        indices = [target] + [n for n in neighbors if n != target][:9]
        samples.append(rater.features(prepared, i, [original[j] for j in indices]))
    return torch.stack(samples)


def train(stem="writer"):
    from .construct_projection import fit as train_projection
    from .induction_train import corpus
    from .program_provenance import fingerprint

    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    clock = time.monotonic()
    net, codec, meta = read_writer(stem)
    pointer, role_stats = interface(meta)
    training, held = corpus()
    corpus_digest = fingerprint(
        json.dumps([(p.source, p.statements) for p in training], ensure_ascii=False)
    )
    if corpus_digest != meta["training"]:
        raise ValueError("unexpected training stream")
    projection = train_projection([(q, p.form) for p in training for q in p.statements])
    rater = Rater(net, codec, pointer, projection)
    calibration = [p for p in held if int(p.label, 16) // 10 % 4]
    verification = [p for p in held if not int(p.label, 16) // 10 % 4]
    if {p.label for p in calibration} & {p.label for p in verification}:
        raise ValueError("calibration leak")
    print("calibration", len(calibration), "validation", len(verification), flush=True)
    x = observations(rater, calibration)
    coeff = fit(x)
    y = observations(rater, verification)
    stats = dict(
        parent=meta["sha256"],
        roles=role_stats["sha256"],
        training=corpus_digest,
        projection_weights=projection.weight.numel(),
        weights=dict(zip(FEATURES, coeff.tolist(), strict=True)),
        source={s: digest(ROOT / s) for s in ("induction_rank.py", "construct_projection.py")},
        calibrated_programs=len(calibration),
        verification_programs=len(verification),
        fit=evaluate(x, coeff),
        audit=evaluate(y, coeff),
    )
    dest = ROOT / "adapters/induction_rater.pt"
    tmp = dest.with_suffix(".pending")
    torch.save(dict(coeff=coeff, projection=vars(projection)), tmp)
    tmp.replace(dest)
    stats.update(sha256=digest(dest), elapsed=round(time.monotonic() - clock, 1))
    (ROOT / "results/induction_rater.json").write_text(
        json.dumps(stats, indent=2) + "\n", encoding="utf8"
    )
    print(stats["weights"], stats["fit"], stats["audit"], flush=True)


def load_rater(stem="writer"):
    net, codec, meta = read_writer(stem)
    pointer, role_stats = interface(meta)
    state, stats = checkpoint("rater")
    if (
        meta["sha256"] != stats["parent"]
        or role_stats["sha256"] != stats["roles"]
        or any(digest(ROOT / f) != h for f, h in stats["source"].items())
    ):
        raise ValueError("rater mismatch")
    projection = Projection(**state["projection"])
    return Rater(net, codec, pointer, projection, state["coeff"]), stats


if __name__ == "__main__":
    train()
