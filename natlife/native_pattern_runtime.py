"""Opt-in, isolated Adhara fast weights for accumulated observations.

Per-identity competitors can keep a long-lived tendency and a different recent
observation. Four orthogonal directions in each group of W1 neurons carry
a cue, a sum of date features, recurrent activity and elapsed time. W2 carries
a low-rank approximation of a sequence of embedding vectors. There is no
parallel text store. This is an experimental read path, not the chat default.
"""

import json
from hashlib import sha256
from math import sqrt

import torch
import torch.nn.functional as F
from torch import nn

from .native_pattern import HIDDEN, Evidence
from .native_phase import PhaseTrace
from .native_plastic import (
    BASIS,
    CHANNELS,
    GROUP,
    MARGIN,
    UNITS,
    agreement,
    pack,
    unpack,
)
from .native_trace import DIM, FIELDS, STEPS, WIDTH, WRITE_SCALE, batch
from .native_trace_fit import REPORT, STORE, digest
from .native_trace_runtime import Recall, Runtime

# Output alphabet used only to interpret the reader's learned classes.
INTENTS = ("skip", "event", "habit", "latest", "withdraw", "replace")


def date_feature(cue):
    """Reduce the correlation of dates that differ by only one digit."""
    return F.normalize(torch.sin(cue * (2.9 * sqrt(DIM))), dim=-1)


def block(index):
    return slice(GROUP * index, GROUP * (index + 1))


def verified(name, report):
    path = STORE / (name + ".pt")
    meta = json.loads((REPORT / (report + ".json")).read_text("utf8"))
    if digest(path) != meta["sha256"]:
        raise ValueError("different pattern weights")
    return torch.load(path, weights_only=True, map_location="cpu"), meta


def components(net, reader, gate):
    if not reader.isalnum() or not gate.isalnum():
        raise ValueError("invalid model tag")
    r, a = verified("pattern_" + reader, "pattern_fit_" + reader)
    g, b = verified("pattern_gate_" + gate, "pattern_gate_" + gate)
    from .day_speech import GATED, VERSION, Scoped

    if isinstance(net, Scoped):
        net = net.reader
    net.role = nn.Linear(WIDTH, len(INTENTS))
    if a.get("speech") is not None:
        if a["speech"] not in (VERSION, GATED) or r["info"].get("speech") != a["speech"]:
            raise ValueError("incompatible speech-act branch")
        net = Scoped(net, a["speech"])
    net.load_state_dict(r["state"], strict=True)
    update = Evidence()
    update.load_state_dict(g["state"], strict=True)
    ledger = set(r["ledger"])
    if sha256("".join(sorted(ledger)).encode()).hexdigest() != a["ledger"]:
        raise ValueError("inconsistent training ledger")
    info = dict(reader=a["sha256"], gate=b["sha256"], parent=a["parent"])
    return net.eval().requires_grad_(False), update.eval().requires_grad_(False), info, ledger


def load(name, reader, gate, threads):
    from .adhara_lora import fold_for_inference
    from .context_eval import AdharaClient

    if not name.isalnum() or threads < 1:
        raise ValueError("invalid model")
    path = STORE / (name + ".pt")
    train = json.loads((REPORT / ("train_" + name + ".json")).read_text("utf8"))
    if digest(path) != train["sha256"]:
        raise ValueError("changed language adapter")
    fw = AdharaClient(lora_path=str(path), threads=threads).fw
    model = fw.model
    if fw.digest_before != train["base"] or fold_for_inference(model) != train["modules"]:
        raise ValueError("different Adhara base or adapter layout")
    model.eval().requires_grad_(False)
    model.sync_live_memory_from_init()
    memory = model.blocks[-1].memory
    if memory.grown_banks or model.tok_emb.weight is not model.lm_head.weight:
        raise ValueError("requires empty banks and tied input/output weights")
    net = PhaseTrace(model.tok_emb.weight, memory.W1_init)
    net, update, info, ledger = components(net, reader, gate)
    info.update(base=fw.digest_before, adapter=train["sha256"])
    return Pattern(fw, net, update), info, ledger


class Pattern(Runtime):
    def __init__(self, fw, net, update):
        super().__init__(fw, net)
        self.gate = update

    def columns(self):
        m = self.memory
        w = (m.live_W1 - m.W1_init).T.reshape(UNITS, GROUP, DIM)
        return BASIS.T @ (w / WRITE_SCALE)

    def commit(self, idx, row, value=None):
        m = self.memory
        w = block(idx)
        if not torch.isfinite(row).all() or value is not None and not torch.isfinite(value).all():
            raise ValueError("invalid update")
        m.live_W1[:, w].copy_(m.W1_init[:, w] + WRITE_SCALE * (BASIS @ row).T)
        if value is not None:
            m.live_W2[w].copy_(m.W2_init[w] + value)

    def drop(self, idx):
        w = block(idx)
        m = self.memory
        m.live_W1[:, w].copy_(m.W1_init[:, w])
        m.live_W2[w].copy_(m.W2_init[w])

    def value(self, idx):
        m = self.memory
        w = block(idx)
        return m.live_W2[w] - m.W2_init[w]

    def scores(self, cols):
        state = cols[:, 2, :HIDDEN]
        elapsed = torch.expm1(cols[:, 3, 0].clamp(0, 20))
        return self.gate.score(state, elapsed).sigmoid()

    @torch.no_grad()
    def advance(self, days=1):
        if type(days) is not int or not 0 <= days <= 10**6:
            raise ValueError("expected days in [0,1000000]")
        if not days:
            return
        cols = self.columns()
        mask = cols[:, 0].norm(dim=1) > 0.5
        cols[:, 3, 0] = torch.log1p(torch.expm1(cols[:, 3, 0].clamp(0, 20)) + days)
        survives = self.scores(cols)[:, 2] >= 0.5
        for idx in mask.nonzero().flatten().tolist():
            if survives[idx]:
                self.commit(idx, cols[idx])
            else:
                self.drop(idx)

    def allocate(self, cols, competitors):
        vacant = (cols[:, 0].norm(dim=1) < 0.5).nonzero()
        if len(vacant):
            return int(vacant[0, 0])
        # Favor active, well-supported traces when all columns are occupied.
        p = self.scores(cols)
        priority = (p[:, 0] + p[:, 1] + p[:, 2]) / (1 + cols[:, 3, 0].clamp_min(0))
        if len(competitors) < UNITS:
            priority[competitors] = torch.inf
        return int(priority.argmin())

    @torch.no_grad()
    def observe(self, key, date, value, confidence, mode):
        cols = self.columns()
        nearby = ((cols[:, 0] @ key) >= MARGIN).nonzero().flatten().tolist()
        if mode in ("withdraw", "replace"):
            for i in nearby:
                self.drop(i)
                cols[i].zero_()
            if mode == "withdraw":
                return len(nearby)
            nearby = []
        if mode not in ("event", "replace"):
            raise ValueError("unsupported observation")
        strength = {i: agreement(self.value(i), value) for i in nearby}
        winner = max(nearby, key=strength.get, default=None)
        if winner is None or strength[winner] < 0.91:
            winner = self.allocate(cols, nearby)
            cols[winner].zero_()
            if winner not in nearby:
                nearby.append(winner)
            strength[winner] = 1.0

        cols[winner, 0] = key
        features = date_feature(date)
        sim = (cols[nearby, 1] @ features).clamp(-0.25, 1.1)
        same = key.new_tensor([strength[i] if i == winner else 0 for i in nearby])
        current = cols[nearby, 2, :HIDDEN]
        confidence = torch.full_like(same, float(confidence))
        h = self.gate.step(current, same, sim, confidence)
        cols[nearby, 2, :HIDDEN] = h
        if sim[nearby.index(winner)] < 0.5:
            cols[winner, 1] += features
        cols[winner, 3, 0] = 0
        for i in nearby:
            self.commit(i, cols[i], value if i == winner else None)
        return len(nearby)

    @torch.no_grad()
    def write(self, event):
        item = batch(self.fw.tokenizer, [event])
        out = self.net(item)
        probs = out.role[0].softmax(-1)
        mode = INTENTS[int(probs.argmax())]
        certainty = probs.max() * (1 - out.field[0, 0].softmax(-1)[0])
        if mode != "withdraw":
            certainty *= out.field[0, 1].softmax(-1)[FIELDS.index("intention")]
        changed = 0
        if mode in ("event", "replace", "withdraw") and certainty >= 0.65:
            seq = self.net.values(item, out.spans, torch.arange(STEPS)[None])[0, 0]
            value = WRITE_SCALE * pack(seq)
            changed = self.observe(*out.cue[0], value, certainty, mode)
        return dict(role=mode, confidence=round(float(certainty), 5), updated=changed)

    def match(self, key, latest):
        cols = self.columns()
        ids = ((cols[:, 0] @ key) >= MARGIN).nonzero().flatten()
        if len(ids):
            p = self.scores(cols[ids])
            confidence = p[:, int(latest)] * p[:, 2]
            supported = (confidence >= 0.5).nonzero().flatten()
            if len(supported) == 1:
                j = int(supported[0])
                return unpack(self.value(int(ids[j])) / WRITE_SCALE), float(confidence[j])
        # Empty or conflicting evidence projects a trained uncertainty state.
        return self.gate.empty, 1.0

    @torch.no_grad()
    def read(self, question):
        out = self.net(batch(self.fw.tokenizer, [question]))
        probs = out.role[0].softmax(-1)
        field = out.field[0, 0].softmax(-1)
        content, signal = self.match(out.cue[0, 0], bool(probs[3] > probs[2]))
        active = (probs[2] + probs[3]) * (1 - field[0])
        return Recall(
            content @ self.net.lift[:, :CHANNELS].T, signal, float(active), FIELDS[int(field.argmax())]
        )
