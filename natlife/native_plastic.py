"""Competing fast-weight columns on a disposable Adhara2 instance.

Use the learned PhaseTrace encoder as a frozen control. Only two existing
tensors change, in a fixed orthonormal basis. No text, IDs, token lists or
per-encounter Python objects survive outside the two matrices. This opt-in
read uses competition in place of the dense SiLU superposition experiment.
"""

from dataclasses import dataclass
from math import exp, log
from time import perf_counter

import torch
import torch.nn.functional as F

from .native_trace import DIM, FIELDS, ROLES, STEPS, WRITE_SCALE, batch
from .native_trace_runtime import Runtime
from .native_trace_runtime import load as load_trace

GROUP = 4
UNITS = 1024 // GROUP
CHANNELS = GROUP * DIM // STEPS
MARGIN = 0.75
FLOOR = 0.25
HALF_LIVES = (2.0, 48.0)
BASIS = (
    torch.tensor([[1, 1, 1, 1], [1, -1, 1, -1], [1, 1, -1, -1], [1, -1, -1, 1]], dtype=torch.float32)
    * 0.5
)


@dataclass
class Match:
    states: torch.Tensor
    signal: float
    read: float
    field: str
    strength: float
    consolidation: float

    @property
    def active(self):
        return self.read >= 0.5 and self.signal >= MARGIN and self.strength >= FLOOR


def retention(fast, slow):
    return fast + slow - fast * slow


def decay(fast, slow, days):
    if type(days) is not int or days < 0:
        raise ValueError("elapsed days must be a nonnegative integer")
    return (fast * exp(-days * log(2) / HALF_LIVES[0]), slow * exp(-days * log(2) / HALF_LIVES[1]))


def potentiate(fast, slow, today, confidence, overlap):
    """Spaced, consistent re-exposure strengthens a slow component.

    A conflicting, high-confidence correction replaces the answer and
    clears the older slow support. Its event still starts a new fast trace.
    A read or an immediate repetition cannot by itself build slow strength.
    """
    if overlap < 0.95:
        return confidence, 0.0
    support = min(1.0, max(0.0, (overlap - 0.95) / 0.05))
    if not today:
        slow = slow + (1 - slow) * 0.43 * confidence * support * min(1.0, retention(fast, slow))
    return max(fast, confidence), slow


def pack(values):
    if values.shape != (STEPS, DIM):
        raise ValueError("unexpected value shape")
    # All positions including EOS receive the same random subspace.
    # The last 8 scalars are padding, independent of the event length.
    z = values[:, :CHANNELS] * (DIM / CHANNELS) ** 0.5
    dense = F.pad(z.flatten(), (0, GROUP * DIM - z.numel())).view(GROUP, DIM)
    return BASIS @ dense


def unpack(weight):
    if weight.shape != (GROUP, DIM):
        raise ValueError("unexpected hidden shape")
    return (BASIS.T @ weight).flatten()[: STEPS * CHANNELS].reshape(STEPS, CHANNELS)


def agreement(left, right):
    # One changed position counts even when almost the entire value
    # is identical. Padding from soft endpoints is not a new token.
    a, b = unpack(left / WRITE_SCALE), unpack(right / WRITE_SCALE)
    active = torch.maximum(a.norm(dim=1), b.norm(dim=1)) > 0.4
    if not active.any():
        return 0.0
    return float(F.cosine_similarity(a[active], b[active], dim=1).min().clamp(-1.0, 1.0))


def interference(fast, slow, similar):
    # Competition at encoding, in addition to calendar-based forgetting.
    # Similar directions cost more; consolidation protects against erosion.
    pressure = 0.0025 * (1 + 4 * similar.clamp_min(0).square())
    return fast * torch.exp(-pressure), slow * torch.exp(-0.06 * pressure)


class Plastic(Runtime):
    def columns(self):
        m = self.memory
        # Four hidden neurons share a cue. The first orthogonal direction
        # represents its address. The others carry transient, slow and
        # same-day activity as projections on a fixed, content-free vector.
        w = (m.live_W1 - m.W1_init).T.reshape(UNITS, GROUP, DIM) / WRITE_SCALE
        key = BASIS[0] @ w
        state = (w @ self.net.markers[0]) @ BASIS[1:].T
        fast, slow, fresh = state.clamp(0.0, 1.5).unbind(-1)
        slow = slow.clamp_max(1.0)
        return key, fast, slow, fresh

    def install(self, idx, key, fast, slow, fresh):
        m = self.memory
        state = key.new_tensor([fast, slow, fresh])[:, None] * self.net.markers[:1]
        weights = BASIS @ torch.cat([key[None, :], state])
        w = slice(idx * GROUP, (idx + 1) * GROUP)
        m.live_W1[:, w].copy_(m.W1_init[:, w] + WRITE_SCALE * weights.T)

    @torch.no_grad()
    def advance(self, days=1):
        """A clock pulse changes weights only. Erase unsupported directions."""
        key, fast, slow, fresh = self.columns()
        fast, slow = decay(fast, slow, days)
        if days == 0:
            return
        self.refresh(key, fast, slow, torch.zeros_like(fresh))

    def refresh(self, key, fast, slow, fresh):
        valid = retention(fast, slow) >= FLOOR
        state = torch.stack((fast, slow, fresh), 1)
        data = torch.cat((key[:, None], state[:, :, None] * self.net.markers[:1]), 1)
        offset = (BASIS @ data) * valid[:, None, None]
        m = self.memory
        m.live_W1.copy_(m.W1_init + WRITE_SCALE * offset.flatten(0, 1).T)
        mask = valid.repeat_interleave(GROUP)[:, None]
        m.live_W2.copy_(torch.where(mask, m.live_W2, m.W2_init))

    def evaluate(self, cue):
        key, fast, slow, fresh = self.columns()
        strength = retention(fast, slow)
        similarities = (key @ cue) / key.norm(dim=-1).clamp_min(0.1)
        scores = similarities.masked_fill(strength < FLOOR, -1.0)
        best, idx = scores.max(0)
        return float(best), int(idx), strength, fast, slow, fresh, key, similarities

    @torch.no_grad()
    def write(self, event):
        start = perf_counter()
        item = batch(self.fw.tokenizer, [event])
        out = self.net(item)
        prob = out.role[0].softmax(-1)
        field = out.field[0].softmax(-1)
        slots = [i for i, p in enumerate(field) if p.argmax() != 0] if prob[2] >= 0.5 else []
        updates = []
        m = self.memory
        if slots:
            values = self.net.values(item, out.spans, torch.arange(STEPS)[None])[0]
            for i in slots:
                cue = out.cue[0, i]
                conf = float(prob[2] * (1 - field[i, 0]))
                score, idx, mass, fast, slow, fresh, key, similarities = self.evaluate(cue)
                same = score >= MARGIN
                if not same:
                    idx = int((fast + 1.8 * slow).argmin())
                area = slice(idx * GROUP, (idx + 1) * GROUP)
                weight = m.live_W2[area] - m.W2_init[area]
                new = WRITE_SCALE * pack(values[i])
                if not torch.isfinite(new).all() or not torch.isfinite(cue).all():
                    raise ValueError("nonfinite change")
                overlap = agreement(new, weight) if same else 0.0
                f, s = potentiate(
                    float(fast[idx]), float(slow[idx]), bool(fresh[idx] > 0.5), conf, overlap
                )
                if f < FLOOR:
                    continue
                # A contradiction is salient but has no earned slow support.
                # Never consolidate the old content under the new value.
                changed = same and overlap < 0.95
                if changed:
                    f *= 1.45
                if not same or changed:
                    other, older = interference(fast, slow, similarities)
                    self.refresh(key, other, older, fresh)
                self.install(idx, cue, f, s, 1.0)
                m.live_W2[area].copy_(m.W2_init[area] + new)
                updates.append(
                    dict(
                        field=FIELDS[int(field[i].argmax())],
                        reused=same,
                        conflict=changed,
                        similarity=round(score, 5),
                        agreement=round(overlap, 5),
                        fast=round(f, 5),
                        slow=round(s, 5),
                        change=round(float((new - weight).norm()), 7),
                    )
                )
        # The update receipt counts accepted slot presentations. Identical
        # same-day presentations can have zero weight drift.
        return dict(
            role=ROLES[int(prob.argmax())],
            confidence=round(float(prob[2]), 5),
            fields=[x["field"] for x in updates],
            update=sum(x["change"] for x in updates),
            writes=updates,
            ms=round(1000 * (perf_counter() - start), 3),
        )

    @torch.no_grad()
    def read(self, question):
        net, m = self.net, self.memory
        item = batch(self.fw.tokenizer, [question])
        out = net(item)
        best, idx, mass, _, slow, _, _, _ = self.evaluate(out.cue[0, 0])
        w = slice(idx * GROUP, (idx + 1) * GROUP)
        if best >= MARGIN:
            content = unpack((m.live_W2[w] - m.W2_init[w]) / WRITE_SCALE)
            states = content @ net.lift[:, :CHANNELS].T
        else:
            states = net.lift.new_zeros((STEPS, net.lift.size(0)))
        return Match(
            states,
            best,
            float(out.role[0].softmax(-1)[1]),
            FIELDS[int(out.field[0, 0].argmax())],
            float(mass[idx]) if best >= MARGIN else 0.0,
            float(slow[idx]) if best >= MARGIN else 0.0,
        )


def load(tag="v5"):
    rt, info, ledger = load_trace(tag)
    return Plastic(rt.fw, rt.net), info, ledger
