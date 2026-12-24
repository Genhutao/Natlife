"""Store a compact prediction of recalled content in the address weights.

The fast, consolidated and within-day marks use one direction each.
Their orthogonal complements can bind the address to the particular
content observed at write time. A query cannot manufacture that binding.
"""

import torch

from .native_metric import Learned
from .native_plastic import BASIS, FLOOR, GROUP, MARGIN, UNITS, retention
from .native_trace import DIM, WRITE_SCALE

WIDTH = 24
GAIN = 1.0
MATCH = 0.997


def predict(key_rows, markers):
    # The three address state rows have a single scalar on markers[0].
    return ((BASIS[1:] @ key_rows) @ markers[1:9].T).reshape(-1, WIDTH) / GAIN


def lift(model, markers):
    return GAIN * (BASIS[1:].T @ (model.reshape(-1, 3, 8) @ markers[1:9]))


def observed(value_rows, markers):
    return (value_rows @ markers[1:7].T).reshape(-1, WIDTH)


def coherence(expected, actual):
    # A symmetric agreement on direction and magnitude. An absent signal
    # contributes zero even when both values are missing.
    return (
        2
        * (expected * actual).sum(1)
        / (expected.square().sum(1) + actual.square().sum(1)).clamp_min(1e-10)
    )


class Coupled(Learned):
    def __init__(self, reader):
        super().__init__(reader, reader.metric)
        self._installed = None

    def keys(self):
        m = self.memory
        return ((m.live_W1 - m.W1_init).T / WRITE_SCALE).reshape(UNITS, GROUP, DIM)

    def values(self):
        m = self.memory
        return ((m.live_W2 - m.W2_init) / WRITE_SCALE).reshape(UNITS, GROUP, DIM)

    def support(self):
        h = self.net.markers
        return coherence(predict(self.keys(), h), observed(self.values(), h))

    def refresh(self, key, fast, slow, fresh):
        saved = predict(self.keys(), self.net.markers)
        super().refresh(key, fast, slow, fresh)
        # Preserve the old expectation exactly in its own subspace. In
        # particular, aging damaged contents does not legitimize them.
        alive = (retention(fast, slow) >= FLOOR).unsqueeze(-1)
        extra = lift(saved * alive, self.net.markers).flatten(0, 1)
        self.memory.live_W1.add_(WRITE_SCALE * extra.T)

    def install(self, idx, key, fast, slow, fresh):
        if self._installed is None:
            raise RuntimeError("install outside write")
        super().install(idx, key, fast, slow, fresh)
        self._installed.add(idx)

    @torch.no_grad()
    def write(self, event):
        if self._installed is not None:
            raise RuntimeError("overlapping writes")
        self._installed = set()
        try:
            out = super().write(event)
            if self._installed:
                # Only committed rows acquire new traces. No state is
                # retained outside the two native matrices after return.
                h = self.net.markers
                ids = sorted(self._installed)
                prediction = observed(self.values()[ids], h)
                residual = lift(prediction, h)
                for i, v in zip(ids, residual, strict=True):
                    self.memory.live_W1[:, i * GROUP : (i + 1) * GROUP].add_(WRITE_SCALE * v.T)
            return out
        finally:
            self._installed = None

    def evaluate(self, cue):
        q, idx, strength, fast, slow, fresh, key, similarities = super().evaluate(cue)
        if q < 0:
            return q, idx, strength, fast, slow, fresh, key, similarities
        # On a failed check the same cue must not search successively
        # weaker neighbours in this parse until it can make a claim.
        agree = self.support()[idx]
        if not bool(agree >= MATCH):
            if self._installed is not None and q >= MARGIN:
                # A subsequent explicit statement may repair this address,
                # but inconsistent content must not inherit consolidation.
                # Do not touch the live parameters until the write commits.
                for values in (fast, slow, fresh):
                    values[idx] = 0.0
                return q, idx, strength, fast, slow, fresh, key, similarities
            return -1.0, idx, strength, fast, slow, fresh, key, similarities
        return q, idx, strength, fast, slow, fresh, key, similarities
