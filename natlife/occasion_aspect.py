"""Decode typed spans, including discontinuous actions, from the joint heads."""

import torch

from .occasion_model import ASK, DAYS, MODES, WORDS, OccasionReader, Reading, temporal_alias
from .timeline import batch_text, decode

ASPECT = "n1_occasion_aspect"


class AspectReader(OccasionReader):
    @torch.inference_mode()
    def read(self, text):
        if not isinstance(text, str) or not 0 < len(text.strip()) <= 94:
            return None
        text = temporal_alias(text)
        ids, lengths = batch_text([text])
        if int(lengths[0]) > 96:
            return None
        *labels, spans, tags = self(ids)
        cls = [y[0].softmax(-1).max(-1) for y in labels]
        mode, k, day, period, weather = [int(x.indices) for x in cls]
        if not mode:
            return None
        op = MODES[mode]
        if (op in ("query", "habit")) != (k != 0):
            return None
        confidence = min(float(x.values) for x in cls)
        starts = spans[0, ::2].log_softmax(-1)
        ends = spans[0, 1::2].log_softmax(-1)
        n = ids.size(1)
        pair = starts[:, :, None] + ends[:, None, :]
        a = torch.arange(n)
        ok = (a[:, None] <= a[None, :]) & (a[:, None].eq(0) == a[None, :].eq(0))
        joint = pair.masked_fill(~ok, -1e4).flatten(1).softmax(-1)
        prob, index = joint.max(-1)
        words = []
        regions = []
        used = set()
        token_type = tags[0].argmax(-1)
        for j, t in enumerate(index.tolist()):
            x, y = divmod(t, n)
            regions.append((x, y))
            confidence = min(confidence, float(prob[j].sqrt()))
            if x == 0:
                words.append("")
                continue
            if used.intersection(range(x, y + 1)):
                return None
            used.update(range(x, y + 1))
            loc = [
                pos
                for pos in range(x, y + 1)
                if WORDS[j] != "activity" or pos in (x, y) or int(token_type[pos]) != 0
            ]
            try:
                words.append(decode(ids[0, loc].tolist()))
            except ValueError:
                return None
        return Reading(op, ASK[k], DAYS[day], period, weather, tuple(words), confidence, tuple(regions))
