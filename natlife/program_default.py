"""Read evidence for an optional scoring operation separately from routing constraints."""

import re

import torch

from .program_semantic import Reader, encode


class OptionalOperation:
    def __init__(self, model, parent):
        self.parent = parent
        self.terms = model["terms"]
        self.reader = Reader(len(self.terms) + 1, model["widths"])
        self.reader.load_state_dict(model["reader"])
        self.reader.eval()

    @torch.inference_mode()
    def evidence(self, text):
        clauses = [s.strip() for s in re.split(r"[。；！？;\n]+", text) if s.strip()] or [""]
        words = torch.nn.utils.rnn.pad_sequence(
            [torch.tensor(encode(s, self.terms)) for s in clauses], batch_first=True
        )
        heads = self.reader(words)
        score = heads[-1]
        diff = score[:, :-1] - score[:, -1:]
        values, labels = diff.max(dim=1)
        row = int(values.argmax())
        if float(values[row]) <= 0:
            return None, None, text
        # A clause may express another constraint too. Only omit a span from
        # the old reader if none of the other heads found relevant information.
        mixed = any(int(z[row].argmax()) != z.shape[1] - 1 for z in heads[:-1])
        context = text if mixed else "。".join(c for i, c in enumerate(clauses) if i != row)
        return int(labels[row]), row, context

    @torch.inference_mode()
    def generate(self, text, branch="full"):
        if branch == "prior":
            src, fields, focus, site = self.parent.generate(text)
            return src, fields, focus[-1], site
        if branch == "base":
            src, fields = self.parent.base.generate(text)
            return src, [*fields, 0], None, -1
        if branch not in ("full", "keep", "local"):
            raise ValueError(branch)
        mode, pos, remaining = self.evidence(text)
        if branch == "local":
            fields, _ = self.parent.interpret(remaining)
            fields = fields[:5]
            src = self.parent.base.decode(fields)
        else:
            src, fields = self.parent.base.generate(text if branch == "keep" else remaining)
        if mode is None or mode == 0:
            return src, [*fields, 0], pos, -1
        src, site = self.parent.compose(src, mode)
        return src, [*fields, mode], pos, site
