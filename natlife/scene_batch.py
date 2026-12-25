"""Share exact causal prefixes across supervised turns of one conversation.

Separate examples use EOS as target, but continuation context uses SEP. Never
replace that SEP, never expose a future reply, and never assign loss to an
unsupervised turn. Independent dialogues remain separate rows.
"""

from dataclasses import dataclass

import torch
from torch.nn import functional as F


@dataclass(frozen=True)
class SceneBatchRow:
    tokens: tuple
    columns: tuple
    targets: tuple
    lengths: tuple


def merge(pairs):
    """Each pair contains a complete prompt and the assistant response including EOS."""
    if not pairs or any(not p or not t for p, t in pairs):
        raise ValueError("empty scene or turn")
    turns = sorted(pairs, key=lambda x: len(x[0]))
    p, t = turns[-1]
    stream = tuple(p) + tuple(t[:-1])
    columns = []
    targets = []
    lengths = []
    for prompt, answer in turns:
        expected = tuple(prompt) + tuple(answer[:-1])
        if stream[: len(expected)] != expected or answer[-1] != t[-1]:
            raise ValueError("non-causal prefix or inconsistent EOS")
        start = len(prompt) - 1
        if columns and start <= columns[-1]:
            raise ValueError("overlapping supervision")
        columns.extend(range(start, start + len(answer)))
        targets.extend(answer)
        lengths.append(len(answer))
    return SceneBatchRow(stream, tuple(columns), tuple(targets), tuple(lengths))


def project(model, rows, pad):
    """Project only selected source positions. As in continual, requires checkpointing off."""
    if not rows or (model.training and getattr(model, "gradient_checkpointing", False)):
        raise ValueError("need a nonempty batch and no gradient checkpointing")
    device = next(model.parameters()).device
    inputs = torch.nn.utils.rnn.pad_sequence(
        [torch.tensor(r.tokens, device=device) for r in rows], batch_first=True, padding_value=pad
    )
    which = torch.tensor([i for i, r in enumerate(rows) for _ in r.columns], device=device)
    columns = torch.tensor([j for r in rows for j in r.columns], device=device)
    hook = model.lm_head.register_forward_pre_hook(lambda _, xs: (xs[0][which, columns],))
    try:
        return model(inputs, use_live_memory=False)["logits"]
    finally:
        hook.remove()


def objective(logits, rows):
    """Same per-answer weight as continual.answer_loss, including short replies."""
    y = torch.tensor([j for r in rows for j in r.targets], device=logits.device)
    lengths = [n for r in rows for n in r.lengths]
    ce = F.cross_entropy(logits, y, reduction="none")
    return torch.stack([x.mean() for x in ce.split(lengths)]).mean()


def scene_loss(model, rows, pad):
    return objective(project(model, rows, pad), rows)
