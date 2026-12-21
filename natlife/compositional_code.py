"""Use learned cross-attention to condition each program token on the original statement."""

import torch
from torch import nn
from torch.nn import functional as F

from .model import NatlifeConfig, NatlifeModel
from .program_model import CONFIG, PAD, UNK, ProgramN1


class ContextualProgram(ProgramN1):
    def __init__(self, words, config=CONFIG, hidden=192):
        super().__init__(words, config, hidden)
        d = config.d_model
        self.key = nn.Linear(d, hidden)
        self.value = nn.Linear(d, hidden)
        self.cross = nn.Linear(hidden, hidden)
        self.fuse = nn.Sequential(nn.Linear(hidden * 2, hidden), nn.SiLU(), nn.Linear(hidden, hidden))
        self.shortcut = nn.LayerNorm(hidden)
        # This head trains lexical reconstruction and is discarded for decoding.
        self.presence = nn.Linear(hidden, len(words))

    def encode(self, ids, lengths):
        info = NatlifeModel.forward(self, ids, project_logits=False)
        h = info["hidden"]
        valid = torch.arange(ids.size(1), device=ids.device)[None, :] < lengths[:, None]
        att = self.pool(h).masked_fill(~valid[:, :, None], -100).transpose(1, 2).softmax(-1)
        code = self.condition((att @ h).flatten(1))
        return (code, self.key(h), self.value(h), valid), info["aux_loss"]

    def write_tokens(self, memory, prev, state=None):
        code, *context = memory
        seq = torch.cat([self.lexemes(prev), code[:, None, :].expand(-1, prev.size(1), -1)], -1)
        h, state = self.writer(seq, state)
        return self.project_context(h, *context), state

    def project_context(self, h, key, value, valid):
        def heads(x):
            return x.reshape(x.shape[0], x.shape[1], 4, -1).transpose(1, 2)

        q, k, v = heads(self.cross(h)), heads(key), heads(value)
        if q.device.type == "privateuseone":
            scores = (q @ k.transpose(-1, -2)) / (q.size(-1) ** 0.5)
            reads = scores.masked_fill(~valid[:, None, None, :], -1000).softmax(-1) @ v
        else:
            reads = F.scaled_dot_product_attention(q, k, v, attn_mask=valid[:, None, None, :])
        facts = reads.transpose(1, 2).flatten(2)
        z = self.shortcut(h + self.fuse(torch.cat((h, facts), -1)))
        return self.project(z)

    def loss(self, ids, lengths, outputs, supervision=None):
        memory, aux = self.encode(ids, lengths)
        code, *rest = memory
        prev = outputs[:, :-1]
        mask = (prev >= 4) & (torch.rand_like(prev, dtype=torch.float) < 0.1)
        logits, _ = self.write_tokens(
            (F.dropout(code, 0.05, self.training), *rest), prev.masked_fill(mask, UNK)
        )
        target = outputs[:, 1:]
        presence = torch.zeros_like(logits[:, 0]).scatter(1, target, 1)
        lex = F.binary_cross_entropy_with_logits(
            self.presence(code), presence, pos_weight=code.new_full((1,), 3)
        )
        ce = F.cross_entropy(logits.transpose(1, 2), target, ignore_index=PAD)
        align = code.new_zeros(())
        if supervision is not None:
            head, labels = supervision
            align = F.cross_entropy(head(code), labels)
        with torch.no_grad():
            exact = ((logits.argmax(-1) == target) | (target == PAD)).all(1).sum()
        return ce + 0.12 * align + 0.5 * lex + 0.003 * aux, exact


def warm_start(base, words, model_class=ContextualProgram):
    model = model_class(words, config=base.config, hidden=base.writer.hidden_size)
    with torch.no_grad():
        source = base.state_dict()
        current = model.state_dict()
        previous = torch.tensor([words.index(w) for w in base.words])
        for key, value in source.items():
            if key in (
                "lexemes.weight",
                "project.1.weight",
                "project.1.bias",
                "presence.weight",
                "presence.bias",
            ):
                current[key].index_copy_(0, previous, value)
            elif value.shape == current[key].shape:
                current[key].copy_(value)
    model.load_state_dict(current)
    return model


def load_contextual(path):
    data = torch.load(path, weights_only=True, map_location="cpu")
    if data.get("architecture") == "duplex-v1":
        from .duplex_review import Duplex

        return Duplex.restore(data)
    cls = ContextualProgram
    if data.get("architecture") == "planning-v1":
        from .plan_program import PlanningProgram

        cls = PlanningProgram
    if data.get("architecture") == "phases-v1":
        from .phase_program import PhaseProgram

        cls = PhaseProgram
    if data.get("architecture") == "variety-v1":
        from .variety_program import VarietyProgram

        cls = VarietyProgram
    if data.get("architecture") == "linked-v1":
        from .variety_program import LinkedProgram

        cls = LinkedProgram
    model = cls(data["words"], NatlifeConfig(**data["config"]), data["hidden"])
    model.load_state_dict(data["model"])
    return model.eval()
