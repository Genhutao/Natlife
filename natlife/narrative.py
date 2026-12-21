"""Condition an autonomous narrative on its source and prior deliveries."""

from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from .afterthought import ACTIONS, Decision
from .dialogue_state import MOODS, ROLES
from .dialogue_voice import VARIANTS, DialogueVoice
from .neural_dialogue import restore

MOVES = ("proposal", "quiet", "consider", "wonder", "ending")


class NextPart(nn.Module):
    """Plan until a learned conclusion or interruption, sharing one state per active focus."""

    def __init__(self, cues, width=48):
        super().__init__()
        self.cues = cues
        self.input = nn.Linear(len(cues) + len(ACTIONS) + len(MOODS) + 4, width)
        self.recurrent = nn.GRU(width, width, batch_first=True)
        self.outputs = nn.Linear(width, len(MOVES))

    def forward(self, x, state=None):
        x = self.input(x)
        if x.device.type == "privateuseone":
            g = self.recurrent
            h = x.new_zeros((x.size(0), g.hidden_size)) if state is None else state[0]
            seq = []
            for value in F.linear(x, g.weight_ih_l0, g.bias_ih_l0).unbind(1):
                ir, iz, inv = value.chunk(3, -1)
                hr, hz, hn = F.linear(h, g.weight_hh_l0, g.bias_hh_l0).chunk(3, -1)
                z = (iz + hz).sigmoid()
                new = (inv + (ir + hr).sigmoid() * hn).tanh()
                h = new + z * (h - new)
                seq.append(h)
            y, state = torch.stack(seq, 1), h[None]
        else:
            y, state = self.recurrent(x, state)
        return self.outputs(y), state


def code(cues, cue, proposal, mood, available, spoken, short, confidence):
    def one(label, vocab):
        x = [0.0] * len(vocab)
        x[vocab.index(label)] = 1.0
        return x

    return (
        one(cue, cues)
        + one(proposal, ACTIONS)
        + one(mood, MOODS)
        + [float(available), float(spoken), float(short), float(confidence)]
    )


@dataclass
class Narrative:
    sequence: NextPart
    voice: DialogueVoice
    labels: tuple[str, ...]

    @classmethod
    def load(cls, cues):
        data = restore("n1_narrative")
        a = restore("n1_shared_voice")
        if (
            data["cues"] != cues
            or data["actions"] != ACTIONS
            or data["moves"] != MOVES
            or a["roles"] != ROLES
            or not {"story", "wonder", "ending"}.issubset(a["scenes"])
        ):
            raise ValueError("unexpected narrative checkpoint")
        model = NextPart(cues)
        model.load_state_dict(data["model"])
        voice = DialogueVoice(a["alphabet"], a["width"], styles=a["scenes"])
        voice.load_state_dict(a["model"])
        return cls(model.eval(), voice.eval(), a["scenes"])

    def realize(self, style, entity, role, variant):
        def one(k, n):
            return F.one_hot(torch.tensor([k]), n).float()

        return self.voice.generate(
            one(self.labels.index(style), len(self.labels)),
            one(ROLES.index(role), len(ROLES)),
            torch.zeros(1, len(MOODS)),
            one(variant, VARIANTS),
            entity,
            limit=78,
        )[0]

    @torch.inference_mode()
    def choose(self, focus, mood, decision, evidence):
        anchor = evidence.get("story")
        available = anchor is not None and anchor[1] == focus.turn
        observation = code(
            self.sequence.cues,
            focus.cue,
            decision.action,
            mood,
            available,
            focus.sent,
            focus.terse,
            decision.probability,
        )
        logits, state = self.sequence(torch.tensor([[observation]]), focus.state)
        prob, index = logits[0, 0].softmax(-1).max(0)
        move = MOVES[int(index)]
        if move == "proposal":
            return decision, state
        if move in ("wonder", "ending"):
            if not available:
                return Decision("quiet", float(prob)), state
            word, turn = anchor
            return Decision("story", float(prob), word, turn, move, narrative_step=True), state
        return Decision(move, float(prob)), state
