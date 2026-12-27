"""Factor two related operations without duplicating the frozen embedding table."""

import torch
from torch import nn

from .listening import Listener
from .listening_edits import NAME, load as load_single

DUAL = "n1_listen_branched"
OBSERVE = NAME + "b1"
REVISIT = NAME + "b2"


class Branched(nn.Module):
    """The second path is invoked only for an already answered, live episode."""

    def __init__(self, observe, revisit):
        super().__init__()
        if not torch.equal(observe.words.weight, revisit.words.weight):
            raise ValueError("incompatible frozen vocabulary")
        self.observe = observe
        self.revisit = revisit
        self.revisit.words = self.observe.words

    def read(self, texts):
        return self.observe.read(texts)

    def joint(self, ids, numeric):
        return self.observe.joint(ids, numeric)

    def suggest(self, conversation, text):
        return self.observe.suggest(conversation, text)

    def edits(self, texts, events):
        return self.revisit.edits(texts, events)


def load(tag):
    if tag != DUAL:
        return load_single(tag)
    main, check = load_single(OBSERVE), load_single(REVISIT)
    reader = Branched(main.reader, check.reader).eval()
    return Listener(reader, main.link, main.voice)
