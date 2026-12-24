"""A punctuation invariant and repetition insensitive phonation readout."""

import unicodedata

from .word_phonation import Phonation

NAME = "n1_word_sound_units"


def clean(t):
    return "".join(
        c
        for c in t
        if not c.isspace() and not unicodedata.category(c).startswith("P") and c not in "~～"
    )


class Units(Phonation):
    def encode(self, strings):
        # Pool the set of observed sound units. Duration cannot change
        # the animal. Count is a separate head for explicit instructions.
        return super().encode([("".join(sorted(set(clean(s)))) or chr(0)) for s in strings])
