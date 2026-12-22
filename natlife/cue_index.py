"""An immutable inverted index shared by all reads of the same memory revision."""

from dataclasses import dataclass
from types import MappingProxyType


def collect(rows):
    table = {}
    for key, row in rows:
        table.setdefault(key, []).append(row)
    return MappingProxyType({k: tuple(v) for k, v in table.items()})


@dataclass(frozen=True)
class CueIndex:
    archived: object
    live: object
    durable: object

    @classmethod
    def make(cls, state):
        return cls(
            collect((r.key, r) for r in state.archive),
            collect((k, (i, v)) for i, (k, v) in enumerate(state.recent) if state.episodic is not None),
            collect((r.key, r) for r in state.bindings),
        )

    def expand(self, key, *, archive=True):
        for _, word in self.live.get(key, ()):
            yield word
        if archive:
            for row in self.archived.get(key, ()):
                yield row.value
