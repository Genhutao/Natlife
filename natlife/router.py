"""Small habit-route cache for Natlife's sparse experts.

A cache hit replaces "score every promoted expert" with a cached top-k expert
subset for a cue/signature. The caller (e.g. NatlifeModel) supplies a cue string
derived from personal state or the request; the cache itself is not a learned
router and never authorizes actions.

Fast-path active router cost is k rows; cache misses still use the learned
router over all promoted experts. Strict bounded worst-case selection cost
therefore still needs hierarchical/cached routing in a later stage.
"""

from __future__ import annotations

from collections import OrderedDict
from typing import Any, Sequence


class HabitRouteCache:
    def __init__(self, max_entries: int = 128) -> None:
        self.max_entries = max(1, int(max_entries))
        self._data: OrderedDict[str, tuple[int, ...]] = OrderedDict()
        self.hits = 0
        self.misses = 0

    def get(self, key: str) -> tuple[int, ...] | None:
        key = str(key)
        if key in self._data:
            self._data.move_to_end(key)
            self.hits += 1
            return self._data[key]
        self.misses += 1
        return None

    def put(self, key: str, expert_ids: Sequence[int]) -> None:
        clean = tuple(int(x) for x in expert_ids)
        if not clean:
            return
        self._data[str(key)] = clean
        self._data.move_to_end(str(key))
        while len(self._data) > self.max_entries:
            self._data.popitem(last=False)

    def clear(self) -> None:
        self._data.clear()

    def stats(self) -> dict[str, Any]:
        return {"size": len(self._data), "max_entries": self.max_entries,
                "hits": self.hits, "misses": self.misses}
