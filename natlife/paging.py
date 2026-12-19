"""Expert hot-set pager prototype (A2 on-demand loading mechanism).

This manages a bounded LRU hot set over expert state dicts with optional disk
cold storage. It is a mechanism/accounting prototype for on-demand expert
loading; real device offload/quantization and measured memory savings remain a
resource-gated step (R3). Expert compute modules still live in the FFN in this
prototype; the pager verifies which experts are hot before they are computed.
"""

from __future__ import annotations

from collections import OrderedDict
from pathlib import Path
from typing import Any, Iterable

import torch


class ExpertPager:
    def __init__(self, *, max_hot: int = 2, cold_dir: str | Path | None = None) -> None:
        if max_hot < 1:
            raise ValueError("max_hot must be >= 1")
        self.max_hot = int(max_hot)
        self.cold_dir = Path(cold_dir) if cold_dir is not None else None
        if self.cold_dir is not None:
            self.cold_dir.mkdir(parents=True, exist_ok=True)
        self._cold: dict[int, dict[str, torch.Tensor]] = {}
        self._hot: OrderedDict[int, dict[str, torch.Tensor]] = OrderedDict()
        self.loads = 0
        self.hits = 0
        self.evictions = 0
        self.disk_loads = 0

    def _path(self, expert_id: int) -> Path:
        assert self.cold_dir is not None
        return self.cold_dir / f"expert_{int(expert_id)}.pt"

    def register(self, expert_id: int, state_dict: dict[str, torch.Tensor]) -> None:
        clone = {k: v.detach().cpu().clone() for k, v in state_dict.items()}
        self._cold[int(expert_id)] = clone
        if self.cold_dir is not None:
            torch.save(clone, self._path(expert_id))

    def _load(self, expert_id: int) -> dict[str, torch.Tensor]:
        if expert_id in self._cold:
            return self._cold[expert_id]
        if self.cold_dir is not None and self._path(expert_id).is_file():
            data = torch.load(self._path(expert_id), map_location="cpu", weights_only=True)
            self._cold[expert_id] = data
            self.disk_loads += 1
            return data
        raise KeyError(f"expert {expert_id} not registered in pager")

    def ensure_hot(self, expert_ids: Iterable[int]) -> dict[str, Any]:
        ids = [int(x) for x in expert_ids]
        loaded, evicted = [], []
        for eid in ids:
            if eid in self._hot:
                self._hot.move_to_end(eid)
                self.hits += 1
                continue
            state = self._load(eid)
            self._hot[eid] = state
            self.loads += 1
            loaded.append(eid)
        # Bound the hot set by LRU; the most recently requested experts survive.
        while len(self._hot) > self.max_hot:
            old, _ = self._hot.popitem(last=False)
            evicted.append(old)
            self.evictions += 1
        return {"loaded": loaded, "evicted": evicted, "hot": list(self._hot.keys())}

    def get(self, expert_id: int) -> dict[str, torch.Tensor]:
        eid = int(expert_id)
        if eid not in self._hot:
            raise KeyError(f"expert {eid} is not hot; call ensure_hot first")
        self._hot.move_to_end(eid)
        return self._hot[eid]

    @property
    def hot_ids(self) -> list[int]:
        return list(self._hot.keys())

    @property
    def cold_ids(self) -> list[int]:
        return sorted(self._cold.keys())

    def stats(self) -> dict[str, Any]:
        return {"max_hot": self.max_hot, "hot_ids": self.hot_ids, "cold_count": len(self._cold),
                "loads": self.loads, "hits": self.hits, "evictions": self.evictions,
                "disk_loads": self.disk_loads}
