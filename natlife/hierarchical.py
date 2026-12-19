"""Natlife hierarchical grouped router: bounded miss-path selection within capacity.

The flat router reads one row per promoted expert, so miss-path selection cost
grows with capacity. This module adds a two-level grouped router:

- experts are assigned round-robin to a fixed number of groups (`G`), each with
  fixed `S` slots (capacity = G*S);
- a group router scores the active groups (G rows), selects top_groups;
- a member router scores only the promoted experts in the selected groups
  (at most top_groups*S rows), then selects top-k per token;
- miss-path router rows read <= G + top_groups*S, independent of total promoted
  experts within the configured capacity.

Capacity is explicit: once G*S slots are filled, adding experts raises an error
(or requires a new level). Real on-device expert paging is a later step; this
module only bounds routing cost.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from .paging import ExpertPager
from .sparse_core import Expert


@dataclass(frozen=True)
class NatlifeHierarchicalSparseConfig:
    d_model: int = 64
    expert_hidden: int = 96
    shared_hidden: int = 64
    top_k: int = 2
    num_experts: int = 8
    num_groups: int = 4
    group_size: int = 4
    top_groups: int = 1
    router_aux_weight: float = 0.01
    new_expert_router_std: float = 0.02


class NatlifeHierarchicalSparseFFN(nn.Module):
    def __init__(self, config: NatlifeHierarchicalSparseConfig | None = None, *,
                 pager: ExpertPager | None = None) -> None:
        super().__init__()
        self.config = config or NatlifeHierarchicalSparseConfig()
        self.pager = pager
        c = self.config
        if c.num_groups < 1 or c.group_size < 1 or c.top_groups < 1:
            raise ValueError("num_groups/group_size/top_groups must be >= 1")
        if c.top_groups > c.num_groups:
            raise ValueError("top_groups cannot exceed num_groups")
        if c.top_k < 1 or c.top_k > c.top_groups * c.group_size:
            raise ValueError("top_k must be in [1, top_groups*group_size]")
        if c.num_experts < 1 or c.num_experts > c.num_groups * c.group_size:
            raise ValueError("num_experts must be in [1, num_groups*group_size]")
        self.capacity = c.num_groups * c.group_size
        self.shared = Expert(c.d_model, c.shared_hidden)
        self.experts = nn.ModuleList(
            [Expert(c.d_model, c.expert_hidden) for _ in range(c.num_experts)]
        )
        self.group_w = nn.Parameter(torch.randn(c.num_groups, c.d_model) * 0.02)
        self.group_b = nn.Parameter(torch.zeros(c.num_groups))
        # Router rows are preallocated for the configured capacity; only selected
        # rows are read on the miss path (and only hinted rows on a habit hit).
        self.member_w = nn.Parameter(torch.randn(self.capacity, c.d_model) * 0.02)
        self.member_b = nn.Parameter(torch.zeros(self.capacity))
        self.register_buffer("promoted_mask", torch.ones(c.num_experts, dtype=torch.bool))
        self.last_top_idx: torch.Tensor | None = None
        self.last_gates: torch.Tensor | None = None
        self.last_active_experts: list[int] = []
        self.last_aux_loss: torch.Tensor | None = None
        self.last_route_source: str = "none"
        self.last_router_rows_read: int = 0
        self.last_selected_groups: list[int] = []
        self.last_candidates: list[int] = []
        self.last_pager: dict[str, Any] | None = None
        if self.pager is not None:
            for i, expert in enumerate(self.experts):
                self.pager.register(i, expert.state_dict())

    # -- capacity / mapping -------------------------------------------------

    @property
    def num_experts(self) -> int:
        return len(self.experts)

    @property
    def num_promoted(self) -> int:
        return int(self.promoted_mask.sum().item())

    @property
    def k_bound(self) -> int:
        return min(self.config.top_k, self.config.top_groups * self.config.group_size)

    def group_of(self, expert_id: int) -> int:
        return expert_id % self.config.num_groups

    def slot_of(self, expert_id: int) -> int:
        return expert_id // self.config.num_groups

    def _module_params(self, module: nn.Module) -> int:
        return sum(p.numel() for p in module.parameters())

    def expert_parameter_count(self) -> int:
        return self._module_params(self.experts[0])

    def shared_parameter_count(self) -> int:
        return self._module_params(self.shared)

    def total_router_parameter_count(self) -> int:
        return (self.config.num_groups + self.capacity) * (self.config.d_model + 1)

    def active_router_parameter_count(self) -> int:
        # Worst-case miss path: all G group rows + top_groups*S member rows.
        return (self.config.num_groups + self.config.top_groups * self.config.group_size) * (
            self.config.d_model + 1)

    def total_parameter_count(self) -> int:
        return (self.shared_parameter_count() + self.num_experts * self.expert_parameter_count()
                + self.total_router_parameter_count())

    def active_expert_parameter_count(self) -> int:
        return self.shared_parameter_count() + self.k_bound * self.expert_parameter_count()

    def active_parameter_count(self) -> int:
        return self.active_expert_parameter_count() + self.active_router_parameter_count()

    def active_peak_parameter_count(self, route: str = "router") -> int:
        k = self.k_bound
        rows = k if route == "habit" else (self.config.num_groups
                                          + self.config.top_groups * self.config.group_size)
        return (self.shared_parameter_count() + k * self.expert_parameter_count()
                + rows * (self.config.d_model + 1))

    # -- growth / routing ---------------------------------------------------

    def add_expert(self, *, zero_output: bool = True, promote: bool = False) -> int:
        if self.num_experts >= self.capacity:
            raise ValueError(
                f"hierarchical capacity full ({self.capacity}); add a new level or raise capacity")
        new_expert = Expert(self.config.d_model, self.config.expert_hidden,
                            zero_output=zero_output)
        self.experts.append(new_expert)
        if self.pager is not None:
            self.pager.register(self.num_experts - 1, new_expert.state_dict())
        self.promoted_mask = torch.cat(
            [self.promoted_mask, torch.tensor([bool(promote)], dtype=torch.bool)]
        )
        return self.num_experts - 1

    def promote_expert(self, expert_id: int) -> None:
        if not (0 <= expert_id < self.num_experts):
            raise IndexError(expert_id)
        self.promoted_mask[expert_id] = True

    def demote_expert(self, expert_id: int) -> None:
        if not (0 <= expert_id < self.num_experts):
            raise IndexError(expert_id)
        self.promoted_mask[expert_id] = False

    def reset_stats(self) -> None:
        self.shared.call_count = 0
        for expert in self.experts:
            expert.call_count = 0
        self.last_top_idx = None
        self.last_gates = None
        self.last_active_experts = []
        self.last_aux_loss = None
        self.last_route_source = "none"
        self.last_router_rows_read = 0
        self.last_selected_groups = []
        self.last_candidates = []
        self.last_pager = None

    def _valid_hint(self, route_hint) -> list[int]:
        out: list[int] = []
        seen: set[int] = set()
        if route_hint is None:
            return out
        for raw in route_hint:
            e = int(raw)
            if (0 <= e < self.num_experts and bool(self.promoted_mask[e].item())
                    and e not in seen):
                seen.add(e)
                out.append(e)
        return out[: self.config.top_k]

    def forward(self, x: torch.Tensor, *, route_hint: tuple[int, ...] | list[int] | None = None
                ) -> tuple[torch.Tensor, torch.Tensor]:
        if x.shape[-1] != self.config.d_model:
            raise ValueError(f"expected last dim {self.config.d_model}, got {x.shape[-1]}")
        original_shape = x.shape
        flat = x.reshape(-1, self.config.d_model)
        n_tokens = flat.shape[0]
        c = self.config
        out = self.shared(flat)
        active: set[int] = set()
        selected_groups: list[int] = []
        candidates: list[int] = []
        route_source = "none"
        router_rows_read = 0
        aux = flat.new_zeros(())

        promoted_ids = torch.nonzero(self.promoted_mask, as_tuple=False).flatten().tolist()
        hint_ids = self._valid_hint(route_hint)

        if hint_ids:
            route_source = "habit_hint"
            router_rows_read = len(hint_ids)
            candidates = list(hint_ids)
            logits = F.linear(flat, self.member_w[hint_ids], self.member_b[hint_ids])
            gates = F.softmax(logits, dim=-1)
            top_global = torch.tensor(hint_ids, dtype=torch.long).unsqueeze(0).expand(n_tokens, -1)
            if self.pager is not None:
                self.last_pager = self.pager.ensure_hot(hint_ids)
            for expert_id in hint_ids:
                y = self.experts[expert_id](flat)
                slot = hint_ids.index(expert_id)
                out = out + y * gates[:, slot].unsqueeze(-1)
                active.add(expert_id)
        elif promoted_ids:
            route_source = "hierarchical"
            active_groups = sorted({self.group_of(e) for e in promoted_ids})
            group_logits = F.linear(flat, self.group_w[active_groups],
                                    self.group_b[active_groups])       # [N, Ag]
            group_probs = F.softmax(group_logits, dim=-1)
            group_scores = group_logits.mean(dim=0)
            tg = min(c.top_groups, len(active_groups))
            _, top_group_local = torch.topk(group_scores, k=tg)
            selected_groups = [active_groups[int(i)] for i in top_group_local.tolist()]
            candidates = [e for e in promoted_ids if self.group_of(e) in selected_groups]
            cand_t = torch.tensor(candidates, dtype=torch.long)
            member_logits = F.linear(flat, self.member_w[cand_t], self.member_b[cand_t])
            member_probs = F.softmax(member_logits, dim=-1)
            k = min(c.top_k, len(candidates))
            top_vals, top_local = torch.topk(member_logits, k=k, dim=-1)
            gates = F.softmax(top_vals, dim=-1)
            top_global = cand_t[top_local]
            router_rows_read = len(active_groups) + len(candidates)
            if self.pager is not None:
                selected_ids = sorted(set(top_global.reshape(-1).tolist()))
                self.last_pager = self.pager.ensure_hot(selected_ids)

            for expert_id in candidates:
                mask = top_global == expert_id
                if not bool(mask.any()):
                    continue
                rows, slots = torch.nonzero(mask, as_tuple=True)
                y = self.experts[expert_id](flat[rows])
                out = out.index_add(0, rows, y * gates[rows, slots].unsqueeze(-1))
                active.add(expert_id)

            # Aux losses: member load balance + group selection balance (for gradients).
            if len(candidates) > 1:
                counts = torch.bincount(top_local.reshape(-1), minlength=len(candidates)).float()
                frac = counts / float(n_tokens * k)
                aux = aux + float(len(candidates)) * torch.sum(frac * member_probs.mean(dim=0))
            if len(active_groups) > 1:
                g_frac = torch.zeros(len(active_groups), dtype=flat.dtype, device=flat.device)
                for g in selected_groups:
                    g_frac[active_groups.index(g)] = 1.0 / float(tg)
                aux = aux + float(len(active_groups)) * torch.sum(
                    g_frac * group_probs.mean(dim=0))
        else:
            top_global = torch.empty((n_tokens, 0), dtype=torch.long)
            gates = torch.empty((n_tokens, 0), dtype=flat.dtype)

        self.last_top_idx = top_global.detach()
        self.last_gates = gates.detach()
        self.last_active_experts = sorted(active)
        self.last_aux_loss = aux.detach()
        self.last_route_source = route_source
        self.last_router_rows_read = router_rows_read
        self.last_selected_groups = selected_groups
        self.last_candidates = candidates
        return out.reshape(original_shape), aux
