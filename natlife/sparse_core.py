"""Natlife sparse-core prototype: shared expert + birth-safe top-k routed experts.

This is an N0/N1 architecture-contract prototype, not a full Natlife model. It
validates the key structural requirements:

    total stored capacity can grow by adding experts,
    active expert compute per token stays constant for a fixed top_k,
    new experts can be added inert (zero output, not routable),
    so birth does not alter the existing model's output.

Growth model (birth-safe):
    add_expert() adds a candidate expert in the "inert" state: its output
    projection is zero and it is excluded from routing. It can be trained /
    evaluated in an offline shadow lane, then promote_expert() makes it routable.
    Promotion changes routing and therefore is a versioned rollout with
    validation/rollback (the prototype only implements the switch).

Router cost note: a naive linear router reads one row per promoted expert, so
selection cost grows as O(#promoted * d). Expert compute is decoupled from
capacity, but strict bounded active peak in production needs hierarchical /
cached / habit routing; that is a Natlife N1/N2 design item.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass(frozen=True)
class NatlifeSparseConfig:
    d_model: int = 64
    expert_hidden: int = 96
    shared_hidden: int = 64
    top_k: int = 2
    num_experts: int = 4
    router_aux_weight: float = 0.01
    new_expert_router_std: float = 0.02


class Expert(nn.Module):
    """Small residual FFN expert. New experts can be born with zero output."""

    def __init__(self, d_model: int, hidden: int, *, zero_output: bool = False) -> None:
        super().__init__()
        self.w1 = nn.Linear(d_model, hidden)
        self.w2 = nn.Linear(hidden, d_model)
        if zero_output:
            nn.init.zeros_(self.w2.weight)
            nn.init.zeros_(self.w2.bias)
        self.call_count = 0

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        self.call_count += 1
        return self.w2(F.silu(self.w1(x)))


class NatlifeSparseFFN(nn.Module):
    """Shared expert + growable top-k routed experts with inert birth."""

    def __init__(self, config: NatlifeSparseConfig | None = None) -> None:
        super().__init__()
        self.config = config or NatlifeSparseConfig()
        if self.config.top_k < 1 or self.config.top_k > self.config.num_experts:
            raise ValueError("top_k must be in [1, num_experts]")
        self.shared = Expert(self.config.d_model, self.config.shared_hidden)
        self.experts = nn.ModuleList(
            [Expert(self.config.d_model, self.config.expert_hidden)
             for _ in range(self.config.num_experts)]
        )
        self.router_w = nn.Parameter(
            torch.randn(self.config.num_experts, self.config.d_model) * 0.02
        )
        self.router_b = nn.Parameter(torch.zeros(self.config.num_experts))
        self.register_buffer(
            "promoted_mask", torch.ones(self.config.num_experts, dtype=torch.bool)
        )
        self.last_top_idx: torch.Tensor | None = None
        self.last_gates: torch.Tensor | None = None
        self.last_active_experts: list[int] = []
        self.last_aux_loss: torch.Tensor | None = None
        self.last_route_source: str = "none"
        self.last_router_rows_read: int = 0

    # -- capacity ----------------------------------------------------------

    @property
    def num_experts(self) -> int:
        return len(self.experts)

    @property
    def num_promoted(self) -> int:
        return int(self.promoted_mask.sum().item())

    @property
    def k(self) -> int:
        return min(self.config.top_k, self.num_promoted)

    def _module_params(self, module: nn.Module) -> int:
        return sum(p.numel() for p in module.parameters())

    def expert_parameter_count(self) -> int:
        return self._module_params(self.experts[0])

    def shared_parameter_count(self) -> int:
        return self._module_params(self.shared)

    def router_row_params(self) -> int:
        return self.config.d_model + 1

    def total_parameter_count(self) -> int:
        """All stored capacity: shared + every expert (incl. inert) + all router rows."""
        return (self.shared_parameter_count() + self.num_experts * self.expert_parameter_count()
                + self.num_experts * self.router_row_params())

    def active_expert_parameter_count(self) -> int:
        """Shared + top-k expert compute. Constant for fixed top_k once k experts exist."""
        return self.shared_parameter_count() + self.k * self.expert_parameter_count()

    def active_router_parameter_count(self) -> int:
        """Naive router reads one row per promoted expert; grows with promoted count."""
        return self.num_promoted * self.router_row_params()

    def active_parameter_count(self) -> int:
        return self.active_expert_parameter_count() + self.active_router_parameter_count()

    def active_peak_parameter_count(self, route: str = "router") -> int:
        """Active parameters under a route mode.

        ``router``: full learned router over all promoted experts.
        ``habit``: cached top-k route; reads only k router rows (fast path).
        """
        k = self.k
        rows = k if route == "habit" else self.num_promoted
        return (self.shared_parameter_count() + k * self.expert_parameter_count()
                + rows * self.router_row_params())

    def add_expert(self, *, zero_output: bool = True,
                   promote: bool = False, router_std: float | None = None) -> int:
        """Add a candidate expert without changing active compute.

        By default the new expert is inert: zero output projection and excluded
        from routing (promoted_mask=False), so existing outputs are unchanged.
        Call promote_expert() after offline training/validation to make it
        routable (a versioned rollout).
        """
        std = self.config.new_expert_router_std if router_std is None else float(router_std)
        new_expert = Expert(self.config.d_model, self.config.expert_hidden,
                            zero_output=zero_output)
        self.experts.append(new_expert)
        new_row = torch.randn(1, self.config.d_model) * std
        self.router_w = nn.Parameter(
            torch.cat([self.router_w.detach(), new_row], dim=0)
        )
        self.router_b = nn.Parameter(
            torch.cat([self.router_b.detach(), torch.zeros(1)], dim=0)
        )
        self.promoted_mask = torch.cat(
            [self.promoted_mask, torch.tensor([bool(promote)], dtype=torch.bool)]
        )
        return self.num_experts - 1

    def promote_expert(self, expert_id: int) -> None:
        if not (0 <= expert_id < self.num_experts):
            raise IndexError(expert_id)
        self.promoted_mask[expert_id] = True

    def demote_expert(self, expert_id: int) -> None:
        """Remove an expert from routing (its parameters remain stored)."""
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

    # -- forward -----------------------------------------------------------

    def forward(self, x: torch.Tensor, *, route_hint: tuple[int, ...] | list[int] | None = None
                ) -> tuple[torch.Tensor, torch.Tensor]:
        """Sparse FFN forward.

        If ``route_hint`` is a valid promoted expert subset (from a habit cache),
        only those experts are read/computed: the router is evaluated over the
        hinted rows only. Otherwise the learned router runs over all promoted
        experts and selects top-k per token.
        """
        if x.shape[-1] != self.config.d_model:
            raise ValueError(f"expected last dim {self.config.d_model}, got {x.shape[-1]}")
        original_shape = x.shape
        flat = x.reshape(-1, self.config.d_model)
        n_tokens = flat.shape[0]

        promoted_ids = torch.nonzero(self.promoted_mask, as_tuple=False).flatten().tolist()
        out = self.shared(flat)  # always on
        active: set[int] = set()
        route_source = "none"
        router_rows_read = 0

        hint_ids: list[int] = []
        if route_hint is not None:
            seen: set[int] = set()
            for raw in route_hint:
                e = int(raw)
                if 0 <= e < self.num_experts and bool(self.promoted_mask[e].item()) and e not in seen:
                    seen.add(e)
                    hint_ids.append(e)
            hint_ids = hint_ids[: self.config.top_k]
            if not hint_ids:
                hint_ids = []

        if hint_ids:
            # Habit fast path: all tokens use the cached subset; only k router rows are read.
            route_source = "habit_hint"
            router_rows_read = len(hint_ids)
            active_w = self.router_w[hint_ids]
            active_b = self.router_b[hint_ids]
            logits = F.linear(flat, active_w, active_b)          # [N, k_hint]
            gates = F.softmax(logits, dim=-1)
            top_global = torch.tensor(hint_ids, dtype=torch.long, device=flat.device).unsqueeze(0).expand(n_tokens, -1)
            for expert_id in hint_ids:
                y = self.experts[expert_id](flat)               # all tokens route to each hinted expert
                slot = hint_ids.index(expert_id)
                out = out + y * gates[:, slot].unsqueeze(-1)
                active.add(expert_id)
            aux = flat.new_zeros(())
        elif promoted_ids:
            route_source = "router"
            router_rows_read = len(promoted_ids)
            active_w = self.router_w[promoted_ids]
            active_b = self.router_b[promoted_ids]
            logits = F.linear(flat, active_w, active_b)       # [N, P] (promoted only)
            probs = F.softmax(logits, dim=-1)
            k = min(self.config.top_k, len(promoted_ids))
            top_vals, top_local = torch.topk(logits, k=k, dim=-1)
            gates = F.softmax(top_vals, dim=-1)
            top_global = torch.tensor(promoted_ids, dtype=torch.long, device=flat.device)[top_local]

            for expert_id in promoted_ids:
                mask = top_global == expert_id
                if not bool(mask.any()):
                    continue
                rows, slots = torch.nonzero(mask, as_tuple=True)
                y = self.experts[expert_id](flat[rows])
                update = y * gates[rows, slots].unsqueeze(-1)
                if flat.device.type == "privateuseone" and not torch.is_grad_enabled():
                    # DirectML lacks index_add. Top-k gives each expert distinct token rows.
                    out[rows] = out[rows] + update
                else:
                    out = out.index_add(0, rows, update)
                active.add(expert_id)

            if len(promoted_ids) > 1:
                if flat.device.type == "privateuseone":
                    bins = torch.arange(len(promoted_ids), device=flat.device)
                    counts = (top_local.reshape(-1, 1) == bins).float().sum(0)
                else:
                    counts = torch.bincount(top_local.reshape(-1), minlength=len(promoted_ids)).float()
                frac = counts / float(n_tokens * k)
                aux = float(len(promoted_ids)) * torch.sum(frac * probs.mean(dim=0))
            else:
                aux = flat.new_zeros(())
        else:
            top_global = torch.empty((n_tokens, 0), dtype=torch.long)
            gates = torch.empty((n_tokens, 0), dtype=flat.dtype)
            aux = flat.new_zeros(())

        self.last_top_idx = top_global.detach()
        self.last_gates = gates.detach()
        self.last_active_experts = sorted(active)
        self.last_aux_loss = aux.detach()
        self.last_route_source = route_source
        self.last_router_rows_read = router_rows_read
        return out.reshape(original_shape), aux
