"""Natlife N1 prototype: sparse FFN core wired into Adhara2's attention stack.

This is a small, from-scratch *new core* prototype built on reusable Adhara2
engineering (ByteBPE tokenizer, GQA causal attention with RoPE, RMSNorm, and
training/test conventions). It is not the Adhara2 architecture and does not use
the Adhara2 checkpoint or dense micro-experts.

Only the shared trunk + Natlife sparse experts + habit route cache are included;
personal state/emotion adapters and patch-memory conditioning come later.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from .adapters import StateAdapter
from .hierarchical import NatlifeHierarchicalSparseConfig, NatlifeHierarchicalSparseFFN
from .router import HabitRouteCache
from .sparse_core import NatlifeSparseConfig, NatlifeSparseFFN

REPO_ROOT = Path(__file__).resolve().parents[1]
ADHARA2_ROOT = REPO_ROOT / "external" / "Adhara2"
DEFAULT_TOKENIZER_PATH = REPO_ROOT / "external" / "adhara2_hf_artifacts" / "hf_soul_full" / "tokenizer.json"
BUNDLED_TOKENIZER_PATH = REPO_ROOT / "assets" / "adhara2_bytebpe_tokenizer.json"
if str(ADHARA2_ROOT) not in sys.path:
    sys.path.insert(0, str(ADHARA2_ROOT))

from neural.config import NeuralBrainConfig  # type: ignore  # noqa: E402
from neural.model import (  # type: ignore  # noqa: E402
    CausalSelfAttention, RMSNorm, _build_rope_cache, _get_rope_sign, _ROPE_SIGN_CACHE,
)
from neural.tokenizer import ByteBPETokenizer  # type: ignore  # noqa: E402


@dataclass(frozen=True)
class NatlifeConfig:
    vocab_size: int = 32768
    d_model: int = 64
    n_heads: int = 4
    n_kv_heads: int = 2
    n_layers: int = 2
    max_seq_len: int = 128
    local_window_size: int = 64
    global_attn_every: int = 2
    rope_theta: float = 10000.0
    dropout: float = 0.0
    top_k: int = 2
    initial_experts: int = 4
    expert_hidden: int = 96
    shared_hidden: int = 64
    tie_embeddings: bool = True
    route_cache_size: int = 128
    state_dim: int = 24
    state_adapter_hidden: int = 64
    router_mode: str = "flat"       # "flat" or "hierarchical"
    num_groups: int = 4
    group_size: int = 4
    top_groups: int = 1

    def attention_config(self) -> NeuralBrainConfig:
        return NeuralBrainConfig(
            preset="natlife", vocab_size=self.vocab_size, d_model=self.d_model,
            n_heads=self.n_heads, n_kv_heads=self.n_kv_heads, n_layers=self.n_layers,
            max_seq_len=self.max_seq_len, local_window_size=self.local_window_size,
            global_attn_every=self.global_attn_every, dropout=self.dropout,
            rope_theta=self.rope_theta,
        )


def load_bytebpe_tokenizer(path: str | Path | None = None) -> ByteBPETokenizer:
    """Load the released Adhara2 ByteBPE tokenizer for Natlife experiments."""
    if path is not None:
        candidate = Path(path)
    elif DEFAULT_TOKENIZER_PATH.is_file():
        candidate = DEFAULT_TOKENIZER_PATH
    else:
        candidate = BUNDLED_TOKENIZER_PATH
    return ByteBPETokenizer.load(candidate)


class NatlifeBlock(nn.Module):
    def __init__(self, config: NatlifeConfig, attn_config: NeuralBrainConfig, *, layer_idx: int) -> None:
        super().__init__()
        self.layer_idx = layer_idx
        self.norm1 = RMSNorm(config.d_model)
        self.attn = CausalSelfAttention(attn_config, layer_idx=layer_idx)
        self.norm2 = RMSNorm(config.d_model)
        if config.router_mode == "hierarchical":
            self.sparse = NatlifeHierarchicalSparseFFN(NatlifeHierarchicalSparseConfig(
                d_model=config.d_model, expert_hidden=config.expert_hidden,
                shared_hidden=config.shared_hidden, top_k=config.top_k,
                num_experts=config.initial_experts, num_groups=config.num_groups,
                group_size=config.group_size, top_groups=config.top_groups,
            ))
        elif config.router_mode == "flat":
            self.sparse = NatlifeSparseFFN(NatlifeSparseConfig(
                d_model=config.d_model, expert_hidden=config.expert_hidden,
                shared_hidden=config.shared_hidden, top_k=config.top_k,
                num_experts=config.initial_experts,
            ))
        else:
            raise ValueError(f"unknown router_mode {config.router_mode!r}")

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, *,
                route_hint: tuple[int, ...] | list[int] | None = None,
                state_mod: tuple[torch.Tensor, torch.Tensor] | None = None
                ) -> tuple[torch.Tensor, torch.Tensor]:
        if state_mod is not None:
            gamma, beta = state_mod
            x = x * (1.0 + gamma.unsqueeze(1)) + beta.unsqueeze(1)
        attn_out, _ = self.attn(self.norm1(x), cos, sin)
        x = x + attn_out
        sparse_out, aux = self.sparse(self.norm2(x), route_hint=route_hint)
        return x + sparse_out, aux


class NatlifeModel(nn.Module):
    """Tiny Natlife model prototype for the N1 architecture contract.

    The model is intentionally small: it validates wiring, sparse growth,
    habit-route cache and masked loss with Adhara2's tokenizer/attention.
    It is not a trained language model and makes no capability claim.
    """

    def __init__(self, config: NatlifeConfig | None = None) -> None:
        super().__init__()
        self.config = config or NatlifeConfig()
        if self.config.vocab_size < 264:
            raise ValueError("NatlifeConfig.vocab_size must be >= 264 for ByteBPE compatibility")
        attn_cfg = self.config.attention_config()
        self.attn_config = attn_cfg
        self.tok_emb = nn.Embedding(self.config.vocab_size, self.config.d_model)
        nn.init.normal_(self.tok_emb.weight, std=0.02)
        self.blocks = nn.ModuleList([
            NatlifeBlock(self.config, attn_cfg, layer_idx=i)
            for i in range(self.config.n_layers)
        ])
        self.norm_f = RMSNorm(self.config.d_model)
        self.lm_head = nn.Linear(self.config.d_model, self.config.vocab_size, bias=False)
        if self.config.tie_embeddings:
            self.lm_head.weight = self.tok_emb.weight
        self.route_caches = [
            HabitRouteCache(self.config.route_cache_size) for _ in range(self.config.n_layers)
        ]
        self.state_adapter = StateAdapter(
            state_dim=self.config.state_dim, d_model=self.config.d_model,
            n_layers=self.config.n_layers, hidden_dim=self.config.state_adapter_hidden,
        )
        self.last_route_info: list[dict[str, Any]] = []
        self.last_loss: torch.Tensor | None = None

    def _rope(self, seq_len: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        return _build_rope_cache(
            seq_len, self.attn_config.head_dim, self.config.rope_theta,
            device, trained_max_seq_len=self.config.max_seq_len,
        )

    def forward(self, input_ids: torch.Tensor, *, labels: torch.Tensor | None = None,
                project_logits: bool = True,
                route_cue: str | None = None,
                state_vec: torch.Tensor | None = None,
                route_hint: tuple[int, ...] | list[int] | None = None) -> dict[str, Any]:
        if input_ids.ndim != 2:
            raise ValueError("input_ids must be [batch, seq]")
        seq_len = input_ids.shape[1]
        if seq_len > self.config.max_seq_len:
            raise ValueError(f"seq_len {seq_len} exceeds max_seq_len {self.config.max_seq_len}")
        x = self.tok_emb(input_ids)
        # The shared Adhara2 rotation cache outlives this call. A tensor first
        # allocated in inference mode cannot be saved by a later training pass.
        if x.device.type != "privateuseone":
            dtype = x.dtype if x.device.type == "npu" else torch.float32
            key = (str(x.device), self.attn_config.head_dim, dtype)
            sign = _ROPE_SIGN_CACHE.get(key)
            if sign is None or sign.is_inference():
                # Another Adhara client may already have initialized this
                # process-wide entry under inference_mode. Replace only this
                # constant, without invalidating any model's weights or KV.
                with torch.inference_mode(False):
                    if sign is None:
                        sign = _get_rope_sign(self.attn_config.head_dim, x.device, dtype)
                    if sign.is_inference():
                        _ROPE_SIGN_CACHE[key] = sign.clone()
        cos, sin = self._rope(seq_len, x.device)
        if state_vec is None:
            state_mods: list[tuple[torch.Tensor, torch.Tensor] | None] = [None] * len(self.blocks)
        else:
            if state_vec.ndim == 1:
                state_vec = state_vec.unsqueeze(0)
            if state_vec.shape[0] == 1 and input_ids.shape[0] > 1:
                state_vec = state_vec.expand(input_ids.shape[0], -1)
            if state_vec.shape[0] != input_ids.shape[0]:
                raise ValueError("state_vec batch must match input_ids batch")
            if state_vec.shape[-1] != self.config.state_dim:
                raise ValueError(f"state_vec dim must be {self.config.state_dim}, got {state_vec.shape[-1]}")
            mods_fp32 = self.state_adapter(state_vec.to(device=x.device, dtype=torch.float32))
            state_mods = [(g.to(dtype=x.dtype), b.to(dtype=x.dtype)) for g, b in mods_fp32]
        aux_total = x.new_zeros(())
        route_info: list[dict[str, Any]] = []
        for i, block in enumerate(self.blocks):
            cache = self.route_caches[i]
            if route_hint is not None:
                hint = list(route_hint)
            elif route_cue is not None:
                hint = cache.get(route_cue)
            else:
                hint = None
            x, aux = block(x, cos, sin, route_hint=hint, state_mod=state_mods[i])
            aux_total = aux_total + aux
            sp = block.sparse
            if route_cue is not None and hint is None and route_hint is None:
                mass = torch.zeros(sp.num_experts, dtype=torch.float32, device=x.device)
                if sp.last_top_idx is not None and sp.last_top_idx.numel() > 0:
                    mass.index_add_(0, sp.last_top_idx.reshape(-1),
                                    sp.last_gates.reshape(-1).float())
                    k = min(sp.config.top_k, sp.num_promoted)
                    if k > 0:
                        _, ids = torch.topk(mass, k=k)
                        cache.put(route_cue, ids.tolist())
            route_info.append({
                "layer": i, "source": sp.last_route_source,
                "router_rows_read": sp.last_router_rows_read,
                "active_experts": list(sp.last_active_experts),
            })
        hidden = self.norm_f(x)
        if labels is not None and not project_logits:
            raise ValueError('labels require projected logits')
        logits = self.lm_head(hidden) if project_logits else None
        loss = None
        if labels is not None:
            if labels.shape != input_ids.shape:
                raise ValueError("labels must have the same shape as input_ids")
            shift_logits = logits[:, :-1, :].contiguous()
            shift_labels = labels[:, 1:].contiguous()
            loss = F.cross_entropy(
                shift_logits.reshape(-1, self.config.vocab_size),
                shift_labels.reshape(-1), ignore_index=-100,
            )
        self.last_route_info = route_info
        self.last_loss = loss
        return {"logits": logits, "hidden": hidden, "loss": loss,
                "aux_loss": aux_total / max(1, len(self.blocks)),
                "route_info": route_info}

    # -- growth / routing methods -----------------------------------------

    def _clear_route_state(self) -> None:
        for cache in self.route_caches:
            cache.clear()
        self.last_route_info = []

    def add_expert_all_layers(self, *, zero_output: bool = True) -> int:
        """Add one inert candidate expert to every layer; active compute unchanged."""
        expert_id = self.blocks[0].sparse.add_expert(zero_output=zero_output)
        for block in self.blocks[1:]:
            idx = block.sparse.add_expert(zero_output=zero_output)
            if idx != expert_id:
                raise RuntimeError("expert growth diverged across layers")
        self._clear_route_state()
        return expert_id

    def promote_expert_all_layers(self, expert_id: int) -> None:
        for block in self.blocks:
            block.sparse.promote_expert(expert_id)
        self._clear_route_state()

    def demote_expert_all_layers(self, expert_id: int) -> None:
        for block in self.blocks:
            block.sparse.demote_expert(expert_id)
        self._clear_route_state()

    # -- parameter budgets -------------------------------------------------

    def sparse_total_parameter_count(self) -> int:
        return sum(block.sparse.total_parameter_count() for block in self.blocks)

    def _core_parameter_count(self) -> int:
        """Non-sparse trunk params: embeddings, attention, norms, tied head."""
        return sum(p.numel() for p in self.parameters()) - self.sparse_total_parameter_count()

    def total_parameter_count(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def active_expert_parameter_count(self) -> int:
        return sum(block.sparse.active_expert_parameter_count() for block in self.blocks)

    def active_parameter_count(self, route: str = "router") -> int:
        core = self._core_parameter_count()
        if route == "habit":
            return core + sum(block.sparse.active_peak_parameter_count("habit")
                              for block in self.blocks)
        return core + sum(block.sparse.active_parameter_count() for block in self.blocks)

    def route_cache_stats(self) -> list[dict[str, Any]]:
        return [cache.stats() for cache in self.route_caches]
