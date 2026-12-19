"""Natlife core prototype package.

Natlife is the personal-native architecture designed in NATLIFE_ARCHITECTURE.md.
This package currently contains the first sparse-core prototype: a shared expert
plus growing top-k routed experts, validating the capacity/active-peak contract.
"""

from .sparse_core import NatlifeSparseConfig, NatlifeSparseFFN

__all__ = ["NatlifeSparseConfig", "NatlifeSparseFFN"]
