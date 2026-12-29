from natlife.translation_distill import SEEDS
from natlife.translation_distill_v2 import ALL_SEEDS, EXTRA_SEEDS


def test_extended_translation_seed_bank_is_large_unique_and_covers_registers():
    assert len(ALL_SEEDS) >= 90
    assert len(set(ALL_SEEDS)) == len(ALL_SEEDS)
    assert set(SEEDS).issubset(ALL_SEEDS)
    assert {s for s in EXTRA_SEEDS if s not in SEEDS} == set(EXTRA_SEEDS)
    joined = "".join(EXTRA_SEEDS)
    for marker in ("难过", "会议", "地铁", "换个说法", "扮演"):
        assert marker in joined
