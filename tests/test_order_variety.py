from random import Random

from natlife.order_course import describe, held, language
from natlife.order_program import AFFINE, ORDERS, Relation
from natlife.order_variety import compare, decorate, narrative


def test_all_expressions_are_described_consistently():
    rng = Random(74547)
    for plan in language():
        stmt = narrative(plan, rng)
        assert stmt and (not plan.mod or str(plan.mod) in stmt)
        assert stmt in decorate(stmt, rng)
        if plan.reduce in ("shortest", "longest"):
            assert stmt.endswith(str(plan.empty) + "。")
        if plan.view == "pair" and plan.measure in AFFINE:
            _, direct = compare(plan, "EARLY", "LATE", rng)
            assert not direct or (plan.where in ORDERS and plan.measure != "add")


def test_retains_order_of_arguments_in_directional_comparisons():
    for measure, (x, y) in AFFINE.items():
        if x * y > 0:
            continue
        for op in ORDERS:
            rng = Random(133)
            compared = 0
            for _ in range(24):
                word, direct = compare(Relation("pair", measure, op, "number"), "EARLY", "LATE", rng)
                if direct:
                    compared += 1
                    assert (word.index("EARLY") < word.index("LATE")) == (x > 0)
                    for label, factor in (("EARLY", x), ("LATE", y)):
                        if abs(factor) > 1:
                            assert (
                                f"{label}的{abs(factor)}倍" in word or f"{abs(factor)} * {label}" in word
                            )
            assert compared > 0


def test_changed_style_is_independent_of_the_partition():
    rng = Random(8791)
    train, dev = (next(p for p in language() if held(p) == flag) for flag in (False, True))
    for _ in range(25):
        a, b = describe(train, rng), describe(dev, rng)
        seed = rng.getrandbits(32)
        assert decorate(a, Random(seed)).replace(a, "") == decorate(b, Random(seed)).replace(b, "")
