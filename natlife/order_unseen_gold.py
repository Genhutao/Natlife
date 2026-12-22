"""Reference labels for offline evaluation only."""

from .order_program import Relation

GOLD: tuple[Relation, ...] = (
    Relation("span", "sum", "ge", "shortest", empty=-1),
    Relation("span", "sum", "above", "shortest", empty=-1),
    Relation("pair", "forward2", "left_closed", "gap_total"),
    Relation("pair", "forward2", "between", "gap_total"),
    Relation("chain", "unit", "positive", "ways"),
    Relation("chain", "unit", "nonnegative", "ways"),
    Relation("schedule", "value", "positive", "best"),
    Relation("schedule", "value", "nonnegative", "best"),
    Relation("span", "minimum", "all", "weighted", mod=998244353),
    Relation("span", "maximum", "all", "weighted", mod=998244353),
    Relation("pair", "absolute", "all", "small"),
    Relation("pair", "absolute", "all", "large"),
    Relation("chain", "value", "nonpositive", "ways"),
    Relation("schedule", "width", "nonnegative", "ways"),
    Relation("schedule", "unit", "positive", "best"),
    Relation("span", "minimum", "all", "peak"),
    Relation("span", "spread", "all", "total", mod=1000000007),
    Relation("span", "sum", "all", "large"),
    Relation("span", "sum", "inside", "number"),
    Relation("span", "sum", "equal", "longest", empty=-1),
    Relation("pair", "backward3", "below", "shortest"),
    Relation("pair", "rise", "negative", "longest"),
    Relation("pair", "add", "right_closed", "number"),
    Relation("chain", "value", "negative", "best"),
)
