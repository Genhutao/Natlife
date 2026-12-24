from random import Random

from natlife.native_boundary_data import extras
from natlife.native_trace_fit import labels


def test_counterfactual_entities_remain_bound():
    r = Random(86199)
    altered = 0
    for _ in range(521):
        rows = list(extras(r))
        assert len(rows) == 10
        for a, b in rows[:8]:
            assert labels(a)[0] == 2 and labels(b)[0] == 1
            assert b[1][0][:3] in [x[:3] for x in a[1]]
        for a, b in zip(rows[:8:2], rows[1:8:2], strict=True):
            assert [v[0] for v in a[0][1]] == [v[0] for v in b[0][1]]
            altered += a != b
    assert altered > 1500
