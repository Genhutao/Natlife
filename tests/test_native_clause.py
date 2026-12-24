from random import Random

from natlife.native_clause_data import SCENES, curriculum, generate
from natlife.native_trace_fit import labels
from natlife.spoken_fit import SPEC


def test_clause_roles_and_nonempty_evidence():
    r = Random(619625)
    assert set(SCENES) == set(SPEC)
    for kind in SCENES:
        for _ in range(350):
            a, b = generate(r, kind)
            assert labels(a)[0] == 2 and labels(b)[0] == 1
            head, *extra = a[1]
            assert b[1] == ((*head[:3], ""),)
            assert bool(extra) == (kind == "route")
            if extra:
                assert head[1] != extra[0][1] and head[-1] == extra[0][-1]
            for value in head[1:3]:
                if value:
                    assert value in a[0] and value in b[0]
            assert head[-1] in a[0]


def test_negatives_are_pairs_without_positive_targets():
    r = Random(782156)
    for _ in range(128):
        lesson = curriculum(r)
        assert len(lesson) == 13
        for a, b in lesson[-2:]:
            assert not any(labels(a)) and not any(labels(b))
