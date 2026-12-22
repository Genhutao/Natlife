"""Invariants for the Adhara paired-evidence lesson, without any local weight files."""

from random import Random

from natlife.reading_train import UNKNOWN, fingerprint, prose_views, world


def test_interventions_change_evidence_and_at_least_one_answer():
    r = Random(73821)
    for i in range(950):
        family, (a, b) = world(r, i)
        assert len(a) == len(b) and a[0]["u"] != b[0]["u"]
        assert len(a[0]["u"].split("\n")) == 2
        assert [k["u"].split("\n")[-1] for k in a] == [k["u"].split("\n")[-1] for k in b]
        assert any(x["a"] != y["a"] for x, y in zip(a, b, strict=True))
        for t in (a, b):
            assert all(k["a"] in t[0]["u"].split("\n")[0] for k in t)
            assert "\0" not in t[0]["u"]


def test_retain_union_and_explicitly_unknown():
    r = Random(78)
    lines = ["阿书带着折扇。", "折扇是蓝色。", "阿书去了天台。", "海报在客厅。", "帐篷很暖。"]
    qa = [["折扇在哪", "天台", [1, 3]], ["海报在哪", "客厅", [4]], ["折扇多少钱", "", []]]
    seen = set()
    for k in range(100):
        rows, meta = prose_views(lines, qa, r, holdout=k < 25)
        prefix = rows[0]["u"].rsplit("\n", 1)[0]
        if k < 25:
            assert meta["view"] == "complete" and all(line in prefix for line in lines)
        seen.add(meta["view"])
        for i, turn in enumerate(rows):
            _, answer, refs = next(item for item in qa if item[0] == turn["u"].split("\n")[-1])
            assert meta["unknown"][i] == (not answer)
            assert meta["multi"][i] == (len(refs) > 1)
            assert all(lines[n - 1] in prefix for n in refs)
            assert turn["a"] == answer if answer else turn["a"] in UNKNOWN
    assert seen == {"small", "complete"}
    assert fingerprint(lines) == fingerprint([" ".join(lines)])
    assert fingerprint(lines) != fingerprint(list(reversed(lines)))
