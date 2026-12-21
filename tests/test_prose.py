"""No teacher connection or user data is required for the two-pass check."""

import json
from dataclasses import replace

import pytest

from natlife import prose, synthetic_long
from natlife.studio_collect import Ledger


def fixture():
    return dict(
        lines=["春河拿了书。", "书放到了木凳上。", "两边都是窗。", "门口是黑板。"],
        qa=[
            ["谁拿书？", "春河", [1]],
            ["春河拿的东西在哪？", "木凳上", [1, 2]],
            ["边上有什么？", "窗", [3]],
            ["那是什么颜色？", "", []],
        ],
    )


def test_separate_reviewer(tmp_path):
    l = Ledger(tmp_path / "meter.db")
    try:
        gen = prose.form_task(17, 331)
        a = prose.parse_article(json.dumps(fixture()))

        def record(t, data):
            i = l.begin(t, "mock", "unit", 20000, 40000, 1)
            assert not l.end(i, t, "mock", "ok", {}, data)

        record(gen, a)
        (task,) = prose.reviews(l.db, 17, 1, 331)
        body = json.loads(task.messages[1]["content"])
        assert set(body) == {"lines", "questions"} and body["questions"] == [v[0] for v in a["qa"]]
        independent = [["春河", [1]], ["木凳上", [2, 1]], ["窗", [1, 3]], ["", []]]
        record(task, prose.parse_review(task, json.dumps(independent)))
        (matched,) = prose.joint(l.db)
        assert matched[0] == gen.uid
        assert matched[-1] == [a["qa"][k] for k in (0, 1, 3)]
        with pytest.raises(ValueError):
            prose.parse_review(task, json.dumps(independent[1:]))
    finally:
        l.close()


@pytest.mark.parametrize(
    ("answer", "refs"),
    [
        ("春河", [True]),
        ("书", [0]),
        ("春河", [2]),
        ("春河", [1, 1]),
        ("春河", [5]),
        ("书在", [1]),
        ("", [2]),
        ("书", []),
    ],
)
def test_evidence_required(answer, refs):
    assert not prose.validate(fixture()["lines"], "东西在哪", answer, refs)


def test_material_identity():
    item = synthetic_long.form_task(15)
    altered = replace(item, messages=(item.messages[0], {"role": "user", "content": "换一个材料"}))
    a = json.dumps([q["expected"] for q in synthetic_long.build(item.serial, item.seed)["questions"]])
    assert len(synthetic_long.parse_grounded(item, a)) == 3
    with pytest.raises(ValueError):
        synthetic_long.parse_grounded(altered, a)


def test_questions_not_ambiguous():
    data = fixture()
    data["qa"].append(data["qa"][0])
    with pytest.raises(ValueError):
        prose.parse_article(json.dumps(data))
