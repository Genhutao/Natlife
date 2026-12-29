import pytest

from natlife.affect_scope import normalize_self_report


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("我被老板骂了，很难过。", "我被老板骂了，我很难过。"),
        ("我被老板骂了，有点难过。", "我被老板骂了，我有点难过。"),
        ("我看完电影，很伤心。", "我看完电影，我很伤心。"),
        ("我和朋友吵架了，真的很委屈！", "我和朋友吵架了，我真的很委屈！"),
    ],
)
def test_omitted_first_person_subject_is_restored_without_changing_meaning(text, expected):
    assert normalize_self_report(text) == expected


@pytest.mark.parametrize(
    "text",
    [
        "我被老板骂了，我很难过。",
        "我朋友被老板骂了，很难过。",
        "他说我被骂了，很难过。",
        "如果我被骂了，会很难过。",
        "她说她很难过。",
        "今天下雨了，很难过。",
    ],
)
def test_explicit_other_quoted_hypothetical_and_complete_clauses_are_unchanged(text):
    assert normalize_self_report(text) == text
from pathlib import Path

from natlife.affect_scope import normalize_self_report


def test_installed_affect_model_reads_normalized_self_report_as_user_sadness():
    from datetime import date

    from natlife.affective_temporal import TemporalAffect
    from natlife.concept_train import ROOT

    path = ROOT / "adapters" / "n1_affective_temporal_situations.pt"
    if not path.exists():
        import pytest

        pytest.skip("local temporal affect weights are optional")
    model = TemporalAffect.load("n1_affective_temporal_situations")
    _, decision = model.step(None, "我被老板骂了，很难过。", 1, date(2026, 12, 29).toordinal())
    assert decision.action == "empathize" and decision.user == "sad" and decision.salience[0] >= 0.9
