"""Explicit forgetting removes both episodic rows and derived habit patterns."""
from natlife.memory_forget import parse


def test_forget_parser_accepts_contrast_renouncement_and_direct_removal():
    a = parse("我刚才说错了，我其实从来没吃过牛肉面。")
    b = parse("把牛肉面那几次都忘掉。")
    assert a == {"item": "牛肉面", "field": "food", "mode": "renounce"}
    assert b["item"] == "牛肉面" and b["mode"] == "forget"
    assert parse("把牛肉面那几次都忘掉") is not None
    assert parse("忘掉它") is None
    assert parse("我觉得牛肉面很好吃") is None


def test_forget_does_not_accept_quoted_or_third_party_instruction():
    assert parse("她说把牛肉面那几次都忘掉。") is None
    assert parse("别忘掉牛肉面。") is None


def test_forget_crosses_preference_state_and_keeps_unrelated_entries():
    from natlife.growth_session import Acquired
    from natlife.memory_forget import apply

    state = Acquired(preferences=(("香菜", True, 100, 1), ("火锅", True, 101, 2)))
    _, new_state, reading = apply(None, None, state, "把香菜忘掉。", 102, 3, 0)
    assert reading.details["removed_preferences"] == 1
    assert reading.details["removed_rows"] == 0 and reading.details["removed_habits"] == 0
    assert new_state.preferences == (("火锅", True, 101, 2),)
    assert reading.sources == (1,)
