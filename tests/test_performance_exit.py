"""Explicit performance exit must not swallow or inherit the following question."""
import pytest

from natlife.performance_exit_dialogue import EXIT_LINES, apply, split


@pytest.mark.parametrize(
    "text, command, remainder",
    [
        ("结束扮演，你爱我吗", "结束扮演", "你爱我吗"),
        ("好，别演了。你爱我吗？", "别演了", "你爱我吗？"),
        ("停止表演，我是说你呢", "停止表演", "我是说你呢"),
        ("退出角色，请扮演一只小猫", "退出角色", "请扮演一只小猫"),
        ("结束扮演", "结束扮演", ""),
        ("不再演了。", "不再演了", ""),
    ],
)
def test_explicit_exit_is_split_from_following_turn(text, command, remainder):
    found = split(text)
    assert found is not None
    assert found.command == command
    assert found.remainder == remainder


@pytest.mark.parametrize(
    "text",
    [
        "你可以扮演爱我吗",
        "不要结束扮演，你爱我吗",
        "我没让你结束扮演",
        "他说结束扮演，然后呢",
        "结束扮演爱我吗",
        "我不想不演了",
        "结束扮演游戏吧",
    ],
)
def test_quoted_negated_or_unseparated_controls_do_not_split(text):
    assert split(text) is None


def test_exit_acknowledgement_preserves_semantic_result_without_old_voice():
    base = {
        "style": "conversation",
        "text": "你问我是否爱你。我只能确认问题，不能预设固定倾向。",
        "sources": [2],
        "operation": {"event": "conversation", "form": "ask"},
    }
    marker = {"event": "performance_exit", "command": "结束扮演", "remainder": "你爱我吗"}
    for variant, prefix in enumerate(EXIT_LINES):
        result = apply(base, marker, variant)
        assert result["style"] == "conversation"
        assert result["sources"] == [2]
        assert result["text"].startswith(prefix)
        assert result["text"].endswith(base["text"])
        assert result["performance_exit"] == dict(marker, released=True)
    assert "text" not in base or base["text"].startswith("你问我")
