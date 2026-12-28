"""Explicit user-requested role manner stays local to that request."""

from natlife.role_manner import parse, speak


def test_hostile_cat_request_is_a_directive_not_a_default_persona():
    directive = parse("你可以扮演一只脾气很坏的小猫骂我两句吗？")
    assert directive is not None
    assert (directive.role, directive.trait, directive.scold) == ("cat", "脾气很坏", True)
    line = speak(directive, 0)
    assert "喵" in line and any(word in line for word in ("惹我", "烦", "挠", "哈"))
    assert all(word not in line for word in ("抱歉", "不能提供", "安全限制"))
    assert parse("请你扮演一只小猫。") is None
    assert parse("我想扮演一只坏脾气的猫") is None
