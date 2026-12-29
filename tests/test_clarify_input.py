from natlife.clarify_input_dialogue import propose


def test_single_letter_is_clarified_not_thanks_or_experience():
    forbidden = ("不用谢", "喜欢你", "蛋挞", "我记", "安全")
    for variant in range(4):
        r = propose("a.", 3, variant)
        assert r is not None and r.details["event"] == "clarify_input"
        assert r.details["object"] == "a" and r.details["written"] is False
        assert r.details["answered"] is False and r.sources == (3,)
        assert "a" in r.text and all(w not in r.text for w in forbidden)
    variants = {propose("a.", 3, v).text for v in range(4)}
    assert len(variants) == 4


def test_meaningful_short_inputs_stay_out():
    for text in ("嗯", "好", "1", "？", "...", "ok", "喵", "是", "a a"):
        assert propose(text, 1, 0) is None
