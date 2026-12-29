from natlife.translation_dialogue import parse, propose


def test_quoted_and_unquoted_translation_requests_are_not_place_facts():
    cases = (
        ("把“钥匙在客厅”翻译成英语", "钥匙在客厅", "英语"),
        ("把钥匙在客厅翻译成英语。", "钥匙在客厅", "英语"),
        ("「今天很累」用日语怎么说？", "今天很累", "日语"),
        ("翻译成日语：我今天认识了一个新朋友", "我今天认识了一个新朋友", "日语"),
    )
    for index, (text, source, language) in enumerate(cases):
        r = propose(text, 3, index)
        assert r is not None, text
        assert r.details["event"] == "translation_request"
        assert r.details["source"] == source and r.details["target_language"] == language
        assert r.details["answered"] is False and r.details["written"] is False
        assert r.sources == (3,)
        assert all(word not in r.text for word in ("蛋挞", "我喜欢", "N1"))


def test_translation_controls_stay_out():
    for text in ("我喜欢翻译英语", "我在学英语翻译", "钥匙在客厅", "她说把钥匙在客厅翻译成英语", "假如你翻译成日语"):
        assert parse(text) is None
