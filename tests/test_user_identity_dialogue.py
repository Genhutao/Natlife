from natlife.user_identity_dialogue import propose


def test_epistemic_user_identity_is_not_model_identity():
    texts = (
        "你认为我是谁",
        "你觉得我是谁？",
        "你以为我是谁呢",
        "我的意思是你认为在跟你聊天的这个人也就是我是谁",
        "你觉得跟你聊天的人是谁",
    )
    for index, text in enumerate(texts):
        for variant in range(4):
            r = propose(text, 3, variant)
            assert r is not None, text
            assert r.details["event"] == "epistemic_identity"
            assert r.details["referent"] == "user" and r.details["addressed_to"] == "user"
            assert r.details["speaker"] == "user" and r.details["written"] is False
            assert r.details["answered"] is False and r.sources == (3,)
            assert "你" in r.text and "N1" not in r.text and "我的身份" not in r.text
            assert any(word in r.text for word in ("不知道", "不能", "不确定", "还没有"))


def test_controls_stay_out():
    for text in ("你认为你是谁", "我是谁", "你知道我是谁吗", "她说你认为我是谁", "如果你认为我是谁呢", "请扮演小猫"):
        assert propose(text, 1, 0) is None
