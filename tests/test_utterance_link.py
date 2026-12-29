from natlife.utterance_link_dialogue import propose


def test_real_name_origin_pair_is_understood_as_elaboration():
    r = propose(
        "你知道这两句话的联系嘛",
        ((1, "你为什么叫N1呀"), (2, "就是我想问你的名字的由来")),
        3,
        0,
    )
    assert r is not None and r.details["event"] == "utterance_link"
    assert r.details["relation"] == "elaboration"
    assert r.details["topic"] == "名字或身份来源"
    assert r.sources == (1, 2)
    assert r.details["answered"] is False and r.details["written"] is False
    assert "名字" in r.text or "由来" in r.text
    assert all(word not in r.text for word in ("我喜欢", "蛋挞", "我偏爱"))


def test_shared_feeling_topic_and_unclear_pair_are_not_forced_causal():
    same = propose(
        "这两句话有什么联系",
        ((3, "今天和昨天都很累"), (4, "昨天也很累")),
        5,
        1,
    )
    assert same is not None and same.details["relation"] == "same_topic"
    assert "累" in same.details["shared_terms"] and "累" in same.text
    assert "主题" in same.text or "补充" in same.text
    unclear = propose(
        "这两句话有什么关系",
        ((3, "今天去公园散步"), (4, "晚餐吃了面条")),
        5,
        2,
    )
    assert unclear is not None and unclear.details["relation"] == "unclear"
    assert unclear.details["shared_terms"] == []
    assert any(word in unclear.text for word in ("不能", "不足", "无法", "不把"))


def test_link_requires_two_prior_turns_and_stays_within_scope():
    need = propose("这两句话的联系", ((1, "只有一句"),), 2, 0)
    assert need is not None and need.details["action"] == "need_pair"
    assert need.sources == () and need.details["written"] is False
    for text in (
        "这句话的联系是什么",
        "这两句话是什么意思",
        "如果我说这两句话有联系呢",
        "她说这两句话的联系",
    ):
        assert propose(text, ((1, "你为什么叫N1呀"), (2, "就是我想问你的名字的由来")), 3, 0) is None
    # Surface variation changes wording without changing the relation/source contract.
    texts = {
        propose("这两句话的联系", ((1, "今天很累"), (2, "昨天也很累")), 3, v).text
        for v in range(4)
    }
    assert len(texts) == 4
