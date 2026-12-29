from natlife.tease_dialogue import propose as tease
from natlife.touch_dialogue import propose as touch


def test_touch_is_explained_as_touch_and_correction_recalls_prior_turn():
    direct = touch("摸摸你", 16, 0)
    assert direct is not None and direct.details["event"] == "touch"
    assert "亲近" in direct.text and "亲口告诉" not in direct.text
    assert direct.sources == (16,)

    correction = touch("我摸摸你为什么要听见呀", 17, 0)
    assert correction is not None and correction.details["action"] == "correct"
    assert "触摸" in correction.text and correction.sources == (16,)
    assert touch("他摸摸你", 18, 0) is None


def test_teasing_insult_is_never_written_as_an_experience_and_softening_links_back():
    first = tease(None, "笨蛋", 18, 0)
    assert first is not None and first.details["event"] == "tease"
    assert first.details["action"] == "insult" and first.details["written"] is False
    assert "记下" not in first.text

    second = tease(first.state, "笨笨", 19, 1)
    assert second is not None and second.details["action"] == "soften"
    assert second.sources == (18, 19) and second.details["corrected"] is True
    assert "笨蛋" in second.text and "笨笨" in second.text
    assert tease(None, "我昨天买了笨蛋玩偶", 20, 0) is None


def test_occasion_dialogue_rejects_teasing_before_it_reaches_event_readers():
    from natlife.occasion_bank import OccasionBank
    from natlife.occasion_model import Reading
    from natlife.occasion_dialogue import hear

    # A lightweight dummy is enough because the guard returns before the model.
    class Net:
        def advance(self, state, day, turn):
            from natlife.occasion_bank import Diary
            return state or Diary(turn=turn, day=day)

    state, answer = hear(Net(), None, "笨蛋", 20, 1)
    assert answer is None and state.rows == ()


def test_venting_at_model_is_understood_without_episode_or_persona():
    forbidden = ("蛋挞", "我喜欢", "我偏爱", "别生气", "安全", "规范")
    for index, text in enumerate(("我只是想骂你！", "我现在好想骂你一顿", "其实我想冲你发火一下", "我只是想骂你")):
        for variant in range(4):
            r = tease(None, text, 21 + index, variant)
            assert r is not None, text
            assert r.details["event"] == "tease" and r.details["action"] == "vent"
            assert r.details["written"] is False and r.details["aggressive_intent"] is True
            assert r.details["addressed_to"] == "agent"
            assert all(word not in r.text for word in forbidden)
            assert ("听" in r.text or "听出" in r.text or "明白" in r.text) and ("骂" in r.text or "发火" in r.text or "发泄" in r.text or "出气" in r.text or "愤怒" in r.text)
    assert tease(None, "她说我只是想骂你", 22, 0) is None
    assert tease(None, "如果我骂你会怎么样", 22, 0) is None
    assert tease(None, "我不是想骂你", 22, 0) is None
    assert tease(None, "我昨天骂了那个笨蛋", 22, 0) is None
    assert tease(None, "骂你的人来了", 22, 0) is None
