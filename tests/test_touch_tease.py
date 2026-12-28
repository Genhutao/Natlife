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
