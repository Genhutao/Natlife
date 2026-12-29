import pytest

from natlife.gratitude_dialogue import TEXTS, propose


@pytest.mark.parametrize(
    "text",
    [
        "谢谢。",
        "谢谢你！",
        "谢谢你的陪伴。",
        "感谢你一直听我说。",
        "真的太感谢你了！",
        "辛苦你啦。",
        "多谢关心。",
    ],
)
def test_direct_thanks_acknowledge_without_memory_or_persona(text):
    result = propose(text, 7, 2)
    assert result is not None
    assert result.text == TEXTS[2]
    assert result.sources == (7,)
    assert result.details["event"] == "gratitude"
    assert result.details["act"] == "acknowledge"
    assert result.details["addressed_to"] == "agent"
    assert result.details["written"] is False and result.details["fixed_persona"] is False


@pytest.mark.parametrize(
    "text",
    [
        "谢谢是什么意思",
        "把谢谢翻译成英文",
        "他说谢谢你的陪伴",
        "谢谢你但是请帮我翻译这句话",
        "请复述刚才的谢谢",
        "这故事里他说谢谢",
    ],
)
def test_quotes_meta_requests_and_overlong_inputs_do_not_use_courtesy_head(text):
    assert propose(text, 1, 0) is None


def test_surface_variants_are_distinct_and_neutral():
    lines = [propose("谢谢你的陪伴。", 1, variant).text for variant in range(4)]
    assert len(set(lines)) == 4
    assert all("喜欢" not in line and "在意你" not in line for line in lines)
