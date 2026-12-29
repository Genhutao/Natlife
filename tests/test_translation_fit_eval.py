from natlife.translation_eval import score_translation
from natlife.translation_fit import split_rows


ROWS = [
    {"meta": {"part": "train", "target_language": "ja"}, "messages": [], "target": "こんにちは"},
    {"meta": {"part": "dev", "target_language": "ja"}, "messages": [], "target": "おはよう"},
]


def test_split_and_translation_scoring():
    train, dev = split_rows(ROWS)
    assert len(train) == 1 and len(dev) == 1
    assert score_translation("こんにちは。", "こんにちは")["exact"]
    assert score_translation("Hello!", "Hello.")["near"]
    bad = score_translation("コーヒー", "お茶")
    assert not bad["exact"] and not bad["near"]
