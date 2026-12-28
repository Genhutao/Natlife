from natlife.occasion_bank import OccasionBank, retention_floor, supplement_event
from natlife.occasion_model import Reading
from natlife import salient_memory


def test_salient_statement_requires_committed_past_event():
    text = "今天我和小林彻底吵架到分手，心里非常难过。"
    assert salient_memory.statement(text)
    assert (salient_memory.person(text), salient_memory.activity(text), salient_memory.feeling(text)) == (
        "小林", "吵架", "非常难过"
    )
    assert not salient_memory.statement("如果我和小林分手会怎么样？")
    assert not salient_memory.statement("我想和小林吵架。")
    assert not salient_memory.statement("分手是什么意思？")
    assert salient_memory.question("之前小林发生了什么让我非常难过？")
    assert salient_memory.question("小林那次为什么吵架？")
    assert not salient_memory.question("分手是什么意思？")
    assert not salient_memory.question("如果我和小林分手会怎样？")


def test_salient_event_gets_typed_cells_and_specific_cue_floor():
    base = Reading("record", "none", 0, 0, 0, ("小林彻", "分手", "", "", ""), 0.65, ())
    typed = supplement_event(base, "今天我和小林彻底吵架到分手，心里非常难过。")
    assert typed.words[0] == "小林" and typed.words[1] == ""
    assert typed.words[3] == "吵架" and typed.words[4] == "非常难过"
    anchors = type("Focus", (), {"anchors": (type("Anchor", (), {"field": "person"})(),)})()
    generic = type("Focus", (), {"anchors": ()})()
    assert retention_floor(anchors) == 0.10 and retention_floor(generic) == 0.16
