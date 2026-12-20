import json
from datetime import date
from pathlib import Path

from natlife.code_challenge import parse
from natlife.life_memory import LifeMemory
from natlife.recall_cues import strength
from natlife.situated import Situated, emotion_event
from natlife.web_life import choose


def test_affect_inertia_and_reset():
    state = Situated()
    for expected, q in enumerate(["我今天太开心了", "我很生气", "今天心里难过", "我担心明天"]):
        assert state.observe(q) == expected
    assert state.observe("唉") == 3
    assert state.observe("换个话题，介绍一下春天。") is None
    assert emotion_event("我已经不紧张了。") is None
    state.clear()
    assert state.seed() is None
    state.observe("我想学摄影，怎么入门？")
    for _ in range(4):
        seed = state.seed()
        assert "摄影" in seed and "摄影" in state.review(seed, "完全无关的内容")
    assert state.seed() is None
    state.observe("我不想存这条记录", store=False)
    assert not state.history


def test_cued_time_and_forgetting(tmp_path):
    db = LifeMemory(tmp_path)
    today = date(2026, 12, 26)
    try:
        for text in (
            "昨天中午我吃了鸡蛋。",
            "昨天晚上我吃了饺子。",
            "24天前中午我在杏花楼吃了砂锅。",
            "24天前我和同学争吵了。",
        ):
            assert db.remember(text, today)
        assert "鸡蛋" in db.recall("昨天中午吃了啥？", today).text
        assert "饺子" not in db.recall("昨天中午吃了啥？", today).text
        assert db.recall("24天前中午吃的啥？", today).kind == "L2 需要线索"
        evidence = db.recall("24天前中午吃的啥，线索是杏花楼？", today)
        assert "砂锅" in evidence.text
        assert not db.recall("24天前中午吃的啥，线索是梨花楼？", today).ids
        assert "同学" in db.recall("24天前我和谁争吵了？", today).text
        assert db.forget(evidence.ids[0]) and db.cues.weights is None
        assert not db.recall("24天前中午吃的啥，线索是杏花楼？", today).ids
        assert strength("难忘", 24) > strength("吃饭", 24) > strength("吃饭", 24, 10)
    finally:
        db.close()


def test_code_has_no_fake_pass():
    assert parse("def solve(a):\n    return a") == "requires_judge"
    assert choose([dict(role="user", content="用 Python 写一个函数。")]) == "python"
    results = Path(__file__).resolve().parents[1] / "natlife" / "results"

    def read(tag):
        return json.loads((results / (tag + ".json")).read_text(encoding="utf8"))

    cases = read("code_python40")
    report = read("code_counterexamples")
    assert report["adapter_sha"] == cases["sha256"]
    assert report["failed"] == len(cases["cases"])
    assert read("cue_memory")["passed"]
