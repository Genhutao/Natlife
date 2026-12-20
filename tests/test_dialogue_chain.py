import hashlib
import json
from datetime import date
from pathlib import Path

from natlife.dialogue_chain import CASES, assess
from natlife.dialogue_focus import relocation, subject_boundary
from natlife.life_memory import LifeMemory

ROOT = Path(__file__).resolve().parents[1] / "natlife"


def test_scoring_detects_inversion_and_echo():
    assert "conflict" in assess("你想一个人待着", "一个人", "你想一个人", [])
    assert "echo" in assess("你冲动做事！", "冲动", "", [("你怎么看", "你冲动做事。")])
    assert assess("我误解了。", "误解", "冲动", []) == []


def test_boundary_and_reference():
    def u(q):
        return dict(role="user", content=q)

    old = [u("我在学拉琴"), dict(role="assistant", content="好")]
    assert subject_boundary([*old, u("换个话题，明天几点出发？")]) == [u("明天几点出发？")]
    assert subject_boundary([*old, u("别换话题，继续吧。")]) == [*old, u("别换话题，继续吧。")]
    assert relocation("我把它移到了花园。", ["我把水壶放在了窗边。", "它在哪儿？"]) == ("水壶", "花园")
    assert relocation("我把它移到了门口。", ["我把雨衣放在桌上，钢笔放在书包。"]) is None
    assert relocation("我把它移到了门口。", ["我把水壶放在了窗边。", "现在聊聊别的吧。"]) is None


def test_correction_uses_local_source_only(tmp_path):
    m = LifeMemory(tmp_path)
    day = date(2026, 3, 12)
    try:
        older = "我喜欢听摇滚。"
        latest = "我喜欢画水彩。"
        for u in (older, latest):
            assert m.remember(u, day)
        m.consolidate()
        assert m.remember("更正一下，我喜欢的是画素描。", day, users=[latest])
        assert not m.remember("我没有啊", day)
        assert not m.remember("我把它移到沙发。", day)
        m.consolidate()
        answer = m.recall("我喜欢什么？", day)
        assert "画水彩" not in answer.text and "摇滚" in answer.text and "素描" in answer.text
        assert not any("画水彩" in c.gist for c in m.rows("concept"))
        u = "我把闹钟放在了茶几。"
        assert m.remember(u, day)
        assert m.remember("后来我把它移到了卧室。", day, users=[u])
        answer = m.recall("我的闹钟在哪儿？", day)
        assert "卧室" in answer.text and "茶几" not in answer.text
    finally:
        m.close()


def test_dialogue_reports_are_replayable():
    def load(name):
        return json.loads((ROOT / "results" / (name + ".json")).read_text(encoding="utf8"))

    report = load("chain_current")
    base = load("chain_baseline")
    assert report["complete"] == len(CASES) and report["passed"] == report["total"] >= 29
    assert report["passed"] > base["passed"]
    for tag, sha in report["weights"].items():
        r = load("train_" + tag)
        assert r["sha256"] == sha
        assert (
            hashlib.sha256((ROOT.parent / r["data"].replace("\\", "/")).read_bytes()).hexdigest()
            == r["data_sha256"]
        )
    for dialog, (kind, seed, questions) in zip(report["dialogues"], CASES, strict=True):
        assert dialog["kind"] == kind and dialog["seed"] == [list(t) for t in seed]
        prior = list(seed)
        for row, (q, need, avoid) in zip(dialog["turns"], questions, strict=True):
            assert row["question"] == q
            assert not row["issues"] and not assess(row["reply"], need, avoid, prior[-2:])
            prior.append((q, row["reply"]))
