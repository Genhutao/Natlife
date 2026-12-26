import argparse
import json
import sqlite3
from pathlib import Path

import pytest

from natlife import day_release, resonance_teacher, studio_collect
from natlife.day_voice import SLOTS, Resonance, render


def test_token_ceiling_and_ranges_are_shared_by_both_passes(monkeypatch):
    calls = []

    def run(a):
        calls.append((a.start, a.count, a.judge, a.batch, a.limit, a.global_limit))
        return a.start == 203 and a.judge

    monkeypatch.setattr(studio_collect, "run", run)
    args = argparse.Namespace(
        start=3, count=408, judge=False, batch="test", limit=9876, global_limit=9999
    )
    studio_collect.synthesize_and_grade(args)
    assert calls == [(i, 200, j, "test", 9876, 9999) for i in (3, 203) for j in (False, True)]
    assert not args.judge and args.start == 3


def test_review_must_match_task_and_individual_slots():
    gen = resonance_teacher.form_task(3, 555)
    responses = [
        "好在你从【甲】找回了【物】呀。",
        "【甲】的【物】竟然让你找到了！",
        "总算找到【物】了，原来在【甲】。",
        "你在【甲】找到了你找的东西。",
    ]
    rows = resonance_teacher.extract(gen, json.dumps(responses))
    assert len(rows) == 3 and all(x[0] == resonance_teacher.opening(3) for x in rows)
    audit = resonance_teacher.review_task(3, 555, rows)
    with pytest.raises(ValueError):
        resonance_teacher.parse_review(audit, json.dumps(["好"]))
    choices = [resonance_teacher.expected(3), "不明", "其他"]
    assert resonance_teacher.parse_review(audit, json.dumps(choices)) == choices
    db = sqlite3.connect(":memory:")
    db.execute("create table accepted(serial,uid,seed,version,model,payload)")
    for task, payload in ((gen, rows), (audit, choices)):
        db.execute(
            "insert into accepted values(?,?,?,?,?,?)",
            (3, task.uid, 555, task.version, "teacher", json.dumps(payload)),
        )
    assert list(resonance_teacher.accepted(db, 555, 5)) == [(3, *rows[0])]
    db.execute("update accepted set payload='[]' where version=?", (gen.version,))
    with pytest.raises(ValueError):
        list(resonance_teacher.accepted(db, 555, 5))
    db.close()


def test_release_review_uses_strict_one_based_indices():
    task = day_release.review_task(2, 88, ["一", "二", "三"])
    assert day_release.parse_review(task, "[1,3]") == ["好", "差", "好"]
    assert day_release.parse_review(task, "[]") == ["差"] * 3
    for invalid in ("[0]", "[1,1]", "[true]", "[4]", "[1.0]", "{}"):
        with pytest.raises(ValueError):
            day_release.parse_review(task, invalid)


def test_slots_are_not_interchangeable():
    who, obj, value = SLOTS
    assert render(f"{who}在{value}找到{obj}", ("青禾", "录音笔", "门口")) == "青禾在门口找到录音笔"
    assert render(value, ("青禾", "录音笔", "门口")) is None
    assert render(value + value, ("我", "", "门口")) is None
    assert render(value, ("我", "", obj)) is None


def test_real_release_voice_does_not_replay_identifying_slots():
    p = Path("natlife/adapters/day_voice_v2.pt")
    if not p.exists():
        pytest.skip("requires day voice weights")
    voice = Resonance.load("v2")
    for k, who, action, tone in voice.available:
        if action != "retract":
            continue
        for v in range(3):
            s = voice.express(
                k,
                (
                    "白莺" if who else "" if k == "heard" else "我",
                    "纸灯" if k == "where" else "",
                    "北园",
                ),
                "withdraw",
                False,
                {"light": "happy", "warm": "sad"}.get(tone),
                v,
            )
            assert s and not any(phrase in s for phrase in ("白莺", "纸灯", "北园", *SLOTS))
