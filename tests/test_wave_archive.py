"""Check the boundary between post-review additions and inherited holdouts."""

import json
import sqlite3
from collections import Counter

import pytest

from natlife import wave_archive as wave


def row(tag, part=None, first=None, last=None, mid=None):
    prompts = [first or "起始" + tag, mid or "中途" + tag, last or "结尾" + tag]
    value = dict(
        uid=tag,
        family="dialogue",
        source="studio2",
        dialogues=[[dict(u=q, a="好") for q in prompts]],
        lengths=[40],
    )
    return value if part is None else dict(value, part=part)


def test_append_preserves_holdout_and_excludes_exact_prior_dev_followups():
    prior = [row("甲", "train"), row("乙", "dev"), row("丙", "dev")]
    pool = [row(str(i)) for i in range(24)] + [
        row("重复", first="起始乙"),
        row("隐藏", mid="结尾乙"),
        row("旧结尾", last="结尾甲"),
    ]
    counts = Counter()
    full, kept, fresh = wave.extend(pool, prior, set(), counts)
    assert all(x in kept for x in prior[1:])
    assert len(fresh) == 24 and len(full) == 24 + len(kept)
    assert counts["prior_prompt"] == 3
    assert {r["part"] for r in fresh} == {"train", "dev"}
    assert all(wave.ending(r) not in {wave.ending(v) for v in prior} for r in fresh)
    with pytest.raises(ValueError):
        wave.extend([row("甲")], prior, set(), Counter())


def test_review_arriving_after_frozen_boundary_cannot_change_this_wave(monkeypatch):
    db = sqlite3.connect(":memory:")
    db.execute("create table accepted(uid,version,serial,seed,level,payload,family,model)")
    monkeypatch.setattr(wave, "split_for", lambda _: "train")
    name = "deepseek-v4.1-flash-1214"
    text = json.dumps(row("例")["dialogues"][0])
    for i in range(3):
        db.execute(
            "insert into accepted values (?,?,?,?,?,?,?,?)",
            (f"p{i}", "studio2", i, 7, 0, text, "toy", name),
        )
    for i in range(3):
        mark = json.dumps(dict(total=3, quality=(3 if i == 1 else 5), keep=2))
        db.execute(
            "insert into accepted values (?,?,?,?,?,?,?,?)",
            (f"g{i}", "judge1", i, 7, f"p{i}", mark, "toy", name),
        )
    stats = Counter()
    rows = list(wave.additions(db, 7, 0, 4, 5, stats))
    assert [x["uid"] for x in rows] == ["p0"]
    assert len(rows[0]["dialogues"][0]) == 2
    assert stats["missing"] == stats["ungraded"] == stats["review_rejected"] == 1
    assert len(list(wave.additions(db, 7, 0, 4, 6, Counter()))) == 2
    db.execute("insert into accepted select * from accepted where uid='g0'")
    with pytest.raises(ValueError):
        list(wave.additions(db, 7, 0, 4, 7, Counter()))
    db.close()
