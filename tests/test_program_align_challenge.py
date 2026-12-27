"""Challenge accounting, using only synthetic prompts and fabricated judge records."""

from copy import deepcopy

import pytest

from natlife import program_align_challenge as challenge
from natlife.program_provenance import fingerprint


def fixture():
    texts = [f"合成练习第{i}题" for i in range(20)]
    answers = {
        branch: [
            {
                "question_sha256": fingerprint(q),
                "answer": "",
                "diag": {"mode": mode, "ended": False},
            }
            for q in texts
        ]
        for branch, mode in zip(challenge.BRANCHES, challenge.MODES, strict=True)
    }
    return texts, answers


def test_seal_validates_order_modes_count_and_branch_membership():
    texts, replies = fixture()
    challenge.submissions(replies, texts)
    with pytest.raises(ValueError, match="size"):
        challenge.submissions(replies, texts[:-1])
    with pytest.raises(ValueError, match="size"):
        challenge.submissions(replies, [texts[0]] * 20)
    with pytest.raises(ValueError, match="query"):
        challenge.submissions(replies, list(reversed(texts)))
    with pytest.raises(ValueError, match="model"):
        challenge.submissions(dict(reversed(list(replies.items()))), texts)
    replies["aligned"][0]["diag"]["mode"] = "program_reason_revision"
    with pytest.raises(ValueError, match="query"):
        challenge.submissions(replies, texts)


def records():
    texts, branches = fixture()
    proposals = branches["language"]
    training = "def solve(a):\n    return a + 3"
    screen = challenge.base.TrainingScreen([("旧例题", training, "test")])
    controls = {challenge.family(training)}
    problems, judgments = [], []
    for i, (q, reply) in enumerate(zip(texts, proposals, strict=True)):
        code = (
            [
                "def solve(a):\n    return a * a",
                training,
                "def solve(v):\n    return v + 8",
                "def solve(a):\n    return a * a",
                "def solve(",
            ][i]
            if i < 5
            else ""
        )
        reply["answer"] = code
        reply["diag"]["ended"] = i != 3 and bool(code)
        n = 68 + int(i < 13)
        problems.append((q, q, [None] * n, {}))
        judgments.append(
            {
                **deepcopy(reply),
                "submission": fingerprint(code),
                "origin": screen.check(q, q, code),
                "static": challenge.base.clean(code),
                "status": "small_cases_passed" if i < 4 else "syntax",
                "passed": n if i < 4 else 0,
                "total": n,
            }
        )
    return judgments, proposals, problems, screen, controls


def test_complete_grounded_nonoverlap_only_and_fixed_denominator():
    result = challenge.reviewed(*records())
    assert result["questions"] == 20
    assert result["samples"] == 1373
    assert result["passed"] == 4
    assert result["independent_candidates"] == 1
    assert [r["index"] for r in result["items"] if r["independent_candidate"]] == [0]
    assert result["items"][1]["overlap"] and result["items"][2]["overlap"]
    assert result["items"][4]["status"] == "syntax"


def test_declared_pass_must_cover_every_example_and_match_submission():
    args = records()
    args[0][0]["passed"] -= 1
    with pytest.raises(ValueError, match="success"):
        challenge.reviewed(*args)
    args = records()
    args[1][0]["answer"] = ""
    with pytest.raises(ValueError, match="submission"):
        challenge.reviewed(*args)
    args = records()
    args[0][0]["static"] = False
    with pytest.raises(ValueError, match="static"):
        challenge.reviewed(*args)
