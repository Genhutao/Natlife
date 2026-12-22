from natlife.twin_probe import evaluate, pairs, score


def test_twin_intervention_keeps_questions_and_answer_choices():
    for x in pairs(31209, 160):
        u, v, z = x["inputs"]
        assert u != v and sorted(u) == sorted(v) and len(z) < len(u)
        assert "\0" not in u + v
        for index, (a, b) in enumerate(x["answers"]):
            assert a in u and b in v
            if index < 2:
                assert a != b
            else:
                assert a == b and a in z
        ideal = list(map(list, zip(*x["answers"], strict=True))) + [["", "", ""]]
        t = score(x, ideal)
        assert t["correct_both"] == 2 and t["stable_both"] == 1 and t["perfect"] == 1
        t = score(x, [ideal[0], ideal[0], ideal[1]])
        assert t["perfect"] == t["correct_both"] == 0
        assert t["unchanged_output"] == t["missing_contains_either"] == 2
        t = score(x, [ideal[1], ideal[0], ideal[2]])
        assert t["wrong_way"] == 2 and t["correct_both"] == 0


def test_twin_feeds_predictions_never_labels():
    cases = list(pairs(220, 5))

    def respond(histories):
        for j, h in enumerate(histories):
            assert all(p == {"role": "assistant", "content": f"generated_{j}"} for p in h[1::2])
            assert h[-1]["role"] == "user"
            if len(h) > 1:
                assert all(
                    x["content"] == h[-1]["content"]
                    for line in histories[j // 3 * 3 : j // 3 * 3 + 3]
                    for x in line[-1:]
                )
        return [f"generated_{j}" for j in range(len(histories))]

    records = list(evaluate(cases, respond, 3))
    assert len(records) == 5
    assert all(item["counts"]["full_exact"] == 0 for item in records)
