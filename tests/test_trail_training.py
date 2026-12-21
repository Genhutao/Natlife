from random import Random

from natlife.fact_train import batch
from natlife.reading_data import length, split
from natlife.trail_data import task
from natlife.trail_model import Trails, path_loss


def test_graph_intermediate_and_support():
    rng = Random(812)
    rows = [task(rng, True, 4) for _ in range(16)]
    for row in rows:
        t, l, r = row.via
        item = row.turns[t][l:r]
        assert sum(item in s for s in row.turns) == 1 + len(row.answers)
        if row.answers:
            i, left, right = row.answers[0]
            assert i != t and item in row.turns[i] and row.turns[i][left:right]
    x, q, d, *_ = batch(rows)
    net = Trails(16)
    out = net(x, q, d)
    loss = path_loss(out, x, rows)
    loss.backward()
    assert net.infer[-1].weight.grad.abs().sum() > 0


def test_boundaries_keep_source_offsets():
    s = "桥上，云端的书包在飞。" + ("🌕换个地方，在哪儿？" * 8)
    lines = list(split(s, 17))
    assert all(length(t) <= 17 and s[k : k + len(t)] == t for k, t in lines)
    assert "".join(t for _, t in lines) == s


from collections import Counter

from natlife.fact_session import Finding
from natlife.reading_audit import record
from natlife.reading_data import parse, revisions


def test_short_spans_do_not_change_document_boundaries():
    p = dict(
        context="明宇订了茶点。柳枝买了面包。",
        qas=[dict(id="a", question="柳枝买了什么？", answers=[dict(answer_start=12, text="面包")])],
    )
    p["qas"][0]["answers"][0]["answer_start"] = p["context"].index("面包")
    a = list(parse(p))
    assert len(a) == 1
    row = a[0].row
    i, l, r = row.answers[0]
    assert row.turns[i][l:r] == "面包" and "".join(row.turns) == p["context"]
    p["qas"][0]["answers"][0]["answer_start"] = 0
    assert not list(parse(p))


def test_multi_hop_does_not_credit_only_one_of_multiple_premises():
    ans = Finding("single", ("假山",), (5,), 0.97, (0.90,), bridge=1, weight=0.91)
    by = Counter()
    record(by, ans, "假山", 5, (1, 4))
    assert by["joint"] == 1 and by["intermediate"] == 1 and by["all_sources"] == 0
    record(by, ans, "假山", 5, (1,))
    assert by["all_sources"] == 1
    record(by, ans, "假山", 6, (1,))
    assert by["all_sources"] == 1 and by["accepted_joint"] == 2


def test_revisions_source_is_first_or_last_for_same_subject():
    rng = Random(400)
    for test in (True, False):
        for _ in range(60):
            item = revisions(rng, test)
            i, l, r = item.answers[0]
            x = item.turns[i][l:r]
            assert x and sum(x in t for t in item.turns) == 1
            subject = item.question.split("，")[-1][:2] if test else None
            if test:
                valid = [j for j, s in enumerate(item.turns) if s.startswith(subject)]
                assert len(valid) == 3 and i == valid[0 if item.family == "initial" else -1]
