"""Offline regression tests for studio collection, grading and prefix snapshots."""

import json
import sys
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from types import SimpleNamespace

import pytest

from natlife import studio, studio_collect as collect, studio_grade as grade
from natlife import studio_train as train, synthetic_long as long

AUTH = ("https://example.invalid", "synthetic-only", "dummy-model")
USAGE = dict(prompt_tokens=21, completion_tokens=9, total_tokens=30)
CHAT = [
    dict(u="纸风车放哪儿了？", a="我先把它收进了抽屉。"),
    dict(u="后来呢？", a="后来小松把它装进了背包。"),
    dict(u="哪个包？", a="那个白色的帆布背包。"),
    dict(u="谢谢。", a="不客气，记得把拉链拉上。"),
]


@pytest.fixture(autouse=True)
def offline(monkeypatch, tmp_path):
    # No credential lookup, network, workspace DB, real model, or saved tokenizer.
    def blocked(*args, **kwargs):
        pytest.fail("unexpected external request or credential lookup")

    monkeypatch.setattr(collect.requests.sessions.Session, "request", blocked)
    monkeypatch.setattr(collect, "credentials", blocked)
    monkeypatch.setattr(collect, "HOME", tmp_path)
    monkeypatch.setattr(train, "HOME", tmp_path)


@pytest.fixture
def ledger(tmp_path):
    with closing(collect.Ledger(tmp_path / "usage.sqlite3")) as book:
        yield book


def begin(book, task, batch="alpha", limit=10**6, global_limit=10**6, attempts=2):
    return book.begin(task, AUTH[2], batch, limit, global_limit, attempts)


def accept(book, task, payload):
    entry = begin(book, task)
    assert type(entry) is int
    assert not book.end(entry, task, AUTH[2], "ok", USAGE, payload)


def response(status=200, text=None, finish="stop"):
    choice = dict(finish_reason=finish, message=dict(content=text))
    return SimpleNamespace(status_code=status, json=lambda: dict(usage=USAGE, choices=[choice]))


def test_failed_attempt_is_charged_then_retry_commits_once(tmp_path, monkeypatch):
    answers = iter([collect.requests.exceptions.Timeout(), response(text=json.dumps(CHAT))])
    calls = []

    def post(url, **kwargs):
        assert url == AUTH[0] and kwargs["allow_redirects"] is False
        calls.append(kwargs["json"]["messages"])
        out = next(answers)
        if isinstance(out, Exception):
            raise out
        return out

    monkeypatch.setattr(collect, "credentials", lambda _: AUTH)
    monkeypatch.setattr(collect.requests, "post", post)
    args = SimpleNamespace(
        credentials=None, seed=27138, start=0, count=1, batch="retry", attempts=2,
        limit=100000, global_limit=200000, workers=1, reason=False, judge=False, long=False,
    )
    collect.run(args)
    collect.run(args)
    assert len(calls) == 2 and calls[0] == calls[1]
    with closing(collect.Ledger(tmp_path / "usage.sqlite3")) as book:
        records = book.db.execute("select status,reserved,charged from requests order by id").fetchall()
        assert records[0][0] == "timeout" and records[0][1] == records[0][2] > 0
        assert records[1][0] == "ok" and records[1][2] == 30
        assert book.stats("retry")["charged"] == records[0][1] + 30
        assert book.db.execute("select count(*) from accepted").fetchone()[0] == 1
        assert begin(book, studio.form_task(0), batch="next") == "existing"


@pytest.mark.parametrize("bad", [
    response(302), response(429), response(text=json.dumps(CHAT), finish="length"),
    response(text="not json"), response(text=json.dumps([*CHAT, dict(u="再说一次", a=AUTH[1])])),
    collect.requests.exceptions.ConnectionError(),
])
def test_failed_response_never_returns_samples(monkeypatch, bad):
    def post(url, **kwargs):
        if isinstance(bad, Exception):
            raise bad
        return bad

    monkeypatch.setattr(collect.requests, "post", post)
    status, _, result = collect.query(AUTH, studio.form_task(0))
    assert status != "ok" and result is None


@pytest.mark.parametrize("cost", [
    {}, None, dict(USAGE, completion_tokens=True), dict(USAGE, total_tokens=28),
    dict(USAGE, prompt_tokens=-1), dict(USAGE, total_tokens=0),
])
def test_unusable_usage_keeps_full_reservation(ledger, cost):
    task = studio.form_task(0)
    entry = begin(ledger, task)
    reserved = ledger.stats("alpha")["charged"]
    ledger.end(entry, task, AUTH[2], "format", cost, None)
    assert ledger.stats("alpha")["charged"] == reserved > 0
    assert begin(ledger, task, attempts=1) == "skipped"
    assert ledger.db.execute("select count(*) from accepted").fetchone()[0] == 0


def test_settlement_is_bound_to_uid_and_model_and_cannot_be_repeated(ledger):
    task = studio.form_task(0)
    entry = begin(ledger, task)
    before = ledger.stats("alpha")
    for other, model in ((studio.form_task(1), AUTH[2]), (task, "different-model")):
        with pytest.raises(ValueError):
            ledger.end(entry, other, model, "ok", USAGE, CHAT)
        assert ledger.stats("alpha") == before
    ledger.end(entry, task, AUTH[2], "ok", USAGE, CHAT)
    with pytest.raises(ValueError):
        ledger.end(entry, task, AUTH[2], "network", {}, None)
    assert ledger.stats("alpha")["charged"] == USAGE["total_tokens"]
    assert ledger.db.execute("select uid from accepted").fetchall() == [(task.uid,)]


def test_overspent_request_is_reported_and_failure_payload_is_not_accepted(ledger):
    task = studio.form_task(0)
    entry = begin(ledger, task)
    n = ledger.stats("alpha")["charged"] + 1
    cost = dict(USAGE, completion_tokens=n - USAGE["prompt_tokens"], total_tokens=n)
    assert ledger.end(entry, task, AUTH[2], "incomplete", cost, CHAT)
    assert ledger.stats("alpha")["charged"] == n
    assert begin(ledger, studio.form_task(1), global_limit=n) == "budget"
    assert ledger.db.execute("select count(*) from accepted").fetchone()[0] == 0


def test_batch_and_global_limits_count_previous_failures_and_inflight(ledger, monkeypatch):
    task = studio.form_task(0)
    entry = begin(ledger, task)
    reservation = ledger.stats("alpha")["charged"]
    ledger.end(entry, task, AUTH[2], "network", {}, None)
    assert begin(ledger, task, limit=2 * reservation - 1) == "budget"
    assert begin(ledger, task, "beta", global_limit=2 * reservation - 1) == "budget"
    monkeypatch.setattr(collect, "MAX_TOKENS", 2 * reservation - 1)
    assert begin(ledger, task, "beta") == "budget"
    monkeypatch.setattr(collect, "MAX_TOKENS", 2 * reservation)
    assert type(begin(ledger, task, "beta", limit=reservation)) is int
    assert ledger.stats("beta")["all_batches"] == 2 * reservation
    assert begin(ledger, studio.form_task(1), "gamma") == "budget"


def test_two_connections_cannot_reserve_same_task_twice(ledger, tmp_path):
    task = studio.form_task(0)
    with closing(collect.Ledger(tmp_path / "usage.sqlite3")) as other:
        with ThreadPoolExecutor(max_workers=2) as pool:
            a = pool.submit(begin, ledger, task, "alpha")
            b = pool.submit(begin, other, task, "beta")
            assert sum(type(f.result()) is int for f in (a, b)) == 1
    assert ledger.db.execute("select count(*) from requests").fetchone()[0] == 1


def test_parallel_reservations_respect_one_global_ceiling(ledger, tmp_path):
    tasks = [studio.form_task(i) for i in range(10)]
    cap = max(len(json.dumps(t.messages, ensure_ascii=False).encode()) + t.cap + 512 for t in tasks)
    with closing(collect.Ledger(tmp_path / "usage.sqlite3")) as other:
        def reserve(i):
            return begin((ledger, other)[i % 2], tasks[i], "batch" + str(i), global_limit=cap)

        with ThreadPoolExecutor(max_workers=5) as pool:
            ids = list(pool.map(reserve, range(len(tasks))))
    assert sum(type(i) is int for i in ids) == 1
    assert ledger.stats("batch0")["all_batches"] <= cap


@pytest.mark.parametrize("row", [
    CHAT[0], dict(u="另一问", a="另一问"), dict(u="再问", a="<think>隐藏内容"),
    dict(u="再问", a=" "), dict(u=3, a="数值"), dict(u="再问", a="答", extra=True),
    dict(u="再问", a="你自己可以试试再问一次呀。"),
])
def test_chat_rejects_duplicates_contamination_and_malformed_rows(row):
    base = CHAT + [dict(u="先问", a="你自己可以试试再问一次呀。")]
    with pytest.raises(ValueError):
        studio.parse_chat(json.dumps([*base, row]))


def test_judgment_is_bound_to_source_and_only_good_prefix_is_retained(ledger):
    for i in range(5):
        accept(ledger, studio.form_task(i), CHAT)
    judges = list(grade.tasks(ledger.db, 0, 4, 27138))
    assert len(judges) == 4 and not list(grade.tasks(ledger.db, 0, 5, 9876))
    for judge, (keep, quality) in zip(judges, ((2, 5), (4, 3), (0, 5), (4, 4)), strict=True):
        assert judge.level == studio.form_task(judge.serial).uid
        data = dict(keep=keep, quality=quality, issue="内容有误" if keep < len(CHAT) else "")
        accept(ledger, judge, grade.parse_score(judge, json.dumps(data)))
    rows = list(train.scenes(ledger.db, max_index=5))
    assert [(r[0], r[3]) for r in rows] == [
        (studio.form_task(0).uid, CHAT[:2]), (studio.form_task(3).uid, CHAT)
    ]
    assert not list(train.scenes(ledger.db, min_index=1, max_index=3))


@pytest.mark.parametrize("patch", [
    dict(keep=True), dict(keep=5), dict(quality=2.5), dict(quality=6), dict(keep=-1),
    dict(extra="无关字段"), dict(issue="有问题"), dict(keep=3, issue=" "),
    dict(keep=2, issue="错" * 21), dict(keep=3, issue=1),
])
def test_invalid_grade_does_not_reach_training(ledger, patch):
    accept(ledger, studio.form_task(0), CHAT)
    judge = next(grade.tasks(ledger.db, 0, 1, 27138))
    with pytest.raises(ValueError):
        grade.parse_score(judge, json.dumps(dict(keep=4, quality=4, issue="") | patch))


@pytest.mark.parametrize("bad_mark", [
    dict(total=3, keep=1, quality=4), dict(total=4, keep=5, quality=5),
    dict(total=4, keep=-1, quality=5), dict(total=4, keep=True, quality=5),
    dict(total=4, keep=2, quality=6), dict(total=4, keep=1, quality=4.0),
    dict(total=4, keep=1), ["invalid"],
])
def test_training_skips_corrupt_stored_grades(ledger, bad_mark):
    accept(ledger, studio.form_task(0), CHAT)
    judge = next(grade.tasks(ledger.db, 0, 1, 27138))
    accept(ledger, judge, bad_mark)
    assert not list(train.scenes(ledger.db, max_index=1))


def test_every_long_family_and_length_has_reproducible_grounded_answers():
    observed = set()
    for i in range(25):
        t = long.form_task(i)
        world = long.build(i, t.seed)
        observed.add((world["kind"], world["level"]))
        answers = []
        for q in world["questions"]:
            text = "".join(world["lines"][s] for s in q["sources"])
            assert q["expected"] in text
            answers.append(q["expected"])
        pairs = long.parse_grounded(t, json.dumps(answers))
        assert pairs[0]["u"].startswith("".join(world["lines"]))
        assert [p["a"] for p in pairs] == answers
        assert t.uid == long.form_task(i).uid
    assert len(observed) == 25


@pytest.mark.parametrize("tamper", ["wrong", "decoy", "negation", "excluded", "ambiguous"])
def test_long_rejects_false_or_ambiguous_answers_even_if_name_is_present(tamper):
    task = long.form_task(20)
    questions = long.build(task.serial, task.seed)["questions"]
    answers = [q["expected"] for q in questions]
    correct, decoy = answers[0], questions[0]["other"][0]
    answers[0] = {
        "wrong": decoy, "decoy": correct + "或" + decoy, "negation": "不在" + correct,
        "excluded": correct + "已排除", "ambiguous": correct + "或梅花亭",
    }[tamper]
    with pytest.raises(ValueError):
        long.parse_grounded(task, json.dumps(answers))


@pytest.fixture
def fake_tokenizer(monkeypatch):
    # The snapshot logic sees one token per character and one token per message boundary.
    class Tokenizer:
        def encode(self, text, *, allow_special):
            assert not allow_special
            return list(text)

    def prompt_ids(_tok, messages):
        return list("|".join(m["content"] for m in messages))

    tok = Tokenizer()
    monkeypatch.setitem(sys.modules, "natlife.model", SimpleNamespace(load_bytebpe_tokenizer=lambda: tok))
    monkeypatch.setitem(sys.modules, "natlife.distill", SimpleNamespace(messages_to_prompt_ids=prompt_ids))
    return tok


def test_context_and_targets_are_not_truncated(fake_tokenizer):
    examples = list(train.examples(CHAT, fake_tokenizer))
    assert len(examples) == len(CHAT)
    assert examples[1]["messages"] == [
        dict(role="user", content=CHAT[0]["u"]), dict(role="assistant", content=CHAT[0]["a"]),
        dict(role="user", content=CHAT[1]["u"]),
    ]
    assert examples[1]["target"] == CHAT[1]["a"]
    assert list(train.examples(CHAT, fake_tokenizer, max_tokens=examples[1]["n"] - 1)) == examples[:1]
    assert list(train.examples(CHAT, fake_tokenizer, max_tokens=examples[0]["n"] - 1)) == []


def test_snapshot_deduplication_conflicts_and_splits(tmp_path, ledger, fake_tokenizer):
    def sample(number):
        return [dict(u=f"初始记录{number}", a="我看过了。"), dict(u="有补充吗？", a="没有。")]

    first = sample(0)
    split = train.split_for(first)
    second = next(rows for i in range(1, 200) if train.split_for(rows := sample(i)) != split)
    punctuated = [dict(first[0], u=" " + first[0]["u"] + "？"), first[1]]
    assert train.split_for(punctuated) == split
    follow = dict(u="然后呢？", a="把选好的放进盒子。")
    conflict = [dict(u="先拿哪一个？", a="拿绿色。"), follow]
    opposite = [dict(u=conflict[0]["u"], a="拿红色。"), follow]
    scenes = [first, first, second, punctuated, conflict, opposite]
    for i, rows in enumerate(scenes):
        accept(ledger, studio.form_task(i), rows)
    for judge in grade.tasks(ledger.db, 0, len(scenes), 27138):
        n = len(scenes[judge.serial])
        accept(ledger, judge, dict(keep=n, quality=5, total=n))
    dest = tmp_path / "snapshot"
    stats = train.write_snapshot(dest, len(scenes), max_tokens=100)
    assert stats["conflicts"] == 1
    prompts, scene_ids = {}, {}
    for group in ("train", "holdout"):
        lines = dest.with_suffix("." + group + ".jsonl").read_text(encoding="utf8").splitlines()
        items = [json.loads(line) for line in lines]
        assert len(items) == stats[group]["items"] > 0
        excluded = {"拿绿色。", "拿红色。", follow["a"]}
        assert all(item["target"] not in excluded for item in items)
        assert all(m["content"] not in excluded for item in items for m in item["messages"])
        prompts[group] = {json.dumps(item["messages"], sort_keys=True) for item in items}
        scene_ids[group] = {item["meta"]["scene"] for item in items}
        assert len(prompts[group]) == len(items)
        assert stats[group]["multiturn"] > 0
    assert not prompts["holdout"] & prompts["train"]
    assert not scene_ids["holdout"] & scene_ids["train"]
    assert len(prompts["train"] | prompts["holdout"]) == 6
    assert train.write_snapshot(dest, len(scenes), max_tokens=100) == stats
    with pytest.raises(ValueError):
        train.write_snapshot(dest, len(scenes), max_tokens=1)


def test_teacher_override_only_changes_model():
    assert collect.select_teacher(AUTH, None) == AUTH
    assert collect.select_teacher(AUTH, "other-version") == (*AUTH[:2], "other-version")
    for name in ("", AUTH[1], "bad name", "name\nleak"):
        with pytest.raises(ValueError):
            collect.select_teacher(AUTH, name)


def test_running_totals_migrate_and_track_legacy_writers(tmp_path):
    path = tmp_path / "usage.sqlite3"
    with closing(collect.Ledger(path)) as book:
        t = studio.form_task(91)
        first = begin(book,t)
        reserve = book.stats("alpha")["all_batches"]
        assert reserve>0
        # A second process opens a prepopulated ledger with one outstanding call.
        with closing(collect.Ledger(path)) as new:
            assert new.stats("alpha")["all_batches"]==reserve
            assert begin(new,studio.form_task(92),global_limit=reserve)=="budget"
            book.end(first,t,AUTH[2],"format",USAGE,None)
            settled=USAGE["total_tokens"]
            assert new.stats("alpha")["all_batches"]==settled
            assert type(begin(new,t,batch="beta")) is int
            assert book.stats("beta")["all_batches"]==settled+reserve
            assert begin(book,studio.form_task(93),global_limit=settled+reserve)=="budget"
            assert book.db.execute("select sum(charged) from requests").fetchone()[0]==settled+reserve
