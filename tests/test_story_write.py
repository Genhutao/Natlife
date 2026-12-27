import pytest

from natlife.listening_course import split
from natlife.listening_teacher import RULES
from natlife.story_write_course import (
    BRIEF,
    CORPUS,
    draw,
    encounters,
    language,
    partition,
)


def row(i):
    return [
        "开场",
        f"场地{i}",
        f"心情{i}",
        f"反转甲{i}",
        f"反转乙{i}",
        "我的事如何",
        f"感受{i}",
        f"建议{i}",
    ]


def test_one_changed_observation_per_pair():
    assert set(BRIEF) == {t[0] for t in RULES}
    assert len(set(BRIEF.values())) == len(BRIEF)
    for i in range(24, 144):
        x, y = encounters(i, row(i), "结果？")
        assert x.question == y.question and x.answer != y.answer
        assert x.events[:-1] == y.events[:-1] and x.events[-1] != y.events[-1]
        assert x.events[-1] == row(i)[3] and y.events[-1] == row(i)[4]
        assert not any(a in x.events for a in row(i)[5:])


def test_causal_collisions_are_excluded_without_breaking_pairs():
    train = [i for i in range(24, 124) if split(i, CORPUS) > 1]
    dev = next(i for i in range(24, 124) if split(i, CORPUS) == 1)
    hold = next(i for i in range(24, 124) if split(i, CORPUS) == 0)
    group = [(i, row(i)) for i in train] + [(dev, row(dev)), (hold, row(hold))]
    group[0][1][3] = row(dev)[4] + "！"
    group[1][1][4] = row(hold)[3]
    group[2][1][1:4] = group[3][1][1:4]
    pools, report = partition(group)
    assert report["counts"]["collision"] == 2 and report["counts"]["duplicate"] == 1
    target = len(train) - 3
    seen = draw(pools, 841, target)
    assert seen == draw(pools, 841, target)
    assert {i for i, p in seen} == set(train) - {train[0], train[1], train[3]}
    with pytest.raises(ValueError):
        draw(pools, 841, target + 1)
    with pytest.raises(ValueError):
        partition(group + group[:1])


def test_free_dialogue_only_teaches_the_last_response():
    from neural.tokenizer import EOS_ID

    from natlife.distill import messages_to_prompt_ids
    from natlife.model import load_bytebpe_tokenizer
    from natlife.native_train import example

    tok = load_bytebpe_tokenizer()
    p = row(50)
    batch = language(tok, p)
    assert not batch.contrast and len(batch.inputs) == 2
    for j, (part, pair) in enumerate(zip(batch.inputs, encounters(50, p, p[5]), strict=True)):
        msgs, _ = example(pair)
        assert all(m["content"] == "" for m in msgs if m["role"] == "assistant")
        prompt = messages_to_prompt_ids(tok, msgs)
        assert list(part.tokens[: len(prompt)]) == list(prompt)
        assert list(part.targets) == list(tok.encode(p[6 + j], allow_special=False)) + [EOS_ID]
        assert len(part.lengths) == 1
