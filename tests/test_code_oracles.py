from natlife.code_challenge import TASKS
from natlife.code_counterexamples import REVIEWED
from natlife.code_oracles import ORACLES, examples


def test_manual_answers_and_original_counterexamples():
    assert len(ORACLES) == len(TASKS) == 10
    controls = [
        [1, 3, -1, 1],
        [0, 2, 1, 0],
        [0, 10, 0, 10],
        ["aa", "", "ab", "aa"],
        [False, True, True, True, True],
        [18, 0, 3, 6],
        [[0], [0, 1, 2], [], [1]],
        [3, 1, 0, 0],
        [3, 7, 0, 0],
        [1, 3, 3, 0],
    ]
    for i, control in enumerate(controls):
        assert [expected for _, expected in examples(i, count=0)] == control
        assert len(list(examples(i))) == len(control) + 64
        assert list(examples(i, seed=43)) == list(examples(i, seed=43))
    for i, (_, args, expected) in REVIEWED.items():
        assert ORACLES[i](*args) == expected
