from unittest import TestCase

from natlife.breadth_course import episodes, teach_fork
from natlife.visit_eval import key, suite


class Tok:
    def encode(self, s, allow_special=False):
        return list(map(ord, s))

    def encode_multi_turn(self, turns):
        from neural.tokenizer import EOS_ID

        data = [1]
        for u, a in turns:
            data += [2, *map(ord, u), 4, 3]
            if a is not None:
                data += [*map(ord, a), 4]
        return [*data, EOS_ID]


class LessonTest(TestCase):
    def test_visit_exclusion(self):
        train, meta = episodes(31673, 360)
        blocked = {key(t) for _, p in suite(273176, 2) for t in p}
        items = {key(t) for group in train for t in group}
        self.assertTrue(items.isdisjoint(blocked))
        self.assertEqual(len(items), 720)
        self.assertEqual(meta["count"], 360)

    def test_one_prefix_one_copy(self):
        a = [
            dict(u="约好上课", a="几点？"),
            dict(u="三点", a="明白了"),
            dict(u="那么几点上课", a="是三点"),
        ]
        b = [a[0], dict(u="五点", a="明白了"), dict(u=a[-1]["u"], a="是五点")]
        lesson = teach_fork(Tok(), dict(dialogues=[a, b], change=1))
        left, right = lesson.inputs
        self.assertEqual(len(left.lengths), 3)
        self.assertEqual(len(right.lengths), 2)
        pos, alt, good, rival = lesson.contrast[0]
        self.assertEqual((good, rival), (ord("三"), ord("五")))
        self.assertEqual(left.targets[pos], good)
        self.assertEqual(right.targets[alt - len(left.targets)], rival)
        b[1]["a"] = "好"
        with self.assertRaises(ValueError):
            teach_fork(Tok(), dict(dialogues=[a, b], change=1))
