import runpy
import unittest
from collections import defaultdict
from datetime import datetime
from pathlib import Path

cases = runpy.run_path(str(Path(__file__).resolve().parents[1] /
                           'natlife' / 'pattern_blind.py'))['cases']


class BlindTest(unittest.TestCase):
    def test_pairs(self):
        groups = defaultdict(list)
        rows = cases()
        self.assertEqual(len(rows), 80)
        self.assertEqual({r['topic'] for r in rows},
                         {'comfort', 'flavor', 'effort', 'place', 'listener'})
        for r in rows:
            self.assertEqual(set(r), set('topic question events expected mode pair'.split()))
            groups[r['pair']].append(r)
            self.assertIsInstance(r['events'], tuple)
            dates = []
            for line in r['events']:
                self.assertLessEqual(len(line), 75)
                self.assertRegex(line, r'^\d+月\d+日，[^。！？]+。$')
                dates.append(datetime.strptime(line.split('，')[0], '%m月%d日'))
            self.assertEqual(dates, sorted(dates))
            self.assertTrue(2 <= len(set(dates)) <= 6)
            if r['expected'] is not None:
                self.assertRegex(r['expected'], r'^[一-鿿]{2,4}$')
        for left, right in groups.values():
            for key in ('topic', 'question', 'mode'):
                self.assertEqual(left[key], right[key])
            self.assertEqual(left['events'][-1], right['events'][-1])
            self.assertNotEqual(left['events'][:-1], right['events'][:-1])
            self.assertNotEqual(left['expected'], right['expected'])

    def test_reviewed_evidence(self):
        # 人工核对的有效原句序号，从零计。空元组表示没有有效证据。
        evidence = {1: ((0, 2, 3),) * 2, 2: ((0, 1, 2),) * 2,
                    3: ((0, 1, 2, 3),) * 2, 4: ((2,), ())}
        groups = defaultdict(list)
        for r in cases():
            groups[r['pair']].append(r)
        for pair, rows in groups.items():
            topic, number, tag = pair.split('-')
            candidates = {r['expected'] for k, group in groups.items()
                          if k.startswith(f'{topic}-{number}-') for r in group} - {None}
            self.assertEqual(len(candidates), 2)
            for side, r in enumerate(rows):
                self.assertEqual(r['mode'], {'h': 'habit', 'l': 'latest'}[tag])
                days = defaultdict(set)
                last = None
                indices = (1, 3) if number == '4' and tag == 'h' else evidence[int(number)][side]
                for i in indices:
                    line = r['events'][i]
                    last, = [s for s in candidates if s in line]
                    days[last].add(line.split('，')[0])
                usual = [s for s in days if len(days[s]) >= 2]
                answer = last if tag == 'l' else usual[0] if len(usual) == 1 else None
                self.assertEqual(r['expected'], answer)


if __name__ == '__main__':
    unittest.main()
