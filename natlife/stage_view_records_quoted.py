"""Paired attributed events and quotation/hypothetical negatives with varied foods."""
from .stage_view_course import Example, observations, target
from .stage_view_model import PARTIES
from .stage_view_food_more import excluded, wide_query, wide_lexical
from .stage_view_subject import examples as subject_examples
from .stage_view_food_records import attributed

def quoted(r, deny):
    base = attributed(r, deny)
    raw = base.text
    form = r.choice((
        '转述一遍：' + raw, '请原样复述：' + raw, '如果' + raw.rstrip('。！啊呀') + '怎么办？',
        '假如' + raw.rstrip('。！啊呀') + '，会怎么样？', '这句话：‘' + raw + '’',
        '她问：' + raw, '翻译一下：' + raw, '他说的是“' + raw + '”这几个字',
        '只是举例，不说真的：' + raw, '我不确定' + raw,
    ))
    return Example(form, 'other', '', '', (0,0,0,0))

def examples(r, n, deny):
    rows = subject_examples(r, n // 3, deny)
    while len(rows) < n:
        p = r.random()
        if p < .39:
            ex = attributed(r, deny)
        elif p < .72:
            ex = quoted(r, deny)
        elif p < .87:
            ex = wide_query(r, deny)
        else:
            ex = wide_lexical(r, deny)
        a,b = observations(r, ex)
        if r.random() < .28:
            b = (r.choice(('past','playing','outside')), r.choice(PARTIES), r.random() > .5)
        rows.extend((ex,state,target(ex.intent,state)) for state in (a,b))
    return rows[:n]
