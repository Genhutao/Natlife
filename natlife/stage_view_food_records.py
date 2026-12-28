"""Semantic-head curriculum for attributed wants/refusals with varied object lengths."""
from .stage_view_cases import key
from .stage_view_course import Example, observations, target
from .stage_view_model import MAX_LEN, PARTIES
from .stage_view_subject import examples as subject_examples, person
from .stage_view_food_more import excluded, wide_lexical, wide_query
from .stage_food_span_more import food as wide_food

REPORT = ('他说','她说','阿澈刚说','小光告诉我','朋友表示','我听见小葵说')
WANT = ('想吃','想尝','想要','也想吃','自己想吃','有点想吃','特别想吃','想试试')
NO = ('不想吃','不要了','不想尝','不吃了','不愿意吃')

def attributed(r, deny):
    while True:
        reporter = r.choice(REPORT); who = person(r)
        if r.random() < .74:
            text = reporter + who + r.choice(WANT) + wide_food(r) + r.choice(('。','呀','啊','！'))
            intent = 'peer_desire'
        else:
            text = reporter + who + r.choice(NO) + wide_food(r) + r.choice(('。','呀','啊','！'))
            intent = 'peer_refusal'
        if len(text)>MAX_LEN or key(text) in deny:
            continue
        start = text.index(who, len(reporter)) + 1
        return Example(text, intent, who, '', (start, start+len(who)-1, 0, 0))

def examples(r, n, deny):
    rows = subject_examples(r, n // 3, deny)
    while len(rows) < n:
        p = r.random()
        ex = attributed(r, deny) if p < .58 else wide_query(r, deny) if p < .79 else wide_lexical(r, deny)
        a,b = observations(r, ex)
        if r.random() < .28:
            b = (r.choice(('past','playing','outside')), r.choice(PARTIES), r.random() > .5)
        rows.extend((ex,state,target(ex.intent,state)) for state in (a,b))
    return rows[:n]
