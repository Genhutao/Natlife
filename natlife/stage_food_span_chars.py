"""Occasional character combinations for lexical-class independence."""
import random
from .stage_food_span_fit import HELD, PERSON, SAY, WANT, NEG, p

def food(r, forbid=HELD):
    while True:
        w = ''.join(chr(r.randrange(0x4E00, 0x9FA6)) for _ in range(r.choice((2, 3, 3, 4))))
        if w not in forbid:
            return w

def row(r):
    who, food_name = p(r, PERSON), food(r)
    reporter = p(r, PERSON)
    amount = r.choice(('', '', '一口', '一点', '一份', '半块', '两口'))
    k = r.random()
    if k < .45:
        core = reporter + p(r, SAY) + who + p(r, WANT) + amount + food_name
    elif k < .72:
        core = reporter + p(r, SAY) + who + p(r, NEG) + amount + food_name
    elif k < .88:
        core = '我替' + who + p(r, ('要','留','分','拿')) + amount + food_name
    else:
        core = p(r, ('今天天气不错','我不太确定', reporter+p(r,SAY)+who+p(r,WANT)+amount))
    text = p(r, ('','','刚才','其实','听说','对了','而且','后来')) + core + p(r, ('','。','呀','呢','啊','！'))
    pos = text.find(food_name) if k < .88 else -1
    return text, ((pos+1, pos+len(food_name)) if pos >= 0 else (0,0))

def sample(r, n):
    out=[]
    while len(out)<n:
        t,(a,b)=row(r)
        if len(t)<=94: out.append((t,a,b))
    return out
