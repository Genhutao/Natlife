"""Frozen, human-written probes of source and perspective transfer. No answer labels at inference."""
import argparse
import json
from collections import Counter
from datetime import date

import torch
from .concept_train import ROOT
from .continual import digest
from .fact_session import Book
from .participant_probes import PROBES
from .reader import load_reader


def audit(name):
    torch.set_num_threads(1)
    model=load_reader(name)
    d=date(2026,8,15)
    counters={}
    raw=[]
    for sample in PROBES:
        book=Book()
        for i,text in enumerate(sample.turns,1):
            book=book.add(model,text,d,i)
        for condition in ("full","concept","bridge"):
            query=book.recall(model,sample.question,d,"" if condition=="full" else condition)
            words=query.spoken()
            available=bool(sample.source)
            direct=words==(sample.answer,)
            cited=query.sources==(sample.source,)
            admitted=bool(words and query.score()>=.70 and query.form!="missing")
            for tag in (["all",sample.category] if condition=="full" else ["all"]):
                c=counters.setdefault(condition+"_"+tag,Counter())
                c["cases"]+=1
                if available:
                    c["answerable"]+=1
                    c["answer"]+=direct
                    c["source"]+=cited
                    c["joint"]+=direct and cited
                    c["used"]+=admitted
                    c["correct_used"]+=direct and cited and admitted
                    if sample.answer in ("我","你"):
                        c["dyadic"]+=1
                        c["dyadic_joint"]+=direct and cited
                else:
                    c["unknown"]+=1
                    c["abstain"]+=not admitted
                    c["model_missing"]+=query.kind=="missing"
            if condition=="full":
                raw.append(dict(key=sample.key,actual=words,refs=query.sources,form=query.form,score=round(query.score(),4),used=admitted,joint=direct and cited if available else None))
    result=dict(sha256=digest(ROOT/"adapters"/(name+".pt")),probes=digest(ROOT/"participant_probes.py"),scores=counters,cases=raw)
    (ROOT/"results"/("participant_"+name+".json")).write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding="utf8")
    print(name,counters["full_all"])


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("name",choices=("n1_trails","n1_anchor","n1_participant","n1_relay","n1_everyday","n1_committee"))
    audit(p.parse_args().name)
