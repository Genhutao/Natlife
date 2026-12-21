"""Run independent sequences, counterfactuals and hardware checks for retractable affect."""
import argparse
import itertools
import json
import warnings
from collections import Counter
from datetime import date,timedelta

import torch
from torch.nn import functional as F

from .concept_train import ROOT
from .concurrent_audit import counts,examples
from .concurrent_mood import READOUT
from .continual import digest
from .deliberation_train import Teacher
from .dialogue_state import MOODS,N,SIGNALS
from .impression_model import Imprint,REGISTERS,features
from .neural_dialogue import entity_tensor,restore
from .revised_mood import Revisions
from .revision_train import run
from .timeline import decode


def controls():
    streams=[]
    for a,b,r,k,next_day in itertools.product(MOODS[1:],MOODS[1:],("villain","cat","greet","knight"),("dispute","report","request","switch"),(False,True)):
        if a==b:
            continue
        expected=Teacher()
        rows=[]
        for i,word in enumerate((r,a,"advice","deny" if k=="dispute" else "listen" if k=="request" else b,"advice","identity","hint")):
            later=i==3 and next_day
            dispute=i==3 and k=="dispute"
            past=i==3 and k=="report"
            state=b if i==3 and k=="request" else word
            if dispute or later:
                expected.mood="neutral"
            old=expected.mood
            if i==3 and k=="request":
                expected.mood=b
            answer=list(expected.label(word))
            if past:
                expected.mood=old
                answer[1]=MOODS.index(old)
            rows.append([SIGNALS.index(word),SIGNALS.index(state),later,dispute,past,*answer[1:7]])
        streams.append(rows)
    raw=torch.tensor(streams).transpose(0,1)
    x,y=F.one_hot(raw[:,:,:2],N).float().unbind(2)
    return x,y,raw[:,:,2:5].float(),raw[:,:,5:]


def score(readings,gold):
    y=torch.stack([v.argmax(-1) for v in readings[:6]],-1)
    m=y==gold
    return dict(trials=m.size(1),joint=int(m.all(-1).all(0).sum()),mid=int(m[3,:,0].sum()),after=int(m[4,:,0].sum()),
                decisions=int(m.all(-1).sum()),total=len(m)*m.size(1),by_head={k:int(m[:,:,i].sum()) for i,k in enumerate(READOUT)})


def episodes(net):
    d=date(2026,6,17)
    report=Counter()
    for a,b,role in itertools.product(MOODS[1:],MOODS[1:],("墨琉","薄荷汽水","A7","洛可")):
        if a==b:
            continue
        one=net.advance(None,d,1,mood=a)
        two=net.advance(one,d,2,role=entity_tensor(role))
        three=net.advance(two,d+timedelta(days=1),3,mood=b,action="listen")
        four=net.advance(three,d+timedelta(days=1),4)
        fields={s:four.access(s) for s in REGISTERS}
        def matching(field,want,turn):
            row=fields[field]
            return row is not None and row[0]==want and row[2]==turn
        report["episodes"]+=1
        for field,expected in {"recent":(b,3),"today":(b,3),"previous":(a,1),"earliest":(a,1),"yesterday":(a,1)}.items():
            report[field]+=matching(field,*expected)
        trace=fields["last_role"]
        report["role"]+=bool(trace and trace[2]==2 and decode([n for n in trace[1][0].tolist() if n>=8])==role)
        deny=net.advance(four,four.day,5,action="deny")
        report["withdraw"]+=deny.access("recent") is None
        report["no_branch_write"]+=four.access("recent") is not None
        for days in (1,4,9,14,24):
            older=net.advance(four,four.day+timedelta(days=days),5)
            report["survives_"+str(days)]+=older.access("recent") is not None
        report["no_decay_24"]+=net.advance(four,four.day+timedelta(days=24),5,ablate="decay").access("recent") is not None
        report["no_history"]+=net.advance(three,four.day,4,ablate="history").access("recent") is not None
    return report


@torch.inference_mode()
def audit(gpu):
    torch.set_num_threads(2)
    net=Revisions().eval()
    net.load_state_dict(restore("n1_revisions")["model"])
    matrix=Imprint.load()
    x,a,context,labels=controls()
    cpu=run(net,x,a,context)
    control=run(net,x,a,torch.zeros_like(context))
    s,m,t=examples()
    reference=run(net,s,m,torch.zeros(*s.shape[:2],3))
    results=dict(parent=digest(ROOT/"adapters/n1_revisions.pt"),transfer=digest(ROOT/"adapters/n1_imprint.pt"),
                 tested=score(cpu,labels),no_boundary=score(control,labels),prior=counts(reference,t),memory=episodes(matrix))
    if gpu:
        import torch_directml as dml
        dev=dml.device()
        torch.manual_seed(171)
        b=2048
        probes=features(torch.randint(0,7,(b,)),torch.randint(0,9,(b,)),torch.randint(0,2,(b,)),torch.randint(0,5,(b,)),torch.randint(0,2,(b,)),torch.rand(b,len(REGISTERS))>.5)
        baseline=matrix(probes)
        with warnings.catch_warnings():
            warnings.filterwarnings("error",message=".*will fall back to run on the CPU.*")
            actual=run(net.to(dev),x.to(dev),a.to(dev),context.to(dev))
            transfers=matrix.to(dev)(probes.to(dev))
            if not all(row.device==dev for row in (*actual,*transfers)):
                raise RuntimeError("unexpected output device")
            differences=[float((u-v.cpu()).abs().max()) for u,v in zip([*cpu,*baseline],[*actual,*transfers],strict=True)]
            choices=all(torch.equal(u.argmax(-1),v.cpu().argmax(-1)) for u,v in zip(cpu[:6]+list(baseline[:2]),actual[:6]+list(transfers[:2]),strict=True))
        results.update(hardware=dml.device_name(0).strip(chr(0)),max_difference=max(differences),probes=b,identical=choices,passed=choices and max(differences)<.002)
    p=ROOT/"results"/(("gpu" if gpu else "eval")+"_n1_revisions.json")
    p.write_text(json.dumps(results,indent=2),encoding="utf8")
    print(results)
    if gpu and not results["passed"]:
        raise SystemExit(1)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--gpu",action="store_true")
    audit(parser.parse_args().gpu)
