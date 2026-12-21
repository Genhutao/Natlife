"""Causal controls and device agreement for concurrent writes in N1."""

import argparse
import itertools
import json
import warnings

import torch
from torch.nn import functional as F

from .concept_train import ROOT
from .concurrent_mood import READOUT, REQUESTS, simulate
from .continual import digest
from .deliberation_train import AFFECT, OUTPUTS, Teacher
from .dialogue_state import N, SIGNALS, Deliberation
from .neural_dialogue import restore


def examples():
    # Deliberately test every change of valence, with and without a concurrent act.
    tests=[]
    for prior,now,request,role in itertools.product(("greet",*AFFECT),AFFECT,REQUESTS,("knight","greet")):
        if prior==now:
            continue
        state=Teacher()
        sequence=[]
        for i,word in enumerate([role,prior,request,"idle","advice","hint","identity"]):
            emotion=now if i==2 else word
            if i==2:
                state.mood=now
            expected=state.label(word)
            sequence.append([expected[0],SIGNALS.index(emotion),*expected[1:7]])
        tests.append(sequence)
    raw=torch.tensor(tests).transpose(0,1)
    return F.one_hot(raw[:,:,0],N).float(),F.one_hot(raw[:,:,1],N).float(),raw[:,:,2:]


def counts(results,labels):
    scores=torch.stack([x.argmax(-1) for x in results[:6]],-1)
    ok=scores==labels
    return dict(joint=int(ok.all(-1).all(0).sum()),fresh=int(ok[2,:,0].sum()),later=int(ok[4,:,0].sum()),
                request=int(ok[2,:,2].sum()),actions=int(ok[:,:,3].sum()),roles=int(ok[:,:,1].sum()))


@torch.inference_mode()
def audit(gpu=False):
    torch.set_num_threads(2)
    signal,affect,gold=examples()
    models=("n1_mind","n1_concurrent")
    net=Deliberation().eval()
    results=dict(traces=signal.size(1),steps=gold.shape[0],torch=str(torch.__version__),
                 hashes={name:digest(ROOT/f"adapters/{name}.pt") for name in models})
    for name in models:
        weights=restore(name)
        if weights["outputs"]!=OUTPUTS or weights["signals"]!=SIGNALS:
            raise ValueError("labels changed")
        net.load_state_dict(weights["model"])
        cpu=simulate(net,signal,affect)
        results[name]=counts(cpu,gold)
    results["suppressed"]=counts(simulate(net,signal,signal),gold)
    if gpu:
        import torch_directml as dml
        device=dml.device()
        results["device"]=dml.device_name(0).strip("\0")
        with warnings.catch_warnings():
            warnings.filterwarnings("error",message=".*will fall back to run on the CPU.*")
            net.to(device)
            assert all(p.device==device for p in net.parameters())
            hardware=simulate(net,signal.to(device),affect.to(device))
            assert all(x.device==device for x in hardware)
            outputs=[x.cpu() for x in hardware]
        results["differences"]=[float((x-y).abs().max()) for x,y in zip(cpu,outputs,strict=True)]
        results["same"]={key:int((x.argmax(-1)==y.argmax(-1)).sum()) for key,x,y in zip(READOUT,cpu[:6],outputs[:6],strict=True)}
        results["hardware"]=counts(outputs,gold)
        results["passed"]=min(results["same"].values())==gold[:,:,0].numel() and max(results["differences"])<0.001
    tag="gpu" if gpu else "eval"
    (ROOT/f"results/{tag}_n1_concurrent.json").write_text(json.dumps(results,indent=2),encoding="utf8")
    print(results)
    if gpu and not results["passed"]:
        raise SystemExit(1)


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--gpu",action="store_true")
    audit(**vars(ap.parse_args()))
