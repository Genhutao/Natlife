"""Adapt only semantic output heads so a frozen encoder cannot lose party spans."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from random import Random
from time import monotonic
import torch

from .concept_train import ROOT
from .continual import digest
from .stage_view_fit import stamp
from .stage_view_food_more import examples, excluded, key
from .stage_view_model import SCHEMA
from .stage_view_subject_fit import inherited_state, loss_for

HEADS = ('read.', 'intent.', 'context.', 'describe.', 'choose.')

def train(tag,parent,steps,batch,seed,rate):
    pname='n1_stage_view_reader_'+parent; name='n1_stage_view_reader_'+tag
    pp=ROOT/'adapters'/(pname+'.pt'); pr=json.loads((ROOT/'results'/('train_'+pname+'.json')).read_text('utf8'))
    out=ROOT/'adapters'/(name+'.pt'); report=ROOT/'results'/('train_'+name+'.json')
    if out.exists() or report.exists(): raise FileExistsError(name)
    if digest(pp)!=pr['sha256']: raise ValueError('parent changed')
    sources={n+'.py':digest(ROOT/(n+'.py')) for n in ('stage_view_model','stage_view_course','stage_view_food_more','stage_view_view_heads_fit','stage_view_subject','stage_view_more','stage_view_link','stage_view_linkfoodx','stage_view_fit','stage_food_span_more','role_goal_plan','verbatim','timeline')}
    torch.manual_seed(seed); rng=Random(seed); net,old,copied=inherited_state(pp)
    trained=[p for k,p in net.named_parameters() if k.startswith(HEADS)]
    opt=torch.optim.AdamW(trained,lr=rate,weight_decay=.004)
    decay=torch.optim.lr_scheduler.CosineAnnealingLR(opt,steps,eta_min=.00007)
    deny=excluded(); seen=set(); counts=Counter(); h=sha256(); hist=[]; begin=monotonic()
    for i in range(1,steps+1):
        rows=examples(rng,batch,deny); stamp(h,rows); seen.update(key(e.text) for e,_,_ in rows); counts.update(m for _,_,m in rows)
        loss=loss_for(net,rows); opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(trained,1.5,error_if_nonfinite=True); opt.step(); decay.step()
        if i in (1,steps) or i%250==0:
            row=dict(step=i,loss=round(loss.item(),5),elapsed=round(monotonic()-begin,2)); hist.append(row); print(row,flush=True)
    if digest(pp)!=pr['sha256'] or any(digest(ROOT/f)!=v for f,v in sources.items()) or seen&deny: raise ValueError('changed source')
    with out.open('xb') as f: torch.save(dict(schema=SCHEMA,model=net.state_dict()),f)
    meta=dict(checkpoint=out.name,sha256=digest(out),parent=pname,parent_sha256=pr['sha256'],parent_tensors_copied=copied,steps=steps,batch=batch,seed=seed,rate=rate,unique=len(seen),samples=dict(counts),normalized_overlap=sorted(seen&deny),excluded=len(deny),training_scope='semantic_heads_only',trained_parameters=sum(p.numel() for p in trained),params=sum(p.numel() for p in net.parameters()),sources=sources,history=hist,row_sha256=h.hexdigest(),scope='Frozen lexical encoder and boundary features; wider generated foods train only typed decision heads.')
    with report.open('x',encoding='utf8') as f: json.dump(meta,f,ensure_ascii=False,indent=2);f.write('\n')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('tag');p.add_argument('--parent',default='o');p.add_argument('--steps',type=int,default=3600);p.add_argument('--batch',type=int,default=64);p.add_argument('--seed',type=int,default=415715);p.add_argument('--rate',type=float,default=.001);torch.set_num_threads(1);torch.set_num_interop_threads(1);train(**vars(p.parse_args()))
