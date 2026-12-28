"""Continue locator with occasional characters while replaying accepted syntax."""
import argparse
from hashlib import sha256
import json
from random import Random
from time import monotonic
import torch
from torch.nn import functional as F
from .concept_train import ROOT
from .continual import digest
from .stage_food_span import SCHEMA, Encoder
from .stage_food_span_fit import sample as replay
from .stage_food_span_chars import sample as chars
from .verbatim import encode

def score(net,data):
 ids=encode([x[0] for x in data]); a,b=net(ids); ok=0; errs=[]
 for (t,wa,wb),aa,bb in zip(data,a,b,strict=True):
  got=[int(aa.argmax()),int(bb.argmax())]; ok+=got==[wa,wb]
  if got!=[wa,wb]: errs.append(dict(text=t,want=[wa,wb],got=got))
 return dict(ok=ok,total=len(data),errors=errs[:40])

def run(tag,parent,steps,batch,seed,rate):
 pp=ROOT/'adapters'/('n1_food_span_'+parent+'.pt'); pr=json.loads((ROOT/'results'/('train_n1_food_span_'+parent+'.json')).read_text('utf8'))
 out=ROOT/'adapters'/('n1_food_span_'+tag+'.pt'); report=ROOT/'results'/('train_n1_food_span_'+tag+'.json')
 if out.exists() or report.exists(): raise FileExistsError(tag)
 if digest(pp)!=pr['sha256']: raise ValueError('parent changed')
 sources={n:digest(ROOT/n) for n in ('stage_food_span.py','stage_food_span_fit.py','stage_food_span_chars.py','stage_food_span_chars_fit.py','verbatim.py')}
 torch.manual_seed(seed); rng=Random(seed); net=Encoder(); net.load_state_dict(torch.load(pp,map_location='cpu',weights_only=True)['model']); net.train()
 opt=torch.optim.AdamW(net.parameters(),lr=rate,weight_decay=.004); decay=torch.optim.lr_scheduler.CosineAnnealingLR(opt,steps,eta_min=.00007)
 hist=[]; h=sha256(); start=monotonic()
 for i in range(1,steps+1):
  rows=replay(rng,batch//2)+chars(rng,batch-batch//2); rng.shuffle(rows); ids=encode([x[0] for x in rows]); ids[(torch.rand(ids.shape)<.02)&ids.ne(0)]=1
  a,b=net(ids); loss=F.cross_entropy(a,torch.tensor([x[1] for x in rows]))+F.cross_entropy(b,torch.tensor([x[2] for x in rows])); opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),1.5,error_if_nonfinite=True);opt.step();decay.step();h.update(repr(rows).encode())
  if i in (1,steps) or i%250==0:
   row=(i,round(float(loss.detach()),5),round(monotonic()-start,2));hist.append(row);print(row,flush=True)
 net.eval()
 if digest(pp)!=pr['sha256'] or any(digest(ROOT/f)!=v for f,v in sources.items()): raise ValueError('changed sources')
 with out.open('xb') as f: torch.save(dict(schema=SCHEMA,model=net.state_dict()),f)
 val=score(net,replay(Random(56902),240)); held=score(net,replay(Random(56903),200,held=True)); transfer=score(net,chars(Random(seed+101),400))
 manual=score(net,[('她说他想吃三明治',6,8),('她说他想吃芝士',6,7),('她说他想吃披萨',6,7),('同学说过弟弟想吃芝士',9,10),('阿澈刚说小葵想吃三明治',9,11),('朋友表示姐姐不想尝虾滑',10,11)])
 meta=dict(checkpoint=out.name,sha256=digest(out),parent='n1_food_span_'+parent,parent_sha256=pr['sha256'],steps=steps,batch=batch,seed=seed,rate=rate,validation=val,heldout=held,transfer=transfer,manual=manual,sources=sources,row_sha256=h.hexdigest(),history=hist,scope='Character-combinatorial food boundaries; original held-out list is still excluded.')
 with report.open('x',encoding='utf8') as f: json.dump(meta,f,ensure_ascii=False,indent=2);f.write('\n')
 print('held',held['ok'],held['total'],'manual',manual['ok'],manual['total'],flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--tag',default='c');p.add_argument('--parent',default='b');p.add_argument('--steps',type=int,default=2800);p.add_argument('--batch',type=int,default=64);p.add_argument('--seed',type=int,default=991702);p.add_argument('--rate',type=float,default=.00065);torch.set_num_threads(1);torch.set_num_interop_threads(1);run(**vars(p.parse_args()))
