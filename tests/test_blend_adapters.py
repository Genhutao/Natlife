import torch
from natlife.blend_adapters import blend_state

def blob(r,a,seed):
 g=torch.Generator().manual_seed(seed)
 return {'r':r,'alpha':a,'state_dict':{'x.A':torch.randn(r,4,generator=g),'x.B':torch.randn(3,r,generator=g)}}

def test_blend_endpoints_and_scaling():
 p=blob(2,4,1); c=blob(4,8,2)
 # Place the scaled parent delta into the child prefix, as grow_from does.
 c['state_dict']['x.A'][:2]=p['state_dict']['x.A']
 c['state_dict']['x.B'][:,:2]=p['state_dict']['x.B']*((4/2)/(8/4))
 r,a,s=blend_state(p,c,0.0)
 assert r==4 and a==8 and torch.equal(s['x.A'][:2],p['state_dict']['x.A'])
 r,a,s=blend_state(p,c,1.0)
 assert all(torch.equal(s[k],c['state_dict'][k]) for k in s)
 r,a,s=blend_state(p,c,0.5)
 assert torch.allclose(s['x.A'],0.5*(c['state_dict']['x.A']+torch.nn.functional.pad(p['state_dict']['x.A'],(0,0,0,2))))
