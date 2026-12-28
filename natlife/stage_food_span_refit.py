"""Continue the food locator on new lexical shapes; the old holdout stays frozen."""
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
from .stage_food_span_more import sample as broaden
from .verbatim import encode


def score(net, data):
    ids = encode([x[0] for x in data])
    start, end = net(ids)
    ok, errors = 0, []
    for (text, wa, wb), aa, bb in zip(data, start, end, strict=True):
        got = [int(aa.argmax()), int(bb.argmax())]
        ok += got == [wa, wb]
        if got != [wa, wb]:
            errors.append(dict(text=text, want=[wa, wb], got=got))
    return dict(ok=ok, total=len(data), errors=errors[:60])


def run(tag='b', steps=3600, batch=64, seed=991701, parent='a', rate=.0009):
    dst = ROOT / 'adapters' / ('n1_food_span_' + tag + '.pt')
    report = ROOT / 'results' / ('train_n1_food_span_' + tag + '.json')
    if dst.exists() or report.exists():
        raise FileExistsError(dst)
    parent_path = ROOT / 'adapters' / ('n1_food_span_' + parent + '.pt')
    parent_report = json.loads((ROOT / 'results' / ('train_n1_food_span_' + parent + '.json')).read_text('utf8'))
    if digest(parent_path) != parent_report['sha256']:
        raise ValueError('changed parent')
    sources = {name: digest(ROOT / name) for name in (
        'stage_food_span.py', 'stage_food_span_fit.py', 'stage_food_span_more.py',
        'stage_food_span_refit.py', 'verbatim.py')
    }
    torch.manual_seed(seed)
    rng = Random(seed)
    net = Encoder()
    state = torch.load(parent_path, map_location='cpu', weights_only=True)
    if state['schema'] != SCHEMA:
        raise ValueError('parent schema')
    net.load_state_dict(state['model'])
    net.train()
    opt = torch.optim.AdamW(net.parameters(), lr=rate, weight_decay=.004)
    decay = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=.00007)
    start = monotonic(); history = []; h = sha256()
    for step in range(1, steps + 1):
        rows = replay(rng, batch // 2) + broaden(rng, batch - batch // 2)
        rng.shuffle(rows)
        ids = encode([x[0] for x in rows])
        ids[(torch.rand(ids.shape) < .02) & ids.ne(0)] = 1
        a, b = net(ids)
        loss = (F.cross_entropy(a, torch.tensor([x[1] for x in rows]))
                + F.cross_entropy(b, torch.tensor([x[2] for x in rows])))
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.5, error_if_nonfinite=True)
        opt.step(); decay.step(); h.update(repr(rows).encode())
        if step in (1, steps) or step % 250 == 0:
            item = (step, round(float(loss.detach()), 5), round(monotonic()-start, 2))
            history.append(item); print(item, flush=True)
    net.eval()
    if digest(parent_path) != parent_report['sha256'] or any(digest(ROOT/f) != v for f,v in sources.items()):
        raise ValueError('changed sources')
    with dst.open('xb') as f:
        torch.save(dict(schema=SCHEMA, model=net.state_dict()), f)
    validation = score(net, replay(Random(56902), 240))
    heldout = score(net, replay(Random(56903), 200, held=True))
    transfer = score(net, broaden(Random(seed + 101), 400))
    result = dict(checkpoint=dst.name, sha256=digest(dst), parent='n1_food_span_'+parent,
                  parent_sha256=parent_report['sha256'], steps=steps, batch=batch,
                  seed=seed, rate=rate, parameters=sum(x.numel() for x in net.parameters()),
                  row_sha256=h.hexdigest(), validation=validation, heldout=heldout,
                  transfer=transfer, sources=sources,
                  scope='Object-span continuation. The original held-out sentences remain excluded from training.')
    with report.open('x', encoding='utf8') as f:
        json.dump(result, f, indent=2, ensure_ascii=False); f.write('\n')
    print('validation', validation['ok'], validation['total'], 'heldout', heldout['ok'], heldout['total'], 'transfer', transfer['ok'], transfer['total'], flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('--tag', default='b'); p.add_argument('--steps', type=int, default=3600)
    p.add_argument('--batch', type=int, default=64); p.add_argument('--seed', type=int, default=991701)
    p.add_argument('--parent', default='a'); p.add_argument('--rate', type=float, default=.0009)
    torch.set_num_threads(1); torch.set_num_interop_threads(1)
    run(**vars(p.parse_args()))
