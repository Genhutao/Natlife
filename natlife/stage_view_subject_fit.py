"""Continue the named-subject semantic reader without overwriting its parent."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from random import Random
from time import monotonic

import torch
from torch.nn import functional as F

from .concept_train import ROOT
from .continual import digest
from .role_goal_plan import vector
from .stage_view_fit import stamp
from .stage_view_model import ACTIONS, CONTEXT, INTENTS, NAME, SCHEMA, Encoder, encode
from .stage_view_subject import examples, excluded, key


def loss_for(net, rows):
    tokens = encode([ex.text for ex, _, _ in rows])
    tokens[(torch.rand(tokens.shape) < .012) & tokens.ne(0)] = 1
    x, y, b = net(tokens, vector([state for _, state, _ in rows], CONTEXT))
    labels = torch.tensor([INTENTS.index(ex.intent) for ex, _, _ in rows])
    moves = torch.tensor([ACTIONS.index(move) for _, _, move in rows])
    bounds = torch.tensor([ex.spans for ex, _, _ in rows])
    loss = .8 * F.cross_entropy(x, labels) + F.cross_entropy(y, moves)
    focus = bounds[:, 0] > 0
    if focus.any():
        loss = loss + 1.35 * F.cross_entropy(b[focus].flatten(0, 1), bounds[focus].flatten())
    return loss + .12 * F.cross_entropy(b.flatten(0, 1), bounds.flatten())


def inherited_state(parent):
    old = torch.load(parent, map_location='cpu', weights_only=True)
    net = Encoder()
    current = net.state_dict()
    copied = 0
    for k, value in old['model'].items():
        if k not in current:
            continue
        target = current[k]
        if tuple(value.shape) == tuple(target.shape):
            target.copy_(value)
            copied += 1
        elif k == 'choose.3.weight' and value.shape[1] == target.shape[1] and value.shape[0] < target.shape[0]:
            target[:value.shape[0]].copy_(value)
            copied += 1
        elif k == 'choose.3.bias' and value.shape[0] < target.shape[0]:
            target[:value.shape[0]].copy_(value)
            copied += 1
        else:
            raise ValueError(('incompatible parent tensor', k, tuple(value.shape), tuple(target.shape)))
    return net, old, copied


def train(tag, seed, steps, batch, parent, rate, scope='full'):
    if scope not in ('full', 'boundary'):
        raise ValueError('bad training scope')
    if not all(t.isalnum() for t in (tag, parent)) or tag == parent or steps < 20 or batch < 4 or batch % 4 or not 0 < rate <= .003:
        raise ValueError('bad configuration')
    name = NAME + '_reader_' + tag
    parent_name = NAME + '_reader_' + parent
    path = ROOT / 'adapters' / (name + '.pt')
    report = ROOT / 'results' / ('train_' + name + '.json')
    if path.exists() or report.exists():
        raise FileExistsError(name)
    parent_path = ROOT / 'adapters' / (parent_name + '.pt')
    parent_report = json.loads((ROOT / 'results' / ('train_' + parent_name + '.json')).read_text('utf8'))
    if digest(parent_path) != parent_report['sha256']:
        raise ValueError('changed parent checkpoint')
    sources = {n + '.py': digest(ROOT / (n + '.py')) for n in (
        'stage_view_model', 'stage_view_cases', 'stage_view_course', 'stage_view_subject_fit',
        'stage_view_subject', 'stage_view_more', 'stage_view_link', 'stage_view_linkfoodx',
        'stage_view_fit', 'role_goal_plan', 'verbatim', 'timeline',
    )}
    torch.manual_seed(seed)
    r = Random(seed)
    net, old, copied = inherited_state(parent_path)
    trained = list(net.parameters()) if scope == 'full' else list(net.boundary.parameters())
    opt = torch.optim.AdamW(trained, lr=rate, weight_decay=.004)
    decay = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=.00007)
    deny = excluded()
    counts, seen, start, h, history = Counter(), set(), monotonic(), sha256(), []
    for i in range(1, steps + 1):
        rows = examples(r, batch, deny)
        if len(rows) != batch:
            raise ValueError('batch length')
        stamp(h, rows)
        counts.update(move for _, _, move in rows)
        seen.update(key(ex.text) for ex, _, _ in rows)
        loss = loss_for(net, rows)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(trained, 1.5, error_if_nonfinite=True)
        opt.step()
        decay.step()
        if i in (1, steps) or i % 250 == 0:
            history.append(dict(step=i, loss=round(loss.item(), 5), elapsed=round(monotonic()-start, 2)))
            print(name, history[-1], flush=True)
    if digest(parent_path) != parent_report['sha256'] or any(digest(ROOT / f) != v for f, v in sources.items()) or seen & deny:
        raise ValueError('changed parent, sources or corpus')
    with path.open('xb') as f:
        torch.save(dict(schema=SCHEMA, model=net.state_dict()), f)
    result = dict(
        checkpoint=path.name, sha256=digest(path), parent=parent_name,
        parent_sha256=parent_report['sha256'], parent_tensors_copied=copied,
        samples=dict(counts), steps=steps, batch=batch, seed=seed, unique=len(seen),
        rate=rate, training_scope=scope, trained_parameters=sum(p.numel() for p in trained),
        normalized_overlap=sorted(seen & deny), params=sum(p.numel() for p in net.parameters()),
        sources=sources, history=history, row_sha256=h.hexdigest(), excluded=len(deny),
        scope='Synthetic counterfactual state pairs. Explicit-party query spans are trained against held-out role phrases.',
    )
    with report.open('x', encoding='utf8') as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
        f.write('\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('tag')
    parser.add_argument('--seed', type=int, default=415705)
    parser.add_argument('--steps', type=int, default=2600)
    parser.add_argument('--batch', type=int, default=64)
    parser.add_argument('--parent', default='g')
    parser.add_argument('--rate', type=float, default=.00055)
    parser.add_argument('--scope', choices=('full', 'boundary'), default='full')
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    train(**vars(parser.parse_args()))
