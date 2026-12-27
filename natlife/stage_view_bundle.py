"""Package a frozen perspective reader with small copy-program decoders."""
import argparse
from collections import Counter
from hashlib import sha256
import json

import torch
from torch.nn import functional as F

from .concept_train import ROOT
from .continual import digest
from .role_goal_plan import vector
from .stage_view_model import EMOTE, FORM, NAME, SCHEMA, Reader
from .stage_view_voice import words, signs


def corpus(iterator, schema):
    keys, rows = zip(*iterator(), strict=True)
    if len(set(keys)) != len(keys):
        raise ValueError("duplicate control")
    if schema == FORM:
        for (move, _), line in zip(keys, rows, strict=True):
            from .stage_view import ARGUMENTS
            if Counter(c for c in line if c in "NXPRQ") != Counter(ARGUMENTS[move]):
                raise ValueError((move, line))
    chars = ("", *sorted(set("".join(rows))))
    width = max(map(len, rows)) + 1
    labels = torch.tensor([[chars.index(c) for c in text] + [0] * (width-len(text)) for text in rows])
    return (width, chars), vector(keys, schema), labels


def run(tag, seed, steps):
    if not tag.isalnum() or steps < 10:
        raise ValueError("invalid options")
    parent = NAME+"_reader_"+tag
    name = NAME+"_"+tag
    path = ROOT / "adapters" / (name+".pt")
    report = ROOT / "results" / ("train_"+name+".json")
    if path.exists() or report.exists():
        raise FileExistsError(path)
    meta = json.loads((ROOT / "results" / ("train_"+parent+".json")).read_text("utf8"))
    weights = ROOT / "adapters" / meta["checkpoint"]
    if digest(weights) != meta["sha256"]:
        raise ValueError("wrong parent")
    files = {n+".py": digest(ROOT/(n+".py")) for n in (
        "stage_view_model", "stage_view_bundle", "stage_view_voice", "role_goal_plan",
    )}
    torch.manual_seed(seed)
    wd, x, y = corpus(words, FORM)
    sg, a, b = corpus(signs, EMOTE)
    model = Reader(wd, sg)
    base = torch.load(weights, map_location="cpu", weights_only=True)
    if base["schema"] != SCHEMA:
        raise ValueError("reader schema")
    model.encoder.load_state_dict(base["model"])
    model.encoder.requires_grad_(False)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=0.005)
    decay = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=0.0003)
    history = []
    for i in range(1, steps+1):
        f, g = model.voice(x), model.manner(a)
        loss = F.cross_entropy(f.transpose(1, 2), y) + F.cross_entropy(g.transpose(1, 2), b)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.5, error_if_nonfinite=True)
        opt.step()
        decay.step()
        if i == 1 or i == steps or i % 100 == 0:
            ok = sum(net.spell(key) == value for seq, net in ((words, model.voice), (signs, model.manner))
                     for key, value in seq())
            history.append(dict(step=i, passed=ok, total=len(x)+len(a), loss=round(loss.item(), 6)))
            print(history[-1], flush=True)
            if ok == len(x)+len(a) and loss.item() < 0.004:
                break
    if ok != len(x)+len(a):
        raise ValueError("voice copy reconstruction failed")
    if digest(weights) != meta["sha256"] or any(digest(ROOT/p) != h for p, h in files.items()):
        raise ValueError("changed data")
    with path.open("xb") as f:
        torch.save(dict(schema=SCHEMA, words=wd, signs=sg, model=model.state_dict()), f)
    restored = Reader.load(name)
    for kind, decoder in ((words, restored.voice), (signs, restored.manner)):
        if any(decoder.spell(k) != sentence for k, sentence in kind()):
            raise ValueError("bad restored data")
    result = dict(checkpoint=path.name, sha256=digest(path), parent=parent, parent_sha256=meta["sha256"],
                  seed=seed, steps=i, requested_steps=steps, history=history, sources=files,
                  trained=sum(p.numel() for p in params), parameters=sum(p.numel() for p in model.parameters()),
                  controls=ok, row_sha256=sha256(repr([*words(), *signs()]).encode()).hexdigest(),
                  scope="Finite spoken controls. A mood changes the gesture, never factual values.")
    with report.open("x", encoding="utf8") as f:
        json.dump(result, f, indent=2)
        f.write("\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("tag")
    parser.add_argument("--seed", type=int, default=606629)
    parser.add_argument("--steps", type=int, default=1250)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    run(**vars(parser.parse_args()))
