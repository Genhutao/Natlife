"""Compare isolated N1 evidence, attention and expression modules on DirectML.

These are numerical device checks. Text encoding, building frames, and the final
comparison are host work. No dialogue score or semantic success is implied.
"""

import argparse
import json
from importlib.metadata import version
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from .citation import Citation
from .concept_train import ROOT
from .continual import digest
from .grounded_voice import Voice
from .grounded_voice_course import course
from .growth_gpu import LIMIT
from .listening import EVENTS
from .listening_branched import OBSERVE, REVISIT, load
from .occasion_verify_model import encode as describe
from .path_gpu import compare
from .place_survey import SurveyLens
from .quantity_net import code
from .role_focus import RoleFocus
from .statement_source import StatementReader, encode as statement
from .timeline import batch_text
from .trace_context_reader import ContextReader
from .verbatim import encode

LINES = (
    "我说的是昨天午饭和谁一起，你说的那家店是今天去的。",
    "和晓晗在江边我经常吃什么？",
    "你从哪几件事知道我的习惯？",
    "那次我带着谁去的？",
    "我不是说自己刚才难过，是她没收到消息。",
    "为什么你还没等到通知？",
    "不要复述我刚才的话。",
    "先听我把后半段讲完再说。",
    "可以接着往下讲了。",
    "上次你让我想想的到底是哪件事？",
    "他想知道你怎么确定的。",
    "你扮成一只叼着豆沙包的猫。",
    "让我尝一小口好吗？",
    "不是都给我，我只要一小块。",
    "刚才是谁想要吃的？",
    "别演了，那是真的发生过吗？",
    "这段你演一个抱着木箱的骑士。",
    "我亲眼看到梳子在蓝布袋里。",
    "小丘告诉我常欣说画笔在门房。",
    "想把画笔找回来得去哪里？",
    "还有谁也这么说过？",
    "那说画笔在大厅角落的又是谁？",
    "我刚才说错了，实际上看见的是雨伞。",
    "我不是要求现在就算出123加6。",
)


class Head(nn.Module):
    def __init__(self, model, kind):
        super().__init__()
        self.net = model
        self.kind = kind

    def forward(self, *args):
        if self.kind == "cue":
            y = self.net.cue(*args)
            return torch.stack((-y, y), 1)
        if self.kind == "listen":
            return self.net.multi(*args)
        if self.kind == "source":
            ids, batch, start = args
            h, tags, status = self.net(ids)
            ptr = self.net.pointers(h, ids, batch, start)
            return tags, status, ptr.transpose(1, 2).contiguous()
        if self.kind == "frame":
            direction, food, ptr, request = self.net(*args)
            return direction, food, ptr.transpose(1, 2).contiguous(), request
        if self.kind == "amount":
            size, ptr = self.net(*args)
            return size, ptr.transpose(1, 2).contiguous()
        if self.kind == "focus":
            return self._focus(*args)
        if self.kind == "voice":
            return self._voice(*args)
        raise ValueError(self.kind)

    def _voice(self, controls, prior):
        net = self.net
        if controls.device.type == "cpu" and not getattr(self, "expanded", False):
            return net(controls, prior)
        h = net.condition(controls)
        context = net.context(h)
        cell = net.cell
        outputs = []
        for i in range(prior.shape[1]):
            x = torch.cat((net.symbols(prior[:, i]), context), -1)
            a = F.linear(x, cell.weight_ih_l0, cell.bias_ih_l0)
            b = F.linear(h, cell.weight_hh_l0, cell.bias_hh_l0)
            ir, iz, ix = a.chunk(3, -1)
            hr, hz, hx = b.chunk(3, -1)
            n = torch.tanh(ix + torch.sigmoid(ir + hr) * hx)
            h = n + torch.sigmoid(iz + hz) * (h - n)
            outputs.append(h)
        return net.emit(torch.stack(outputs, 1))

    def _focus(self, ids, actor):
        net = self.net
        if ids.device.type == "cpu" and not getattr(self, "expanded", False):
            intent, labels, letters, spans = net(ids)
        else:
            x, valid, letters = net.encode(ids)
            cell = net.recurrent
            features = net.scale(x) * valid
            sides = []
            for suffix in ("", "_reverse"):
                h = features[:, 0, :cell.hidden_size] * 0
                c = h
                out = []
                indices = range(features.shape[1])
                for j in (reversed(indices) if suffix else indices):
                    def affine(z, name):
                        return F.linear(z, getattr(cell, "weight_" + name + "_l0" + suffix),
                                        getattr(cell, "bias_" + name + "_l0" + suffix))

                    i, f, g, o = (affine(features[:, j], "ih") + affine(h, "hh")).chunk(4, -1)
                    c = f.sigmoid() * c + i.sigmoid() * g.tanh()
                    h = o.sigmoid() * c.tanh()
                    out.append(h)
                sides.append(torch.stack(out[::-1] if suffix else out, 1))
            x = (x + net.projection(torch.cat(sides, -1))) * valid
            pooled = net.summarize(x, valid)
            intent, labels = net.intent(pooled), net.tags(x)
            spans = torch.cat((net.empty(pooled)[:, None], net.bounds(x).masked_fill(~valid, -1e4)), 1)
        return intent, labels, spans.transpose(1, 2).contiguous(), net.classify_actor(letters, actor)


def jobs(basis, lens, source, role):
    yield lens, "place", SurveyLens.load(lens), code(LINES)
    readings = statement(LINES)
    # Query each row at three different candidate offsets. These are not labels.
    positions = readings.ge(3).sum(1)
    starts = torch.stack((torch.ones_like(positions), 1 + positions // 2, positions), -1)
    net = StatementReader.load(ROOT / "adapters" / (source + ".pt")).model
    yield source, "source", Head(net, "source"), (
        readings, torch.arange(len(LINES)).repeat_interleave(3), starts.flatten()
    )
    name = "n1_trace_context_a"
    yield name, "context", ContextReader.load(name), (describe(LINES),)
    for name in (OBSERVE, REVISIT):
        last = torch.arange(len(LINES)) % len(EVENTS)
        yield name, name, Head(load(name).reader, "listen"), (*code(LINES), last)
    yield basis, "basis", Head(Citation.load(basis), "cue"), (batch_text(LINES)[0],)
    net = RoleFocus.load(role)
    ids = encode(LINES)
    flags = torch.zeros_like(ids)
    for i, text in enumerate(LINES):
        for k, field in enumerate(("猫", "豆沙包", "门房"), 1):
            j = text.find(field)
            if j >= 0:
                flags[i, j:j + len(field)] = k
    yield role, "role", Head(net.focus, "focus"), (ids, flags.eq(1))
    yield role, "scene", net.address, (ids,)
    yield role, "scope", net.scope, (ids,)
    yield role, "amount", Head(net.measure, "amount"), (ids,)
    yield role, "frame", Head(net.frame, "frame"), (ids, flags, torch.arange(len(LINES)) % 2)
    name = "n1_grounded_voice_b"
    voice = Voice.load(name)
    rows = list(course())
    prior = torch.zeros(len(rows), voice.width, dtype=torch.long)
    prior[:, 0] = len(voice.alphabet)
    for i, (_, text) in enumerate(rows):
        prior[i, 1:len(text)+1] = torch.tensor([voice.alphabet.index(ch) for ch in text])
    yield name, "voice", Head(voice, "voice"), (torch.tensor([k for k, _ in rows]), prior)


@torch.inference_mode()
def run(tag, **options):
    import torch_directml as dml

    if not tag.isalnum():
        raise ValueError("tag")
    dst = ROOT / "results" / ("gpu_grounded_" + tag + ".json")
    if dst.exists():
        raise FileExistsError(dst)
    torch.set_num_threads(1)
    device = dml.device()
    if device.type != "privateuseone":
        raise RuntimeError("no DirectML device")
    results = {}
    for name, key, net, inputs in jobs(**options):
        path = ROOT / "adapters" / (name + ".pt")
        weight = digest(path)
        net.eval()
        print(key, flush=True)
        try:
            cpu_error = None
            if key in ("role", "voice"):
                base = net(*inputs)
                net.expanded = True
                expanded = net(*inputs)
                net.expanded = False
                torch.testing.assert_close(base, expanded, atol=2e-5, rtol=1e-5)
                if isinstance(base, tuple):
                    cpu_error = max((a - b).abs().max().item() for a, b in zip(base, expanded, strict=True))
                else:
                    cpu_error = (base - expanded).abs().max().item()
            row = compare(net, inputs, device)
        except (RuntimeError, AssertionError, UserWarning, NotImplementedError) as exc:
            row = dict(passed=False, error=type(exc).__name__, reason=str(exc).splitlines()[0][:280])
        if digest(path) != weight:
            raise RuntimeError("changed checkpoint")
        results[key] = dict(checkpoint=name, sha256=weight, examples=len(inputs[0]),
                            parameters=sum(p.numel() for p in net.parameters()),
                            expanded_cpu_error=cpu_error, **row)
        print(row, flush=True)
    passed = len(results) == 12 and all(row["passed"] for row in results.values())
    report = dict(device=dml.device_name(0).strip(chr(0)), torch=str(torch.__version__),
                  directml=version("torch-directml"), backend=str(device), options=options,
                  source=digest(Path(__file__)), compare=digest(ROOT / "path_gpu.py"),
                  operations=digest(ROOT / "reactivation_gpu.py"), max_abs_limit=LIMIT,
                  scope="Host tokenization, test frame creation and comparisons. Device forward only. "
                        "LSTM and GRU expanded on device, checked against native CPU. Voice uses "
                        "teacher-forced prior symbols for each control. No semantic or end-to-end score.",
                  results=results, passed=passed)
    with dst.open("x", encoding="utf8") as f:
        json.dump(report, f, indent=2)
        f.write("\n")
    if not passed:
        raise SystemExit(1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("tag")
    parser.add_argument("--basis", default="n1_recall_basis_b")
    parser.add_argument("--lens", default="n1_place_surveyb")
    parser.add_argument("--source", default="statement_source_observedb")
    parser.add_argument("--role", default="n1_role_focus_l")
    run(**vars(parser.parse_args()))
