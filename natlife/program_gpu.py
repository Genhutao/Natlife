"""Compare ProgramN1 on CPU and DirectML. Generated programs are never executed."""

import argparse
import hashlib
import io
import json
import warnings
from dataclasses import dataclass
from functools import partial
from importlib.metadata import version
from unittest.mock import patch

import torch
from torch.nn import functional as F

from .concept_train import ROOT
from .gpu_check import rotation
from .program_model import BOS, EOS, load_program
from .timeline import batch_text

PROBES = (
    "请写 Python 函数 solve(a)，统计整数列表 a 里奇数的个数。",
    "用 Python 实现 solve(s)，判断字符串 s 正着读和倒着读是否相同。",
    "给定正整数 n，写 Python 函数 solve(n) 算出从 1 到 n 的平方和。",
    "写一个 Python 函数 solve(a,k)，把列表 a 循环右移 k 位后返回。",
    "用 Python 写 solve(a,b)，返回两个整数列表共有的元素，去重后升序排列。",
    "实现 Python 函数 solve(a)，求整数数组中最长连续严格递增段的长度。",
)
LIMIT = 256
TOLERANCE = 0.01


def unrolled_step(model, code, prev, state=None):
    """One batch-first step with the writer's original PyTorch i, f, g, o weights."""
    if prev.ndim != 2 or prev.size(1) != 1:
        raise ValueError("expected one previous token per row")
    memory = code
    if isinstance(memory, tuple):
        code = memory[0]
    writer = model.writer
    x = torch.cat((model.lexemes(prev)[:, 0], code), dim=-1)
    if state is None:
        zeros = code.new_zeros(writer.num_layers, len(code), writer.hidden_size)
        state = zeros, zeros
    hidden, cells = [], []
    # DirectML lacks aten::_thnn_fused_lstm_cell. Keep both affine maps on device.
    for layer in range(writer.num_layers):
        h, c = state[0][layer], state[1][layer]
        gates = F.linear(x, getattr(writer, f"weight_ih_l{layer}"), getattr(writer, f"bias_ih_l{layer}"))
        gates += F.linear(
            h, getattr(writer, f"weight_hh_l{layer}"), getattr(writer, f"bias_hh_l{layer}")
        )
        i, f, g, o = gates.chunk(4, dim=-1)
        c = f.sigmoid() * c + i.sigmoid() * g.tanh()
        x = o.sigmoid() * c.tanh()
        hidden.append(x)
        cells.append(c)
    scores = (
        model.project_context(x[:, None], *memory[1:])
        if isinstance(memory, tuple)
        else model.project(x[:, None])
    )
    return scores, (torch.stack(hidden), torch.stack(cells))


@dataclass
class Trace:
    tokens: list[list[int]]  # Includes EOS, excludes any steps after that row ended.
    logits: torch.Tensor
    hidden: torch.Tensor
    cells: torch.Tensor


@torch.no_grad()
def decode(step, code, limit=LIMIT, prefix=None):
    """Greedy rollout, or replay supplied CPU tokens to measure errors after divergence."""
    if not 1 <= limit <= LIMIT:
        raise ValueError("invalid token limit")
    inputs = code
    if isinstance(inputs, tuple):
        code = inputs[0]
    prev = torch.full((len(code), 1), BOS, device=code.device)
    state = None
    tokens = [[] for _ in range(len(code))]
    logits, hidden, cells = [], [], []
    for t in range(limit):
        scores, state = step(inputs, prev, state)
        if any(x.device != code.device for x in (scores, *state)):
            raise RuntimeError("writer returned tensors on the wrong device")
        logits.append(scores[:, 0].cpu())
        hidden.append(state[0].transpose(0, 1).cpu())
        cells.append(state[1].transpose(0, 1).cpu())
        if prefix is None:
            prev = scores.argmax(-1)
        else:
            prev = torch.tensor(
                [[row[t] if t < len(row) else EOS] for row in prefix], device=code.device
            )
        for row, (token,) in zip(tokens, prev.tolist(), strict=True):
            if not row or row[-1] != EOS:
                row.append(token)
        if all(row[-1] == EOS for row in tokens):
            break
    return Trace(tokens, torch.stack(logits, 1), torch.stack(hidden, 1), torch.stack(cells, 1))


def compare(questions, cpu_code, cpu, gpu_code, step):
    # Free decoding always runs independently. Only reuse its scores when all
    # prefixes are identical. Otherwise replay through the CPU endpoint, even EOS.
    gpu = decode(step, gpu_code)
    aligned = gpu if cpu.tokens == gpu.tokens else decode(step, gpu_code, prefix=cpu.tokens)
    cases = []
    for i, (question, a, b) in enumerate(zip(questions, cpu.tokens, gpu.tokens, strict=True)):
        n = len(a)
        if isinstance(cpu_code, tuple):
            delta = max(
                (a0[i].float() - b0[i].cpu().float()).abs().max().item()
                for a0, b0 in zip(cpu_code, gpu_code, strict=True)
            )
        else:
            delta = (cpu_code[i] - gpu_code[i].cpu()).abs().max().item()
        errors = {"max_code_error": delta}
        for field, metric in (("logits", "logit"), ("hidden", "hidden"), ("cells", "cell")):
            ref, trial = getattr(cpu, field)[i, :n], getattr(aligned, field)[i, :n]
            errors[f"max_{metric}_error"] = (ref - trial).abs().max().item()
        same = a == b
        ended = a[-1] == b[-1] == EOS
        cases.append(
            dict(
                probe=question,
                probe_sha256=hashlib.sha256(question.encode("utf8")).hexdigest(),
                cpu_ids=a,
                gpu_ids=b,
                cpu_eos=a[-1] == EOS,
                gpu_eos=b[-1] == EOS,
                same_tokens=same,
                prefix_steps=n,
                passed=same and ended and n > 1 and all(v < TOLERANCE for v in errors.values()),
                **errors,
            )
        )
    return cases


@torch.no_grad()
def evaluate(name):
    import neural.model as neural
    import torch_directml as dml

    torch.set_num_threads(2)
    weights = (ROOT / "adapters" / f"{name}.pt").read_bytes()
    if name in {
        "n1_composition",
        "n1_breadth",
        "n1_algorithms",
        "n1_planning",
        "n1_replay",
        "n1_pairs",
        "n1_delta",
        "n1_phases",
        "n1_variety",
        "n1_linked",
    }:
        from .compositional_code import load_contextual

        model = load_contextual(io.BytesIO(weights))
    else:
        model = load_program(io.BytesIO(weights))
    cpu_code, _ = model.encode(*batch_text(PROBES))
    cpu = decode(model.write_tokens, cpu_code)
    device = dml.device(0)
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message=".*will fall back to run on the CPU.*")
        model.to(device)
        if any(p.device != device for p in model.parameters()):
            raise RuntimeError("model parameters missing from DirectML")
        with patch.object(neural, "_apply_rope", rotation(model.attn_config.head_dim, device)):
            gpu_code, _ = model.encode(*batch_text(PROBES, device))
        if any(x.device != device for x in (gpu_code if isinstance(gpu_code, tuple) else (gpu_code,))):
            raise RuntimeError("encoder output missing from DirectML")
        cases = compare(PROBES, cpu_code, cpu, gpu_code, partial(unrolled_step, model))
    report = dict(
        model=name,
        sha256=hashlib.sha256(weights).hexdigest(),
        device=dml.device_name(0).rstrip("\0"),
        parameter_device=str(model.tok_emb.weight.device),
        torch=str(torch.__version__),
        torch_directml=version("torch-directml"),
        limit=LIMIT,
        tolerance=TOLERANCE,
        same_tokens=sum(c["same_tokens"] for c in cases),
        max_logit_error=max(c["max_logit_error"] for c in cases),
        passed=all(c["passed"] for c in cases),
        cases=cases,
    )
    path = ROOT / "results" / f"gpu_{name}.json"
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2), encoding="utf8")
    print({k: v for k, v in report.items() if k != "cases"})
    return report["passed"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "name",
        nargs="?",
        choices=(
            "n1_grounded",
            "n1_program",
            "n1_composition",
            "n1_breadth",
            "n1_algorithms",
            "n1_planning",
            "n1_replay",
            "n1_pairs",
            "n1_delta",
            "n1_phases",
            "n1_variety",
            "n1_linked",
        ),
        default="n1_grounded",
    )
    raise SystemExit(int(not evaluate(parser.parse_args().name)))
