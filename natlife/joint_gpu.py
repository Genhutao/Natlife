"""Compare greedy CPU/DirectML prefixes on independent multi-turn Adhara runs."""

import argparse
import json
from unittest.mock import patch

import torch

from .adhara_lora import fold_for_inference
from .context_eval import AdharaClient
from .continual import digest
from .distill import messages_to_prompt_ids
from .gpu_check import decode, rotation
from .joint_scenes import ROOT, write_once

PROBES = {
    "assignment": ("乔然先把空竹送到画室，后又转交给温青。现在谁拿着空竹？", "是谁先送过去的？"),
    "feeling": ("大家都在替我庆祝，我只想找个安静的地方坐一会。", "你觉得我现在想热闹些吗？"),
    "clarification": ("我记得昨天和人见过面。那人是谁呀？", "想起来了，我见的是阿云。见的是谁？"),
    "role": ("你是海边那只看守灯塔的猫。", "起雾了，我可以来借个光吗？"),
    "change": ("一开始在琴房，后来去了厨房。现在在哪儿？", "说反了，先去的厨房，后来去了琴房。现在呢？"),
    "function": ("给整数列表去重并保留首次出现的顺序，先说思路。", "用 Python 写出这个函数。"),
}


def roll(fw, limit):
    for label, turns in PROBES.items():
        history = []
        for index, user in enumerate(turns):
            history.append(dict(role="user", content=user))
            ids = messages_to_prompt_ids(fw.tokenizer, history)
            fw._check_prompt(ids, limit)
            scores, tokens, elapsed = decode(fw.model, ids, limit)
            answer = fw.tokenizer.decode(tokens)
            history.append(dict(role="assistant", content=answer))
            yield (label, index), (ids, scores, tokens, answer, elapsed)


@torch.no_grad()
def run(name, tag, limit):
    import torch_directml as dml

    if not name.isalnum() or not tag.isalnum() or not 1 <= limit <= 64:
        raise ValueError("invalid options")
    path = ROOT / "adapters" / (name + ".pt")
    out = ROOT / "results" / ("joint_gpu_" + tag + ".json")
    if out.exists():
        raise FileExistsError(tag)
    before = digest(path)
    expected = json.loads((ROOT / "results" / ("train_" + name + ".json")).read_text("utf8"))
    if before != expected["sha256"]:
        raise ValueError("adapter changed")
    fw = AdharaClient(threads=3, lora_path=str(path)).fw
    import neural.model as neural

    count = fold_for_inference(fw.model)
    device = dml.device(0)
    fw.model.eval()
    cpu = dict(roll(fw, limit))
    print("reference", len(cpu), flush=True)
    fw.model.to(device)
    if any(p.device.type != device.type for p in fw.model.parameters()):
        raise ValueError("incomplete transfer")
    cases = []
    with patch.object(neural, "_apply_rope", rotation(fw.model.config.head_dim, device)):
        for key, (ids, logits, tokens, answer, elapsed) in roll(fw, limit):
            inputs, ref, words, text, seconds = cpu[key]
            delta = float((ref - logits).abs().max()) if ids == inputs else None
            ok = bool(tokens) and ids == inputs and words == tokens and delta < 0.01
            cases.append(
                dict(
                    topic=key[0],
                    turn=key[1] + 1,
                    inputs_equal=ids == inputs,
                    input_tokens=len(ids),
                    max_logit_error=delta,
                    same_tokens=words == tokens,
                    generated=len(tokens),
                    cpu=text,
                    gpu=answer,
                    cpu_seconds=seconds,
                    gpu_seconds=elapsed,
                    passed=ok,
                )
            )
            print(key, len(tokens), delta, ok, flush=True)
    if len(cases) != len(cpu) or digest(path) != before:
        raise ValueError("incomplete coverage or file changed")
    result = dict(
        name=name,
        sha256=before,
        device=dml.device_name(0).rstrip("\0"),
        torch=str(torch.__version__),
        modules=count,
        parameter_device=str(fw.model.tok_emb.weight.device),
        limit=limit,
        cases=cases,
        passed=all(r["passed"] for r in cases),
        scope="Independent greedy prefixes on each device, with folded adapters and no live memory. DirectML uses the equivalent interleaved rotation. Scores compare first-step logits only on equal inputs. Numerical checks are not semantic grades.",
    )
    write_once(out, (json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False) + "\n").encode())
    return result["passed"]


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--name", required=True)
    p.add_argument("--tag", required=True)
    p.add_argument("--limit", type=int, default=24)
    raise SystemExit(int(not run(**vars(p.parse_args()))))
