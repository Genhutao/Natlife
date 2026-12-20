"""DirectML parity check on Adhara itself, with folded Galaxy adapters."""

import argparse
import json
import time
from pathlib import Path
from unittest.mock import patch

import torch

from .adhara_lora import fold_for_inference
from .context_eval import SYSTEM, AdharaClient
from .continual import digest
from .distill import messages_to_prompt_ids


def rotation(width, device):
    # DirectML 0.2.5 crashes on flip of a strided 5D tensor. A signed
    # permutation implements exactly the same interleaved rotation.
    mat = torch.zeros(width, width)
    for i in range(0, width, 2):
        mat[i + 1, i], mat[i, i + 1] = -1.0, 1.0
    mat = mat.to(device)

    def rotate(x, cos, sin):
        t = x.contiguous()
        return t * cos + (t @ mat) * sin

    return rotate


@torch.no_grad()
def decode(model, ids, limit):
    from neural.tokenizer import EOS_ID, SEP_ID, USER_ID

    device = model.tok_emb.weight.device
    cache = None
    generated = []
    start = time.perf_counter()
    for i in range(limit):
        x = torch.tensor([ids if not i else generated[-1:]], device=device)
        out = model(x, past_kv=cache, use_live_memory=False, isolate_documents=False)
        cache = out["present_kv"]
        scores = out["logits"][0, -1].cpu()
        if i == 0:
            initial = scores
        token = int(scores.argmax())
        if token in (EOS_ID, SEP_ID, USER_ID):
            break
        generated.append(token)
    return initial, generated, round(time.perf_counter() - start, 3)


def run(adapter, limit):
    import torch_directml as dml

    fw = AdharaClient(threads=3, lora_path=adapter).fw
    import neural.model as neural

    device = dml.device()
    model = fw.model
    count = fold_for_inference(model)
    items = []
    probes = [
        ("只说答案：三加五等于多少？", ""),
        ("今天终于毕业啦！", SYSTEM),
        ("负责人和时间呢？", SYSTEM + "\n【长期记忆摘要】\n潮音项目由颜清负责，周日评审。"),
    ]
    if adapter.stem == "reaction48":
        from .reaction_practice import SYSTEM as reaction

        probes.extend((q, reaction) for q in ("！", "没让你回来呀", "？"))
    if adapter.stem.startswith("python"):
        from .python_practice import SYSTEM as programming

        probes.extend(
            (q, programming)
            for q in (
                "Python 函数 solve(a)，对整数数组 a 返回升序的不重复元素。",
                "用 Python 写函数 solve(a,b) 返回两个整数的最大公因数。",
                "请用 Python 实现 solve(a,k)，整数数组 a 的所有长度正好是 k 的子段里，最大的元素总和是多少？",
            )
        )
    if adapter.stem == "beat44":
        from .performance_practice import setting

        probes.extend((q, setting("小猫")) for q in ("喜欢我嘛喵", "！", "没让你回来呀"))
    if adapter.stem == "companion52":
        from .bond_practice import DIRECT
        from .bond_practice import SYSTEM as companion
        from .companion_practice import BINARY

        probes.extend(
            [
                ("你爱我吗", companion),
                ("你爱我吗", companion + DIRECT),
                ("你可以理解我的话吗", companion + BINARY),
                ("你现在能听到我房间里的声音吗", companion + BINARY),
            ]
        )
    for q, system in probes:
        msgs = ([dict(role="system", content=system)] if system else []) + [dict(role="user", content=q)]
        ids = messages_to_prompt_ids(fw.tokenizer, msgs)
        items.append((ids, q, decode(model, ids, limit)))
    print("CPU reference ready", flush=True)
    model.to(device)
    assert all(p.device.type == device.type for p in model.parameters())
    result = dict(
        device=dml.device_name(0).rstrip("\0"),
        torch=str(torch.__version__),
        adapter=str(adapter),
        sha256=digest(adapter),
        modules=count,
        parameter_device=str(model.tok_emb.weight.device),
        cases=[],
    )
    with patch.object(neural, "_apply_rope", rotation(model.config.head_dim, device)):
        for ids, q, (ref, orig, t0) in items:
            scores, tokens, t1 = decode(model, ids, limit)
            diff = (scores - ref).abs().max().item()
            item = dict(
                prompt=q,
                max_logit_error=diff,
                cpu=fw.tokenizer.decode(orig),
                gpu=fw.tokenizer.decode(tokens),
                same_tokens=tokens == orig,
                cpu_sec=t0,
                gpu_sec=t1,
                generated=len(tokens),
            )
            result["cases"].append(item)
            print(item, flush=True)
    result["passed"] = all(
        c["same_tokens"] and c["generated"] and c["max_logit_error"] < 0.01 for c in result["cases"]
    )
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("adapter", type=Path)
    p.add_argument("--limit", type=int, default=24)
    args = p.parse_args()
    res = run(args.adapter, args.limit)
    (Path("natlife/results") / ("gpu_" + args.adapter.stem + ".json")).write_text(
        json.dumps(res, ensure_ascii=False, indent=2), encoding="utf8"
    )
    raise SystemExit(int(not res["passed"]))
