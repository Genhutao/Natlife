"""Actual completions and contrast losses from one student, isolated from the chat services."""

import json
import random
from pathlib import Path

import torch

from .adhara_lora import fold_for_inference
from .batch_decode import chat_many
from .concept_train import ROOT
from .context_eval import AdharaClient
from .continual import answer_loss, digest
from .distill import messages_to_prompt_ids
from .open_dialogue_audit import _evaluate
from .studio_collect import HOME


@torch.inference_mode()
def audit(tag, reference=None, seed=20261221):
    from neural.tokenizer import EOS_ID, PAD_ID

    path = ROOT / "adapters" / (tag + ".pt")
    ck = Path(reference) if reference and reference != "base" else None if reference == "base" else path
    client = AdharaClient(threads=3, lora_path=str(ck) if ck else None)
    if ck:
        fold_for_inference(client.fw.model)
    tok = client.fw.tokenizer

    def begin():
        messages = []

        def step(text):
            messages.append(dict(role="user", content=text))
            result = chat_many(client, [messages], limit=80, batch_size=1)[0]
            messages.append(dict(role="assistant", content=result))
            return dict(text=result, turn=len(messages) // 2)

        return step

    data = HOME / (tag + ".holdout.jsonl")
    records = [json.loads(x) for x in data.read_text(encoding="utf8").splitlines()]
    random.Random(seed).shuffle(records)
    scores = []
    for x in records[:120]:
        prompt = messages_to_prompt_ids(tok, x["messages"])
        ids = tok.encode(x["target"], allow_special=False) + [EOS_ID]
        loss = answer_loss(client.fw.model, [(prompt, ids)], PAD_ID)
        scores.append(loss.item())
    report = _evaluate(begin, seed)
    for k in [
        "role_label_matches",
        "owner_label_matches",
        "mood_label_matches",
        "ordered_route_present",
        "required_sources_present",
        "extraneous_support_present",
        "refs_in_bounds",
    ]:
        report["objective"].pop(k, None)
    report.update(
        sha256=digest(ck) if ck else "base",
        data=digest(data),
        targets=len(scores),
        nll=sum(scores) / len(scores),
        scope="Unprompted single Adhara2 student. No N1 memory or controller. Independent synthetic prompts, semantic review required.",
    )
    dest = (
        ROOT / "results" / ("free_" + tag + ("_" + Path(reference).stem if reference else "") + ".json")
    )
    dest.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf8")
    print("audit", report["nll"], report["turn_count"], dest, flush=True)


if __name__ == "__main__":
    import sys

    audit(*sys.argv[1:])
