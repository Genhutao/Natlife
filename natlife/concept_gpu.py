"""N1 DirectML comparison on actual memory writes, hops, action logits and answers."""

import argparse
import json
from unittest.mock import patch

import torch

from .concept_eval import MANUAL, load
from .concept_stress import PROBES
from .concept_train import ROOT, pack, tokenizer
from .continual import digest
from .gpu_check import rotation


@torch.no_grad()
def evaluate(path):
    import neural.model as neural
    import torch_directml as dml

    torch.set_num_threads(3)
    model = load(path)
    device = dml.device()
    cases = MANUAL + PROBES if model.adaptive else MANUAL

    if model.conflict:
        from .idle_eval import scenarios

        cases = cases + [(s.turns, s.query, s.target) for _, a, b in scenarios(2) for s in (a, b)]

    decoder = None
    if hasattr(model, "mix"):
        from .utterance import load_decoder

        voice = ROOT / "adapters" / "n1_voice.pt"
        decoder = load_decoder(voice, path)

    def predict(turns, q, dev):
        x, l = pack(turns)
        state = model.remember(x[None].to(dev), l[None].to(dev))
        ids, lengths = pack([q])
        out = model(ids.to(dev), lengths.to(dev), memory=state)
        utterance = decoder.generate(out, model.tok_emb.weight)[0] if decoder is not None else None
        return utterance, [
            out[k].cpu() for k in ("logits", "focus", "first", "second", "third", "support") if k in out
        ]

    refs = [predict(t, q, "cpu") for t, q, _ in cases]
    model.to(device)
    if decoder is not None:
        decoder.to(device)
    report = dict(
        sha256=digest(path),
        device=dml.device_name(0).rstrip("\x00"),
        torch=str(torch.__version__),
        cases=[],
        voice_sha256=digest(voice) if decoder is not None else None,
    )
    with patch.object(
        neural, "_apply_rope", rotation(model.config.d_model // model.config.n_heads, device)
    ):
        for (turns, q, target), ref in zip(cases, refs, strict=True):
            text, ref = ref
            generated, pred = predict(turns, q, device)
            row = dict(
                query=q,
                same_sentence=text == generated,
                sentence=generated,
                target=target,
                token=tokenizer().decode([int(pred[0].argmax())]),
                error=max((a - b).abs().max().item() for a, b in zip(pred, ref)),
                same=[bool(a.argmax() == b.argmax()) for a, b in zip(pred, ref)],
            )
            print(row, flush=True)
            report["cases"].append(row)
    report["passed"] = all(
        r["same_sentence"] and all(r["same"]) and r["error"] < 0.01 for r in report["cases"]
    )
    (ROOT / "results" / f"gpu_{path.stem}.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf8"
    )
    return report["passed"]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("name")
    raise SystemExit(int(not evaluate(ROOT / "adapters" / (ap.parse_args().name + ".pt"))))
