"""Check neural candidate review on untouched teaching programs and damaged copies."""

import json
import warnings
from random import Random

import torch

from .concept_train import ROOT
from .continual import digest
from .program_model import BOS, EOS, PAD
from .program_review import Review
from .program_review_train import perturb, practice


@torch.inference_mode()
def parity():
    import torch_directml as dml

    torch.set_num_threads(1)
    path = ROOT / "adapters/n1_review.pt"
    ckpt = torch.load(path, weights_only=True, map_location="cpu")
    words = ckpt["words"]
    rng = Random(49763)
    all_rows = practice(words)
    rows = []
    for tokens, _ in rng.sample(all_rows, 32):
        changed = tokens
        for _ in range(100):
            changed, _ = perturb(rng, tokens, all_rows, len(words))
            if changed != tokens:
                break
        if tokens == changed:
            raise ValueError("no corruption generated")
        for t in (tokens, changed):
            rows.append(torch.tensor([BOS, *t, EOS]))
    ids = torch.nn.utils.rnn.pad_sequence(rows, batch_first=True, padding_value=PAD)
    model = Review(len(words))
    model.load_state_dict(ckpt["model"])
    model.eval()
    cpu = model(ids)
    device = dml.device()
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message=".*will fall back to run on the CPU.*")
        gpu = model.to(device)(ids.to(device))
        assert all(t.device == device for t in (*model.parameters(), *gpu))
        gpu = tuple(out.cpu() for out in gpu)
    errs = [float((a - b).abs().max()) for a, b in zip(cpu, gpu, strict=True)]
    same = dict(
        quality=int(((cpu[0] > 0) == (gpu[0] > 0)).sum()),
        arity=int((cpu[2].argmax(-1) == gpu[2].argmax(-1)).sum()),
        token=int((((cpu[1] > 0) == (gpu[1] > 0)) | ids.eq(PAD)).all(1).sum()),
    )
    return dict(
        sha256=digest(path),
        seed=49763,
        device=dml.device_name(0).strip("\0"),
        torch=str(torch.__version__),
        items=len(rows),
        same=same,
        errors=errs,
        passed=min(same.values()) == len(rows) and max(errs) < 0.01,
    )


if __name__ == "__main__":
    report = parity()
    print(report, flush=True)
    (ROOT / "results/gpu_n1_review.json").write_text(json.dumps(report, indent=2), encoding="utf8")
    raise SystemExit(int(not report["passed"]))
