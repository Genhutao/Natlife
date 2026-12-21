"""Compare the recurrent narrative plan and spoken text on CPU and DirectML."""

import json
import warnings
from random import Random

import torch
from torch.nn import functional as F

from .concept_train import ROOT
from .continual import digest
from .dialogue_state import MOODS, ROLES
from .dialogue_voice import VARIANTS
from .narrative import Narrative
from .narrative_train import batch
from .neural_dialogue import entity_tensor, restore
from .shared_voice import SCENES, variants_for


@torch.inference_mode()
def audit():
    import torch_directml as dml

    torch.set_num_threads(2)
    cues = restore("n1_shared_memory")["cues"]
    model = Narrative.load(cues)
    x, y = batch(Random(791326), cues, 1024)
    cases = [(scene, role, index) for scene in SCENES for role in ROLES for index in range(VARIANTS)]

    def one(items, bank):
        return F.one_hot(torch.tensor([bank.index(i) for i in items]), len(bank)).float()

    names = (
        "霜",
        "铜铃",
        "琉璃鸟",
        "黎明之星",
        "飞行的水母",
        "云朵里的花园",
        "山顶的旧自行车",
        "会打喷嚏的独角兽",
    )
    refs = [
        variants_for(r, s)[j].replace("#", names[i % len(names)]) for i, (s, r, j) in enumerate(cases)
    ]
    inputs = (
        one([s for s, r, j in cases], SCENES),
        one([r for s, r, j in cases], ROLES),
        torch.zeros(len(cases), len(MOODS)),
        one([j for s, r, j in cases], tuple(range(VARIANTS))),
        torch.cat([entity_tensor(names[i % len(names)]) for i in range(len(cases))]),
    )

    def run(device):
        for m in (model.sequence, model.voice):
            m.to(device)
            assert all(p.device == device for p in m.parameters())
        state = None
        values = []
        for part in x.to(device).split(1, dim=1):
            scores, state = model.sequence(part, state)
            assert scores.device == device and state.device == device
            values.append(scores.cpu())
        output = model.voice.generate(*(v.to(device) for v in inputs), limit=78)
        return torch.cat(values, 1), output

    logits, a = run(torch.device("cpu"))
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message=".*will fall back to run on the CPU.*")
        values, b = run(dml.device())
    correct = values.argmax(-1) == y
    errors = float((values - logits).abs().max())
    report = dict(
        device=dml.device_name(0).strip("\0"),
        torch=str(torch.__version__),
        models={k: digest(ROOT / f"adapters/{k}.pt") for k in ("n1_narrative", "n1_shared_voice")},
        whole_dialogues=int(correct.all(1).sum()),
        trajectories=len(y),
        ticks=int(y.numel()),
        right_actions=int(correct.sum()),
        error=errors,
        same_actions=int((logits.argmax(-1) == values.argmax(-1)).sum()),
        utterances=len(a),
        same_text=sum(t == v for t, v in zip(a, b, strict=True)),
        faithful=sum(v == (ref, True) for v, ref in zip(b, refs, strict=True)),
        passed=bool(a == b and errors < 0.01 and torch.equal(logits.argmax(-1), values.argmax(-1))),
    )
    print(report)
    (ROOT / "results/gpu_n1_narrative.json").write_text(json.dumps(report, indent=2), encoding="utf8")
    if not report["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    audit()
