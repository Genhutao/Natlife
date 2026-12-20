"""DirectML parity for open speech, all voluntary message classes and learned pacing."""

import json
import random
import warnings
from unittest.mock import patch

import torch
from torch.nn import functional as F

from .concept_train import ROOT
from .continual import digest
from .dialogue_state import MOODS, ROLES
from .dialogue_voice import VARIANTS
from .gpu_check import rotation
from .initiative_audit import TESTS
from .initiative_model import SAY
from .initiative_phrases import PHRASES
from .initiative_runtime import InitiativeSystem
from .initiative_train import sample
from .neural_dialogue import entity_tensor
from .timeline import batch_text


@torch.inference_mode()
def parity():
    import neural.model as neural
    import torch_directml as dml

    torch.set_num_threads(1)
    system = InitiativeSystem.load(None)
    rng = random.Random(214520)
    input_ids = torch.tensor([sample(rng, 30, 0.5)[0] for _ in range(24)])
    prompts = [q for v in TESTS.values() for q in v]
    labels = []
    for category, phrases in PHRASES.items():
        for k, phrase in enumerate(phrases):
            word = (
                rng.choice(("星", "云溪", "阿喜", "月桂糕", "北海图书馆", "浅蓝色的手提袋"))
                if "#" in phrase
                else ""
            )
            labels.append((SAY.index(category), k, word, phrase.replace("#", word)))

    def run(device):
        sensor = system.sensor.to(device)
        policy = system.controller.to(device)
        voice = system.decoder.to(device)
        if any(p.device != device for net in (sensor, policy, voice) for p in net.parameters()):
            raise RuntimeError("wrong weight device")
        results = policy(input_ids.to(device))
        logits = sensor(*batch_text(prompts, device))[0]
        outputs = (results.mode, results.pace, results.say, results.mix, logits)
        if any(x.device != device for x in outputs):
            raise RuntimeError("wrong result device")
        n = len(labels)
        s = F.one_hot(torch.tensor([i for i, k, w, t in labels]), len(SAY)).float().to(device)
        v = F.one_hot(torch.tensor([k for i, k, w, t in labels]), VARIANTS).float().to(device)
        entities = torch.cat([entity_tensor(w) for i, k, w, t in labels]).to(device)
        decoded = voice.generate(
            s, s.new_zeros(n, len(ROLES)), s.new_zeros(n, len(MOODS)), v, entities, limit=64
        )
        return [x.cpu() for x in outputs], decoded

    cpu, left = run(torch.device("cpu"))
    device = dml.device()
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message=".*will fall back to run on the CPU.*")
        with patch.object(neural, "_apply_rope", rotation(system.sensor.attn_config.head_dim, device)):
            gpu, right = run(device)
    differences = [float((a - b).abs().max()) for a, b in zip(cpu, gpu, strict=True)]
    match = [int((a.argmax(-1) == b.argmax(-1)).sum()) for a, b in zip(cpu, gpu, strict=True)]
    equal = [a.argmax(-1).numel() for a in cpu]
    success = sum(v == (target, True) for v, (*_, target) in zip(right, labels, strict=True))
    passed = match == equal and max(differences) < 0.01 and right == left
    report = dict(
        weights={
            name: digest(ROOT / "adapters" / (name + ".pt"))
            for name in ("n1_initiative", "n1_initiative_voice", system.version)
        },
        device=dml.device_name(0).strip("\0"),
        torch=str(torch.__version__),
        max_error=differences,
        matches=match,
        n=equal,
        utterance_n=len(right),
        same_utterances=sum(r == l for r, l in zip(right, left, strict=True)),
        exact_voice_targets=success,
        passed=passed,
    )
    print(report, flush=True)
    (ROOT / "results" / "gpu_n1_initiative.json").write_text(
        json.dumps(report, indent=2), encoding="utf8"
    )
    return passed


if __name__ == "__main__":
    raise SystemExit(int(not parity()))
