from hashlib import sha256
from pathlib import Path

import pytest
import torch
from torch import nn

from fusion.frozen import FrozenAdhara
from natlife import native_isolation, native_train
from natlife.adhara_lora import attach_lora
from natlife.native_isolation import audit_base, compatible


def mock_run():
    fw = FrozenAdhara()
    layer = nn.Module()
    layer.memory = nn.Module()
    layer.memory.k_proj = nn.Linear(5, 6)
    layer.memory.register_buffer("live_W1", torch.zeros(4, 8))
    layer.memory.register_buffer("live_updates", torch.tensor(0))
    layer.ffn = nn.Module()
    layer.ffn.w1 = nn.Linear(5, 5, bias=False)
    fw.model = nn.Module()
    fw.model.blocks = nn.ModuleList([layer])
    fw.digest_before = fw.state_digest()
    fw.live_digest_before = fw.live_digest()
    attach_lora(fw.model, r=3, alpha=6)
    return fw, layer


def test_trainable_factors_are_the_only_exception():
    fw, layer = mock_run()
    assert fw.live_digest() != fw.live_digest_before
    before = audit_base(fw)
    with torch.no_grad():
        layer.memory.k_proj.B.add_(0.21)
        layer.ffn.w1.A.add_(0.1)
    assert audit_base(fw) == before
    assert before["live_tensors"] == 2
    assert before["lora_factors"] == 4
    layer.memory.k_proj.base.bias.requires_grad_(True)
    with pytest.raises(ValueError, match="LoRA"):
        audit_base(fw)


@pytest.mark.parametrize(
    "target",
    ["live_W1", "live_updates", "memory.k_proj.base.weight", "ffn.w1.base.weight", "unexpected"],
)
def test_mutations_rejected(target):
    fw, layer = mock_run()
    if target == "unexpected":
        layer.register_buffer("unexpected", torch.ones(1))
    elif "." in target:
        layer.get_parameter(target).add_(1)
    else:
        getattr(layer.memory, target).add_(1)
    with pytest.raises(ValueError, match="frozen|leaked"):
        audit_base(fw)


def test_only_the_exact_audit_migration_is_allowed(tmp_path):
    trainer = Path(native_train.__file__)
    old = "e2f907d4096e36c52ff0a8e36afa640c877a0a314fedbf9de091c139f1f1da04"
    spec = dict(training_source={"native_train.py": old, "other.py": "locked"}, seed=34)
    data = trainer.read_bytes().replace(b"\r\n", b"\n")

    def changed(data):
        return dict(
            training_source={
                "native_train.py": sha256(data).hexdigest(),
                "native_isolation.py": sha256(Path(native_isolation.__file__).read_bytes()).hexdigest(),
                "other.py": "locked",
            },
            seed=34,
        )

    check = tmp_path / "changed.py"
    check.write_bytes(data)
    expected = changed(data)
    assert compatible(spec, expected, check)
    assert not compatible(dict(spec, seed=35), expected, check)
    tampered = data.replace(b"SEED = 362471", b"SEED = 362472")
    check.write_bytes(tampered)
    assert not compatible(spec, changed(tampered), check)
