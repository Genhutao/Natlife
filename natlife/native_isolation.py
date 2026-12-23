"""Audit every persisted Adhara tensor except the actual adapter trainables.

The digest of the unloaded base uses the original names. LoRALinear moves
the linear parameters under "base" and adds A and B. Any other new tensor
or change to *any* base parameter, including a live buffer, must fail.
"""

from hashlib import sha256
from pathlib import Path

from .adhara_lora import LoRALinear


def audit_base(fw):
    adapters = {name for name, sub in fw.model.named_modules() if isinstance(sub, LoRALinear)}
    allowed = {f"{prefix}.{p}" for prefix in adapters for p in ("A", "B")}
    if not adapters or allowed != {k for k, v in fw.model.named_parameters() if v.requires_grad}:
        raise ValueError("only LoRA factors may train")
    base = {}
    for k, t in fw.model.state_dict().items():
        if k in allowed:
            continue
        parent, _, local = k.rpartition(".")
        if parent.endswith(".base") and parent[:-5] in adapters and local in ("weight", "bias"):
            k = parent[:-5] + "." + local
        if k in base:
            raise ValueError("duplicate base tensor")
        base[k] = t
    h = sha256()
    memory = sha256()
    live = 0
    for name in sorted(base):
        raw = base[name].detach().cpu().contiguous().view(-1).numpy().tobytes()
        tag = name.encode("utf8")
        h.update(tag)
        h.update(raw)
        if "live_" in name or "memory" in name or "micro_expert" in name:
            memory.update(tag)
            memory.update(raw)
        live += int(name.rsplit(".", 1)[-1].startswith("live_"))
    if not live or memory.hexdigest() != fw.live_digest_before:
        raise ValueError("episode leaked into live state or a frozen memory tensor changed")
    if h.hexdigest() != fw.digest_before:
        raise ValueError("frozen base changed")
    return dict(
        base=h.hexdigest(),
        memory=memory.hexdigest(),
        live_tensors=live,
        base_tensors=len(base),
        lora_factors=len(allowed),
    )


def compatible(previous, spec, trainer):
    """Accept a pre-audit cursor only if reverting the audit patch exactly
    reproduces the original source. Other inputs must match byte-for-byte.
    """
    if previous == spec:
        return True
    legacy = "e2f907d4096e36c52ff0a8e36afa640c877a0a314fedbf9de091c139f1f1da04"
    original = previous.get("training_source", {})
    current = spec["training_source"]
    if original.get("native_train.py") != legacy:
        return False
    src = Path(trainer).read_bytes()
    if sha256(src).hexdigest() != current["native_train.py"]:
        return False
    if sha256(Path(__file__).read_bytes()).hexdigest() != current["native_isolation.py"]:
        return False
    old = dict(current)
    del old["native_isolation.py"]
    old["native_train.py"] = legacy
    if dict(spec, training_source=old) != previous:
        return False
    for before, after in REVERT_AUDIT:
        if src.count(before) != 1:
            return False
        src = src.replace(before, after)
    return sha256(src).hexdigest() == legacy


REVERT_AUDIT = (
    (b"from .native_isolation import audit_base, compatible\n", b""),
    (b"    before = audit_base(fw)\n", b""),
    (b'                ROOT / "native_isolation.py",\n', b""),
    (b'        if not compatible(ck["spec"], spec, __file__):', b'        if ck["spec"] != spec:'),
    (
        b'        resumed = dict(cursor=len(rows), source=ck["spec"]["training_source"]["native_train.py"])\n',
        b"",
    ),
    (
        b"    after = audit_base(fw)\n    if before != after:",
        b"    if fw.live_digest() != fw.live_digest_before:",
    ),
    (b"    resumed = None\n", b""),
    (b'    spec["audit"] = dict(before=before, after=after, recovery=resumed)\n', b""),
)
