"""Isolated, in-process Adhara2 experiments. No API, chat history or retrieval."""

from dataclasses import dataclass
import json
from time import perf_counter

import torch

from .adhara_lora import fold_for_inference, load_lora
from .native_trace import FIELDS, MARKER, ROLES, STEPS, WRITE_SCALE, Trace, batch
from .native_trace_fit import REPORT, STORE, digest
from .native_train import prompt

THRESHOLD = 0.32
GAIN = 2.25


@dataclass
class Recall:
    # Ephemeral current-query activations, never serialized.
    states: torch.Tensor
    signal: float
    read: float
    field: str

    @property
    def active(self):
        return self.read >= 0.50 and self.signal >= THRESHOLD


def fit_delta(phi, target, current):
    """Normalized residual learning, with a joint update for token positions.

    The solve is at most 12 by 12. Rewriting the same address removes its
    previous suffix, even when the replacement is shorter.
    """
    gram = phi @ phi.T
    gram.diagonal().add_(1e-4)
    residual = target - phi @ current
    return current + phi.T @ torch.linalg.solve(gram, residual)


def load(tag="v1"):
    from fusion.frozen import DEFAULT_SOUL_DIR, FrozenAdhara

    if not tag.isalnum():
        raise ValueError(tag)
    torch.set_num_threads(2)
    path = STORE / f"native_trace_{tag}.pt"
    report = json.loads((REPORT / f"native_trace_fit_{tag}.json").read_text(encoding="utf8"))
    if digest(path) != report["sha256"]:
        raise ValueError("trace adapter changed")
    blob = torch.load(path, weights_only=True, map_location="cpu")
    for key, name in (("model", "soul.pt"), ("tokenizer", "tokenizer.json")):
        if digest(DEFAULT_SOUL_DIR / name) != blob["info"][key]:
            raise ValueError("different release checkpoint")
    fw = FrozenAdhara(threads=2).load()
    teacher = STORE / "studio192.pt"
    model = fw.model
    lora = load_lora(model, teacher)
    if lora["unexpected"] or lora["loaded"] != 440 or fold_for_inference(model) != 220:
        raise ValueError("unexpected studio192 layout")
    model.eval().requires_grad_(False)
    model.sync_live_memory_from_init()
    memory = model.blocks[-1].memory
    if memory.grown_banks or model.tok_emb.weight is not model.lm_head.weight:
        raise ValueError("unexpected base or nonempty memory banks")
    network = Trace
    if blob["info"].get("architecture") == "phase":
        from .native_phase import PhaseTrace

        network = PhaseTrace
    net = network(model.tok_emb.weight, memory.W1_init)
    net.load_state_dict(blob["state"], strict=True)
    net.eval().requires_grad_(False)
    info = dict(base=fw.digest_before, studio192=digest(teacher), trace=report["sha256"],
                tokenizer=blob["info"]["tokenizer"])
    # The ledger stays with the evaluation caller. The runtime never sees
    # the synthetic training examples, hashes, alternatives or labels.
    return Runtime(fw, net), info, {k: set(v) for k, v in blob["ledger"].items()}


class Runtime:
    """Use only on a disposable model, one generation at a time."""
    def __init__(self, fw, net):
        self.fw = fw
        self.net = net
        self.memory = fw.model.blocks[-1].memory

    @torch.no_grad()
    def reset(self):
        self.memory.sync_live_from_init()

    @torch.no_grad()
    def snapshot(self):
        return {key: getattr(self.memory, key).clone() for key in ("live_W1", "live_W2")}

    @torch.no_grad()
    def restore(self, state):
        # Validate both matrices before mutating either. No attribution,
        # step index, IDs or text can be required for a successful reload.
        if set(state) != {"live_W1", "live_W2"}:
            raise ValueError("only two native weights are allowed")
        for key, value in state.items():
            dst = getattr(self.memory, key)
            if not isinstance(value, torch.Tensor) or value.shape != dst.shape or value.dtype != dst.dtype:
                raise ValueError(key)
            if not torch.isfinite(value).all():
                raise ValueError(key)
        self.reset()
        for key, value in state.items():
            getattr(self.memory, key).copy_(value)

    @torch.no_grad()
    def write(self, event):
        start = perf_counter()
        item = batch(self.fw.tokenizer, [event])
        net, memory = self.net, self.memory
        out = net(item)
        prob = out.role[0].softmax(-1)
        field = out.field[0].softmax(-1)
        slots = []
        if prob[2] >= 0.50:
            slots = [i for i, p in enumerate(field) if p.argmax() != 0]
        change = 0.0
        if slots:
            w1 = net.w1()
            indices = torch.arange(STEPS)[None]
            phi = net.phi(out.cue, indices, w1)[0]
            target = net.pack(net.values(item, out.spans, indices), indices)[0]
            prev = memory.live_W2 - memory.W2_init
            delta = prev
            for i in slots:
                confidence = prob[2] * (1 - field[i, 0])
                delta = fit_delta(phi[i], target[i] * (confidence * WRITE_SCALE), delta)
            # Keep the isolated experiment within the native drift budget.
            delta = delta * (1.9 / delta.norm().clamp_min(1.9))
            if not torch.isfinite(delta).all():
                raise ValueError("non-finite trace")
            change = float((delta - prev).norm())
            memory.live_W1.copy_(w1)
            memory.live_W2.copy_(memory.W2_init + delta)
            memory.live_updates.add_(1)
        return dict(role=ROLES[int(prob.argmax())], confidence=round(float(prob[2]), 5),
                    fields=[FIELDS[int(field[i].argmax())] for i in slots],
                    update=round(change, 7), ms=round(1000 * (perf_counter() - start), 3))

    @torch.no_grad()
    def read(self, question):
        """Native SiLU MLP output relative to the frozen W2 prior."""
        net, memory = self.net, self.memory
        item = batch(self.fw.tokenizer, [question])
        out = net(item)
        address = net.address(out.cue[:, :1], torch.arange(STEPS)[None])[:, 0]
        w1 = memory.live_W1
        raw = memory._mlp_read(address, w1[None], memory.live_W2[None])
        prior = memory._mlp_read(address, w1[None], memory.W2_init[None])
        denom = net.hidden_norm(net.hidden(address, w1))
        recovered = ((raw - prior) / (denom * WRITE_SCALE))[0]
        signal = (recovered * net.markers).sum(-1).mean() / MARKER
        states = net.content(recovered) @ net.lift.T
        return Recall(states, float(signal), float(out.role[0].softmax(-1)[1]),
                      FIELDS[int(out.field[0, 0].argmax())])

    @torch.no_grad()
    def generate(self, question, *, gain=GAIN, enabled=True):
        """Inject the native read into the memory residual *before* the last
        FFN. Generation itself is model.generate with greedy full-vocab
        decoding. Neither answer lengths nor special stop IDs are supplied.
        """
        start = perf_counter()
        recall = self.read(question)
        prefix = prompt(self.fw.tokenizer, question)
        self.fw._check_prompt(prefix, STEPS)
        block = self.fw.model.blocks[-1]
        hooks = []
        scale = None
        offset = 0

        def capture(_, args):
            nonlocal scale
            scale = args[0][:, -1].norm(dim=-1, keepdim=True)

        def augment(_, args, result):
            nonlocal offset
            if offset >= STEPS:
                return result
            y = result[0].clone()
            y[:, -1] += gain * scale * recall.states[offset]
            offset += 1
            return (y, *result[1:])

        try:
            if enabled and recall.active:
                hooks.append(block.norm2.register_forward_pre_hook(capture))
                hooks.append(block.memory.register_forward_hook(augment))
            output = self.fw.model.generate(prefix, max_new_tokens=STEPS, temperature=0.0,
                                            repetition_penalty=1.0, use_live_memory=True)
        finally:
            for hook in hooks:
                hook.remove()
            self.fw.tokenizer._chunk_cache.clear()
        if output["prompt_ids"] != prefix:
            raise RuntimeError("truncated prompt")
        return dict(text=self.fw.tokenizer.decode(output["new_token_ids"]),
                    prompt=len(prefix), generated=len(output["new_token_ids"]),
                    stop=output["stopped_reason"], field=recall.field,
                    role=round(recall.read, 5), signal=round(recall.signal, 5),
                    active=bool(offset), ms=round(1000 * (perf_counter() - start), 3))
