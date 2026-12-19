"""Frozen Adhara2 adapter for the Phase 0 prototype.

This wrapper never calls NeuralSoulSession.chat, never reads or writes the
session short-term stream, never enables live fast-memory reads, and never
runs online learning or automatic sleep. It builds an exact prompt, checks
that the model does not silently truncate it, and audits that weights and
live-memory tensors are unchanged after generation.
"""

from __future__ import annotations

import hashlib
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .working_set import REPO_ROOT

DEFAULT_SOUL_DIR = REPO_ROOT / "external" / "adhara2_hf_artifacts" / "hf_soul_full"


class FrozenModelUnavailable(RuntimeError):
    pass


class PromptTooLongError(RuntimeError):
    pass


@dataclass
class Generation:
    prompt_ids: list[int]
    new_token_ids: list[int]
    text: str
    stopped_reason: str
    prompt_tokens: int
    generated_tokens: int
    prompt_returned_equal: bool
    live_digest_before: str
    live_digest_after: str
    elapsed_sec: float


class FrozenAdhara:
    def __init__(self, soul_dir: str | Path | None = None, *, device: str = "cpu",
                 threads: int = 8) -> None:
        self.soul_dir = Path(soul_dir) if soul_dir is not None else DEFAULT_SOUL_DIR
        self.device = device
        self.threads = int(threads)
        self._loaded = False
        self.model: Any = None
        self.tokenizer: Any = None
        self.meta: dict[str, Any] = {}
        self.eff_ctx: int = 0
        self.digest_before: str = ""
        self.digest_after: str | None = None
        self.live_digest_before: str = ""
        self.live_digest_after: str | None = None
        self.generations: list[dict[str, Any]] = []

    @property
    def available(self) -> bool:
        return (self.soul_dir / "soul.pt").is_file() and (self.soul_dir / "tokenizer.json").is_file()

    def load(self) -> "FrozenAdhara":
        if self._loaded:
            return self
        if not self.available:
            raise FrozenModelUnavailable(f"frozen checkpoint not found under {self.soul_dir}")
        import torch

        adhara_root = REPO_ROOT / "external" / "Adhara2"
        if str(adhara_root) not in sys.path:
            sys.path.insert(0, str(adhara_root))
        from neural.model import AdharaNeuralBrain  # type: ignore
        from neural.tokenizer import ByteBPETokenizer  # type: ignore

        torch.set_num_threads(self.threads)
        self.model, self.tokenizer, self.meta = AdharaNeuralBrain.load_soul(
            self.soul_dir, device=self.device,
        )
        self.model.eval()
        self.eff_ctx = int(self.model.effective_inference_ctx_len)
        # Ensure the tokenizer used for prompt construction is the release tokenizer.
        self.tokenizer = ByteBPETokenizer.load(self.soul_dir / "tokenizer.json")
        self.digest_before = self.state_digest()
        self.live_digest_before = self.live_digest()
        self._loaded = True
        return self

    # -- audits ------------------------------------------------------------

    def _state_tensor_digest(self, predicate: Any) -> str:
        h = hashlib.sha256()
        for name, tensor in sorted(self.model.state_dict().items()):
            if not predicate(name):
                continue
            h.update(name.encode("utf-8"))
            h.update(tensor.detach().cpu().contiguous().view(-1).numpy().tobytes())
        return h.hexdigest()

    def state_digest(self) -> str:
        return self._state_tensor_digest(lambda name: True)

    def live_digest(self) -> str:
        return self._state_tensor_digest(
            lambda name: "live_" in name or "memory" in name or "micro_expert" in name
        )

    def finish_audit(self) -> dict[str, Any]:
        self.digest_after = self.state_digest()
        self.live_digest_after = self.live_digest()
        return {
            "state_digest_before": self.digest_before,
            "state_digest_after": self.digest_after,
            "slow_state_unchanged": self.digest_before == self.digest_after,
            "live_memory_digest_before": self.live_digest_before,
            "live_memory_digest_after": self.live_digest_after,
            "live_memory_unchanged": self.live_digest_before == self.live_digest_after,
        }

    # -- prompt / scoring --------------------------------------------------

    def _check_prompt(self, prompt_ids: list[int], max_new_tokens: int) -> list[int]:
        if not prompt_ids:
            raise PromptTooLongError("empty prompt")
        if any(int(x) < 0 for x in prompt_ids):
            raise PromptTooLongError("negative token id")
        if len(prompt_ids) + int(max_new_tokens) > self.eff_ctx:
            raise PromptTooLongError(
                f"prompt {len(prompt_ids)} + output {max_new_tokens} exceeds effective context {self.eff_ctx}; "
                "refusing to rely on silent left truncation"
            )
        return [int(x) for x in prompt_ids]

    def single_token_scores(self, prompt_ids: list[int], labels: dict[str, str]) -> dict[str, float]:
        """Log-probability of single-token labels immediately after the prompt."""
        import torch

        ids = self._check_prompt(prompt_ids, 1)
        label_ids: dict[str, int] = {}
        for name, label in labels.items():
            enc = self.tokenizer.encode(label, allow_special=False)
            if len(enc) != 1:
                raise ValueError(f"label {label!r} for {name!r} is not a single token: {enc}")
            label_ids[name] = int(enc[0])
        with torch.no_grad():
            logits = self.model(torch.tensor([ids], dtype=torch.long), use_live_memory=False)["logits"][0, -1].float()
            logprobs = torch.log_softmax(logits, dim=-1)
        return {name: float(logprobs[tid]) for name, tid in label_ids.items()}

    def generate(self, prompt_ids: list[int], *, max_new_tokens: int = 40,
                 temperature: float = 0.0, stop_token_ids: tuple[int, ...] | None = None) -> Generation:
        import time

        import torch
        from neural.tokenizer import EOS_ID, SEP_ID, USER_ID  # type: ignore

        ids = self._check_prompt(prompt_ids, max_new_tokens)
        stop = tuple(stop_token_ids) if stop_token_ids is not None else (EOS_ID, USER_ID, SEP_ID)
        live_before = self.live_digest()
        t0 = time.time()
        out = self.model.generate(
            ids, max_new_tokens=max_new_tokens, temperature=temperature,
            repetition_penalty=1.0, use_live_memory=False, stop_token_ids=stop,
        )
        elapsed = time.time() - t0
        live_after = self.live_digest()
        returned = [int(x) for x in out["prompt_ids"]]
        new_ids = [int(x) for x in out["new_token_ids"]]
        gen = Generation(
            prompt_ids=ids, new_token_ids=new_ids,
            text=self.tokenizer.decode(new_ids),
            stopped_reason=str(out.get("stopped_reason", "")),
            prompt_tokens=len(ids), generated_tokens=len(new_ids),
            prompt_returned_equal=(returned == ids),
            live_digest_before=live_before, live_digest_after=live_after,
            elapsed_sec=round(elapsed, 3),
        )
        self.generations.append({
            "prompt_tokens": gen.prompt_tokens, "generated_tokens": gen.generated_tokens,
            "stopped_reason": gen.stopped_reason, "elapsed_sec": gen.elapsed_sec,
            "prompt_returned_equal": gen.prompt_returned_equal,
            "live_memory_unchanged": live_before == live_after,
        })
        return gen

    def isolation_summary(self) -> dict[str, Any]:
        audit = self.finish_audit()
        return {
            "checkpoint": str(self.soul_dir),
            "parameter_count_m": round(sum(p.numel() for p in self.model.parameters()) / 1e6, 2),
            "effective_context": self.eff_ctx,
            "bypasses_session_chat": True,
            "history_refill": False,
            "live_memory_read": False,
            "online_learning": False,
            "automatic_sleep": False,
            "single_forward_chunkwise_memory": True,
            "prompt_returned_equal_all": all(g["prompt_returned_equal"] for g in self.generations),
            "live_memory_unchanged_all": all(g["live_memory_unchanged"] for g in self.generations),
            "generations": list(self.generations),
            **audit,
        }
