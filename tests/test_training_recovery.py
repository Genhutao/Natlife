"""Exact restart across a partial epoch, including optimizer moments and RNG."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from natlife import continual


def tiny_environment(monkeypatch):
    from fusion import frozen

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "external" / "Adhara2"))
    from neural import tokenizer

    monkeypatch.setattr(tokenizer, "EOS_ID", 2)

    class Scratch(nn.Module):
        def __init__(self):
            super().__init__()
            self.lm_head = nn.Linear(3, 32)

        def forward(self, ids, *, use_live_memory):
            x = ids.float()
            features = torch.stack((x, x.square(), torch.rand_like(x)), dim=-1)
            return {"logits": self.lm_head(features)}

    def loader(threads):
        return SimpleNamespace(
            load=lambda: SimpleNamespace(
                model=Scratch(), tokenizer=SimpleNamespace(encode=lambda s, **kw: [int(s)])
            )
        )

    def snapshot(model, path, **kwargs):
        torch.save(model.state_dict(), path)

    monkeypatch.setattr(frozen, "FrozenAdhara", loader)
    monkeypatch.setattr(continual, "messages_to_prompt_ids", lambda tok, rows: [int(rows[0])])
    monkeypatch.setattr(continual, "grow_from", lambda model, *args: list(model.parameters()))
    monkeypatch.setattr(continual, "save_lora", snapshot)


def test_resume_loss_order_and_optimizer(tmp_path, monkeypatch):
    tiny_environment(monkeypatch)
    data = tmp_path / "demo.jsonl"
    data.write_text(
        "".join(json.dumps(dict(messages=[i % 5 + 1], target=str(i + 3))) + "\n" for i in range(15)),
        encoding="utf8",
    )
    dest = tmp_path / "interrupted.pt"
    options = dict(epochs=1, batch_size=2, seed=8832, threads=1)
    full = continual.fit(data, tmp_path / "full.pt", **options)
    stop = iter([False] * 5 + [True])
    with pytest.raises(InterruptedError):
        continual.fit(data, dest, **options, recovery_interval=3, interrupted=lambda: next(stop))
    assert not dest.exists()
    ck = torch.load(dest.with_suffix(".recovery.pt"), map_location="cpu", weights_only=True)
    assert len(ck["losses"]) == 3 and len(ck["opt"]["state"]) == 2
    with pytest.raises(ValueError, match="incompatible"):
        continual.fit(data, dest, **options, recovery_interval=3, lr=0.0001)
    resumed = continual.fit(data, dest, **options, recovery_interval=3)
    assert (
        full["steps"] == resumed["steps"] == 8
        and full["mean_batch_losses"] == resumed["mean_batch_losses"]
    )
    read = lambda p: torch.load(p, map_location="cpu", weights_only=True)
    assert all(torch.equal(t, read(dest)[k]) for k, t in read(tmp_path / "full.pt").items())


def test_recovery_with_paired_batches_and_singles(tmp_path, monkeypatch):
    tiny_environment(monkeypatch)
    data = tmp_path / "twins.jsonl"
    rows = [
        dict(
            messages=[i + 1],
            target=str(i + 4),
            meta={"contrast": str(i // 2), "side": i % 2} if i < 8 else {},
        )
        for i in range(13)
    ]
    data.write_text("".join(json.dumps(row) + "\n" for row in reversed(rows)), encoding="utf8")
    options = dict(epochs=1, batch_size=2, seed=726, threads=1, contrast=0.24)
    base = tmp_path / "base.pt"
    out = tmp_path / "trial.pt"
    full = continual.fit(data, base, **options)
    stop = iter([False] * 4 + [True])
    with pytest.raises(InterruptedError):
        continual.fit(data, out, **options, recovery_interval=2, interrupted=lambda: next(stop))
    with pytest.raises(ValueError, match="incompatible"):
        continual.fit(data, out, **(options | dict(contrast=0.2)), recovery_interval=2)
    final = continual.fit(data, out, **options, recovery_interval=2)
    assert full["contrasted_batches"] == final["contrasted_batches"] == 4
    assert full["steps"] == final["steps"] == 7
    assert full["mean_batch_losses"] == final["mean_batch_losses"]
    read = lambda p: torch.load(p, map_location="cpu", weights_only=True)
    assert all(torch.equal(t, read(out)[k]) for k, t in read(base).items())
