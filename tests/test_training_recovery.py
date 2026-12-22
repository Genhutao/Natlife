"""Exact restart across a partial epoch, including optimizer moments and RNG."""

import json
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from natlife import continual


def tiny_environment(monkeypatch):
    from fusion import frozen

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
    from neural import tokenizer

    monkeypatch.setattr(tokenizer, "EOS_ID", 2)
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
