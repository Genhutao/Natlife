"""A tiny synthetic run verifies LR, Reptile and preemption wiring."""
import json
import sys
from types import SimpleNamespace

import pytest
import torch

import natlife.paper_fit as pf


class FakeModel:
    gradient_checkpointing = False

    def train(self):
        return self


def fixture(tmp_path, monkeypatch, interrupted=None):
    data = tmp_path / "rows.jsonl"
    rows = [dict(messages=[dict(role="user", content=f"q{i}")], target=f"a{i}") for i in range(3)]
    data.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf8")
    tokenizer = SimpleNamespace(encode=lambda text, allow_special=False: [1])
    frozen = SimpleNamespace(FrozenAdhara=lambda threads=0: SimpleNamespace(load=lambda: SimpleNamespace(model=FakeModel(), tokenizer=tokenizer)))
    monkeypatch.setitem(sys.modules, "fusion.frozen", frozen)
    param = torch.nn.Parameter(torch.tensor([2.0]))
    monkeypatch.setattr(pf, "grow_from", lambda *args, **kwargs: [param])
    monkeypatch.setattr(pf, "messages_to_prompt_ids", lambda tok, messages: [1])
    monkeypatch.setattr(pf, "answer_loss", lambda model, batch, pad: param.square().sum())
    saved = []

    def save(model, path, **kwargs):
        saved.append((path, kwargs))
        path.write_bytes(b"candidate")

    monkeypatch.setattr(pf, "save_lora", save)
    out = tmp_path / "candidate.pt"
    kwargs = dict(parent=None, rank=8, epochs=1, lr=0.1, batch_size=2, seed=3,
                  threads=1, interrupted=interrupted, warmup=0.5, floor=0.1,
                  meta_every=2, meta_rate=0.1)
    return data, out, param, saved, kwargs


def test_synthetic_personal_run_applies_schedule_and_one_meta_step(tmp_path, monkeypatch):
    data, out, param, saved, kwargs = fixture(tmp_path, monkeypatch)
    result = pf.fit(data, out, **kwargs)
    assert result["steps"] == 2 and result["planned_steps"] == 2
    assert result["reconciliations"] == 1
    assert result["last_reconciliation"]["step"] == 2 and result["last_reconciliation"]["rate"] == 0.1
    assert 0 < result["last_reconciliation"]["lr"] <= kwargs["lr"]
    assert result["last_reconciliation"]["distance"] > 0
    assert result["paper_method"]["lr_rewarm"] and result["paper_method"]["meta_reptile"]
    # Reptile anchors the final parameter close to the initial 2.0 instead of
    # retaining the full two-step AdamW move.
    assert float(param.detach()) > 1.7
    assert out.read_bytes() == b"candidate" and saved and saved[0][1]["r"] == 8


def test_preemption_discards_partial_personal_candidate(tmp_path, monkeypatch):
    calls = iter([False, True])
    data, out, param, saved, kwargs = fixture(tmp_path, monkeypatch, interrupted=lambda: next(calls))
    with pytest.raises(InterruptedError):
        pf.fit(data, out, **kwargs)
    assert not out.exists() and not saved
