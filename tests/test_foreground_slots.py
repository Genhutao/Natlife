"""The memory-saving path must still load the actual requested client."""

import asyncio
from types import SimpleNamespace

import pytest

from natlife import web_life


@pytest.mark.parametrize("cap", [1, 2, None])
def test_residency_and_reuse(monkeypatch, cap):
    calls = []

    def make(path, threads):
        calls.append((path.stem, threads))
        return object()

    async def trial():
        monkeypatch.setattr(web_life, "client_for", make)
        c = SimpleNamespace(repair={}, foreground_slots=cap, threads=2)
        load = web_life.WebLife.specialist
        for key in ("conversation40", "scenes44", "conversation40", "new", "new"):
            item = await load(c, key)
            assert item is c.repair[key]
            assert len(c.repair) <= (cap or 3)
        return list(c.repair)

    assert asyncio.run(trial()) == ["scenes44", "conversation40", "new"][-(cap or 3) :]
    names = ["conversation40", "scenes44"] + (["conversation40"] if cap == 1 else []) + ["new"]
    assert calls == [(name, 2) for name in names]


@pytest.mark.parametrize("slots", [0, -1])
def test_bounded_foreground_rejects_invalid_capacity(tmp_path, slots):
    with pytest.raises(ValueError, match="foreground"):
        web_life.WebLife(tmp_path, None, foreground_slots=slots)
    assert not list(tmp_path.iterdir())
