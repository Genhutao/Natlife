"""Training status audit is bounded, read-only and never a capability claim."""
from natlife.joint_status import summarize


def test_summary_groups_losses_and_gradients_across_windows():
    trace = [dict(kind="code", loss=4.0, norms={"write": 2.0}),
             dict(kind="language", loss=3.0, norms={"general": 1.0}),
             dict(kind="code", loss=2.0, norms={"write": 4.0}),
             dict(kind="code", loss=1.0, norms={"write": 6.0}),
             dict(kind="language", loss=2.0, norms={"general": 3.0})]
    out = summarize(trace)
    assert out["steps"] == 5
    assert out["kinds"]["code"]["steps"] == 3
    assert out["kinds"]["code"]["mean_loss"] == 2.33333
    assert out["kinds"]["code"]["last50_loss"] == 2.33333
    assert out["kinds"]["code"]["median_gradient"] == 4.0
    assert out["kinds"]["language"]["mean_loss"] == 2.5
    assert all(len(row["loss_windows"]) <= 4 for row in out["kinds"].values())
    assert summarize([]) == dict(steps=0, kinds={})


def test_invalid_trace_rows_are_rejected():
    import pytest
    with pytest.raises(ValueError):
        summarize([dict(kind="code", loss=float("nan"), norms={})])
    with pytest.raises(ValueError):
        summarize([dict(kind="code", loss="bad", norms={})])
