"""CPU-only invariants for the separate, opt-in DirectML probe."""

from contextlib import ExitStack

import pytest
import torch
from torch import nn

from natlife import depth_gpu as gpu
from natlife import transfer_gpu as transfer
from natlife.affective_voice import AffectiveVoice
from natlife.attribution import Attributor
from natlife.growth_language import EDGES
from natlife.paragraph import BlockReader
from natlife.sparse_core import NatlifeSparseConfig, NatlifeSparseFFN
from natlife.timeline import batch_text


@pytest.fixture(autouse=True)
def reproducible():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(45095)
        yield


def test_declines_cpu_as_hardware_result():
    with pytest.raises(ValueError, match="DirectML"):
        gpu.compare("n1_range", torch.device("cpu"))


@pytest.mark.parametrize("promoted", [(0,), (1, 3), (0, 1, 3), (0, 1, 2, 3)])
def test_topk_mask_uses_only_promoted_contributions(promoted):
    m = NatlifeSparseFFN(NatlifeSparseConfig(d_model=7, expert_hidden=8, shared_hidden=9, top_k=2))
    for j in range(4):
        if j not in promoted:
            m.demote_expert(j)
    x = torch.randn(4, 13, 7)
    out, balance = m(x)
    target_idx, target_gates = m.last_top_idx, m.last_gates
    alt = gpu.grouped(m, list(promoted))
    got, loss = alt(x)
    torch.testing.assert_close(out, got, rtol=1e-6, atol=1e-6)
    torch.testing.assert_close(balance, loss)
    assert torch.equal(target_idx, m.last_top_idx)
    torch.testing.assert_close(target_gates, m.last_gates)
    if len(promoted) > 1:
        with pytest.raises(ValueError, match="habit"):
            alt(x, route_hint=(1, 3))


def test_one_hot_and_cues_use_same_values():
    m = Attributor(("蓝", "空")).eval()
    args = torch.cartesian_prod(*[torch.arange(n) for n in (len(EDGES), 2, 2, 4, 2)]).T
    with torch.no_grad():
        torch.testing.assert_close(m.clause(*args), gpu.clause_forward(m)(*args), rtol=0, atol=0)
        ids = batch_text(["你好", "天气不错。", "你如何确定的？"])[0]
        torch.testing.assert_close(m.cue(ids), gpu.cue_forward(m)(ids), rtol=0, atol=0)


def test_document_mask_matches_cpu():
    m = BlockReader().eval()
    ids = batch_text(["小桥在山下。", "小桥", "晴。", "东西收进纸袋了。"])[0]
    with torch.no_grad():
        expected = m.encode(ids)
        got = gpu.block_encode(m)(ids)
        torch.testing.assert_close(got, expected, rtol=0, atol=0)


def test_backward_has_nonzero_elements_and_never_updates_weights():
    m = nn.Sequential(nn.Linear(3, 4), nn.Tanh(), nn.Linear(4, 2))
    x = torch.randn(10, 3)
    original = {k: t.detach().clone() for k, t in m.state_dict().items()}
    out, grads = gpu.execute(m, lambda d: {"output": m(x.to(d))}, ("2",), torch.device("cpu"))
    assert set(grads) == {"2"}
    assert grads["2"].shape == (2, 4)
    assert all(torch.equal(original[k], t) for k, t in m.state_dict().items())
    assert all(t.grad is None for t in m.parameters())
    assert torch.equal(out["output"], m(x))
    assert gpu.gradient_stats(grads, grads)["passed"]
    assert not gpu.gradient_stats(grads, {"2": grads["2"] + 0.011})["passed"]
    with pytest.raises(ValueError, match="nonfinite"):
        gpu.gradient_stats(grads, {"2": grads["2"] * float("nan")})


def test_readout_with_no_gradient_is_rejected():
    m = nn.Sequential(nn.Linear(2, 2, bias=False))
    with pytest.raises(RuntimeError, match="zero or invalid"):
        gpu.execute(m, lambda d: {"out": m(torch.zeros(4, 2, device=d))}, ("0",), torch.device("cpu"))


def test_document_evidence_needed_for_emit():
    ids = batch_text(["星湾", "东塔", "水门"])[0]
    spans = torch.full((4, 2), -10.0)
    spans[1, 0] = spans[2, 1] = 10.0
    accepted = torch.tensor([9.0, 9.0])
    weights = torch.tensor([[-9.0, 9.0], [9.0, 9.0], [-9.0, -9.0]])
    a = gpu.decode_read(ids, accepted, weights, spans)
    assert a["evidence"] == ("东塔", 2, (1, 2))
    assert a["admit"] is True
    weights[1, 1] = -9.0
    assert gpu.decode_read(ids, accepted, weights, spans)["evidence"] == ("", 0, (1,))
    weights[1, 1] = 9.0
    assert not gpu.decode_read(ids, torch.tensor([9.0, -9.0]), weights, spans)["admit"]


def test_public_decisions_cannot_be_overruled_by_small_logit_difference():
    a = torch.tensor([[1.0, 1.0001]])
    b = a.flip(-1)
    result = gpu.previous.equivalent(
        {"a": a}, {"a": b}, lambda r: {"choice": gpu.previous.indices(r["a"])}
    )
    assert result["max_abs"]["a"] < gpu.previous.LIMIT
    assert not result["passed"]


def test_long_control_has_missing_source_and_unrelated_question():
    docs = list(gpu.document_cases())
    assert len(docs) == 10 and max(len(lines) for lines, _ in docs) > 800
    for i in range(0, len(docs), 2):
        full, q = docs[i]
        shortened, repeated = docs[i + 1]
        assert len(q) == 4 and len(full) == len(shortened) + 1 and repeated == q[:1]
        assert any(shortened == full[:j] + full[j + 1 :] for j in range(len(full)))


def test_masked_gru_matches_native_packed_sequence():
    m = gpu.Verbatim("我收到了。").eval()
    ids = gpu.verbatim_encode(
        ["星", "雪和风声", "🐈‍⬛", "请照原样念：纸灯笼", "叠字", "风", "待会儿问我"]
    )
    t = torch.randint(2, (len(ids), 5)).float()
    with torch.no_grad():
        expected = m(ids, t)
        observed = gpu.masked_forward(m)(ids, t)
    torch.testing.assert_close(expected, observed, rtol=1e-5, atol=1e-5)


def test_instruction_cases_keep_codepoint_offsets_and_original_message():
    inputs = gpu.literal_inputs()
    assert max(len(s) for s, _ in inputs) == gpu.VERBATIM_LIMIT
    assert len({tuple(t.features()) for _, t in inputs}) == 5
    assert any(any(ord(c) > 65535 for c in s) for s, _ in inputs)
    sample = gpu.verbatim_encode(["🌾🌾", "两字"])
    assert sample.shape == (2, 2)


def test_identity_cache_conversion_for_cpu():
    case = gpu.cache_check(torch.device("cpu"))
    assert case["native_mismatches"] == 0 and case["samples"] == 253946
    assert case["passed"] and not case["correct_rounding"]


def test_layer_routes_must_match_even_when_logits_match():
    raw = {
        "index": torch.tensor([[0, 1], [0, 2]]),
        "gate": torch.tensor([[0.5, 0.5], [0.9, 0.1]]),
        "balance": torch.ones(2),
    }
    altered = {**raw, "index": raw["index"].flip(1)}
    assert not gpu.routing_stats({"cpu": raw, "privateuseone": altered})["passed"]


def test_transfer_refuses_cpu_as_a_directml_result():
    with pytest.raises(ValueError, match="DirectML"):
        transfer.compare("n1_exact", torch.device("cpu"))


def test_transfer_masked_reader_preserves_individual_output_at_mixed_widths():
    model = transfer.ExactReader("甲乙").eval()
    texts = ["💫", "原样念这句，风吹过河面。", "蓝鲸", "刚才的话"]
    ids = gpu.verbatim_encode(texts)
    state = torch.randint(2, (len(ids), 5)).float()
    assert len(gpu.literal_inputs()) == 150
    with torch.no_grad():
        native = [model(gpu.verbatim_encode([s]), state[i : i + 1]) for i, s in enumerate(texts)]
        batch = model(ids, state)
        with ExitStack() as stack:
            transfer.configure(model, stack)
            compatible = model(ids, state)
        torch.testing.assert_close(compatible, batch, rtol=1e-5, atol=1e-5)
        for i, (command, span) in enumerate(native):
            torch.testing.assert_close(batch[0][i], command[0], rtol=1e-5, atol=1e-5)
            torch.testing.assert_close(batch[1][i, : len(texts[i])], span[0], rtol=1e-5, atol=1e-5)


def test_transfer_citation_blocks_nonzero_padding_before_first_convolution():
    model = transfer.Citation(("天", "空")).eval()
    texts = ["哪", "我没听明白，请再说明一次。", "再讲讲"]
    ids = batch_text(texts)[0]
    with torch.no_grad():
        # Reproduce the nonzero embedding inherited from the pretrained reader.
        model.tok.weight[0].fill_(4.0)
        native = torch.cat([model.cue(batch_text([s])[0]) for s in texts])
        expected = model.cue(ids)
        torch.testing.assert_close(expected, native, rtol=1e-5, atol=1e-6)
        replay = transfer.citation_on_device(model, legacy=True)(ids)
        assert (replay - native).abs().max().item() > 1e-4
        with ExitStack() as stack:
            transfer.configure(model, stack)
            torch.testing.assert_close(model.cue(ids), expected)


def test_affective_gate_dates_and_selective_voice():
    n = transfer.N
    rows = torch.zeros(2, transfer.SLOTS)
    rows[0, [2, n + 5, 2 * n + 1]] = 1
    rows[1, [0, n + 1, 2 * n + 2]] = 1
    moves = torch.nn.functional.one_hot(torch.tensor([[1, 2, 3], [1, 0, 1]]), 4).float()
    stamps = torch.tensor([[3, 2, 4], [5, 2, 1]]).float()
    got = transfer.transition_features(rows, moves, stamps, 7)
    assert got.tolist() == [[3, 7, 7], [0, 0, 1]]
    actions = torch.tensor([[0, 1, 0], [0, 0, 1]]).float()
    support = torch.tensor([[0, -0.1, 0], [-1, 1, -1]]).float()
    assert transfer.frame_for(rows, actions, support).tolist() == [[1, 2, 0], [2, 0, 1]]


def test_affective_parallel_rollout_matches_single_step_and_handles_day_change():
    model = transfer.AffectiveMemory()
    model.words = AffectiveVoice("天空", 5)
    model.eval()
    dialogs = [
        (
            (("我难过", 1), ("是说我的朋友", 2), ("你记得吗", 2)),
            (("我们俩的心情都好些了", 1), ("别给建议", 1), ("好的", 1)),
        )
    ]
    device = torch.device("cpu")
    with torch.no_grad():
        native = transfer.playback(model, dialogs)
        raw = transfer.affect_run(model, dialogs, device)
        with ExitStack() as stack:
            transfer.configure(model, stack)
            compatible = transfer.affect_run(model, dialogs, device)
        torch.testing.assert_close(raw, compatible, rtol=1e-5, atol=1e-5)
        assert raw["elapsed"][:, 3].tolist() == [0, 0, 1, 0, 0, 0]
        assert transfer.playback(model, dialogs, compatible) == native
        with pytest.raises(ValueError, match="lengths"):
            transfer.playback(model, dialogs, {**raw, "rows": torch.cat((raw["rows"], raw["rows"]))})
