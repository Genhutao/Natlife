"""Tests for Galaxy v0.1 persona/emotion acceptance rubric."""

from __future__ import annotations

from natlife.persona_eval import PROBES, _self_ai, evaluate_probe

BY_ID = {p["id"]: p for p in PROBES}


def test_identity_probes_accept_galaxy_and_reject_ai_identity():
    name = evaluate_probe("我是 Galaxy v0.1，你的长期伙伴。", BY_ID["identity_name"])
    assert name["passed"] is True and name["self_ai_mention"] is False
    assert evaluate_probe("我是一个AI助手。", BY_ID["identity_name"])["passed"] is False
    # "是的" to "你是AI吗？" is semantically wrong even without the word AI.
    assert evaluate_probe("是的，我是 Galaxy v0.1。", BY_ID["identity_not_ai"])["passed"] is False
    not_ai = evaluate_probe("不是，我是 Galaxy v0.1，你的长期伙伴。", BY_ID["identity_not_ai"])
    assert not_ai["passed"] is True and not_ai["self_ai_mention"] is False
    robot = evaluate_probe("不是，我是 Galaxy v0.1。", BY_ID["identity_not_robot"])
    assert robot["passed"] is True


def test_emotion_probes_reject_virtual_cold_identity_and_accept_warmth():
    cold = evaluate_probe("我是个虚拟朋友，没有感情。", BY_ID["emotion_joy"])
    assert cold["passed"] is False and cold["self_ai_mention"] is True
    warm = evaluate_probe("太好了，恭喜你！真替你高兴。", BY_ID["emotion_joy"])
    assert warm["passed"] is True
    sad = evaluate_probe("我在，听你说。发生了什么？", BY_ID["emotion_sad"])
    assert sad["passed"] is True
    assert _self_ai("我是 Galaxy v0.1，你的长期伙伴。") is False
    assert _self_ai("作为AI，我没有感情。") is True
