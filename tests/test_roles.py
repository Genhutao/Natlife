import json
from pathlib import Path

from natlife.roles import change, current
from natlife.galaxy_runtime import Galaxy, route
from natlife.role_eval import CASES, inputs
from natlife.profile_eval import PROFILES
from natlife.transfer_eval import messages


def test_unseen_roles_and_prompt_isolation():
    for kind, q, target in CASES:
        prompt = inputs(kind, q, target)
        lane, model_input = Galaxy.prepare(prompt)
        assert lane == route(prompt) == "roles"
        assert model_input[-1] == prompt[-1]
        assert "Galaxy" not in str(model_input)
        if kind == "switch":
            assert "清和" not in str(model_input)
        if kind != "scene":
            assert target in model_input[0]["content"]

    for name in ("role_names", "role_refine"):
        data = (Path(__file__).parents[1] / "natlife" / "data" / (name + ".jsonl")).read_text(
            encoding="utf8"
        )
        rows = [json.loads(line) for line in data.splitlines()]
        reserved = {q for _, q, _ in CASES}
        assert not any(r["messages"][-1]["content"] in reserved for r in rows)
        assert all(f"你叫{n}。" not in data for n, *_ in PROFILES)
        assert all(f"你叫{n}。" not in data for kind, _, n in CASES if kind != "scene")


def test_independent_session_role_changes_and_exits():
    original = change("可以扮演「玉竹」嘛")
    updated = change("她是一位文静的画家。", original)
    assert updated.name == "玉竹" and "画家" in updated.detail
    for q in ("你叫什么呀？", "你现在是谁呀？", "你叫啥名字？", "不要出戏", "你正在扮演谁？"):
        assert change(q, updated) == updated
    for q in ("那换成春华吧", "请你扮演春华。", "你来演一下春华吧！"):
        next_role = change(q, updated)
        assert next_role.name == "春华" and not next_role.detail
    for q in ("别演了", "回到你自己", "退出角色", "结束扮演"):
        assert change(q, updated) is None
    assert current(messages("你叫什么？")) == (None, False)
    assert change("我来扮演一位船长。") is None
    assert change("你知道谁扮演这个角色吗？") is None


def test_role_packet_survives_without_old_dialogue():
    role = change("请扮演云梨，你是一位温柔的画家。")
    packet = role.packet()
    assert current([packet, *messages("再聊聊吧。")]) == (role, False)
    for question in ["你叫什么名字？", "去散步吧！"]:
        lane, prepared = Galaxy.prepare([packet, *messages(question)])
        assert lane == "roles"
        assert "云梨" in str(prepared) and "画家" in str(prepared)
    lane, prepared = Galaxy.prepare([packet, *messages("回到你自己吧。")])
    assert lane == "social" and "云梨" not in str(prepared)


def test_named_animal_preserves_voice():
    role = change("现在你是一只叫果冻的小猫，喵一声。")
    assert role.name == "果冻"
    assert Galaxy.prepare([role.packet(), *messages("叫一声吧。")])[0] == "social"
    assert Galaxy.prepare([role.packet(), *messages("你叫什么？")])[0] == "roles"
