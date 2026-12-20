import hashlib
import json
from pathlib import Path

from natlife.companion_eval import BINARY_PROBES, PROBES
from natlife.respond import directive, is_bid, performance_input, resolve
from natlife.roles import change


def user(q):
    return dict(role="user", content=q)


def test_request_recovers_question_not_greeting_or_assistant_guess():
    context = [user("你好喵"), dict(role="assistant", content="今天怎么样？")]
    original = context + [user("你可以理解我说的意思吗？")]
    reply = dict(role="assistant", content="我是你的伙伴。")
    f = resolve([*original, reply, user("回答我呀"), reply, user("你回答能或者不能就行")])
    assert f.style == "binary" and f.recovered and f.messages == original
    assert resolve([*context, user("请回答我")]).missing
    assert resolve([user("只回答能或不能")]).missing
    assert resolve([*original, reply, user("换个话题"), reply, user("快回答我")]).missing
    assert resolve([user("你能说中文吗？只用‘能’或‘不能’。")]).messages == [user("你能说中文吗？")]
    assert directive("能不能？") == ""
    assert directive("只有能或者不能两种可能吗") == ""
    assert directive("回答我呀") == "direct"


def test_specialist_scope():
    for q, *_ in PROBES + BINARY_PROBES:
        assert is_bid(q), q
    for q in (
        "你觉得他喜欢我吗",
        "把你爱我吗翻译成英语",
        "你还记得我昨天中午吃的什么吗",
        "我喜欢的是散步",
        "你觉得这句话表达了什么感情？",
        "我说的是你喜欢我吗",
        "我把它移到了沙发。",
        "你可以用 Python 写一个求和函数吗？",
    ):
        assert not is_bid(q), q


def test_stay_in_role_and_explicit_exit():
    cat = change("请扮演一只小猫")
    assert cat
    for q in ("！", "没让你回来呀", "不要退出角色", "我没有叫你出戏", "谁让你回来的", "继续演呀"):
        assert change(q, cat) == cat
        msgs = performance_input(
            cat, [user("！！"), dict(role="assistant", content="我回来了。"), user(q)]
        )
        assert len(msgs) == 2 and msgs[-1] == user(q) and "小猫" in msgs[0]["content"]
    assert change("现在不演了", cat) is None
    assert change("换成骑士", cat) != cat


def test_interaction_weight_lineage():
    root = Path(__file__).resolve().parents[1]

    def load(name):
        return json.loads((root / "natlife" / "results" / (name + ".json")).read_text(encoding="utf8"))

    for chain in [
        ("conversation40", "bond44", "companion48", "companion52"),
        ("roles36", "performance40", "beat44", "reaction48"),
    ]:
        for parent, child in zip(chain, chain[1:]):
            r = load("train_" + child)
            assert r["parent_sha256"] == load("train_" + parent)["sha256"]
            assert (
                hashlib.sha256((root / r["data"].replace(chr(92), "/")).read_bytes()).hexdigest()
                == r["data_sha256"]
            )
    report = load("bids_companion52")
    assert report["sha256"] == load("train_companion52")["sha256"]
    assert report["passed"] == len(report["cases"]) == 2 * len(PROBES) + len(BINARY_PROBES)


def test_short_response_does_not_invent_a_role():
    from natlife.respond import is_reaction

    a = dict(role="assistant", content="我回来了。")
    assert is_reaction([user("你会想我吗"), a, user("！")])
    assert is_reaction([user("你会想我吗"), a, user("！"), a, user("没让你回来呀")])
    assert not is_reaction([user("我爱画画"), a, user("！")])
    assert not is_reaction([user("你会想我吗"), a, user("换个话题"), a, user("！")])
    assert not is_reaction([user("你会想我吗"), a, user("回来")])
    assert change("喜欢我嘛喵") is None


def test_local_gpu_evidence():
    root = Path(__file__).resolve().parents[1] / "natlife" / "results"
    for name in ("reaction48", "beat44", "companion52"):
        gpu = json.loads((root / f"gpu_{name}.json").read_text(encoding="utf8"))
        train = json.loads((root / f"train_{name}.json").read_text(encoding="utf8"))
        assert gpu["sha256"] == train["sha256"]
        assert gpu["passed"] and len(gpu["cases"]) >= 6
        assert all(c["cpu"] == c["gpu"] and c["same_tokens"] for c in gpu["cases"])
