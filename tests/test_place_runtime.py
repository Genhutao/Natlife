"""Directional evidence, immutable branches and memory controls for place questions."""

from dataclasses import replace
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
from natlife.claims_dynamics import Evidence
from natlife.claims_runtime import LIMIT, Ledger
from natlife.concept_train import ROOT
from natlife.growth_language import EDGES, Reading
from natlife.growth_memory import Experience, Growth, Path, codes
from natlife.growth_session import Acquired
from natlife.initiative_runtime import InitiatedConversation
from natlife.place_bridge import ConceptLink
from natlife.place_evidence import OUTPUT
from natlife.place_runtime import (
    PlaceLedger,
    PlaceReading,
    Places,
    project,
    records,
    resolve,
)
from natlife.place_view import View
from natlife.statement_source import Claim, Span, Statement

KEY = ("thing", "挂坠", "position")


def block(**items):
    return {k: list(items.get(k, ())) for k in OUTPUT}


def test_nested_verification_is_not_an_independent_observation():
    def s(t):
        return Span(t, 1, 1 + len(t), 0.97)

    people = (s("白露"), s("天舒"))
    c = Claim("verified", None, s("挂坠"), s("东楼"), people, 0.98, s("保管员"))
    (e,) = records(Statement(people, (c,), 0.99), 3, 77)
    assert e.mode == "report" and e.chain == ("白露", "天舒")
    p = project(View("truth"), block(direct=[e]))
    assert not p[3] and p[0] == "unknown"
    assert project(View("agent"), block(witness=[e]))[0] == "not_named"
    assert project(View("outer"), block(via=[e]))[2]["K"] == "白露"
    assert project(View("nearest"), block(via=[e]))[2]["K"] == "天舒"
    assert not records(Statement(people, (replace(c, confidence=0.2),), 0.8), 3, 77)
    assert not records(Statement(people, (replace(c, status="belief"),), 0.8), 3, 77)


def test_graph_proof_is_temporary_and_does_not_keep_focus_alive():
    a = Evidence(KEY, "西楼", "belief", 1, 42, "雨桑")
    b = replace(a, turn=2, key=("thing", "钱包", "position"))
    g = replace(a, mode="statement", speaker="", turn=3)
    s = PlaceLedger((a, b), KEY, 3, 3, 42, (a, b, g))
    future = s.live(5, 42)
    assert future.rows == (a, b) and not hasattr(future, "inspected")
    assert resolve(future, View("truth"), 5) == KEY
    assert not resolve(future, View("truth", "胸针"), 5)
    distant = s.live(9, 42)
    assert not resolve(distant, View("truth"), 9)
    assert not resolve(distant, View("belief", person="雨桑"), 9)
    assert resolve(distant, View("truth", entity="钱包"), 9) == b.key
    assert not s.live(4, 43).rows and not s.live(4 + LIMIT, 42).rows
    assert not s.live(3, 42).rows and s.rows == (a, b)


def test_parallel_people_and_conflicting_direct_observations():
    a = Evidence(KEY, "西楼", "belief", 1, 7, "雨桑")
    b = replace(a, turn=4, speaker="青禾", value="西街")
    k, proof, values, known, conflict = project(View("belief"), block(mind=(a, b)))
    assert k == "many" and set(proof) == {a, b} and values["S"] == "雨桑、青禾"
    assert not known and not conflict
    groups = block(direct=[replace(row, speaker="", mode="statement") for row in (a, b)])
    k, proof, values, known, conflict = project(View("truth"), groups)
    assert k == "conflict" and conflict and not known and len(proof) == 2
    assert {values["V"], values["W"]} == {"西楼", "西街"}


def test_no_guess_wrong_type_future_or_unsupported_route_can_cross():
    p = Path(
        True,
        (1, 4),
        (codes("小盒"), codes("南门")),
        0.92,
        relations=(EDGES.index("container"), EDGES.index("located")),
    )
    seen = []

    def query(*args):
        seen.append(args[1])
        return path

    link = ConceptLink(SimpleNamespace(query=query), Experience())
    path = p
    entry = link.recall(KEY, 6, 99)
    assert entry.route == (1, 4) and entry.record.refs() == (1, 4)
    assert entry.record.value == "南门" and entry.record.mode == "statement"
    assert not link.recall(("thing", "甲" * 10, "position"), 6, 99)
    assert not replace(link, ablate="graph").recall(KEY, 6, 99) and len(seen) == 1
    for path in (
        replace(p, confidence=0.4),
        replace(p, settled=False, guessed=codes("南门")),
        replace(p, sources=(1, 6)),
        replace(p, relations=(1, 0)),
        replace(p, relations=(2, 1)),
        replace(p, evidence=replace(p.evidence, bounded=True)),
        replace(p, evidence=replace(p.evidence, alternatives=((2, 3),))),
    ):
        assert not link.recall(KEY, 6, 99)


def test_only_accepted_current_unquoted_verification_can_store():
    stored = []

    def record(mem, item, day, turn, ablate):
        stored.append((item, turn, day))
        return replace(mem, clock=4)

    acc = Acquired()
    link = ConceptLink(SimpleNamespace(record=record), acc.memory)
    e = Evidence(KEY, "东站", "verified", 4, 98, observer="金奇")
    row = PlaceReading("示例", (4,), 0.98, "assert", "confirmed", ("established",), True, True, False)

    def apply(e=e, r=row):
        return link.commit(acc, Ledger((e,), KEY, 4, 4, 98), r, 4, 98)

    for mode in ("report", "belief", "conditional", "statement", "deny"):
        assert apply(replace(e, mode=mode)) is acc
    for update in (dict(conflict=True), dict(committed=False), dict(known=False), dict(sources=(1,))):
        assert apply(r=replace(row, **update)) is acc
    assert apply(replace(e, chain=("岚",))) is acc
    assert apply(replace(e, turn=3)) is acc
    assert not stored
    edited = apply()
    assert edited.memory.clock == 4 and acc.memory.clock == 0 and len(stored) == 1
    r = replace(row, action="truth", committed=False, route=(1, 3))
    query = apply(r=r)
    assert query.attention.question.subject == codes("挂坠")
    assert query.memory is acc.memory and len(stored) == 1


def test_release_only_when_the_current_floor_is_open_and_no_pending_message():
    def choose(before, action, suspended=None, delayed=None):
        floor = SimpleNamespace(sense=lambda t, s: ("release", action, 42))
        policy = SimpleNamespace(
            floor_action=before,
            floor_state=None,
            delayed=delayed,
            suspended=suspended,
            _floor_model=lambda: floor,
            system=SimpleNamespace(voice_return=None),
        )
        policy._hear_floor = lambda text: InitiatedConversation._hear_floor(policy, text)
        return InitiatedConversation._projection(policy, "anything")

    assert choose("pass", "pass") == ("release", "pass", 42)
    assert choose("listen", "pass") == ("release", "pass", 42)
    assert choose("listen", "listen") is None
    assert choose("quiet", "pass") is None
    assert choose("pass", "pass", suspended=2) is None
    assert choose("defer", "pass", delayed=4) is None


def trained():
    names = (
        "statement_source_spans",
        "n1_place_view_ellipsis",
        "n1_evidence_role",
        "n1_commitments",
        "n1_claims_voice_place",
        "n1_sprout_clues",
        "n1_conflicts",
    )
    if not all((ROOT / "adapters" / (name + ".pt")).is_file() for name in names):
        pytest.skip("requires local training runs")


@torch.inference_mode()
def test_learned_movement_and_attribution_do_not_overwrite_one_another():
    trained()
    torch.set_num_threads(1)
    g = Growth.load(encoder="n1_sprout_clues", branches=True)
    model = Places.load("statement_source_spans", "n1_place_view_ellipsis")
    store = Experience()

    def write(kind, k, v, t):
        return g.record(store, Reading(kind, k, v, 0.99, 0.8), 73, t)

    store = write("container", "发卡", "纸盒", 1)
    store = write("located", "纸盒", "画室", 2)
    old, reply = model.step(None, "林音以为发卡在排练厅。", 3, 73, link=ConceptLink(g, store))
    assert reply.route == (1, 2) and set(reply.sources) == {1, 2, 3}
    assert len(old.rows) == 1 and old.rows[0].mode == "belief"
    store = write("located", "纸盒", "琴房", 4)
    now = ConceptLink(g, store)
    revised, reply = model.step(old, "发卡到底在哪里？", 5, 73, link=now)
    assert "琴房" in reply.text and "画室" not in reply.text and reply.sources == (1, 4)
    _, blank = model.step(old, "发卡到底在哪里？", 5, 73, link=now, without="graph")
    assert not blank.known and blank.sources == (3,)
    _, belief = model.step(revised, "她以为放哪了？", 6, 73, link=now)
    assert "排练厅" in belief.text and belief.sources == (3,)
    assert not model.step(revised, "发卡到底在哪里？", 7, 74, link=now)[1]
    assert old.pointed == 3 and revised.pointed == 5 and old.rows == revised.rows
