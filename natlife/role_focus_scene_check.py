"""Exercise actual branch-local sharing, pointer, voice and concept recall. No web or profile."""

import argparse
import json
from types import SimpleNamespace

import torch

from .concept_train import ROOT
from .growth_language import GrowthEncoder
from .growth_memory import Growth
from .referent_share import Reader
from .referent_share_session import observe, propose
from .role_focus import RoleFocus
from .role_focus_eval import PAIRS
from .word_sharing_binding import load
from .word_sharing_session import offered


def system(name):
    graph = Growth(GrowthEncoder.load("n1_sprout"), None, None)
    return SimpleNamespace(
        role_entry=RoleFocus.load(name),
        referent_share=Reader.load("n1_referent_share"),
        sharing=load("n1_word_sharing_commit", "n1_word_sharing_context"),
        learning=SimpleNamespace(graph=graph),
    )


def enter(net, prompt, role="cat", **flags):
    c = SimpleNamespace(
        system=net,
        turn=1,
        active_role=role,
        live_flow=None,
        witness=None,
        share_trace=None,
        _origin=lambda track: 1,
        floor_action="pass",
    )
    reader = net.role_entry
    entry, _ = reader.scene(prompt, None, 90, 1, 0)
    # These booleans simulate the already-accepted branch. The real theatre
    # transition itself is tested separately in test_role_focus.py.
    out = {
        "role": role,
        "stage": {"kind": entry.kind},
        "ended": True,
        "outgoing": True,
        "text": "✓",
        "style": role,
        **flags,
    }
    c.share_trace = reader.seed_sharing(c, prompt, 90, out, 1.0, None)
    return c, offered(c, out, 1.1)


def respond(c, text, now, variant=0):
    c.witness = None
    proposal = c.system.role_entry.propose_scene(c, text, 90, variant, now)
    if proposal is None:
        proposal = propose(c, text, 90, variant, now)
    if not proposal:
        return
    c.turn += 1
    c.witness = proposal.witness
    out = {
        "role": c.active_role,
        "style": "word_use",
        "operation": proposal.report(),
        "text": proposal.text,
        "ended": True,
        "outgoing": True,
    }
    c.share_trace = observe(c, text, 90, out, now)
    c.share_trace = c.system.role_entry.seed_sharing(c, text, 90, out, now, c.share_trace)
    return {
        "text": text,
        "line": proposal.text,
        "report": proposal.report(),
        "sources": proposal.sources,
    }


def check(net):
    rows = []
    for text, follow in (
        (PAIRS[0][0][0], ("我可以吃一小口吗？", "我没有要抢，小块就好")),
        ("这一幕你是保护着面包的黑猫。", ("我能吃上小半块么？", "我并不打算独吞，给我一小片就好。")),
        ("跟我对戏吧，你扮演端着蛋糕的骑士。", ("能不能让我也尝一丁点啊？", "我没有要抢。")),
    ):
        role = net.role_entry.parse(text)[0].kind
        c, portion = enter(net, text, role)
        first = portion.recall(net, 1, 1.1) if portion else None
        rows.append(
            {
                "input": text,
                "role": role,
                "item": first,
                "replies": [respond(c, message, float(i + 2), i) for i, message in enumerate(follow)],
            }
        )
    return rows


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument(
        "name",
        choices=(
            "n1_role_focus_d",
            "n1_role_focus_e",
            "n1_role_focus_f",
            "n1_role_focus_g",
            "n1_role_focus_h",
            "n1_role_focus_i",
            "n1_role_focus_j",
            "n1_role_focus_k",
            "n1_role_focus_l",
        ),
    )
    p.add_argument("--save", action="store_true")
    args = p.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    result = check(system(args.name))
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if args.save:
        with (ROOT / "results" / ("scene_" + args.name + ".json")).open("x", encoding="utf8") as f:
            json.dump(result, f, ensure_ascii=False, indent=2)
            f.write("\n")
