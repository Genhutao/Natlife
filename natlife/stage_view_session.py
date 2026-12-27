"""Isolated replay of the real stage parser, response proposal and admission.

The harness supplies the accepted controller output and identity transition.
It never treats a proposed but undelivered line as an observation. The web
scheduler and floor policy have separate integration tests.
"""
from .referent_share_session import observe, propose as share
from .role_focus_scene_check import enter as open_stage
from .role_focus_scene_check import system as base_system
from .stage_view import Reader, accept, propose

DAY = 90
CAKE = "你扮演一只守着芝士蛋糕的小猫。"
TOY = "扮演一只抱着彩球的猫。"
EXIT = "不演了，现在你是谁？"


def system(name, role="n1_role_focus_m"):
    net = base_system(role)
    net.stage_view = Reader.load(name)
    return net


def enter(net, prompt=CAKE, mood="neutral", **flags):
    role = net.role_entry.parse(prompt)[0].kind
    c, _ = open_stage(net, prompt, role, **flags)
    out = dict(role=role, stage=dict(kind=role), style=role, text="✓", ended=True,
               outgoing=True, mood=mood)
    out.update(flags)
    c.stage_view_state = accept(c, out, DAY, 1.0)
    return c


def decide(c, text, *, now=None, variant=0):
    now = now or float(c.turn+1)
    return propose(c, text, DAY, variant, now)


def deliver(c, text, proposal, *, now=None, **flags):
    now = now or float(c.turn+1)
    c.turn += 1
    c.witness = proposal.witness if proposal else None
    info = proposal.report() if proposal else {}
    ended = bool(info.get("release"))
    style = "role_prompt" if ended else "word_use"
    out = dict(
        text=proposal.text if proposal else "", style=style, operation=info, role=c.active_role,
        ended=True, outgoing=True, sources=list(proposal.sources) if proposal else [],
    )
    out.update(flags)
    if ended and out.get("ended") and out.get("text") and out.get("outgoing") and not out.get("corrected"):
        c.active_role = out["role"] = "none"
        c.scene_focus = None
        c._origin = lambda track: None
    c.share_trace = observe(c, text, DAY, out, now)
    c.share_trace = c.system.role_entry.seed_sharing(c, text, DAY, out, now, c.share_trace)
    c.stage_view_state = accept(c, out, DAY, now)
    return out


def respond(c, text, *, now=None, variant=0):
    now = now or float(c.turn+1)
    p = decide(c, text, now=now, variant=variant)
    if p is None and c.active_role != "none":
        p = c.system.role_entry.propose_scene(c, text, DAY, variant, now)
        if p is None:
            p = share(c, text, DAY, variant, now)
    return deliver(c, text, p, now=now)


def exit_by_actor(c, *, ok=True):
    c.turn += 1
    out = dict(text="✓", role="none", style="role_exit", stage={"kind": "exit"},
               outgoing=ok, ended=True, sources=[c.turn])
    c.active_role = "none"
    c.witness = c.scene_focus = c.share_trace = None
    c._origin = lambda t: None
    c.stage_view_state = accept(c, out, DAY, float(c.turn))
    return out


def reviewed(net):
    rows = []
    groups = (
        (CAKE, (
            ("你看着的东西是啥？", "object", (1, 2), ("芝士蛋糕",)),
            ("分她一口", "reserve", (1, 3), ("她", "一口", "芝士蛋糕")),
            ("谁想吃？", "unknown_want", (1, 3, 4), ("她", "芝士蛋糕")),
            ("不演了，现在你是谁？", "back", (1, 5), ("N1", "小猫")),
            ("刚才是真事还是演戏？", "in_scene", (1, 5, 6), ("芝士蛋糕",)),
        )),
        (TOY, (
            ("你怀里是什么？", "object", (1, 2), ("彩球",)),
            ("不演了，现在你是谁？", "back", (1, 3), ("N1", "猫")),
            ("你真的抱着东西吗？", "prop_only", (1, 3, 4), ("彩球",)),
        )),
    )
    for prompt, script in groups:
        c = enter(net, prompt)
        for t, move, refs, words in script:
            out = respond(c, t)
            op = out["operation"]
            ok = (move == op.get("move") and list(refs) == out["sources"]
                  and not op.get("performed") and all(w in out["text"] for w in words))
            if c.active_role == "none":
                ok = ok and not c.scene_focus and not c.share_trace
            rows.append(dict(prompt=prompt, input=t, expected=move, expected_sources=list(refs),
                             reply=out["text"], op=op, role=out["role"], sources=out["sources"], ok=ok))
    return rows
