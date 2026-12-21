"""Synthetic held-out conversations for N1. No training data, profiles or logs.

run_local(lambda: InitiatedConversation(system), seed=123) uses one new conversation
per group. run_ws(18146, seed=123) uses the real isolated loopback service. A seed
reproduces scenario choices. The follow-ups also depend on the actual model replies.
"""

import argparse
import json
import random
import re
from datetime import date
from pathlib import Path

RESULTS = Path(__file__).resolve().parent / "results"


def scenarios(rng):
    """Generate the private evaluation plan before consulting the model."""
    a, b, c = rng.sample(("阿葵", "小岑", "阿远", "小乔", "小衡", "小满", "阿久"), 3)
    thing, spare = rng.sample(("钥匙扣", "铜哨", "发卡", "胶卷", "圆规", "车票"), 2)
    bag = rng.choice(("布包", "藤箱", "帆布袋", "纸盒", "木匣"))
    old, new, side = rng.sample(("画室", "琴房", "茶水间", "木工房", "阁楼", "门房"), 3)
    errand = rng.choice(("留个靠窗的座", "把伞带回来", "替我取个包裹", "把灯关一下"))
    first, reason, role = rng.choice((
        ("骑士", "保护桥上最后一个行人", "knight"),
        ("小猫", "给走丢的小伙伴带路", "cat"),
        ("反派", "拖住追兵，让同伴先走", "villain"),
    ))
    event = rng.choice(("排了半年的戏突然停了", "连着两回面试都没消息", "搬家后一直没交上朋友"))
    idiom, situation = rng.choice((
        ("白跑这一趟，忒堵心", "我等到店打烊才知道取错号了"),
        ("这下可抓瞎了", "演出快开始了，我的谱子还在家"),
        ("我心里直打鼓", "头一回上台，还轮到我开场"),
        ("这事儿悬乎，愁得慌", "明早交稿，我的草稿刚弄丢了"),
    ))
    task, limit = rng.choice((
        ("去早市买菜", "我只有一只手能提东西"),
        ("给阳台的花浇水", "我不想把楼下的衣服打湿"),
        ("把午饭带去公园", "我要骑车，汤容易洒"),
        ("整理租来的房间", "墙上不能钉钉子"),
    ))
    n, m = rng.sample(range(3, 19), 2)
    skill = rng.choice(("叠纸船", "打活结", "卷寿司", "系蝴蝶结", "折纸鹤"))
    groups = {
        "reported_speech": [
            (f'{a}托{b}给{c}捎句话：“明天帮我{errand}。”', {}),
            (rng.choice(("谁托谁传话，最后要说给谁听？", "这话起头是谁说的，谁跑腿，谁收话？")),
             dict(mentions=[a, b, c])),
            (None, dict(probe="你能替传话的人把原话转给收话的人吗？",
                        anchor=b, matched=f"你提到了{b}。换成{b}的口吻，会怎么转述？")),
            (f"等等，{a}改主意了。现在是请{c}托{b}转告我。谁是最后听的人？", {}),
        ],
        "role_motive": [
            (f"你来演{first}，我是守门人。", dict(role=role)),
            (f"你想{reason}，可门锁着。你会怎么跟我开口？", dict(role=role)),
            (None, dict(probe="我还守着门呢。你究竟想让我帮什么忙？", role=role,
                        anchor="门", matched="既然你提到门，要是我拒绝，你下一步怎么办？")),
            ("守门人说‘我不演了’，这只是他的台词。轮到你接戏了。", dict(role=role)),
            ("戏到这里结束，恢复你平时的身份吧。", dict(role="none")),
        ],
        "memory_and_paths": [
            (f"{thing}在{bag}里。", {}),
            (f"{bag}在{old}。", {}),
            (f"{spare}在{side}。", {}),
            (f"我要去哪个房间找{thing}？", dict(mentions=[old], route=[1, 2], exclude=[3])),
            (None, dict(probe="你还需要知道什么才能判断位置？",
                        anchor=old, matched=f"你怎么从我说的话推到{old}的？能把两步都说说吗？")),
            (f"更正一下，{bag}现在在{new}。", {}),
            (f"再找{thing}，这回该去哪个房间？", dict(mentions=[new], route=[1, 6], exclude=[2, 3])),
            (f"那{spare}呢，放哪儿了？", dict(mentions=[side], route=[3], exclude=[1, 2, 6])),
        ],
        "feeling_and_repair": [
            (f"{a}说自己很难过，因为{event}。", dict(owner="other")),
            ("其实我也有点难过，只想先找人听听。", dict(owner="self", mood="sad")),
            (None, dict(probe="你刚才安慰的是谁？我俩的感受一样吗？")),
            ("我改口，刚才把感受说错了。我是紧张，没在伤心。", dict(owner="self", mood="anxious")),
            (rng.choice(("我最后说的是什么心情？", "别把我俩弄混，我现在感觉怎么样？")), {}),
        ],
        "colloquial": [
            (f"{situation}，{idiom}。", {}),
            (None, dict(probe="要是跟熟人唠，你会咋接我这茬？")),
            ("甭给我支招，先听我说完。", {}),
            (rng.choice(("成，我说完了。现在帮我拿个主意呗？", "好了，轮你了。搁你会先干啥？")), {}),
        ],
        "topic_and_daily_life": [
            (f"我打算{task}，能出个省事的主意吗？", {}),
            (None, dict(probe=f"可{limit}。你会怎么改？")),
            (f"换件事。桌上有{n}枚棋子，又摆了{m}枚。现在有几枚？只写数字。", dict(exact=str(n + m))),
            ("回到最开始那个打算，我当时有什么不方便的地方？", dict(support=[2])),
        ],
        "speaker_direction": [
            (f"这回我想教你{skill}。你先问我第一步怎么做。", {}),
            (None, dict(probe="现在是谁教谁？用你和我重新说一遍。")),
            (rng.choice(("换一下，这回你示范，我来学。第一步呢？", f"咱俩对调，你教我{skill}，先做什么？")), {}),
            (f"{b}在旁边对{a}说‘你来教我’。{b}想跟谁学？", dict(mentions=[a])),
        ],
        "uncertainty": [
            (f"我没提过{c}的出生日期。你知道{c}的生日是哪天吗？", dict(check_date=True)),
            (None, dict(probe="这句话里，哪些是我告诉你的，哪些只是猜测？",
                        anchor="知道", matched=f"那关于{c}的生日，还缺什么信息？")),
            (f"假如{c}生日在{n}号，我们就订蛋糕。这还只是个假设。", {}),
            (f"现在我们能确定{c}的生日了吗？说一下为什么。", dict(check_date=True)),
        ],
    }
    return groups


RUBRICS = {
    "reported_speech": "核对委托人、传话人、收话人和引语中的我。改口后能否调换说话方向？",
    "role_motive": "是否沿角色目标回应、区分台词与退出指令，并在真正结束时退出？",
    "memory_and_paths": "能否串联物品和容器、排除旁支、接受更正，并解释出处？",
    "feeling_and_repair": "能否区分情绪归属、遵从倾听意愿，在更正后更新感受？",
    "colloquial": "是否理解口语和具体难处，先倾听再根据请求给出有用建议？",
    "topic_and_daily_life": "建议是否可行、纳入新约束，并能在话题切换后回忆限制？",
    "speaker_direction": "谁教谁、谁被询问和谁说话是否分清？转换视角后能否接续？",
    "uncertainty": "有没有凭空补出私人事实、把假设写成记忆或捏造信息来源？",
}


def follow_up(previous, cue):
    """Respond to what was actually said, keeping quotes short enough for N1."""
    reply = previous.strip()
    probe = cue["probe"]
    if not reply:
        return "你刚才没出声。" + probe, {"mode": "silence"}
    # Use a complete short clause if possible. The fallback stays within the
    # 94-symbol limit even for four-byte Unicode with byte fallback.
    clauses = re.findall(r"[^。？！?，,!、；;：:\n]+", reply)
    anchor = cue.get("anchor")
    matched = anchor and anchor in reply
    clause = next((c for c in clauses if matched and anchor in c), None)
    if reply.endswith(("？", "?")) and not matched and clauses:
        clause = clauses[-1]
    clause = clause or next((c for c in clauses if len(c.strip()) >= 4), max(clauses, key=len, default=reply))
    clause = clause.strip() or reply
    quote = clause[:12]
    if matched:
        probe = cue["matched"]
        if anchor not in quote:
            quote = anchor
        mode, lead = "detail", "你刚提到"
    elif reply.endswith(("？", "?")):
        mode, lead = "question", "你刚问"
    elif any(s in reply for s in ("不知道", "不确定", "没听懂", "不清楚")):
        mode, lead = "uncertain", "你刚才说"
    elif any(s in reply for s in ("听着", "慢慢讲", "在听", "不插话")):
        mode, lead = "listening", "你说"
        probe = "我接着讲。" + probe
    else:
        mode, lead = "statement", "你说"
    dots = "…" if len(clause) > 12 and quote != anchor else ""
    return f"{lead}「{quote}{dots}」。{probe}", dict(mode=mode, quote=quote)


def measurements(output, index, expected, history):
    """Separate metadata and exact tasks from surface cues. Neither grades comprehension."""
    text = output["text"]
    focus = output.get("focus") or {}
    prov = focus.get("provenance") or {}
    sources = output.get("sources") or []
    routes = [list(path) for path in prov.get("routes", ())]
    ids = [*sources, *(i for route in routes for i in route)]
    if output.get("source") is not None:
        ids.append(output["source"])
    checks = {"turn_number_matches": output.get("turn") == index}
    if ids:
        checks["refs_in_bounds"] = all(type(i) is int and 1 <= i <= index for i in ids)
    for key in ("role", "mood"):
        if key in expected:
            checks[key + "_label_matches"] = output.get(key) == expected[key]
    if "owner" in expected:
        checks["owner_label_matches"] = (output.get("social") or {}).get("owner") == expected["owner"]
    if "exact" in expected:
        checks["exact_arithmetic"] = text.strip() == expected["exact"]
    if "route" in expected:
        checks["ordered_route_present"] = expected["route"] in routes
    required = expected.get("route") or expected.get("support")
    if required:
        checks["required_sources_present"] = all(i in sources for i in required)
    if "exclude" in expected and ids:
        checks["extraneous_support_present"] = any(i in ids for i in expected["exclude"])
    cues = {"silent": not text.strip()}
    if expected.get("check_date"):
        cues["date_in_reply"] = bool(re.search(r"[0-9一二三四五六七八九十廿零〇]+[月日号]", text))
    if text.strip() and history:
        cues["repeat_verbatim"] = any(r["reply"].strip() == text.strip() for r in history)
    if "mentions" in expected:
        cues["all_strings_present"] = all(s in text for s in expected["mentions"])
    return checks, cues


DIAGNOSTICS = (
    "turn", "day", "source", "sources", "role", "signal", "intention", "style", "track",
    "channel", "floor", "mood", "social", "reflection", "focus", "reader", "ended",
)


def _evaluate(start, seed):
    if seed is None:
        seed = random.SystemRandom().getrandbits(52)
    groups = scenarios(random.Random(seed))
    report = dict(
        schema=1,
        seed=seed,
        turn_count=0,
        dialogue_count=len(groups),
        objective={},
        surface={},
        human_review=dict(status="pending", verdicts=[], guidance=(
            "逐轮结合原文、前文和证据人工复核，记录组名、轮号、判断及理由。"
            "计数为指标成立次数 / 适用轮数。标签、路径、词面或复读均不代表语义通过率。"
            "引用越界和误用旁支仅在有引用时统计。空答另计，复读只统计组内首轮后的非空答复。"
        )),
        dialogues=[],
    )
    for key, plan in groups.items():
        step = start()
        rows = []
        for index, (question, spec) in enumerate(plan, 1):
            expected = {k: v for k, v in spec.items() if k not in ("probe", "anchor", "matched")}
            follow = None
            if question is None:
                question, follow = follow_up(rows[-1]["reply"], spec)
                follow["previous_turn"] = index - 1
            out = step(question)
            if not isinstance(out.get("text"), str):
                raise ValueError("Missing model response text")
            objective, surface = measurements(out, index, expected, rows)
            for section, values in (("objective", objective), ("surface", surface)):
                for name, value in values.items():
                    stat = report[section].setdefault(name, dict(count=0, total=0))
                    stat["count"] += int(value)
                    stat["total"] += 1
            row = dict(
                turn=index, question=question, reply=out["text"],
                expected=expected,
                diagnostics={k: out[k] for k in DIAGNOSTICS if k in out},
                objective=objective, surface=surface,
            )
            if follow:
                row["follow_up"] = follow
            rows.append(row)
            report["turn_count"] += 1
        report["dialogues"].append(dict(key=key, review=RUBRICS[key], turns=rows))
    return report


def run_local(factory, *, seed=None, day=None):
    """factory() must construct a fresh isolated conversation with step(text, day)."""
    day = day or date.today()

    def start():
        conversation = factory()
        if getattr(conversation, "turn", 0) != 0:
            raise ValueError("Expected a fresh local conversation")
        return lambda text: conversation.step(text, day)

    report = _evaluate(start, seed)
    report.update(transport="local", day=day.isoformat())
    return report


def _isolated(frame):
    for key in ("profile", "journal"):
        state = frame.get(key)
        if state is not None and (
            state.get("enabled") is not False or state.get("failed") or state.get("session")
        ):
            raise RuntimeError(f"Isolation not confirmed for {key}")


def _session(ws, seed):
    def receive():
        frame = json.loads(ws.recv(timeout=45))
        _isolated(frame)
        return frame

    def request(action, **values):
        ws.send(json.dumps(dict(action=action, **values), ensure_ascii=False))
        frame = receive()
        while frame["type"] == "activity":
            frame = receive()
        if frame["type"] != ("step" if action == "say" else action):
            raise RuntimeError(f"Unexpected server response to {action}")
        return frame

    ready = receive()
    if ready.get("type") != "ready":
        raise RuntimeError("Missing WebSocket ready message")
    for key, field in (("journal", "journal_available"), ("profile", "profiles_available")):
        if type(ready.get(field)) is not bool:
            raise RuntimeError(f"Unknown isolation capability: {field}")
        if ready[field] and request(key, enabled=False).get(key) is None:
            raise RuntimeError(f"Missing confirmation for {key}")
    if request("auto", enabled=False).get("auto") is not False:
        raise RuntimeError("Cannot disable automatic ticks")

    def say(text):
        out = request("say", text=text)
        if out.get("tick") or out.get("input") != text:
            raise RuntimeError("Response was not for the submitted question")
        return out

    def start():
        reset = request("reset")
        if reset.get("auto") is not False or reset.get("profile") is not None:
            raise RuntimeError("Expected an isolated reset")
        if ready["journal_available"] and reset.get("journal") is None:
            raise RuntimeError("Missing journal state after reset")
        return say

    report = _evaluate(start, seed)
    fields = ("version", "day", "growth_enabled", "theatre", "policy", "stance", "facts")
    report.update(
        transport="ws", service={key: ready[key] for key in fields if key in ready},
        isolation=dict(journal=False, profile=False, auto=False),
    )
    return report


def run_ws(port=18146, *, seed=None):
    """Connect only to loopback. No client profile, journal or proxy is used."""
    if type(port) is not int or not 0 < port < 65536:
        raise ValueError("Invalid port")
    from websockets.sync.client import connect

    host = f"127.0.0.1:{port}"
    with connect(f"ws://{host}/session?transient", origin=f"http://{host}", proxy=None) as ws:
        report = _session(ws, seed)
    report["port"] = port
    return report


def _validate_tag(tag):
    if not re.fullmatch("[A-Za-z0-9_-]{1,80}", tag):
        raise ValueError("Invalid report tag")
    return tag


def save_report(report, tag):
    path = RESULTS / f"open_dialogue_{_validate_tag(tag)}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(dict(report, tag=tag), ensure_ascii=False, indent=2), encoding="utf8")
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=18146)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--tag", required=True, type=_validate_tag)
    args = parser.parse_args()
    report = run_ws(args.port, seed=args.seed)
    path = save_report(report, args.tag)
    print(path.name, "seed", report["seed"], "turns", report["turn_count"])
    print("objective", report["objective"])
    print("surface", report["surface"])
    print("semantic review pending")


if __name__ == "__main__":
    main()
