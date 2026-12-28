"""Independent role checks for explicit-party follow-up questions."""
import json

import torch

from .concept_train import ROOT
from .stage_view_model import Reader
from .stage_view_session import enter, respond, system


def run(name="n1_stage_view_u", role="n1_role_focus_m"):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    net = system(name, role)
    rows = []

    def script(group, prompt, turns):
        c = enter(net, prompt)
        for text, move, must in turns:
            out = respond(c, text, variant=c.turn)
            op = out.get("operation") or {}
            ok = (op.get("move") == move and not op.get("performed", False)
                  and all(word in out.get("text", "") for word in must))
            rows.append(dict(group=group, text=text, expected=move, actual=op.get("move"),
                             reply=out.get("text", ""), sources=out.get("sources", []), ok=ok))

    script("linked", "请扮演一只抱着锅贴的小猫。", (
        ("她说他想吃锅贴，但我只是替她要一口。", "linked", ("他", "她", "锅贴")),
        ("她本人想吃吗？", "unknown_want", ("她", "锅贴")),
        ("他想吃吗？", "want", ("他", "锅贴")),
        ("小娴本人想吃吗？", "not_reported", ("小娴",)),
        ("不演了，现在你是谁？", "back", ("N1", "小猫")),
    ))
    script("addressed", "请扮演一只抱着锅贴的小猫。", (
        ("给她留一口锅贴。", "reserve", ("她", "一口锅贴")),
        ("她自己想吃吗？", "unknown_want", ("她", "锅贴")),
        ("他自己想吃吗？", "not_addressed", ("她", "他")),
    ))
    script("multi_fact", "请扮演一只抱着锅贴的小猫。", (
        ("她说他想吃锅贴，我替她要一口，也替阿澈留一点锅贴。", "linked",
         ("他", "她", "阿澈", "锅贴")),
        ("她本人想吃吗？", "unknown_want", ("她", "锅贴")),
        ("阿澈本人想吃吗？", "unknown_want", ("阿澈", "锅贴")),
        ("到底是谁想吃？", "want", ("他", "锅贴")),
    ))
    reader = Reader.load(name)
    scans = (
        ("她本人想吃吗？", "她"), ("他自己想吃吗？", "他"),
        ("他想吃吗？", "他"), ("阿澈本人想吃锅贴吗？", "阿澈"),
        ("那个人自己想吃吗？", "那个人"),
        # New paraphrases added after training, never part of the course.
        ("那位自己想吃吗？", "那位"), ("小葵本人想不想尝锅贴？", "小葵"),
        ("刚才提到想吃锅贴的人是阿澈吗？", "阿澈"), ("隔壁那位真的有想吃吗？", "隔壁那位"),
        ("那个人自己愿意吃锅贴吗？", "那个人"), ("她有没有提过想吃锅贴？", "她"),
    )
    for text, peer in scans:
        reading = reader.encoder.scan(text, ("playing", "reported", True))
        ok = reading.intent == "whose_desire" and reading.peer == peer and reading.score >= 0.65
        rows.append(dict(group="span", text=text, expected=peer, actual=reading.peer,
                         score=round(reading.score, 6), ok=ok))
    result = dict(name=name, total=len(rows), ok=sum(int(row["ok"]) for row in rows), rows=rows)
    path = ROOT / "results" / ("stage_view_subject_eval_" + name + ".json")
    path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf8")
    print(result["ok"], result["total"])
    for row in rows:
        if not row["ok"]:
            print(row)
    return result


if __name__ == "__main__":
    run()
