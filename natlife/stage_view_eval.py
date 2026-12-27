"""Independent role-scene replay with attribution and reality boundaries."""
import json
from pathlib import Path
import torch

from .concept_train import ROOT
from .stage_view_session import system, enter, respond

DAY = 90

def run(name="n1_stage_view_g", role="n1_role_focus_m"):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    net = system(name, role)
    groups = (
        ("reported_wish", "请扮演一只抱着饭团的小猫。", (
            ("她说她想吃一点。", "wish", "她"), ("谁想吃？", "want", "她"),
        )),
        ("contrast_a", "你扮演一只看着奶酪的橘猫。", (
            ("她想吃一点，我不要。", "contrast", "她"), ("是谁想吃呀？", "want", "她"),
            ("那不想要的那个是谁呀", "no_desire", "你"),
        )),
        ("contrast_b", "你扮演一只看着奶酪的橘猫。", (
            ("我想吃一点，她不要。", "contrast", "你"), ("是谁想吃呀？", "want", "你"),
            ("那不想要的那个是谁呀", "no_desire", "她"),
        )),
        ("exit", "请你演一只抱着饭团的小猫。", (
            ("她说她想吃一点。", "wish", "她"), ("不演了，现在你是谁？", "back", "N1"),
            ("戏里你怀里抱的是什么？", "prop", "饭团"),
        )),
        ("boundaries", "请你演一只抱着饭团的小猫。", (
            ("转述一遍：她说她想吃一点。", "defer", ""),
            ("如果她说她想吃一点怎么办？", "defer", ""),
            ("她说饭团在车里。", "defer", ""),
        )),
    )
    rows=[]
    for group,prompt,turns in groups:
        c=enter(net,prompt)
        for text,move,word in turns:
            out=respond(c,text,variant=c.turn)
            op=out.get("operation") or {}
            actual = op.get("move") or ("defer" if not out.get("text") else None)
            ok=actual==move and (not word or word in out.get("text",""))
            ok=ok and not op.get("performed",False)
            rows.append(dict(group=group,text=text,expected=move,actual=actual,reply=out.get("text",""),sources=out.get("sources",[]),performed=op.get("performed",False),ok=ok))
    result=dict(name=name,total=len(rows),ok=sum(int(x["ok"]) for x in rows),rows=rows)
    path=ROOT/"results"/("stage_view_eval_"+name+".json")
    path.write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n",encoding="utf8")
    print(result["ok"],result["total"])
    for row in rows:
        if not row["ok"]: print(row)
    return result

if __name__ == "__main__":
    run()
