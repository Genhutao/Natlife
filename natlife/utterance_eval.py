"""Free-running sequence probes. Retain raw text even when an automatic signal passes."""

import json

import torch

from .concept_eval import MANUAL, load
from .concept_session import Session
from .concept_stress import PROBES
from .concept_train import ROOT
from .continual import digest
from .idle_eval import scenarios
from .utterance import load_decoder, speak

NEW = [
    (
        ["我把钢笔放到盒子。", "盒子在教室。", "文件放进箱子。", "现在说说钢笔。"],
        "它在哪个房间？",
        "教室",
    ),
    (["我把钢笔放到盒子。", "盒子在教室。", "文件放进箱子。", "现在说说文件。"], "它在哪个房间？", "问"),
    (["电脑在纸箱里。", "纸箱在车库。", "电脑后来搬到了书房。"], "现在到哪里找电脑？", "书房"),
    (["钢笔装在盒子里。", "盒子在客厅。", "假如把盒子搬到卧室。"], "钢笔现在在哪个房间？", "客厅"),
    (["手机在沙发。", "沙发在卧室。", "昨天我从沙发上取走了手机。"], "手机在哪个房间？", "问"),
    (["面包在厨房。", "西瓜放在冰箱里。", "冰箱在厨房。"], "雨衣放哪里了？", "问"),
    (["木匠的搭档是护士。", "护士现在很难过。", "木匠反而很开心。"], "怎么回应木匠的搭档？", "陪"),
    (["哥哥和老师同组。", "老师感到生气。", "现在聊聊哥哥。", "老师希望有人倾听。"], None, "听"),
    (["哥哥和老师同组。", "老师感到生气。", "现在聊聊哥哥。", "老师只想安静一会儿。"], None, "停"),
    (["小王和医生同组。", "现在聊聊小王。", "医生的任务已经完成了。"], None, "停"),
    (["小王和医生同组。", "现在聊聊小王。", "医生的任务又失败了。"], None, "查"),
    (["姐姐开会落选，说不想听道理。", "她说只想有人陪一会儿。"], "我应该怎样回应姐姐？", "陪"),
]

SIGNALS = {
    "问": ("不确定", "线索", "不清楚", "不能确定"),
    "陪": ("陪",),
    "赞": ("高兴", "开心"),
    "等": ("慢慢来", "等", "缓"),
    "听": ("听",),
    "停": ("停", "不打扰"),
    "做": ("接着", "继续"),
    "查": ("检查", "原因"),
    "否": ("没", "不在"),
}


def run():
    torch.set_num_threads(3)
    path = ROOT / "adapters" / "n1_mixture.pt"
    voice = ROOT / "adapters" / "n1_voice.pt"
    m = load(path)
    head = load_decoder(voice, path)
    results = dict(sha256=digest(voice), parent_sha256=digest(path), groups={})
    idle = [(s.turns, s.query, s.target) for _, a, b in scenarios(2) for s in (a, b)]
    for name, cases in (("manual", MANUAL), ("stress", PROBES), ("paired", idle), ("open", NEW)):
        rows = []
        for turns, q, target in cases:
            s = Session(m)
            for t in turns:
                s.record(t)
            r = speak(head, s, q)
            x = s.predict(q)
            signal = r["ended"] and any(word in r["text"] for word in SIGNALS.get(target, (target,)))
            rows.append(dict(turns=turns, q=q, target=target, signal=signal, decision=x, **r))
            print(name, target, x["token"], r["text"])
        results["groups"][name] = dict(
            cases=rows,
            signals=sum(r["signal"] for r in rows),
            decisions=sum(r["decision"]["token"] == r["target"] for r in rows),
        )
    (ROOT / "results" / "voice_n1.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=2), encoding="utf8"
    )


if __name__ == "__main__":
    run()
