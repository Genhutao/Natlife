"""Evaluate source swaps and actual-location swaps independently of the chat dispatch."""

import argparse
from hashlib import sha256
import json

import torch

from .concept_train import ROOT
from .continual import digest
from .conversation_transfer_eval import Case
from .place_alignment import AlignedSurvey
from .place_alignment_fit import NAMES, streams, update, write
from .place_seek_eval import analyze, episodes, fresh, legacy, verify
from .utterance_scope_eval import normalized


SCENES = (
    ("苗宇 范珊 乔然 信夹 石阶下 石阶上 等候区 美术馆", "我自己转回去瞅了瞅，", "要取回{}，这就该去哪里？",
     "还有哪位也提过那里？", "他也是你的同学吗？"),
    ("秦语 叶一心 萧霁 护腕 前门里 前门外 车站 游泳馆", "我到那边去看了一遍，", "{}我去什么地方找才对？",
     "他以外呢，谁也说过同个地方？", "还有谁没说好要去？"),
    ("贺竹 余飞 陆宜 手帕 门房左侧 门房右侧 仓库 裁缝店", "我回去亲自找了下，发现", "准备去拿{}，去哪个地方？",
     "再想一想，谁也提过这个位置呀？", "那你要去别的地方吗？"),
    ("姚珂 边文 葛容 钢尺 货架后面 货架前面 校医室 音乐厅", "我刚特意核对了一回，", "去什么地方能取到{}？",
     "刚才那人以外还听谁这样讲过？", "剩下的几个都接受吗？"),
    ("高枫 欧琪 白莉 票夹 纸筐旁边 纸筐里面 食堂 物业处", "我自己走近些看过，", "等下我去哪里拿{}才好？",
     "不提他，还有谁提起过这地方？", "谁还可以帮他打个电话？"),
    ("何屿 熊芃 方双 打孔器 案板上 案板下 广播站 花圃", "我自己去那儿看了看，原来", "想把{}拿走用一用，我该去哪儿？",
     "其他哪位也讲起了相同的地方？", "我想去旅游，你有建议吗？"),
    ("孙林 林蕊 缪南 银勺 玻璃柜内 玻璃柜外 店面 展厅", "我刻意折返去确认了，", "我现在得拿{}走，去哪儿能找到？",
     "这一位我知道了，别的谁也这么说过？", "还有谁知道他多大吗？"),
    ("郭依 杨一 华丰 记分册 楼梯前 楼梯后 邮局 餐馆", "我刚又去现场瞧了下，", "现在上哪儿取{}才合适啊？",
     "第一位之外，还听哪位提过相同的位置？", "还有谁愿意去接他？"),
)


def transfer():
    for i, (row, start, seek, more, distract) in enumerate(SCENES):
        a0, b0, third, x, p, foil, here, there = row.split()
        for a, b in ((a0, b0), (b0, a0)):
            for z in (here, there):
                history = (
                    f"{a}说{x}在{p}。", f"{third}说{x}在{foil}。", f"{b}也说{x}在{p}。",
                    f"{a}又说{x}在{p}。", f"{start}{x}在{z}。",
                )
                tests = (
                    Case("initial", f"最早说起{x}在{p}的那位是谁？", (1,), (a,)),
                    Case("follow", more, (3,), (b,)),
                    Case("truth", seek.format(x), (5,), (z,)),
                    Case("both", f"都有哪些人说过{x}在{p}？", (1, 3, 4), (a, b)),
                    Case("opposite", f"那提到过{x}在{foil}的又是哪一位？", (2,), (third,)),
                    Case("outside", distract, (), ()),
                )
                yield i, history, tests, (x, a, b, third, p, foil, z)


def replay(name, source, tests):
    path = name + "_train" if source else "train_" + name
    meta = json.loads((ROOT / "results" / (path + ".json")).read_text("utf8"))
    for k, v in meta["sources"].items():
        if digest(ROOT / k) != v:
            raise ValueError("changed material " + k)
    if digest(ROOT / "adapters" / meta["checkpoint"]) != meta["sha256"]:
        raise ValueError("changed checkpoint")
    if digest(ROOT / "adapters" / (meta["parent"] + ".pt")) != meta["parent_sha256"]:
        raise ValueError("changed parent")
    data = streams(meta["seed"], int(source))
    seen, h = set(), sha256()
    for _ in range(meta["steps"]):
        batch = next(data)
        if len(batch) != meta["batch"]:
            raise ValueError("changed batch")
        (write if source else update)(h, batch)
        seen.update(normalized(r.text if source else r[0].text) for r in batch)
    if h.hexdigest() != meta["row_sha256"]:
        raise ValueError("changed stream")
    return dict(sha256=meta["sha256"], rows=h.hexdigest(), unique=len(seen),
                overlaps={k: len(seen & v) for k, v in tests.items()})


def run(tag):
    if not tag.isalnum():
        raise ValueError("invalid run")
    output = ROOT / "results" / ("place_alignment_" + tag + ".json")
    if output.exists():
        raise FileExistsError(output)
    sets = dict(original=episodes, prior=fresh, transfer=transfer)
    tests = {k: {normalized(t) for _, h, qs, _ in f() for t in (*h, *(q.text for q in qs))}
             for k, f in sets.items()}
    report = dict(audit={}, models={}, sizes={k: len(v) for k, v in tests.items()})
    for s in "bc":
        for q in "bc":
            reader = AlignedSurvey.load(NAMES[1]+s, NAMES[0]+q)
            scores = dict(**legacy(reader), **{k: analyze(reader, f) for k, f in sets.items()})
            report["models"][s+q] = scores
            print(s+q, scores["regression"], scores["order"], flush=True)
            for key in sets:
                print(key, scores[key]["passed"], flush=True)
    for source, prefix in enumerate(NAMES):
        for v in "bc":
            name = prefix + v
            check = (verify(name, bool(source), set.union(*tests.values())) if v == "b"
                     else replay(name, bool(source), tests))
            report["audit"][name] = check
            print(name, check, flush=True)
    report["code"] = {k: digest(ROOT / k) for k in (
        "place_alignment.py", "place_alignment_eval.py", "place_seek_eval.py", "place_survey.py",
        "place_runtime.py", "place_dialogue.py", "place_survey_eval.py")}
    report["scope"] = (
        "First letter denotes observation, second question. Existing diagnostics plus eight new synthetic scenes, "
        "two speaker orders and two confirmed values each. Four variants per robust transfer result. "
        "A follow-up requires the first answer too. Isolated heads and ledger only. Overlap checks use the "
        "two latest stages of each reader, not their entire ancestry."
    )
    with output.open("x", encoding="utf8") as f:
        json.dump(report, f, indent=2)
        f.write("\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("tag")
    torch.set_num_threads(1)
    run(**vars(p.parse_args()))
