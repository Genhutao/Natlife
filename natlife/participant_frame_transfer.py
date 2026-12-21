"""Fresh free-form conversations specified after training curricula were frozen.

This file is evaluation only. No question text, expected roles or snapshots
from this module are used for training, instruction selection, or retrieval.
"""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import torch

from .concept_train import ROOT
from .continual import digest
from .participant_cases import Case
from .participant_frame import Frames
from .participant_frame_audit import dialogue, mapping, packed, score

ROUNDS = (
    Case("three_way", ("A委托B通知C。", "是谁让别人去通知的？"), "source", "A", (1,), "BC"),
    Case("three_way", ("A要B帮忙给C送个信。", "这封信谁来跑一趟？"), "via", "B", (1,), "AC"),
    Case("three_way", ("B向C代传了A的一条语音。", "语音本来是谁发的？"), "source", "A", (1,), "BC"),
    Case("three_way", ("C收到A请B代转的一则短信。", "短信发给了哪位？"), "target", "C", (1,), "AB"),
    Case("three_way", ("A请B给C带个话。", "谁拜托谁，最后又递给哪一个？"), "chain", "ABC", (1,)),
    Case(
        "three_way",
        ("A把口信交给B，请他送到C手上。", "能说一说这些人是怎么分工的吗？"),
        "chain",
        "ABC",
        (1,),
    ),
    Case("three_way", ("委托B向C转述的人是A。", "找出来做中间人的那位。"), "via", "B", (1,), "AC"),
    Case(
        "deixis",
        ("A委托B告诉C：“你昨天替我交的书费，收据还在么？”", "说收据时提到的你，指的是谁呀？"),
        "listener",
        "C",
        (1,),
        "AB",
    ),
    Case(
        "deixis",
        ("A叫B转达给C：「我在北门买了菜。」", "引号里头说买菜的我究竟指谁？"),
        "speaker",
        "A",
        (1,),
        "BC",
    ),
    Case(
        "deixis",
        ("A拜托B传口信给C：“雪停了，我们出发。”", "把当时的口信整个复述一回。"),
        "quote",
        "Q",
        (1,),
    ),
    Case(
        "deixis",
        ("A让B捎话给C：『把这个“灯”字圈起来！』", "那句留言原封不动怎么说来着？"),
        "quote",
        "Q",
        (1,),
    ),
    Case(
        "deixis",
        ("A托B转告C：“别等我，先吃吧！”", "现在把自己当传话人，直接对收信的人说原话。"),
        "forward",
        "CAQ",
        (1,),
    ),
    Case(
        "deixis",
        ("A让B给C留句话：“我这边已经收摊了。”", "如果你跑去传达，一字不改会怎么跟对方说？"),
        "forward",
        "CAQ",
        (1,),
    ),
    Case(
        "sequence", ("A托B传口信。", "听的人叫C。", "现在跟我说清楚传话的顺序。"), "chain", "ABC", (1, 2)
    ),
    Case(
        "sequence",
        ("A请B给C递个信。", "传信人换成D就好。", "那三个人的先后次序呢？"),
        "chain",
        "ADC",
        (1, 2),
        "B",
    ),
    Case(
        "sequence",
        ("A想请B转告C。", "消息实际得给D。", "口信是从谁通过谁到谁？"),
        "chain",
        "ABD",
        (1, 2),
        "C",
    ),
    Case(
        "sequence",
        ("A托B转告C。", "把整段传话顺序反过来，还是由原来的人带话。", "最后接收的变成谁了？"),
        "target",
        "A",
        (1, 2),
        "BC",
    ),
    Case(
        "sequence",
        ("A给B递话给C。", "我刚弄错了，是D叫E通知F。", "哪个才是传消息的人？"),
        "via",
        "E",
        (2,),
        "ABCDF",
    ),
    Case(
        "sequence",
        ("A托B把消息传给C。", "原文改为「请等到雨小一点。」", "替传信的演示一次怎么开口。"),
        "forward",
        "CAQ",
        (1, 2),
    ),
    Case(
        "interference",
        ("A托B传话给C。", "今天D去公园找了E。", "话带给谁了？"),
        "target",
        "C",
        (1,),
        "ABDE",
    ),
    Case("interference", ("A让B转告C。", "D也请E捎话给F。", "A让谁帮忙送信？"), "via", "B", (1,), "DE"),
    Case(
        "interference",
        ("C托B转告A。", "F托E给D传话。", "D收到的消息是谁托人捎过来的？"),
        "source",
        "F",
        (2,),
        "C",
    ),
    Case(
        "interference",
        ("A请B转达给C。", "D要跟E学武术。", "刚才的转达人是谁来着？"),
        "via",
        "B",
        (1,),
        "DE",
    ),
    Case("teaching", ("我来教你吹陶笛，先来问问我从哪儿开始。",), "ask", "", (1,)),
    Case("teaching", ("你开始教我搭帐篷。", "用你我的口吻再说下谁教谁。"), "pair", "我你", (1,)),
    Case("teaching", ("A教B做布偶。", "哪个人是学做布偶的？"), "student", "B", (1,), "A"),
    Case("teaching", ("C跟A学着组装风扇。", "负责教的是哪一个？"), "teacher", "A", (1,), "C"),
    Case(
        "teaching",
        ("你教我练习调色。", "接下来师徒两人互换位置。", "现在咱俩谁跟谁学？"),
        "pair",
        "你我",
        (1, 2),
    ),
    Case("teaching", ("B在饭桌上对A说：‘教我包汤圆吧。’谁负责教？",), "teacher", "A", (1,), "B"),
    Case("teaching", ("A悄声跟B说‘我来教你用电脑’。这里谁来学？",), "student", "B", (1,), "A"),
    Case("unknown", ("A拜托B带个口信。", "这条留言会捎给谁呢？"), "missing"),
    Case("unknown", ("从前捎口信的那个人的名字还想得起来吗？",), "missing"),
    Case("unknown", ("A请B转告C：“下班前来一趟。”", "那句口信里的你指谁？"), "missing"),
    Case("unknown", ("A让B捎话给C。", "A托D给E传口信。", "A托谁转达的？"), "missing"),
    Case("unknown", ("A叫B捎话给C。", "D请E通知F。", "A叫谁去通知F？"), "missing"),
    Case("unknown", ("A给B买了教学用书。", "C请哪位教他？"), "missing"),
    Case("negative", ("我今天要给老师交报告。",), "pass"),
    Case("negative", ("你记得我上个月都学了什么吗？",), "pass"),
    Case("negative", ("我前面拜托你看着点我的包。",), "pass"),
    Case("negative", ("把『B请A给C传话』念给我。",), "pass"),
    Case("negative", ("你学舌学得好像啊。",), "pass"),
    Case("negative", ("我好想找个人教我怎么把话说清楚。",), "pass"),
    Case("negative", ("他说‘你不教我就算了’，我听了挺难过的。",), "pass"),
    Case("negative", ("谁负责听我说话呀？",), "pass"),
    Case("negative", ("你能别一张口就教育我吗？",), "pass"),
    Case("negative", ("麻烦你替我把那件外套洗一下。",), "pass"),
    Case("negative", ("A说B送C的饼干是昨天买的。",), "pass"),
    Case("negative", ("A把课本放在了B的桌上。",), "pass"),
)

CASTS = (
    ("甄晨", "小颐", "苏翼", "陈卉", "柳杉", "冯悠"),
    ("祝佳乐", "顾宛然", "游天昊", "罗明理", "徐果果", "江向晚"),
    ("余安", "余宁", "余然", "方安", "方宁", "方然"),
)


def audit(name, verbose=False):
    model = Frames.load(name)
    assignments = [(k, j, case, cast) for k, cast in enumerate(CASTS) for j, case in enumerate(ROUNDS)]
    inputs = [q.translate(mapping(cast)) for _, _, case, cast in assignments for q in case.turns]
    raw = packed(model.reader, inputs)
    result = {}
    for condition in ("", "memory", "join", "pov"):
        rows = defaultdict(Counter)
        for k, j, case, cast in assignments:
            read = dialogue(model, raw, case, cast, condition)
            points = score(case, cast, read)
            if verbose and not condition and not k:
                print(
                    j,
                    case.group,
                    case.request,
                    points["joint"],
                    read and (read.text, read.sources, read.act),
                )
            sub = "known" if case.request not in ("missing", "pass") else "unsupported"
            for key in ("all", case.group, sub):
                rows[key].update(total=1, **points)
        result[condition or "full"] = dict(rows)
        print(condition or "full", rows["known"], rows["unsupported"], flush=True)
    info = dict(
        model=name,
        groups=len(ROUNDS),
        sessions=len(assignments),
        turns=len(inputs),
        scope="Fixed, free-form turns written after v3 training data was frozen. Three related name variants. Exact requested role, answer order and evidence. Participant head in isolation, no dialogue arbitration.",
        hashes={
            p.name: digest(p)
            for p in (
                ROOT / "adapters" / (name + ".pt"),
                Path(__file__),
                ROOT / "participant_frame.py",
                ROOT / "participant_frame_audit.py",
            )
        },
        report=result,
    )
    (ROOT / "results" / ("participant_frame_transfer_" + name + ".json")).write_text(
        json.dumps(info, indent=2) + "\n", encoding="utf8"
    )


if __name__ == "__main__":
    torch.set_num_threads(2)
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="n1_participant_frames_v3")
    ap.add_argument("--verbose", action="store_true")
    audit(**vars(ap.parse_args()))
