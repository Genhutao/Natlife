"""Scenarios written separately from the generator; no items are training inputs."""

import argparse
import json
from pathlib import Path

import torch

from .concept_train import ROOT
from .continual import digest
from .purpose import Purpose
from .purpose_fit import course

PROBES = """
task state meaning 我是想看你是不是真能读懂我说的话
asking state choice 只想弄明白你会不会有自己的主意。
guess state attention 我就看看你有没有认真看我写的
asking state memory 我想了解你会不会把前面那茬忘掉
task state playful 其实我纯粹是想逗你一下
asking state precision 看看你能不能把原文一字不差地念一遍
guess state speed 说白了，我想看你反应有多快！
asking state response 想看看面对这种问题你会怎么接招
asking state trial 我当时在做个实验啦
affirmed deny -speed 我可没说想测你的速度
guess deny -choice 跟你愿不愿意没关系
asking deny -meaning 我没想检查你是不是理解了
asking deny -precision 我压根不关心算没算对
task deny -response 我真不是为了看你会说什么
task deny -memory 不是在测你的记性啦。
guess replace meaning-speed 不是比谁速度快，我想知道你能理解题意吗
guess replace choice-precision 我看重的不是答案对不对，是你会不会自己选。
task replace attention-memory 我没有在测记忆，只是看你有没有在听
task replace playful-trial 哪有什么测试啊，我就是想捉弄你。
asking replace memory-speed 重点不是你回得多快，而是还记不记得前面的话。
task suppose response 如果仅仅是想知道你会怎么回应呢？
task suppose playful 我要只是想跟你闹着玩儿呢
guess suppose choice 比方说我为了看你愿不愿意，那会怎样？
asking suppose memory 假设我的意图是看看你有没有印象
asking suppose precision 也许我是来考你能不能听话的呢
affirmed attribute speed 我同事说他只想试试你算得快不快
asking attribute response 朋友觉得我可能想瞧你怎么接话
guess attribute meaning 我弟弟说他想测一测你听不听得懂
task other none 她测试了软件的响应速度。
task other none 我先跟你讲件别的事
asking other none 我自己算得太慢了
task other none 能帮我背几个单词吗
task other none 他觉得今天天气挺好的
guess other none 你看见我的照片了吗
task other none 我只想一个人坐坐
task other none 我想知道我朋友什么时候才会回消息
asking other none 你记得我昨天跟谁去买书吗
task other none 我爱吃什么
empty other none 你怎么这么喜欢说教啊
task ask none 你不想问问我干嘛出这种题？
task ask none 你真的一点也不好奇我的本意吗
excluded ask none 那你现在还有什么想问的吗
task guess none 你能不能猜到我想考的是啥
task guess none 猜猜我干吗这么说呀
task guess none 你不妨猜一下我刚才为什么问这个问题
affirmed recall none 想起来我当初为啥叫你做这件事了吗
excluded recall none 那我当时到底想干啥呀
possible recall none 所以我这么说的用意你搞明白了没
excluded exclude none 你还记得我否认过哪种解释吗
affirmed exclude none 你说说我之前排除了什么
possible confirm none 对，就是你刚才提到的那个理由
guess confirm none 猜得没错呀
affirmed withdraw none 那句话不作数了，我收回
task check meaning 你是不是以为我在测你的理解能力啊
task check speed 难道你觉得我在考反应快慢吗
empty speak none 喂你可以讲话不
task speak none 你是能跟我聊天的吗
empty speak none 会说人话吗
empty read none 我发的这些文字你能看懂不
task read none 你可以明白我的意思吗
empty other none 你可以听到客厅有人说话吗
empty other none 我会说中文，你会画画吗
empty other none 能朗读这段内容吗
empty other none 你理解相对论吗
empty other none 跟我说一句晚安
empty other none 有什么话要对我讲？
task other none 他知道你怎么思考的吗
task other none 你为什么这么回答？
task other none 再把上面的念一次
task other none 能给上一道题的得数吗
task other none 我跟小夏吃的是什么呀
task other none 复读一下：我想知道你会不会做
task other none 先不聊这个了吧
asking other none 昨天我的面试反应不快
"""


def examples():
    for line in PROBES.strip().splitlines():
        phase, act, pair, s = line.split(maxsplit=3)
        pos, _, neg = pair.partition("-")
        yield s, phase, (act, pos or "none", neg or "none")


def run(name):
    torch.set_num_threads(1)
    out = ROOT / "results" / ("audit_" + name + ".json")
    if out.exists():
        raise FileExistsError(out)
    m = Purpose.load(name)
    reports = json.loads((ROOT / "results" / ("train_" + name + ".json")).read_text(encoding="utf8"))
    if name == "n1_purpose_subject":
        from .purpose_subject_fit import dataset

        trained = {s for table, _ in dataset(reports["seed"]) for s, phase in table}
    elif name == "n1_purpose_joint":
        from .purpose_joint_fit import combined

        base, more, _, _ = combined(reports["seed"])
        trained = {s for table in (base, more) for s, phase in table}
    else:
        trained = {x[0] for x in course(reports["seed"])}
    rows = []
    for s, phase, expected in examples():
        v = m.read(s, phase)
        actual = (v.act, v.motive, v.negative) if v.valid else ("other", "none", "none")
        rows.append(
            dict(
                input=s,
                phase=phase,
                target=expected,
                output=actual,
                confidence=round(v.score, 5),
                match=actual == expected,
                overlap=s in trained,
            )
        )
        if actual != expected:
            print(s, expected, actual, round(v.score, 3), flush=True)
    clean = [q for q in rows if not q["overlap"]]
    info = dict(
        source=digest(Path(__file__)),
        checkpoint=digest(ROOT / "adapters" / (name + ".pt")),
        probes=len(rows),
        hits=sum(q["match"] for q in rows),
        unseen=len(clean),
        exact=sum(q["match"] for q in clean),
        false_claim=sum(q["output"][0] in ("state", "replace") and not q["match"] for q in clean),
        rows=rows,
    )
    with out.open("x", encoding="utf8") as h:
        h.write(json.dumps(info, ensure_ascii=False, indent=2) + "\n")
    print({k: v for k, v in info.items() if k != "rows"})


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--name", default="n1_purpose")
    run(**vars(cli.parse_args()))
