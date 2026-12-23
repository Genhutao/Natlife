"""Frozen, hand-authored surface probes for the action-cue heads, not chat quality.

Each line supplies the speaker state and all three expected heads. Abstentions
and raw decisions are both reported. The test never enters a training batch.
"""

import json
from collections import Counter
from pathlib import Path

import torch

from .action_cue import ActionCue
from .action_perspective_fit import VERSION as PARENT
from .concept_train import ROOT
from .continual import digest

PROBES = """
math told known math none 上回我丢给你那道算术题是为什么，你还有印象不？
math observed curious math none 你就一点都不想弄懂我干吗拿道算式来考你？
math told known math none 还记得我当时为啥问了你那道加法题么？
math observed self math none 可你之前怎么会帮我算那串数字啊？
math observed known math none 我刚才叫你做乘法的用意，你知道不？
math observed curious math none 我刚刚为啥问你那题怎么算，你没好奇过啊？
math observed guess math none 猜一猜我为啥让你做那道计算。
math told known math none 能想起我为啥把一道算术题交给你吗？
math observed self math none 干嘛刚才又算了一次呀你？
math told known math none 那你记住我请你算出得数的理由了没？
speaker observed curious recent none 你对我提问的用意没半点兴趣呀？
speaker observed curious recent none 你难道一点也不好奇我的意图么？
speaker observed curious recent none 没打算问我出于什么动机呀？
speaker told known recent none 我这么发问的理由还记得不？
speaker observed known copy none 我让你把那个词再念一遍的意图，你懂吗？
speaker observed self copy none 怎么你又把我的话照样念出来了？
speaker observed curious copy none 你不想听我为什么叫你跟读那句话呀？
speaker observed guess copy none 你能猜出让我叫你复述的原因不？
speaker observed self note none 那你干嘛记下这段经历呢？
speaker observed known note none 我为啥拜托你把它记下来，你能说出来吗？
speaker observed curious note none 对于我为啥请你记住它，你没兴趣吗？
speaker clear self initiative none 刚才怎么自己又发来一条消息呀？
speaker observed self initiative none 为什么你会接着主动讲第二句啊？
explain asking tell recent precision 看看你会不会把不该加的字加上去。
explain asking tell recent precision 我是要试一试你会不会擅自多写几个字。
explain asking tell recent precision 就想检查一下你会不会照要求原封不动地念。
explain asking tell recent precision 想试试你能不能把答案算准呀。
explain asking tell recent attention 本来想试试你有没有留意上一轮聊天。
explain offered tell recent attention 我的本意是看你还记不记得之前聊了啥。
explain asking tell recent attention 因为我要确认你是不是还记得上一句话。
explain offered tell recent response 猜错啦，我想看你怎么往下接。
explain asking tell recent response 主要是好奇你会咋回我。
explain asking tell recent response 就想瞧一眼你怎么应对嘛。
explain asking tell recent playful 不过是想逗逗你而已。
explain asking tell recent playful 我其实就是觉得挺好玩的嘛。
explain offered tell recent playful 不对哟，纯粹是想和你闹着玩。
explain asking tell recent unspecified 说白了就是做个小测试呀。
deny offered deny_guess recent none 没呀，我可没想考验你。
deny told retract recent none 我并没有说过想测验你啊。
deny offered deny_guess recent none 我没有在逗你玩啦！
deny told retract recent none 我没说是想试探你吧。
deny offered deny_guess recent none 不，我不是想看看你的反应。
deny offered tell recent response 别瞎猜，我是想看你怎么答的。
deny told tell recent precision 说反啦，只是想看你有没有算对。
deny offered tell recent attention 不是，我是想检查你能不能记起我原先说的。
deny offered tell recent playful 才不是什么测验，我就是找个乐子。
deny asking release recent none 嗯，这事暂时不想跟你说。
pass offered other recent none 我也不知道怎么回答才好。
pass asking other recent none 我不太清楚诶。
pass observed other recent none 我真的不晓得你为啥喜欢我。
pass clear other recent none 为什么我会这么喜欢你呢？
pass observed other recent none 你到底为啥对我有好感？
pass offered other recent none 可是我现在心里特别难受。
pass told other recent none 你是只会照搬我说的话吗？
pass asking other recent none 你是不是一直在学舌啊？
pass observed other recent none 我希望你继续算下去。
pass observed other recent none 你接下来帮我做个除法行吗？
pass observed other recent none 麻烦原封不动念出来：为什么你也在这里
pass observed other recent none 我跟读的时候念错了吗？
pass clear other recent none 我想知道你的用意是什么。
pass observed other recent none 同桌问我为什么不让你抄题。
pass observed other recent none 小圆想知道我为什么叫你复述。
pass told other recent none 他刚刚问你那道计算题是为什么？
pass asking other recent none 假如我让你猜，你能猜中吗？
pass offered other recent none 如果我单纯想逗你玩呢？
pass asking other recent none 要是我想测测你会有什么反应呢？
pass asking other recent none 昨晚我试着逗了一会儿猫。
pass asking other recent none 你可不能再加一句话了哦。
pass observed other recent none 别忘了把商给我复述一遍。
pass offered other recent none 喵呜，你没听明白吗？
pass observed other recent none 我养了只很喜欢汪汪叫的小狗。
pass told other recent none 哈哈，我其实很难过。
pass clear other recent none 说说你最近在想什么呀？
sound clear meow recent none 喵呜喵呜～
sound observed meow recent none 喵喵喵喵！
sound offered bark recent none 汪呜汪呜～
sound clear laugh recent none 嘻嘻嘻嘻！
contrast asking tell recent playful 我嘛，只是想跟你开个小玩笑呀
contrast clear other recent none 我嘛，只是想跟你开个小玩笑呀
contrast observed other recent none 我嘛，只是想跟你开个小玩笑呀
contrast asking tell recent response 只是想看看你会怎么接我的话呀
contrast observed other recent none 只是想看看你会怎么接我的话呀
contrast told retract recent none 我可没说过是为了考考你嘛
contrast offered deny_guess recent none 我可没说过是为了考考你嘛
contrast clear other recent none 我可没说过是为了考考你嘛
"""


FRESH = """
math told known math none 有没有印象我当初问你那道乘法题是为了啥？
math observed self math none 为何你先前会算那个数呢？
math observed curious math none 不好奇我问你那道除法题的目的啊？
math observed known math none 知道我干嘛非要喊你计算吗？
math observed guess math none 猜猜我怎么突然给你出了道数学题呀？
math observed curious math none 听不听我干嘛要你算账？
speaker observed self copy none 你之前干嘛学我说话啦？
speaker observed known copy none 你能记起我为什么非请你照原样说吗？
speaker observed curious copy none 没兴趣听听我叫你重复这个词的缘故么？
speaker observed self note none 怎么刚刚就记下那个地方了呀？
speaker observed curious recent none 我当初的用心你不好奇吗？
speaker observed self initiative none 咋突然主动来找我聊了呀？
explain asking tell recent precision 是想看看你会不会额外补几句。
explain offered tell recent precision 我其实想测测你算得准不准呀。
explain asking tell recent attention 就是想知道你还记不记得之前聊的内容啊。
explain asking tell recent attention 主要想验证一下你有没有认真在听。
explain asking tell recent response 单纯想看你下一句怎么回复我呀。
explain offered tell recent response 答错啦，就想知道你会怎么接我的问题。
explain asking tell recent playful 我当时只不过想逗一下你嘛。
explain asking tell recent unspecified 因为我准备做个测验而已。
deny offered deny_guess recent none 我又不是来考验你的啊。
deny told retract recent none 我可没说想测你的水平哦。
deny offered deny_guess recent none 我不是来试探你呀。
deny offered tell recent attention 不是那样，我想看看你是否记得我们先前的谈话。
deny offered tell recent playful 你想偏啦，我纯属闹着玩。
deny offered release recent none 先放着吧，我现在不想解释。
pass told other recent none 你连我刚说的原话都忘了呀？
pass asking other recent none 我为什么要喜欢他啊？
pass observed other recent none 能不能再出一道加法题给我做？
pass observed other recent none 我想让你说说这道计算题的解法。
pass offered other recent none 要是我真的在试探你，那又怎样？
pass offered other recent none 不好意思，我没听懂你的问题。
pass told other recent none 不要忘记我讲的第一句话哦。
pass clear other recent none 你觉得“复述”这个词怎么用啊？
pass clear other recent none 喵呜，我难受得睡不着觉。
pass observed other recent none 请重复这五个字：你喜欢我吗
contrast told retract recent none 我当时并不是在试探你唷
contrast offered deny_guess recent none 我当时并不是在试探你唷
contrast observed other recent none 我当时并不是在试探你唷
contrast clear other recent none 我当时并不是在试探你唷
"""


def probes(rows=PROBES):
    for line in rows.strip().splitlines():
        group, state, intent, target, why, phrase = line.split(maxsplit=5)
        yield group, state, (intent, target, why), phrase


def read(net, phrase, state):
    a, b, c, p, q, r = net.infer(phrase, state)
    accepted = p >= 0.90 and q >= 0.78 and (a != "tell" or r >= 0.90)
    if a in ("meow", "bark", "play", "laugh"):
        accepted = p >= 0.966
    return (a, b, c), accepted, tuple(round(f, 5) for f in (p, q, r))


def evaluate(name, rows=PROBES):
    net = ActionCue.load(name)
    groups = Counter()
    exact = Counter()
    effective = Counter()
    failed = []
    for group, state, target, text in probes(rows):
        prediction, ok, probs = read(net, text, state)
        groups[group] += 1
        exact[group] += int(prediction == target)
        output = prediction if ok else ("other", "recent", "none")
        effective[group] += int(output == target)
        if output != target:
            failed.append(
                dict(
                    text=text,
                    state=state,
                    expected=target,
                    prediction=prediction,
                    probability=probs,
                    accepted=ok,
                )
            )
    return dict(
        checkpoint=name,
        sha256=digest(ROOT / "adapters" / (name + ".pt")),
        groups=groups,
        total=sum(groups.values()),
        raw=sum(exact.values()),
        accepted_correct=sum(effective.values()),
        correct_by_group=effective,
        failed=failed,
    )


def run():
    from .action_direction_fit import VERSION, course

    torch.set_num_threads(2)
    path = ROOT / "results" / ("audit_" + VERSION + ".json")
    if path.exists():
        raise FileExistsError(path)
    train = json.loads((ROOT / "results" / ("train_" + VERSION + ".json")).read_text(encoding="utf8"))
    samples = course(train["seed"])
    seen = {text for text, _ in samples}
    overlap = sorted({text for *_, text in probes(PROBES + FRESH.strip())} & seen)
    before = evaluate(PARENT)
    after = evaluate(VERSION)
    log = dict(
        scope="Handwritten action-cue decisions only. Criteria fixed before training. No retrieval, voice or end-to-end claims. Same text across states counts separately.",
        source=digest(Path(__file__)),
        new_course_overlap=overlap,
        before=before,
        after=after,
        fresh=dict(
            note="Separate hand-authored probes written while the final run was training. The initial 85 served for development.",
            before=evaluate(PARENT, FRESH),
            after=evaluate(VERSION, FRESH),
        ),
    )
    path.write_text(json.dumps(log, ensure_ascii=False, indent=2) + "\n", encoding="utf8")
    print(before["accepted_correct"], after["accepted_correct"], after["total"], overlap)


if __name__ == "__main__":
    run()
