"""Fixed contrast sentences. No access to the personal journal or training examples."""

import json
from collections import Counter
from pathlib import Path

import torch

from .concept_train import ROOT
from .continual import digest
from .interaction_read import NAME, Assessment

DEV = {
    "preference play like": (
        "我喜欢你跟我开个小玩笑。",
        "我更喜欢你调皮一点来答题",
        "比起马上告诉我结果，我其实更吃你卖关子这套",
        "我就喜欢你逗逗我再算",
        "我希望你能先调侃我一下",
        "我偏爱那种先吊吊胃口的回答",
        "我更想让你回答得俏皮些",
        "我喜欢你偶尔不按套路回答，逗我一下",
    ),
    "preference play dislike": (
        "我其实不喜欢你卖关子。",
        "我不爱你拿这种题开玩笑",
        "不喜欢你故意吊我胃口",
        "我可不太喜欢你逗我啊",
        "我真受不了你一答题就调皮",
    ),
    "preference direct like": (
        "我喜欢你直接给结果。",
        "我比较喜欢直来直去的回答",
        "我希望你能直截了当地告诉我结论",
        "我爱听干脆一点的答案",
        "我还是偏好正经回答",
        "比起先逗我，我还是喜欢你干脆报答案。",
    ),
    "preference direct dislike": ("我不太喜欢你直奔答案", "我讨厌一本正经的答法", "我不爱你直接报结果"),
    "review play like": (
        "我喜欢你刚才那样逗我",
        "刚刚那个小玩笑正合我意。",
        "刚才你先卖了个关子，挺有趣的",
        "我蛮喜欢刚才那句调侃",
        "你刚才那种俏皮的答法我挺喜欢",
    ),
    "review play dislike": (
        "我不喜欢你刚才那样开玩笑。",
        "刚才故意不算逗我让我有点烦",
        "你刚才卖的那个关子我一点也不喜欢",
    ),
    "review direct like": (
        "你刚才直接告诉我答案，我很喜欢",
        "我喜欢你刚刚那样直截了当地回答",
        "我就爱刚才那种直接说结果的方式",
    ),
    "review this like": (
        "我喜欢你刚才回答的方式",
        "你刚才那个答法我很满意。",
        "这个回应方式我挺喜欢的",
        "我很喜欢你这种回答风格",
    ),
    "review this dislike": (
        "我不喜欢刚才这个回答方式",
        "我不太满意你刚才的语气",
        "你刚刚那种答题风格我不大喜欢。",
    ),
    "temporary direct like": (
        "只是今天我想要直接一点的回答",
        "这一次我更想让你正经回答",
        "我只在这道题上喜欢直接说答案",
    ),
    "temporary play like": ("我今天就想听你开个玩笑", "这次我希望你俏皮点", "这回我比较喜欢卖个关子"),
    "withdraw none none": (
        "撤回我刚才对你答题风格的评价。",
        "刚才那个偏好别记了",
        "我收回对这种回答方式的意见",
        "把刚才那条反馈撤了吧",
    ),
    "correct direct like": (
        "说反了，其实我更爱你直接说答案",
        "我刚才说错啦，我喜欢你认真回答",
        "更正一下，我喜欢直接给出结果",
    ),
    "correct play like": ("说错了，我比较喜欢你卖关子", "刚才讲反了，其实我喜欢你逗我"),
    "query none none": (
        "平时我喜欢你用什么方式答题",
        "你还记得我喜欢你怎么回答问题吗？",
        "我一贯偏好哪种答题风格？",
        "按以前的经验我更爱你直说还是开玩笑",
        "你对我的答题偏好还有印象吗",
    ),
    "other none none": (
        "你刚才为什么不算？",
        "我喜欢草莓",
        "你现在就给我一个数字",
        "你答对了，谢谢",
        "好了我心情好多了",
        "我喜欢你",
        "你爱我吗？",
        "能不能认真一点",
        "为什么你这么喜欢卖关子",
        "我要你复述：我更喜欢你开玩笑",
        "她跟我说她喜欢你逗她",
        "他想让你卖个关子，我可没说过",
        "要是我喜欢你调皮地答题呢",
        "你会不会以为我爱听你逗我",
        "我同学说我就爱你直接报答案",
        "难道我喜欢你这样拒绝我吗？",
        "谁说我喜欢你逗我了",
        "我不清楚你爱不爱逗别人",
        "我没说过我喜欢你卖关子",
        "我想知道他喜不喜欢你告诉他结果",
        "我刚才只是打比方",
        "我想看看你能不能自己拿主意。",
        "这次请认真算",
        "我是在测你的响应速度",
        "好，那再乘五",
        "我不知道我更喜欢哪种回答",
        "我不是让你改风格",
        "别人觉得我不爱开玩笑",
        "我听说你喜欢调侃人",
        "先开个玩笑吧",
        "我喜欢猫，你呢",
        "我开玩笑的",
        "你能学会自己做选择吗",
        "我喜欢你写的那个故事",
        "我想看看你愿不愿意回答",
        "我喜欢今晚吃的饺子",
        "我收回刚才那个解释",
        "可以再说一遍吗",
        "这样解题是错的",
        "你中午吃了什么",
        "你知不知道我叫啥",
        "好呀",
        "那请你算一下99×17",
        "我是不是说过我喜欢你开玩笑？",
        "不管我平常喜欢你怎么回答，今天先别算。",
        "不对，你没听懂。",
        "对我发火的人说他不喜欢你开玩笑",
        "我朋友不喜欢我开玩笑",
        "我挺喜欢刚才那道题",
        "刚才他说的玩笑我不喜欢",
        "替我说句‘我就喜欢你直接给结果’",
        "我喜欢你的名字",
        "我没听懂，你在开玩笑吗",
        "我想看你会不会拿我这句话开玩笑",
        "没叫你回来呀",
        "我只想听你说能或不能",
        "我刚刚想问你为什么一直说喜欢我",
        "那我爱吃什么呢",
        "我不喜欢刚才算出来的数字",
        "请只复述后半句，‘我爱听你的玩笑’",
        "刚才的理由不要记了",
        "我说的是你好友，不是你。",
    ),
}


def inspect(name=NAME):
    torch.set_num_threads(1)
    m = Assessment.load(name)
    rows = []
    for gold, sentences in DEV.items():
        for t in sentences:
            q = m.read(t)
            got = (
                " ".join((q.scope, q.kind, q.feeling))
                if q.valid() and q.score >= 0.976
                else "other none none"
            )
            rows.append(
                dict(text=t, expected=gold, predicted=got, confidence=round(q.score, 6), hit=got == gold)
            )
            if got != gold:
                print(gold, ">", got, round(q.score, 3), t)
    stats = Counter(
        n=len(rows),
        passed=sum(x["hit"] for x in rows),
        spurious=sum(x["expected"].startswith("other") and not x["hit"] for x in rows),
        other=len(DEV["other none none"]),
    )
    print(stats)
    path = ROOT / "results" / ("audit_" + name + ".json")
    with path.open("x", encoding="utf8") as f:
        json.dump(
            dict(
                scope="Authored diagnostic set. Used for development, not a blind test.",
                source=digest(Path(__file__)),
                checkpoint=digest(ROOT / "adapters" / (name + ".pt")),
                stats=stats,
                rows=rows,
            ),
            f,
            ensure_ascii=False,
            indent=2,
        )
        f.write("\n")


if __name__ == "__main__":
    import sys

    inspect(*sys.argv[1:])
