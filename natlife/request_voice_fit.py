"""Learn constrained character distributions from social response demonstrations."""

import json
from itertools import product
from pathlib import Path

import torch
from torch.nn import functional as F

from .concept_train import ROOT
from .continual import digest
from .request_voice import KINDS, NAME, ROLES, SLOTS, VARIANTS, Words

TEXT = {
    "answer": ["算出来是V。", "答案是V。", "结果是V。"],
    "tease": [
        "哼，E 这道K，我偏想先留给你。",
        "E，考我K呀？我先卖个关子。",
        "这道K是 E 吧？这回我想偷个懒。",
    ],
    "decline": [
        "E 这道K，我这会儿不想算。",
        "听懂啦，你在问 E 这道K。我这回想跳过。",
        "哼，E 这道K，这回不给你算。",
    ],
    "describe": ["你是想让我做K，算式是 E。", "我听到的是 E，你要问这道K。", "你问的是K，题目是 E。"],
    "why": [
        "我听懂了，E 是K。刚才我想逗你一下，就没往下算。",
        "我知道你问的是 E 这道K。刚才只是想和你开个小玩笑。",
        "你问的是 E 这道K。刚才我想偷个懒，先没动手。",
    ],
    "ack": ["好，E 是K，先不算结果。", "明白，是 E 这道K。答案先留着。", "听懂了，E 这道K先不算。"],
    "offer": [
        "愿意呀。E 这道K，我可以试试。",
        "我愿意试一下，题目是 E 这道K吧？",
        "愿意。你想让我试试 E 这道K。",
    ],
    "cancel": ["好，这道题先放下。", "行，那就跳过这题。", "嗯，先不算了。"],
    "clarify": [
        "我还没把算式看完整。可以把要算的部分单独写一遍吗？",
        "我没读准这道题。能再写一下完整算式吗？",
        "题里有一部分我没弄清楚。可以再写一遍吗？",
    ],
    "zero": ["这里的除数是零，没法这样除。", "这一步不能除以零。", "除数为零，没有定义。"],
    "missing": [
        "要接着哪个数算？我没找到之前的结果。",
        "上一步用哪个数？我还不确定。",
        "我还缺一个起始值。想从哪个数接着算？",
    ],
    "unverified": [
        "我读到了算式，但结果没能核实。",
        "这题我没能算准。",
        "算式我读到了，结果还没核对好。",
    ],
    "omitted": [
        "你刚才让我先不报结果，我就把题目留着了。",
        "刚才是先确认题意，答案还没算。",
        "我刚才只核对了题目，没算出结果。",
    ],
    "not_requested": [
        "你刚才问的是我愿不愿意，我还没开始算。",
        "我以为你是先问我的意愿，所以还没动手。",
        "刚才我先回应了你问我愿不愿意算的那句话。",
    ],
    "bad": [
        "这道题里有我还不会处理的写法。我先不猜结果。",
        "这里的算式我没能完整读懂。",
        "题里的符号我没有全看懂，暂时算不准。",
    ],
    "play": ["好呀，那我就调皮一点。", "嘿，那我可要偶尔耍个小赖了。", "行，那我就放松一点啦。"],
    "serious": ["嗯，我认真听。", "好，我先不闹了。", "好，我们认真来。"],
    "free": ["嗯，我会自己拿主意。", "好呀，我也想自己选一次。", "好，那我看情况决定。"],
    "unresolved": [
        "上一步还没算，得先有个结果才能接着算。",
        "刚才只是听懂了题目，还没有结果。",
        "上个问题我没实际计算，还不能从那个结果继续。",
    ],
    "no_operand": [
        "我还不确定是哪道题。",
        "我没想起来你指的题，能再给一点线索吗？",
        "你问的是哪次计算呢？",
    ],
}
MORE = {
    "cat": {
        "answer": ["喵，算出来是V。", "是V喵。", "V，喵～"],
        "tease": [
            "喵，E 这道K，先让我的爪子歇歇。",
            "哼，E 这道K，才不给你算呢，喵。",
            "（藏起爪子）E 是K嘛，先不算，喵！",
        ],
        "decline": [
            "哼，E 这道K就不给你算，喵。",
            "喵，E 是K呀。今天猫爪想偷懒。",
            "（甩甩尾巴）听懂啦，E 这道K我先不算。",
        ],
        "describe": ["喵，你问的是 E 这道K。", "你想让我算 E，是K呀，喵。", "我听出来了，E 是K，喵～"],
        "why": [
            "喵，我想逗逗你呀。我听得懂，E 是K。",
            "刚才想耍个小赖嘛。我知道你问的是 E 这道K，喵。",
            "（动动耳朵）E 是K呀，刚才只是想偷会儿懒。",
        ],
        "play": ["那我可就要调皮了，喵。", "喵～这可是你说的。", "（尾巴翘起来）好呀，喵。"],
        "serious": ["喵，我认真听着呢。", "好，我把爪子收起来，认真听。", "不闹啦，喵。"],
    },
    "knight": {"answer": ["阁下，答案是V。", "我算过了，是V。", "算得V，阁下。"]},
    "villain": {
        "answer": ["这点把戏？答案是V。", "V。下次来点有意思的。", "哼，结果是V。"],
        "decline": [
            "哼，E 这道K，我可没答应替你算。",
            "E，区区K。今天我没兴趣。",
            "拿 E 这道K考我？免了。",
        ],
        "tease": [
            "E 这道K？我偏要你自己先试。",
            "哼，E 这道K，先欠着吧。",
            "E，原来是K。想听答案？先等一等。",
        ],
    },
}


def run():
    torch.manual_seed(385649)
    torch.set_num_threads(2)
    dst = ROOT / "adapters" / (NAME + ".pt")
    report = ROOT / "results" / ("train_" + NAME + ".json")
    if dst.exists() or report.exists():
        raise FileExistsError(dst)
    keys = list(product(range(len(ROLES)), range(len(SLOTS)), range(VARIANTS)))
    rows = [MORE.get(ROLES[i], {}).get(list(SLOTS)[j], TEXT[list(SLOTS)[j]])[k] for i, j, k in keys]
    names = ["加法", "减法", "乘法", "除法", "乘方", "混合运算"]
    alphabet = chr(0) + "".join(sorted(set("".join(rows + names))))
    width = max(map(len, rows)) + 1
    tensor = lambda lines, n: torch.tensor(
        [[alphabet.index(c) for c in s.ljust(n, chr(0))] for s in lines]
    )
    t = tensor(rows, width)
    y = tensor(names, 4)
    m = Words(alphabet, width)
    opt = torch.optim.AdamW(m.parameters(), lr=0.008)
    x = torch.tensor(keys)
    streak = 0
    for i in range(1, 1801):
        p, q = m(x, torch.arange(len(names)))
        loss = F.cross_entropy(p.transpose(1, 2), t) + 0.3 * F.cross_entropy(q.transpose(1, 2), y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        same = int((p.argmax(-1) == t).all(1).sum())
        streak = streak + 1 if same == len(t) and q.argmax(-1).eq(y).all() else 0
        if i % 100 == 0:
            print(i, same, len(t), flush=True)
        if streak >= 40:
            break
    else:
        raise RuntimeError("voice did not converge")
    m.eval().cache()
    with dst.open("xb") as f:
        torch.save(
            dict(model=m.state_dict(), schema=(ROLES, SLOTS, KINDS), alphabet=alphabet, width=width), f
        )
    report.write_text(
        json.dumps(
            dict(
                steps=i,
                seed=385649,
                training=len(rows),
                same=same,
                distinct=len(set(rows)),
                params=sum(p.numel() for p in m.parameters()),
                sha256=digest(dst),
                source=digest(Path(__file__)),
                model=digest(ROOT / "request_voice.py"),
            ),
            indent=2,
        )
        + "\n",
        encoding="utf8",
    )


if __name__ == "__main__":
    run()
