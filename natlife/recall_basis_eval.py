"""Check request transfer on reviewed examples, outside the fitting process.

The development rows diagnose known failures. Transfer rows use additional
wording and minimal contrasts. Exact normalized overlaps with either synthetic
stage are reported separately and removed from the clean counts. This measures
only a speech act. Full memory and delivery are tested independently.
"""

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import unicodedata

import torch

from .citation import Citation
from .concept_train import ROOT
from .continual import digest
from .recall_basis_fit import batches as original, record
from .recall_basis_transfer import batches as transfer
from .timeline import batch_text

DEV = {
    "pattern": (1, "你依据什么判断这是我的习惯？|怎么知道这就是我的习惯？|怎么知道我会常吃这个？|你怎么知道我平时吃什么的|你凭啥说这是习惯？|哪几件事能证明这是个习惯？"),
    "reason": (1, "你是怎么想起来的？|怎么把它们关联上的|你怎么记得这回事？|你为什么这么确定呢？"),
    "other": (0, "你还记得我平时吃什么吗|怎么还没想起来呢？|我可以知道吗|为什么还没拿到手|你刚刚问的哪件事？|哪一次来着？|怎么又记错了|为什么你觉得我会喜欢？"),
}

TRANSFER = {
    "habit": (1, "你讲这是我的常态，是拿哪几次作比较的？|你怎么认准了我老点同样的菜？|有哪几回能给你这番判断作证？|为啥说我习惯往那头跑？|凭哪几回就认定我总往那儿去呀？|你说我常这么干，有什么实据？|你拿我哪几次经历归纳出的这个规律？|从前哪些事让你看出我好这口？|我平日里爱吃什么，你打哪知道的？|你怎么发现这一点算是我的喜好？|你是根据哪几段回忆才说我有这偏好的？|我总这样，是从哪儿看出来的？"),
    "episode": (1, "是什么细节帮你把这个答案找回来的呢？|那天的事你靠啥给串起来的？|你怎么还记得那顿下午茶？|上句话用的是我以前给的哪些提示？|什么线索帮你想到了那个人？|你从我说的哪句话里知道这事的？|你靠什么认出来是那一回？|刚刚你用哪两件事对上的？|刚才那个说法有啥凭据吗？|能讲讲你怎么找回那段经历的吗？|那回的细节你是依据什么想起来的？|你凭哪点断定是在那里？"),
    "scope": (0, "把‘你凭啥说我总爱吃辣’这一句照念给我听。|不用解释为什么把这当成了习惯。|小芸也在追问你怎么想起来的。|“这能算是习惯吗”怎么改成反问？|刚才是他问你为啥记得，我没问。|你别再说哪一次能证明了。|‘你咋还能想起这事’是我的台词。|先不要跟我解释你是怎么知道的。|为什么这么确定，这句话重复两次。|翻成日语，‘有什么证据表明我总这么做’。|别讲依据，报个菜名就好。|他还说过‘你怎么记得这么牢’。"),
    "new_request": (0, "能猜猜我平常会往哪家跑吗？|你还想得起我最常吃的那样东西不？|上个月我和谁一直在这家吃？|我爱吃甜口的还是咸口的？|你说我有啥小习惯？|哪天我们去尝一下好不好？|那你知道我还经常和谁一块吗？|怎么才能戒掉这个老毛病？|你觉得我经常这么做合适吗？|平时我会选什么来着？|除了这点你还发现了什么习惯？|你记得我经常去哪条街吗？"),
    "interaction": (0, "方才你向我打听什么来着？|问我的是哪件事，能再问一次吗？|为什么到家了我还收不到货啊？|怎么到现在手上还没东西？|你刚刚那句话想问谁呀？|你说的是哪句话？|怎么还是没给我送过来？|为什么你又说了一遍？|你刚才想问我的到底是什么？|怎么到最后也没买着？|照着上一条把问题念给我听。|怎么老把那两个人记混？"),
}


def norm(text):
    return "".join(c for c in unicodedata.normalize("NFKC", text).casefold() if c.isalnum())


def replay(rows, name, factory):
    report = json.loads((ROOT / "results" / f"train_{name}.json").read_text("utf8"))
    if any(digest(ROOT / p) != h for p, h in report["sources"].items()):
        raise ValueError(f"changed source {name}")
    if digest(ROOT / "adapters" / report["checkpoint"]) != report["sha256"]:
        raise ValueError(f"changed weights {name}")
    seq, h, overlap = factory(report["seed"]), sha256(), set()
    for _ in range(report["steps"]):
        batch = next(seq)
        record(h, batch)
        overlap.update(set(norm(x) for x, _ in batch) & rows)
    if h.hexdigest() != report["row_sha256"]:
        raise ValueError(f"changed rows {name}")
    return dict(rows=report["batch"] * report["steps"], sha256=report["sha256"],
                row_sha256=h.hexdigest(), exact=sorted(overlap))


@torch.inference_mode()
def run(tag):
    if not tag.isalnum():
        raise ValueError("invalid run name")
    path = ROOT / "results" / f"recall_basis_{tag}.json"
    if path.exists():
        raise FileExistsError(path)
    rows = [(group, name, y, text) for group, cases in (("reviewed", DEV), ("transfer", TRANSFER))
            for name, (y, lines) in cases.items() for text in lines.split("|")]
    keys = {norm(t) for _, _, _, t in rows}
    if len(keys) != len(rows):
        raise ValueError("duplicate")
    names = ("n1_recall_basis_a", "n1_recall_basis_b")
    audits = {k: replay(keys, k, fn) for k, fn in zip(names, (original, transfer), strict=True)}
    overlap = set().union(*(x["exact"] for x in audits.values()))
    x = batch_text([t for _, _, _, t in rows])[0]
    results = {}
    for name in names:
        preds = Citation.load(name).cue(x).sigmoid().tolist()
        stats = {}
        errors = []
        for (group, kind, y, text), p in zip(rows, preds, strict=True):
            if norm(text) in overlap:
                continue
            good = (p >= 0.94) == y
            for key in (group, group + "." + kind):
                row = stats.setdefault(key, Counter())
                row["count"] += 1
                row["correct"] += int(good)
                row["false_accept"] += int(not good and not y)
                row["miss"] += int(not good and y)
            if not good:
                errors.append(dict(group=group, kind=kind, expected=y, text=text, score=round(p, 6)))
        results[name] = dict(clean=stats, errors=errors)
        print(name, stats["reviewed"], stats["transfer"], errors, flush=True)
    report = dict(threshold=0.94, source=digest(Path(__file__)), audit=audits, clean=len(keys - overlap),
                  scope="Request identification only. Reviewed examples informed the new data design. "
                        "Transfer is a developer-written diagnostic, not a blind outside benchmark.",
                  results=results)
    with path.open("x", encoding="utf8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
        f.write("\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("tag")
    torch.set_num_threads(1)
    run(**vars(parser.parse_args()))
