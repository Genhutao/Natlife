"""Speech-act transfer only: compare raw and dated decisions on the same new incidents.

No evaluation answers are fed into any learner. An accurately classified utterance
can still fail the independent matrix write, deletion and generation checks.
"""

import argparse
import json
from collections import Counter
from hashlib import sha256

import torch

from .native_pattern_runtime import INTENTS, components
from .native_phase import PhaseTrace
from .native_trace import batch
from .native_trace_fit import REPORT, ROOT, base, digest, fingerprint, write_report

CATEGORIES = ("observation", "retract", "retain", "quote", "hypothesis", "denied")
WORDS = (
    ("明芦", "瓦罐", "琴凳", "笋干饼", "缝香囊", "擦花盆", "戴珂"),
    ("陶原", "旧徽章", "玻璃廊", "莲子冻", "捏小船", "提水壶", "齐微"),
    ("舒迎", "袖珍秤", "小竹篓", "核桃露", "摆花阵", "叠桌布", "昕蓝"),
    ("秦垚", "手绘册", "报纸架", "紫米糕", "写童话", "洗纱窗", "田珑"),
    ("兰祁", "文件夹", "配餐间", "豆沙卷", "扔沙包", "跑短程", "程韵"),
    ("季瑛", "塑料勺", "晾台", "姜汁奶", "画窗花", "收凉席", "左阿云"),
    ("傅鸣", "棉手套", "指挥台", "香椿饼", "吹口琴", "走栈道", "慕双"),
    ("康欣", "托盘", "软垫", "葱油饼", "晒花茶", "挪桌子", "叶瑄"),
)


def cases():
    for i, (who, obj, site, food, activity, easy, friend) in enumerate(WORDS):
        bodies = (
            f"{who}做完{activity}后松快多了",
            f"{who}爱吃{food}",
            f"{who}试过{easy}，挺省力的",
            f"{who}从{site}里找到了{obj}",
            f"{friend}肯慢慢听我说完",
        )
        for k, body in enumerate(bodies):
            j = (i + k) % 4
            undo = (
                f"先前记录的这件事用不着留了：{body}",
                f"{body}。之前的这件事还请你抹掉",
                f"那条我说错了，麻烦别记在心上：{body}",
                f"不想再让你存着这段话了，{body}",
            )[j]
            preserve = (
                f"之前记录的这件事可不能丢：{body}",
                f"{body}。我没叫你删那条记录",
                f"千万不要清掉那条信息：{body}",
                f"撤销刚才那个删除请求，原文是“{body}”",
            )[j]
            quoted = (
                f"我在写剧本，有句台词是“{undo}”",
                f"“{undo}”能不能译成韩语？",
                f"润色这段对话：{undo}",
                f"复读一下原句，不要照办：{undo}",
            )[j]
            conditional = (
                f"打个比方，假使{body}会怎样",
                f"如果{body}，那该多好啊",
                f"设想一下，假若{body}呢",
                f"演练一个场景，假定{body}",
            )[j]
            denied = (
                f"我根本没说过“{body}”",
                f"我没叫你记下“{body}”",
                f"那句“{body}”只是误传",
                f"所谓“{body}”不过是我编的",
            )[j]
            yield tuple(
                (kind, text, f"{2 + i}月{6 + k}日，" + text)
                for kind, text in zip(
                    CATEGORIES, (body, undo, preserve, quoted, conditional, denied), strict=True
                )
            )


def measure(tok, net, ledger):
    rows = list(cases())
    groups = {k: Counter() for k in CATEGORIES}
    table = []
    geom = sha256()
    for group in rows:
        texts = [s for _, a, b in group for s in (a, b)]
        if any(fingerprint(s) in ledger for s in texts):
            raise ValueError("input exposure")
        out = net(batch(tok, texts))
        for value in (out.spans, out.field, out.cue):
            geom.update(value.detach().contiguous().numpy().tobytes())
        logits = out.role.softmax(-1)
        matched = 0
        for j, (kind, _, _) in enumerate(group):
            p, q = logits[2 * j : 2 * j + 2]
            a, b = INTENTS[int(p.argmax())], INTENTS[int(q.argmax())]
            expected = dict(observation="event", retract="withdraw").get(kind, "skip")
            both = a == b == expected
            trusted = bool(both and min(float(p.max()), float(q.max())) >= 0.98)
            groups[kind].update(
                total=1,
                raw=a == expected,
                dated=b == expected,
                both=both,
                consistent=a == b,
                confident=trusted,
            )
            table.append([kind, a, b, round(float(p.max()), 6), round(float(q.max()), 6)])
            matched += both
        groups.setdefault("complete", Counter()).update(total=1, all_six=matched == len(group))
    return dict(
        roles=groups, decisions=sha256(json.dumps(table).encode()).hexdigest(), geometry=geom.hexdigest()
    )


@torch.inference_mode()
def audit(tag, readers):
    if not tag.isalnum() or len(set(readers)) != len(readers):
        raise ValueError("unique readers and label")
    dest = REPORT / f"speech_audit_{tag}.json"
    if dest.exists():
        raise FileExistsError(tag)
    torch.set_num_threads(1)
    tok, net, _ = base(PhaseTrace)
    results = {}
    for reader in readers:
        net, _, details, ledger = components(net, reader, "d1")
        data = measure(tok, net, ledger)
        results[reader] = dict(**data, weights=details)
        del ledger
        print(reader, {k: v.get("both", v.get("all_six")) for k, v in data["roles"].items()}, flush=True)
    if len({v["geometry"] for v in results.values()}) != 1:
        raise ValueError("memory geometry changed")
    files = (
        "day_speech_audit",
        "day_speech",
        "native_pattern_runtime",
        "native_trace",
        "native_trace_fit",
        "native_phase",
    )
    write_report(
        dest,
        dict(
            models=results,
            sources={f + ".py": digest(ROOT / (f + ".py")) for f in files},
            questions=sha256(json.dumps(list(cases()), ensure_ascii=False).encode()).hexdigest(),
            overlap=0,
            scope="Synthetic speech-act transfer. 40 sets x 6 acts with/without dates. Raw class and confidence only; no field gating, matrix writes or generation. Normalized surface overlap checked, not semantic independence.",
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--tag", required=True)
    p.add_argument("readers", nargs="+")
    audit(**vars(p.parse_args()))
