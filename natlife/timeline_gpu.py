"""End-to-end DirectML comparison of N1 encoding, online writes, decay, cueing and recall."""

import argparse
import json
from datetime import date, timedelta
from unittest.mock import patch

import torch

from .concept_train import ROOT
from .continual import digest
from .gpu_check import rotation
from .trace_memory import Timeline, load_timeline

BASE = date(2028, 2, 27)
EVENTS = [
    (0, "今天中午我跟小王一起吃了面条。"),
    (0, "我午饭和小满一起吃了煎饺。"),
    (0, "晚上我准备和小明一起吃西瓜。"),
    (0, "第一次拿奖，我和夜风一起去了科技馆。"),
    (0, "我坐地铁去上班了。"),
    (0, "我心情很开心。"),
    (0, "我跟松子一起读了《西游记》。"),
    (1, "早餐我吃了豆浆。"),
    (1, "晚饭我吃了红烧鱼。"),
    (1, "我心情很难过。"),
]
CASES = [
    (1, "昨天午餐吃的啥？", "煎饺", 2),
    (1, "今天早饭我吃了什么？", "豆浆", 8),
    (1, "昨天我坐什么去的？", "地铁", 5),
    (1, "昨天我是什么心情？", "开心", 6),
    (1, "今天我是什么心情？", "难过", 10),
    (1, "昨天晚上吃了什么？", None, None),
    (1, "昨天我和小王一起吃了什么午餐？", None, None),
    (2, "昨天晚饭吃了什么？", "红烧鱼", 9),
    (24, "24天前我去了哪儿？", "科技馆", 4),
    (24, "24天前我读的哪本书？", None, None),
    (24, "24天前我跟松子一起读的哪本书？", "西游记", 7),
    (24, "24天前午餐我吃了啥？", None, None),
    (24, "24天前中午我跟小满一起吃了什么？", "煎饺", 2),
    (32, "32天前午餐我跟小满一起吃的啥？", None, None),
]


@torch.no_grad()
def evaluate(name):
    import neural.model as neural
    import torch_directml as dml

    torch.set_num_threads(2)
    device = dml.device()
    m = load_timeline(name)

    def replay():
        live = Timeline(m)
        for t, s in EVENTS:
            live.record(s, BASE + timedelta(days=t))
        result = []
        for offset, text, token, source in CASES:
            event = m.event(text)
            words, valid, p, ref, age = m.read(live.state, BASE + timedelta(days=offset), event)
            out = live.predict(event, BASE + timedelta(days=offset))
            result.append(
                (out, [tensor.cpu() for tensor in (event.flags, event.slot, event.age, words, p)])
            )
        return result, live.state.weights.cpu()

    reference, w0 = replay()
    m.to(device)
    cfg = m.encoder.config
    with patch.object(neural, "_apply_rope", rotation(cfg.d_model // cfg.n_heads, device)):
        trial, w1 = replay()
    diff = float((w0 - w1).abs().max())
    report = dict(
        encoder=digest(ROOT / "adapters" / (name + ".pt")),
        retention=digest(ROOT / "adapters" / (getattr(m, "retention_name", "n1_retention") + ".pt")),
        device=dml.device_name(0).strip("\x00"),
        torch=str(torch.__version__),
        weight_error=diff,
        cases=[],
    )
    for (_, text, token, source), (a, x), (b, y) in zip(CASES, reference, trial, strict=True):
        delta = max(float((u - v).abs().max()) for u, v in zip(x, y, strict=True))
        row = dict(
            query=text,
            target=token,
            source=source,
            cpu=a,
            gpu=b,
            error=delta,
            parity=all(a[k] == b[k] for k in ("token", "source", "age")),
            correct=b["token"] == token and b["source"] == source,
        )
        report["cases"].append(row)
        print(row, flush=True)
    report.update(
        passed=diff < 0.01 and all(r["parity"] and r["error"] < 0.01 for r in report["cases"]),
        correct=sum(r["correct"] for r in report["cases"]),
    )
    (ROOT / "results" / f"gpu_{name}.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf8"
    )
    print(report["passed"], report["correct"], diff, flush=True)
    return report["passed"]


if __name__ == "__main__":
    arg = argparse.ArgumentParser()
    arg.add_argument("name", nargs="?", default="n1_contrast")
    raise SystemExit(int(not evaluate(arg.parse_args().name)))
