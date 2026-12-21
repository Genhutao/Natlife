"""Hold back both wording and partner vocabulary. Score direction, copy, and decoding separately."""

import argparse
import json
import warnings
from collections import Counter
from random import Random
from unittest.mock import patch

import torch
from torch.nn import functional as F

from . import theatre_data as data
from .concept_train import ROOT
from .continual import digest
from .dialogue_state import MOODS, ROLES
from .dialogue_voice import VARIANTS
from .gpu_check import rotation
from .neural_dialogue import entity_tensor
from .theatre_model import Interpretation, Theatre
from .timeline import batch_text, decode

DIRECT = (
    ("能做一回戴着小铃铛的小猫么？", "enter_cat", ""),
    ("演只橘猫给我看看。", "enter_cat", ""),
    ("猫咪是这次分给你的角色。", "enter_cat", ""),
    ("在这出戏里，你是穿银甲的骑士。", "enter_knight", ""),
    ("当一回我的护卫骑士吧！", "enter_knight", ""),
    ("能演个骑士吗？就一小会儿。", "enter_knight", ""),
    ("来演一个专爱搞恶作剧的反派。", "enter_villain", ""),
    ("今天让你演坏蛋，我来当裁判", "enter_villain", ""),
    ("你可以客串一段大魔王吗", "enter_villain", ""),
    ("你来演一下栖云吧。", "enter_named", "栖云"),
    ("能不能请你扮演飞霜？", "enter_named", "飞霜"),
    ("这次的角色叫许阿梨，你来演。", "enter_named", "许阿梨"),
    ("请把原本的你还给我吧，戏演完啦", "exit", ""),
    ("我想和原来的你聊天，不演了。", "exit", ""),
    ("先退出扮演再回答问题。", "exit", ""),
    ("喂，我没有要你出戏啊", "stay", ""),
    ("别急，咱们这出戏还没演完", "stay", ""),
    ("你继续做你的角色就好。", "stay", ""),
    ("我想养只小猫，你觉得呢？", "plain", ""),
    ("书中的骑士有几个？", "plain", ""),
    ("你觉得我适合演反派吗？", "plain", ""),
    ("我叫陆茶茶。", "plain", ""),
    ("电影放完了吗？", "plain", ""),
    ("我演一个爱唱歌的人。", "plain", ""),
)
SEED = 15239


def cases():
    rng = Random(SEED)
    return [
        (data.sample_for(rng, role, name, heldout=True), variant)
        for name in data.SCENES
        for role in data.ROLES
        for variant in range(VARIANTS)
    ]


def metadata(model_name):
    return dict(
        seed=SEED,
        sha256={name: digest(ROOT / "adapters" / f"{name}.pt") for name in (model_name, "n1_actor")},
    )


def word(row):
    return decode([x for x in row.entity[0].tolist() if x >= 8])


@torch.inference_mode()
def audit(model_name):
    theatre = Theatre.load(model_name)
    report = metadata(model_name)
    directions = []
    for text, expected, partner in DIRECT:
        row = theatre.perceive(text)
        directions.append(
            dict(
                text=text,
                want=expected,
                expected_word=partner,
                cue=row.cue,
                word=word(row),
                confidence=round(row.confidence, 4),
                ok=row.cue == expected and word(row) == partner,
            )
        )
    counts = Counter()
    bad = []
    table = {}
    for sample, v in cases():
        row = theatre.perceive(sample.utterance)
        cue, partner = sample.scene, sample.partner
        actual = sample.variants[v].replace("#", partner)
        gold = Interpretation(cue, entity_tensor(partner or None), 1.0)
        text, done = theatre.speak(gold, sample.role, v)
        extracted = word(row)
        valid = done and text == actual
        match = row.cue == cue and extracted == partner
        counts.update(
            items=1,
            scene=int(row.cue == cue),
            copy=int(bool(partner) and extracted == partner),
            slots=int(bool(partner)),
            voice=int(valid),
            joint=int(match and valid),
        )
        table.setdefault(cue, Counter()).update(
            items=1, scene=int(row.cue == cue), joint=int(match and valid)
        )
        if not (match and valid) and len(bad) < 48:
            bad.append(
                dict(
                    text=sample.utterance,
                    role=sample.role,
                    expected=cue,
                    partner=partner,
                    cue=row.cue,
                    found=extracted,
                    confidence=round(row.confidence, 4),
                    voice_failure=None if valid else text,
                )
            )
    report.update(counts=dict(counts), directions=directions, by_scene=table, errors=bad)
    print(counts, "directions", sum(d["ok"] for d in directions), len(directions), flush=True)
    return report


@torch.inference_mode()
def gpu(model_name):
    import neural.model as neural
    import torch_directml as dml

    theatre = Theatre.load(model_name)
    model = theatre.sensor
    actor = theatre.actor
    selected = cases()[::9]
    batch = batch_text([x.utterance for x, v in selected])

    def one(x, n):
        return F.one_hot(torch.tensor(x), n).float()

    inputs = (
        one([data.SCENES.index(x.scene) for x, v in selected], len(data.SCENES)),
        one([ROLES.index(x.role) for x, v in selected], len(ROLES)),
        torch.zeros(len(selected), len(MOODS)),
        one([v for x, v in selected], VARIANTS),
        torch.cat([entity_tensor(x.partner or None) for x, v in selected]),
    )

    def run(device):
        model.to(device)
        actor.to(device)
        assert all(x.device == device for net in (actor, model) for x in net.parameters())
        out = model(*(x.to(device) for x in batch))[:2]
        assert all(x.device == device for x in out)
        voice = actor.generate(*(x.to(device) for x in inputs), limit=60)
        return out[0].cpu(), out[1].cpu(), voice

    device = dml.device()
    a, b, v = run(torch.device("cpu"))
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message=".*will fall back to run on the CPU.*")
        with patch.object(neural, "_apply_rope", rotation(model.attn_config.head_dim, device)):
            c, d, w = run(device)
    counts = dict(
        scene=int((a.argmax(-1) == c.argmax(-1)).sum()),
        copy=int(((b > 0) == (d > 0)).all(1).sum()),
        voice=sum(i == j for i, j in zip(v, w, strict=True)),
    )
    errors = [float((a - c).abs().max()), float((b - d).abs().max())]
    print(counts, errors, flush=True)
    return dict(
        **metadata(model_name),
        torch=str(torch.__version__),
        device=dml.device_name(0).strip("\0"),
        items=len(selected),
        same=counts,
        errors=errors,
        passed=min(counts.values()) == len(selected) and max(errors) < 0.01,
    )


if __name__ == "__main__":
    torch.set_num_threads(1)
    p = argparse.ArgumentParser()
    p.add_argument("--gpu", action="store_true")
    p.add_argument(
        "--name", choices=("n1_stage", "n1_perform", "n1_cast", "n1_props"), default="n1_stage"
    )
    args = p.parse_args()
    result = gpu(args.name) if args.gpu else audit(args.name)
    path = (
        ROOT
        / "results"
        / (
            ("gpu_" if args.gpu else "eval_")
            + ("n1_theatre" if args.name == "n1_stage" else args.name)
            + ".json"
        )
    )
    path.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf8")
    raise SystemExit(int(not result.get("passed", True)))
