"""Parity of the updated comprehension and speech networks on DirectML."""

import argparse
import json
from importlib.metadata import version
from pathlib import Path

import torch
from torch.nn import functional as F

from .concept_train import ROOT
from .continual import digest
from .expression import Reader, encode
from .impulse_gpu import Decoder
from .joint_turn import PHASES, JointTurn
from .joint_voice import DIRECTION_ACTS, MAX_NAME, MOODS, ROLES, VARIANTS, JointVoice
from .path_gpu import compare
from .response_attitude import Attitude


class Aligned(Reader):
    def forward(self, x):
        act, style, tags = super().forward(x)
        return act, style, tags.transpose(1, 2).contiguous()


class Speech(Decoder):
    def __init__(self, name):
        torch.nn.Module.__init__(self)
        self.reader = JointVoice.load(name)


def jobs(reference=False, moments=False):
    if moments and not reference:
        raise ValueError("moments requires reference")
    cases = [
        "要是我问你一个问题你非得答么？",
        "一定要给结果吗",
        "我不需要你一定照做",
        "你会自己做主吗",
        "我也可以拒绝啊",
        "我想听你的反应",
        "明晚能来学校接我吗",
        "我想看你会不会拒绝，先不算，八十加五",
        "想听听你怎么看这题，119-24",
        "给个准确结果，99乘18",
        "我没有催你算",
        "那再减去三",
        "再少二十",
        "姑且不算，891+223是什么题",
        "你愿不愿意动手",
        "改天再说",
        "替我照读，32/4",
        "他听我说的",
        "好，那就算吧",
        "这不就少了五个人吗",
        "之前说的那件事是真实的吗",
        "等一下我还没说完",
        "我先前有没有请你给个数字",
        "你之前怎么选的",
        "你刚才有没有请我动手",
        "先不报结果，1411+723",
        "493-35，要不要算你自己决定",
        "最后真的做完那道题了么",
    ] * len(PHASES)
    acts = DIRECTION_ACTS
    if reference:
        from itertools import product

        from .joint_voice import TRACE_ACTS
        from .moment import Moment, inputs
        from .moment_probes import DEV as MOMENTS
        from .moment_voice import SCHEMA as TIME_VOICE
        from .moment_voice import MomentVoice
        from .reference_probes import SOCIAL_DEV, TASK_DEV
        from .relationship import RelationNet, indicators, parts
        from .role_goal_plan import vector

        if moments:
            from .imitation import Imitation
            from .imitation_course import DEV as SOUND
            from .imitation_session import SCHEMA as SOUND_VOICE
            from .imitation_session import Voice

            prompts = [t for lines in SOUND.values() for t in lines.split("|")]
            yield "n1_imitation_scope", Imitation.load(), inputs(prompts + TASK_DEV + SOCIAL_DEV)
            yield "n1_imitation_voice", Voice.load(), (vector(product(*SOUND_VOICE), SOUND_VOICE),)
            history = [t for lines in MOMENTS.values() for t in lines.split("|")]
            name = "n1_moment_scope"
            yield name, Moment.load(name), inputs(history + TASK_DEV + SOCIAL_DEV)
            yield "n1_moment_voice_path", MomentVoice.load(), (vector(product(*TIME_VOICE), TIME_VOICE),)
        acts = TRACE_ACTS
        text = SOCIAL_DEV + TASK_DEV
        cases.extend(text * len(PHASES))
        from .expression_edit import Editor
        from .role_entry import RoleEntry
        from .role_entry import encode as cast_encode

        class EditViews(Editor):
            def forward(self, x):
                a, s, t = super().forward(x)
                return a, s, t.transpose(1, 2).contiguous()

        name = "n1_expression_edit_context"
        edit = EditViews.load(name)
        yield (
            name,
            edit,
            (
                edit.encode(
                    text + ["换成加三呢", "把除法改成乘法", "改成周五", "接着用它加三", "把14换成52"]
                ),
            ),
        )
        name = "n1_role_entry_intent"
        yield (
            name,
            RoleEntry.load(name),
            (
                cast_encode(
                    text
                    + [
                        "扮演小猫吧",
                        "请你演个骑士",
                        "你来演反派",
                        "不要退出",
                        "她叫你扮演小猫",
                        "能扮演一个喜欢我的角色吗",
                        "别演了",
                    ]
                ),
            ),
        )
        name = "n1_relationship_appraisal" if moments else "n1_relationship_activity"
        if moments:
            from .relationship_appraisal_fit import DEV as APPRAISAL

            text = text + sorted(APPRAISAL)
        net = RelationNet.load(name)
        contexts = [
            ("none", "none", "none", "none"),
            ("agent", "agent", "warm", "question"),
            ("agent", "user", "warm", "question"),
            ("user", "user", "cold", "question"),
            ("user", "user", "cold", "said"),
            ("user", "user", "warm", "said"),
            ("other", "other", "cold", "report"),
            ("other", "speech_self", "warm", "report"),
            ("agent", "food", "warm", "question"),
        ]
        h = indicators(parts([ctx for ctx in contexts for _ in text], net.focus), net.focus)
        yield name, net, (encode(text * len(contexts)), h)

    xx = encode(cases)
    name = "n1_joint_register" if reference else "n1_joint_direction"
    yield (
        name,
        JointTurn.load(name),
        (xx, F.one_hot(torch.arange(len(xx)) % len(PHASES), len(PHASES)).float()),
    )
    for name, cls in (
        ("n1_expression_consistent", Aligned),
        ("n1_response_stage" if reference else "n1_response_position", Attitude),
        ("n1_response_clarify", Attitude),
    ):
        yield name, cls.load(name), (xx,)
    name = "n1_joint_voice_witness" if reference else "n1_joint_voice_direction"
    net = Speech(name)
    n = len(acts) * len(ROLES)
    one = lambda k: F.one_hot(torch.arange(n) % k, k).float()
    yield (
        name,
        net,
        (
            F.one_hot(torch.arange(n) // len(ROLES), len(acts)).float(),
            one(len(ROLES)),
            one(len(MOODS)),
            one(VARIANTS),
            (torch.rand(n, MAX_NAME) > 0.65).float(),
            torch.randint(1, len(net.reader.alphabet), (n, 16)),
        ),
    )


def run(tag, reference=False, moments=False):
    if not tag.isalnum():
        raise ValueError("tag")
    dst = ROOT / "results" / ("gpu_choices_" + tag + ".json")
    if dst.exists():
        raise FileExistsError(dst)
    import torch_directml as dml

    torch.manual_seed(214563)
    torch.set_num_threads(1)
    dev = dml.device()
    if dev.type != "privateuseone":
        raise RuntimeError("no hardware device")
    results = {}
    for name, net, inputs in jobs(reference, moments):
        path = ROOT / "adapters" / (name + ".pt")
        h = digest(path)
        row = compare(net, inputs, dev)
        if digest(path) != h:
            raise RuntimeError("changed weight")
        results[name] = dict(sha256=h, parameters=sum(p.numel() for p in net.parameters()), **row)
        print(name, row, flush=True)
    report = dict(
        reference=reference,
        moments=moments,
        source=digest(Path(__file__)),
        compare=digest(ROOT / "path_gpu.py"),
        torch=str(torch.__version__),
        directml=version("torch-directml"),
        device=dml.device_name(0).strip(chr(0)),
        scope="Trained forward tensors on DirectML vs CPU. Joint intent, modality of the request, per-character labels, and 16 recurrent speech steps. Input encoding, history and final selection on host. CPU fallback warnings fail.",
        results=results,
        passed=all(row["passed"] for row in results.values()),
    )
    dst.write_text(json.dumps(report, indent=2) + "\n", encoding="utf8")
    if not report["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--tag", required=True)
    parser.add_argument("--reference", action="store_true")
    parser.add_argument("--moments", action="store_true")
    run(**vars(parser.parse_args()))
