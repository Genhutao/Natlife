"""DirectML parity of real trained modules. Only test observations and decoding live on the host."""

import argparse
import json
import warnings
from importlib.metadata import version
from pathlib import Path

import torch

from .attention_budget import INPUTS, AttentionBudget
from .attention_plan import FocusPolicy
from .concept_train import ROOT
from .continual import digest
from .growth_gpu import LIMIT, equivalent, indices
from .imprint import Imprint
from .quantity_net import QuantityReader, code
from .reactivation import Reinstater
from .reactivation_train import study
from .role_goal_model import Scene, encode


class DeviceOps(torch.overrides.TorchFunctionMode):
    """Preserve training code hashes while lowering three operations to native DirectML.

    This context only surrounds a single device forward. The CPU reference
    uses the original operators and no dispatch override. No tensors cross
    devices here.
    """

    def __init__(self, device):
        super().__init__()
        self.device = device

    def __torch_function__(self, func, types, args=(), kwargs=None):
        kwargs = dict(kwargs or {})
        if func is torch.arange and kwargs.get("device") is None:
            kwargs["device"] = self.device
        if func is torch.nn.functional.glu:
            value, gate = args[0].chunk(2, kwargs.get("dim", args[1] if len(args) > 1 else -1))
            return value * gate.sigmoid()
        if func in (torch.mul, torch.Tensor.mul, torch.Tensor.__mul__) and len(args) == 2:
            first, second = args
            if (
                isinstance(second, torch.Tensor)
                and second.dtype == torch.bool
                and isinstance(first, torch.Tensor)
                and first.is_floating_point()
            ):
                args = (first, second.to(dtype=first.dtype))
        return func(*args, **kwargs)


def all_classes(out):
    return {k: indices(v) for k, v in out.items()}


def prepare(name):
    if name.startswith("n1_native_binding"):
        from .native_binding import Binder
        from .timeline import batch_text

        rows = [
            "我把铅笔落在藏书室了。",
            "谁拿着我的雨衣？",
            "这一幕你是阿律，我演小梁。",
            "书在一楼，花在二楼。",
            "说过要去游泳的是谁？",
            "你要喝杯茶吗？",
        ]
        return Binder.load(name), (batch_text(rows)[0],), tuple, all_classes
    if name.startswith("n1_discourse"):
        from .timeline import batch_text
        from .viewpoint import PointOfView

        phrases = [
            "你要扮成一位叫谷琪的画家，这场我叫吴雨。",
            "我叫阿杜，你饰演那个叫花影的店员。",
            "你还记得自己的名字是什么吗？",
            "这回改你来演坏人。",
            "他只是喊了一句‘出戏’，接着来。",
            "这回结束表演。",
        ]
        return PointOfView.load(name), batch_text(phrases), lambda out: tuple(out[:-1]), all_classes
    if name.startswith("n1_resumption"):
        from .timeline import batch_text
        from .turntaking import load_floor

        class Reading(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.net = load_floor(name)

            def forward(self, ids, lengths):
                x = self.net.encoder(ids, lengths)[0]
                p = torch.nn.functional.pad(x.softmax(-1), (0, 1))
                z, h = self.net(p.view(2, 4, -1))
                return x, z, h

        phrases = [
            "我说完之前你别出声。",
            "她比我早到半小时。",
            "她后来很担心。",
            "讲完了，你怎么看？",
            "先让我发完。",
            "我想听个建议。",
            "那是她的原话。",
            "现在可以回答了。",
        ]
        return Reading().eval(), batch_text(phrases), tuple, all_classes
    if name == "n1_social_subject_voice":
        from .social_subject_voice import RESPONSES, N, Utterance

        net = Utterance.load()
        frames = torch.tensor(
            [[index, variant] for index in range(1, RESPONSES.index("to_user")) for variant in range(N)]
        )
        return net, (frames,), lambda y: (y,), all_classes
    if name.startswith("n1_social_subject"):
        from .social_subject import ViewNet, features
        from .timeline import batch_text

        rows = [
            ("你也觉得累了吗？", "blank", "plain"),
            ("这是什么意思啊？", "appetite", "engage"),
            ("这是什么意思啊？", "mood", "engage"),
            ("我觉得你有点跑题了。", "tired", "engage"),
            ("你心情还好吗？", "repair", "reflect"),
            ("他这会儿吃过饭了吗？", "meal", "engage"),
            ("要不要一起喝点水？", "blank", "plain"),
            ("刚才她是什么心情？", "blank", "plain"),
            ("我们俩谁的感受有变化？", "blank", "plain"),
        ]
        ids = batch_text([r[0] for r in rows])[0]
        cue = torch.cat([features(t, a) for _, t, a in rows])
        return ViewNet.load(name), (ids, cue), tuple, all_classes
    if name.startswith("n1_affective_temporal"):
        from .affective_delta import DeltaReader
        from .neural_dialogue import restore
        from .timeline import batch_text

        class Boundaries(DeltaReader):
            def forward(self, ids):
                return self.features(ids)

        net = Boundaries()
        net.load_state_dict(restore(name)["model"])
        rows = [
            "许辰说自己有些烦躁，我倒挺开心。",
            "她本来是什么感觉？",
            "我想再问一件事情，方便吗？",
            "他和我谁先改变了心情？",
            "我紧张得手心冒汗了。",
            "不能给我一点安静的时间吗？",
            "先别给建议，我想说会儿话。",
            "对方的心情跟现在一样吗？",
            "演讲马上开始，文件找不到了，我慌得不行。",
        ]
        return net.eval(), (batch_text(rows)[0],), tuple, all_classes
    if name == "n1_affective_shift_voice":
        from .affective_shift_fit import rows
        from .affective_shift_voice import ShiftVoice

        net = ShiftVoice.load(name)

        class Expression(torch.nn.Module):
            def __init__(self, module):
                super().__init__()
                self.module = module

            def forward(self, x):
                m = self.module
                hidden = torch.nn.functional.silu(m.project(x)[:, None] + m.embed.weight[None])
                return m.words(hidden)

        frames = torch.tensor([v for v, _ in rows()])
        args = []
        # Construct the one-hot categorical frame on the host. Check that
        # separating this pure encoding from the projection changes no scores.
        hook = net.project.register_forward_pre_hook(lambda _, xs: args.append(xs[0]))
        try:
            reference = net(frames)
        finally:
            hook.remove()
        wrapper = Expression(net).eval()
        torch.testing.assert_close(reference, wrapper(*args))
        return wrapper, tuple(args), lambda y: (y,), all_classes
    if name.startswith("n1_citation"):
        from random import Random

        from .citation import Citation
        from .citation_quoted import quartet
        from .growth_language import EDGES
        from .timeline import batch_text

        class Explain(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.cite = Citation.load(name)

            def forward(self, ids, signals):
                if ids.device.type == "cpu":
                    out = self.cite.clause(*signals.T)
                else:
                    # DirectML lacks one_hot. Form the same categorical features
                    # with equality and run every learned layer on the device.
                    relation, first, last, style, cat = signals.T

                    def one_hot(x, k):
                        return (x[:, None] == torch.arange(k, device=x.device)[None, :]).float()

                    features = torch.cat(
                        (
                            one_hot(relation, len(EDGES)),
                            first[:, None].float(),
                            last[:, None].float(),
                            one_hot(style, 4),
                            one_hot(cat, 2),
                        ),
                        1,
                    )
                    out = self.cite.write(
                        torch.nn.functional.gelu(
                            self.cite.frame(features)[:, None, :] + self.cite.position.weight[None, :, :]
                        )
                    )
                return self.cite.cue(ids), out

        rng = Random(791547)
        ids = batch_text([t for _ in range(32) for t, _ in quartet(rng)])[0]
        cases = torch.cartesian_prod(*(torch.arange(k) for k in (len(EDGES), 2, 2, 4, 2)))
        return (
            Explain().eval(),
            (ids, cases),
            tuple,
            lambda y: dict(request=y["0"].sigmoid().ge(0.85).tolist(), clause=indices(y["1"])),
        )
    if name.startswith("n1_place_view"):
        from random import Random

        from .place_view import Lens
        from .place_view_lessons import sample

        rng = Random(259681)
        return Lens.load(name), code([sample(rng).text for _ in range(128)]), tuple, all_classes
    if name == "n1_evidence_role":
        from .place_evidence import Attach
        from .place_evidence_train import design

        inputs, _ = design(torch.Generator().manual_seed(528733), 1024)
        return Attach.load(name), (inputs,), lambda x: (x,), all_classes
    if name == "n1_claims_voice_place":
        from .place_voice import PlaceVoice

        model = PlaceVoice.load(name)
        n = len(model.intents)
        args = torch.eye(n).repeat_interleave(3, dim=0), torch.eye(3).repeat(n, 1)
        return model, args, lambda x: (x,), all_classes
    if name.startswith("statement_source_"):
        from .statement_source import StatementReader
        from .statement_source import encode as tokens

        class Linked(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.reader = StatementReader.load(ROOT / "adapters" / (name + ".pt")).model

            def forward(self, ids, batch, starts):
                h, tags, states = self.reader(ids)
                pointers = self.reader.pointers(h, ids, batch, starts)
                return tags, states, pointers.transpose(1, 2)

        texts = [
            "银耳环在河畔。",
            "他以为铜币还在车站，实际在花园。",
            "梅琴说『小佩告诉我，白金以为米糕在书房』。",
            "核查之后，警卫发现围巾在礼堂。",
        ]
        anchors = [
            (b, t.index(w) + 1)
            for b, t in enumerate(texts)
            for w in ("河畔", "车站", "花园", "书房", "礼堂")
            if w in t
        ]
        batch, pos = zip(*anchors)
        return (
            Linked().eval(),
            (tokens(texts), torch.tensor(batch), torch.tensor(pos)),
            tuple,
            all_classes,
        )
    if name.startswith("n1_outcome_update"):
        from .outcome_update import Optimizer

        old = torch.rand(512) * 2 - 1
        gap = torch.randint(0, 90, (512,)).float()
        load = torch.randint(0, 2400, (512,)).float()
        outcome = (torch.rand(512) > 0.5).float() * 2 - 1
        reliability = torch.rand(512) * 0.6 + 0.3
        return (
            Optimizer.load(name),
            (old, gap, load, outcome, reliability),
            tuple,
            lambda values: {k: v.gt(0 if k != "2" else 0.5).tolist() for k, v in values.items()},
        )
    if name == "n1_outcome_voice":
        from .outcome_voice import FORM, OutcomeVoice

        args = torch.eye(len(FORM)).repeat_interleave(3, dim=0), torch.eye(3).repeat(len(FORM), 1)
        return OutcomeVoice.load(name), args, lambda x: (x,), all_classes
    if name.startswith("n1_outcome"):
        from .outcome_dev import examples as trials
        from .outcome_language import Reader
        from .verbatim import encode as tokens

        return (
            Reader.load(name),
            (tokens([e.text for _, e in list(trials())[::13]]),),
            tuple,
            all_classes,
        )
    if name.startswith("n1_situational"):
        from .situational_net import SituationNet, candidates
        from .verbatim import encode as dialogue

        class Addressed(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.net = SituationNet.load(name)

            def forward(self, raw, memory):
                op, route, spans = self.net(raw)
                return op, route, spans, self.net.score(route.softmax(-1), memory)

        texts = [
            "准备装个架子。",
            "不过墙不能动。",
            "最开始想做什么？",
            "还有什么要求？",
            "上一个麻烦解决了。",
            "计划改成读影集。",
        ]
        tasks = [(1, "装个架子"), (4, "搭帐篷"), (6, "读影集")]
        features = torch.tensor(
            [candidates(tasks, 4, query) for query in ("", "装架子", "搭", "读影集", "散步", "帐篷")]
        )
        return Addressed().eval(), (dialogue(texts), features), tuple, all_classes
    if name == "n1_commitments":
        from .claims_dynamics import Dynamics
        from .claims_dynamics_train import examples

        args, _ = examples(torch.Generator().manual_seed(398741), 72, 24, 5)
        return Dynamics.load(name), args, lambda x: (x,), all_classes
    if name == "n1_claims_voice":
        from .claims_voice import INTENTS, Voice

        args = torch.eye(len(INTENTS)).repeat_interleave(3, dim=0), torch.eye(3).repeat(len(INTENTS), 1)
        return Voice.load(name), args, lambda x: (x,), all_classes
    if name.startswith("n1_claims"):
        from .claims import ClaimReader
        from .claims_lessons import generate

        events = generate(739271, 128)
        return ClaimReader.load(name), code([x.text for x in events]), tuple, all_classes
    if name.startswith("n1_reinstate"):
        args, _ = study(torch.Generator().manual_seed(290641), 96, 28)
        return (
            Reinstater.load(name),
            args,
            lambda x: (x,),
            lambda x: {"gain": x["0"].sigmoid().gt(0.075).flatten().tolist()},
        )
    if name.startswith("n1_tempo"):
        from .mental_pace import Tempo
        from .mental_pace_train import tasks

        inputs, _, _ = tasks(torch.Generator().manual_seed(29903), 512)
        return Tempo.load(name), (inputs,), tuple, lambda y: dict(level=indices(y["0"]))
    if name.startswith("n1_reverie"):
        from .reverie import MIN_CONFIDENCE, Reverie
        from .reverie import encode as query
        from .reverie_examples import challenge, curriculum

        network = Reverie.load(name)
        vocab, _, rows = curriculum(51317)
        assert network.lexicon == vocab
        rows = rows[::13]
        ids = torch.tensor([[0, *seq[:-1]] for _, seq in rows])
        styles = torch.tensor([m for m, _ in rows])
        positive, negative = challenge()
        requests = query(positive + negative)

        def choose(out):
            decisions = {
                "asks": out["1"][:, 0].sigmoid().ge(MIN_CONFIDENCE).tolist(),
                "specific": out["1"][:, 1].gt(0).tolist(),
            }
            offset = 1
            for j, words in enumerate(vocab):
                decisions[f"part_{j}"] = indices(out["0"][:, j, offset : offset + len(words)])
                offset += len(words)
            return decisions

        return network, (ids, styles, requests), tuple, choose
    if name == "n1_attention_budget":
        x = torch.rand(88, 9, len(INPUTS))

        def decisions(out):
            best = out["0"].max(1)
            return dict(
                choice=best.indices.masked_fill(best.values <= 0, -1).tolist(),
                joined=out["1"].sigmoid().gt(0.65).flatten().tolist(),
                expert=indices(out["2"]),
            )

        return AttentionBudget.load(name), (x,), tuple, decisions
    if name == "n1_incremental":
        x = torch.rand(7, 192)
        x[1] *= 6
        x[2] *= 35
        x[5] = x[5].round()
        x[6] *= 4000
        return Imprint.load(name), tuple(x), tuple, lambda y: {"promotion": y["0"].ge(0.8).tolist()}
    if name == "n1_focus_dialogue":
        return FocusPolicy.load().agenda, (torch.rand(192, 8),), lambda x: (x,), all_classes
    phrases = [
        "你扮演一位骑士，我扮演摆渡人。",
        "我要去接同伴，可是桥断了，你会怎么做？",
        "你知道她现在在想什么吗？",
        "小满收到了二十张卡片，转送出去五张。",
        "突然下起大雨，外面一个人也没有。",
        "盒中有14枚糖，又放进六枚，现在有几枚？",
        "带了四个苹果和十枚李子，分别还剩多少？",
        "你还有没有别的办法可以穿过森林？",
    ]
    if name.startswith("n1_participant_frames"):
        from .participant_net import Reader as FrameReader
        from .participant_net import batch

        texts = phrases + [
            "你先前提过林鹤。以小书的身份给另一方带个信吧。",
            "你刚说‘是老师’。那我又是教谁的？",
            "现在由春庭给温露带个口信。",
            "她说：“这件事你不许告诉别人。”",
            "说到阿梦，请你作为带话的人示范一次。",
            "你先别搭话，我接着说。",
        ]
        codes = batch(texts)
        if name.startswith("n1_participant_frames_mix"):
            from .participant_mixture import Mixture

            class LearnedSwitch(torch.nn.Module):
                def __init__(self):
                    super().__init__()
                    net = Mixture.load(name)
                    self.reader = net.router
                    self.table = net.base.emb

                def forward(self, ids):
                    return self.reader(ids, self.table(ids))

            return (
                LearnedSwitch().eval(),
                (codes,),
                lambda y: (y,),
                lambda y: {"gate": y["0"].gt(0).tolist()},
            )
        return (
            FrameReader.load(name),
            (codes,),
            tuple,
            lambda y: {key: (v.gt(0).tolist() if key == "5" else indices(v)) for key, v in y.items()},
        )
    if name.startswith("role_continuity_"):
        from .role_continuity import Continuity

        scoped = Continuity.load(name)
        cues = phrases + ["万一他不答应呢？", "“到此为止”是戏里的台词。", "这次真的收工。"]
        return scoped.scene, (encode(cues),), tuple, all_classes
    if name == "n1_role_goal_general":
        return Scene.load(name), (encode(phrases),), tuple, all_classes
    if name.startswith("n1_quantity"):
        return QuantityReader.load(name), code(phrases), tuple, all_classes
    raise ValueError(name)


@torch.inference_mode()
def compare(name, device):
    path = ROOT / "adapters" / (name + ".pt")
    before = digest(path)
    model, args, fmt, decide = prepare(name)

    def compute(dev):
        model.to(dev)
        x = tuple(v.to(dev) for v in args)
        if dev.type == "privateuseone" and name.startswith(
            (
                "n1_situational",
                "statement_source_",
                "n1_citation",
                "n1_outcome",
                "n1_participant_frames",
                "n1_affective",
                "n1_social_subject",
                "n1_native_binding",
            )
        ):
            with DeviceOps(dev):
                out = fmt(model(*x))
        else:
            out = fmt(model(*x))
        if not all(z.device == dev for z in (*model.parameters(), *model.buffers(), *x, *out)):
            raise RuntimeError("device mismatch")
        return {str(i): v.cpu() for i, v in enumerate(out)}

    reference = compute(torch.device("cpu"))
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message=".*will fall back to run on the CPU.*")
        if name.startswith(("n1_discourse", "n1_resumption")):
            from unittest.mock import patch

            import neural.model as neural

            from .gpu_check import rotation

            encoder = model.net.encoder if name.startswith("n1_resumption") else model
            with patch.object(neural, "_apply_rope", rotation(encoder.attn_config.head_dim, device)):
                actual = compute(device)
        else:
            actual = compute(device)
    assert before == digest(path)
    return dict(
        sha256=before,
        parameters=sum(v.numel() for v in model.parameters()),
        **equivalent(reference, actual, decide),
    )


def run(
    name,
    quantity,
    tag,
    tempo="",
    reverie="",
    claims="",
    places="",
    place_view="",
    situational="",
    citation="",
    outcomes="",
    motives="",
    frames="",
    affective="",
    self_view="",
    resumption="",
    binding="",
    cast_view="",
):
    import torch_directml as dml

    torch.set_num_threads(1)
    dev = dml.device()
    if dev.type != "privateuseone":
        raise ValueError("DirectML device missing")
    report = dict(
        backend=str(dev),
        device=dml.device_name(0).strip(chr(0)),
        torch=str(torch.__version__),
        directml=version("torch-directml"),
        seed=734407,
        max_abs_limit=LIMIT,
        source=digest(Path(__file__)),
        models={},
        scope="Device parity of real neural forwards, with synthetic inputs. Host feature construction and decoding. No end-to-end GPU generation claim.",
    )
    for key in (
        name,
        "n1_attention_budget",
        "n1_incremental",
        "n1_focus_dialogue",
        quantity,
        "n1_role_goal_general",
        *(s for s in (tempo, reverie, motives) if s),
        *((affective, "n1_affective_shift_voice") if affective else ()),
        *((self_view, "n1_social_subject_voice") if self_view else ()),
        *(n for n in (resumption, cast_view, binding) if n),
        *(
            (frames, "n1_participant_frames_v3", "n1_participant_frames_footing")
            if frames.startswith("n1_participant_frames_mix")
            else (frames,)
            if frames
            else ()
        ),
        *((claims, "n1_commitments", "n1_claims_voice") if claims else ()),
        *(s for s in (places, place_view, situational, citation) if s),
        *(("n1_evidence_role", "n1_claims_voice_place") if places or situational else ()),
        *((outcomes, "n1_outcome_update_trace", "n1_outcome_voice") if outcomes else ()),
    ):
        torch.manual_seed(report["seed"])
        try:
            stats = compare(key, dev)
            print(key, stats["passed"], max(stats["max_abs"].values()), flush=True)
        except (RuntimeError, ValueError, UserWarning, NotImplementedError) as exc:
            stats = dict(passed=False, error=str(exc).splitlines()[0][:220])
            print(key, stats, flush=True)
        report["models"][key] = stats
    report["passed"] = all(r["passed"] for r in report["models"].values())
    (ROOT / "results" / f"gpu_{tag}.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf8"
    )
    if not report["passed"]:
        raise RuntimeError("device parity check failed")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--name", default="n1_reinstate")
    p.add_argument("--quantity", default="n1_quantity_rehearse")
    p.add_argument("--tag", default="reactivation")
    p.add_argument("--tempo", default="")
    p.add_argument("--reverie", default="")
    p.add_argument("--claims", default="")
    p.add_argument("--places", default="")
    p.add_argument("--place-view", default="")
    p.add_argument("--situational", default="")
    p.add_argument("--citation", default="")
    p.add_argument("--outcomes", default="")
    p.add_argument("--motives", default="")
    p.add_argument("--frames", default="")
    p.add_argument("--affective", default="")
    p.add_argument("--self-view", default="")
    p.add_argument("--resumption", default="")
    p.add_argument("--binding", default="")
    p.add_argument("--cast-view", default="")
    args = p.parse_args()
    if not all((args.name, args.quantity, args.tag)) or any(
        s and not s.replace("_", "").isalnum() for s in vars(args).values()
    ):
        p.error("invalid tag")
    run(**vars(args))
