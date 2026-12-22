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


def all_classes(out):
    return {k: indices(v) for k, v in out.items()}


def prepare(name):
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
        out = fmt(model(*x))
        if not all(z.device == dev for z in (*model.parameters(), *model.buffers(), *x, *out)):
            raise RuntimeError("device mismatch")
        return {str(i): v.cpu() for i, v in enumerate(out)}

    reference = compute(torch.device("cpu"))
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message=".*will fall back to run on the CPU.*")
        actual = compute(device)
    assert before == digest(path)
    return dict(
        sha256=before,
        parameters=sum(v.numel() for v in model.parameters()),
        **equivalent(reference, actual, decide),
    )


def run(name, quantity, tag, tempo="", reverie=""):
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
        *(s for s in (tempo, reverie) if s),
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
    args = p.parse_args()
    if not all((args.name, args.quantity, args.tag)) or any(
        s and not s.replace("_", "").isalnum() for s in vars(args).values()
    ):
        p.error("invalid tag")
    run(**vars(args))
