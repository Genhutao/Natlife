"""Hardware checks for the same trained readers and expression heads used by N1."""

import argparse
from importlib.metadata import version
from itertools import product
from pathlib import Path
from types import SimpleNamespace

import torch

from .affective_reception import CUES, REPLY, Reception
from .affective_reception import NAME as PRIOR
from .concept_train import ROOT
from .continual import digest
from .native_trace_fit import write_report
from .path_gpu import compare
from .reception_appraisal import CUE, Appraisal, project
from .reception_appraisal import VOICE as FEEDBACK
from .reception_appraisal_course import CONTEXT, reserve
from .reception_appraisal_course import lines as opinions
from .reception_people import lines, probe
from .reception_questions import NAME as LISTENER
from .reception_source import SPEAK, SourceReader
from .role_goal_plan import vector
from .timeline import batch_text
from .word_inquiry import ACCESS, Inquiry, shared
from .word_inquiry import VOICE as QUESTIONS
from .word_inquiry_course import lines as ask
from .word_inquiry_course import probe as inquiries
from .word_sharing import STATE, VOICE, Sharing, inputs
from .word_sharing_cases import checks
from .word_sharing_lines import voice_rows


@torch.inference_mode()
def run(tag, sharing):
    import torch_directml as dml

    if not tag.isalnum() or not sharing.isidentifier():
        raise ValueError("invalid tag or model")
    dst = ROOT / "results" / ("gpu_word_sharing_" + tag + ".json")
    if dst.exists():
        raise FileExistsError(dst)
    torch.set_num_threads(1)
    device = dml.device()
    if device.type != "privateuseone":
        raise RuntimeError("DirectML unavailable")

    appraisal = "n1_reception_appraisal_interactions"
    earlier = "n1_word_sharing_context"
    inquiry = "n1_word_inquiry_transfer"
    addresses = "n1_word_inquiry_addresses"

    def hashes():
        return {
            x: digest(ROOT / "adapters" / (x + ".pt"))
            for x in (PRIOR, LISTENER, sharing, earlier, appraisal, inquiry, addresses)
        }

    before = hashes()
    stub = SimpleNamespace(base=SimpleNamespace(words=None, empty_age=1.67))
    listener = SourceReader.trained(stub, LISTENER)
    prior = Reception.trained(stub)
    scene = Sharing.load(sharing)
    contexts = list(checks())
    words = [t for t, *_ in probe()]
    text = batch_text(words)[0]
    cues = vector([(CUES[j % len(CUES)],) for j in range(len(words))], (CUES,))
    tone = Appraisal.load(appraisal)
    review = Sharing.load(earlier)
    assessment = [(s, c) for s, _ in reserve() for c in CONTEXT]
    ids = batch_text([s for s, c in assessment])[0]
    features = project(listener, ids)
    question = Inquiry.load(inquiry)
    last = Inquiry.load(addresses)
    queries = list(product([s for s, *_ in inquiries()], list(product(*ACCESS))))
    enc = shared(scene.reader, *inputs([s for s, c in queries]))
    report = {}
    for key, model, args in (
        ("addresses", last.net, (*enc, vector([c for s, c in queries], ACCESS))),
        ("question", question.net, (*enc, vector([c for s, c in queries], ACCESS))),
        ("question_voice", question.voice, (vector([k for k, s in ask()], QUESTIONS),)),
        ("listener_head", listener.speaker, (vector(list(product(*REPLY)), REPLY),)),
        ("ownership_head", listener.account, (vector([k for k, _ in lines()], SPEAK),)),
        ("previous", prior, (text, cues)),
        ("ownership", listener, (text, cues)),
        (
            "direction",
            scene.reader,
            (*inputs([x[0] for x in contexts]), vector([x[1] for x in contexts], STATE)),
        ),
        ("appraisal", tone.reader, (*features, vector([c for s, c in assessment], CUE))),
        ("appraisal_voice", tone.voice, (vector([k for k, _ in opinions()], FEEDBACK),)),
        (
            "review",
            review.reader,
            (*inputs([x[0] for x in contexts]), vector([x[1] for x in contexts], STATE)),
        ),
        ("voice", scene.voice, (vector([k for k, _ in voice_rows()], VOICE),)),
    ):
        stats = compare(model, args, device)
        report[key] = dict(rows=len(args[0]), **stats)
        print(key, stats, flush=True)
    if before != hashes():
        raise ValueError("model changed")
    names = (
        Path(__file__).name,
        "reception_people.py",
        "reception_appraisal.py",
        "reception_appraisal_course.py",
        "reception_source.py",
        "reception_questions.py",
        "affective_reception.py",
        "word_sharing.py",
        "word_inquiry.py",
        "word_inquiry_course.py",
        "word_sharing_cases.py",
        "word_sharing_lines.py",
        "path_gpu.py",
    )
    data = dict(
        device=dml.device_name(0).strip(chr(0)),
        torch=str(torch.__version__),
        directml=version("torch-directml"),
        weights=before,
        sources={n: digest(ROOT / n) for n in names},
        results=report,
        passed=all(v["passed"] for v in report.values()),
        scope="CPU / DirectML numerical and top-class parity only. Does not grade meaning, training or end-to-end GPU serving.",
    )
    write_report(dst, data)
    if not data["passed"]:
        raise RuntimeError("hardware parity failed")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--tag", required=True)
    p.add_argument("--sharing", default="n1_word_sharing_commit")
    run(**vars(p.parse_args()))
