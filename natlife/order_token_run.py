"""One sealed greedy token submission per question, under the original judge."""

import argparse
from collections import Counter

import torch

from .continual import digest
from .induction_audit import family
from .order_fit import ROOT, STORE
from .order_reader import Decoder
from .order_token_fit import corpus, materials
from .order_tokens import Emitter
from .order_varied_run import inputs, protocol
from .program_provenance import fingerprint, structural


def emit(model, backup, queries):
    reader, emitter = model
    predictions = list(reader.read(queries))
    programs = iter(emitter.emit([p.tokens() for p, s, _ in predictions if s >= 0.5]))
    other = [q for q, (_, s, _) in zip(queries, predictions, strict=True) if s < 0.5]
    if backup["architecture"]["selection"] == "formal":
        from .typed_actions_select import generate
    else:
        from .typed_actions_decode import generate
    fallback = iter(generate(backup["model"], other) if other else ())
    answers = []
    for q, (p, s, prob) in zip(queries, predictions, strict=True):
        if s >= 0.5:
            out = next(programs)
            code = out.pop("answer")
            result = dict(
                question_sha256=fingerprint(q),
                answer=code,
                diag=dict(
                    mode="tokens",
                    plan=list(p.tokens()),
                    formals=p.arity,
                    support=round(s, 6),
                    joint=round(prob, 6),
                    **out,
                ),
            )
        else:
            result = next(fallback)
        if result["question_sha256"] != fingerprint(q):
            raise ValueError("out of order")
        answers.append(result)
    if next(fallback, None) or next(programs, None):
        raise ValueError("extra program")
    return answers


def execution(program, groups, *, name="order_tokens"):
    full, train, meta, reader, backup = inputs(program, groups)
    path = STORE / "order_tokens.pt"
    source = torch.load(path, map_location="cpu", weights_only=True)
    examples, _ = corpus()
    program.check(source["meta"]["training"] == materials(examples), "changed token curriculum")
    emitted = {structural(s) for s in examples.values()}
    families = {family(s) for s in examples.values()}
    meta.update(
        emitter=digest(path),
        tokens=source["meta"],
        inference="greedy lexical emission, no compiler, plus previous action decoder",
    )
    meta["sources"]["order_token_run.py"] = digest(ROOT / "order_token_run.py")
    prior_score = program.score

    def score(key, rows, answers, suite, screen, implied, forms):
        base = prior_score(key, rows, answers, suite, screen, implied, forms)
        counts = Counter()
        for row in rows:
            lexical = row["diag"].get("mode") == "tokens"
            known = structural(row["answer"]) in emitted
            related = family(row["answer"]) in families
            clear = not row["origin"]["overlap"]
            ok = row["status"] == "small_cases_passed"
            counts.update(
                token_attempt=int(lexical),
                token_pass=int(ok and lexical),
                training_ast=int(known),
                pass_new_ast=int(ok and clear and not known),
                pass_new_family=int(
                    ok and clear and not related and not known and family(row["answer"]) not in forms
                ),
            )
        # The earlier judge did not know the new token teacher. Preserve the
        # diagnostics but prevent token copies from inflating independent pass.
        a = base["attribution"]
        a["previous_screen_only"] = a.pop("unassisted_nonoverlap")
        a["all_neural_pass"] = a.pop("prior_decoder_pass")
        a["unassisted_nonoverlap"] = counts["pass_new_ast"]
        base["token_generation"] = dict(counts)
        program.check(meta["emitter"] == digest(path), "emitter changed")
        return base

    program.generate = emit
    program.score = score
    program.SEAL = STORE / (name + "_seal.json")
    program.RECEIPT = STORE / (name + "_receipt.json")
    program.DETAIL = STORE / (name + "_verdicts.json")
    program.REPORT = ROOT / "results" / (name + "_program.json")
    return full, train, meta, (Decoder(reader), Emitter(source)), backup


def run(step):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    prog = protocol()
    groups = prog.tasks()
    full, train, meta, model, backup = execution(prog, groups)
    if step in ("seal", "all"):
        prog.seal(groups, meta, model, backup)
    if step in ("all", "judge", "audit"):
        prog.judge(groups, full, train, meta, model, backup, step == "audit")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("step", choices=("all", "seal", "judge", "audit"))
    run(**vars(p.parse_args()))
