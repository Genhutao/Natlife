"""One greedy generation per task, offline in a disposable Wasm worker. No retries."""

import argparse
import json
from hashlib import sha256

import torch
from playwright.sync_api import sync_playwright

from .concept_train import ROOT
from .continual import digest
from .program_model import load_program


def audit(name, seed=1729, review=False):
    torch.set_num_threads(3)
    weights = ROOT / "adapters" / (name + ".pt")
    report = json.loads((ROOT / "results" / ("train_" + name + ".json")).read_text(encoding="utf8"))
    checksum = digest(weights)
    if checksum != report["sha256"]:
        raise ValueError("weights differ from final training report")
    if name in {
        "n1_composition",
        "n1_breadth",
        "n1_algorithms",
        "n1_planning",
        "n1_replay",
        "n1_pairs",
        "n1_delta",
        "n1_phases",
        "n1_variety",
        "n1_linked",
        "n1_duplex",
    }:
        from .compositional_code import load_contextual

        model = load_contextual(weights)
    else:
        model = load_program(weights)
    # No solution, example or execution feedback is provided to the decoder.
    from . import code_challenge, code_oracles, unseen_challenge, wasm_judge

    groups = [
        ("original", code_challenge.TASKS, code_oracles.examples),
        ("held_out", unseen_challenge.TASKS, unseen_challenge.examples),
    ]
    prompts = [code_challenge.prompt(text) for _, tasks, _ in groups for text in tasks]
    if review:
        from .program_review import Review, reviewed

        path = ROOT / "adapters" / "n1_review.pt"
        metadata = json.loads((ROOT / "results" / "train_n1_review.json").read_text(encoding="utf8"))
        if metadata["parent"] != checksum or digest(path) != metadata["sha256"]:
            raise ValueError("incompatible review checkpoint")
        data = torch.load(path, weights_only=True, map_location="cpu")
        if data["words"] != model.words or data["parent"] != checksum:
            raise ValueError("invalid token inventory")
        critic = Review(len(data["words"]))
        critic.load_state_dict(data["model"])
        critic.eval()
        responses = iter(reviewed(model, critic, prompts))
    else:
        responses = iter(model.generate(prompts))
    evaluation = dict(
        sha256=checksum,
        seed=seed,
        decoding="greedy",
        attempts=1,
        complexity_checked=False,
        pyodide=json.loads((wasm_judge.ASSETS / "package.json").read_text(encoding="utf8"))["version"],
    )
    if name == "n1_duplex":
        evaluation.update(decoding="inverse_reader", width=model.width)
    if review:
        evaluation.update(decoding="neural_review", width=12, review_sha256=metadata["sha256"])
    if evaluation["pyodide"] != "0.27.7":
        raise RuntimeError("unexpected judge version")
    with sync_playwright() as p:
        browser = p.chromium.launch()
        try:
            if wasm_judge.execute(browser, "def solve(x):\n    return x*x", [[7]]) != {
                "data": [{"value": 49}]
            }:
                raise RuntimeError("execution control failed")
            for group, tasks, examples in groups:
                cases = []
                for j, task in enumerate(tasks):
                    answer, ended = next(responses)
                    tests = list(examples(j, seed=seed))
                    if not tests:
                        raise ValueError("missing test cases")
                    result = wasm_judge.check(browser, answer, tests)
                    result.update(
                        answer=answer,
                        eos=ended,
                        question_sha256=sha256(code_challenge.prompt(task).encode()).hexdigest(),
                    )
                    cases.append(result)
                    print(group, j, result["status"], result["passed"], result["total"], flush=True)
                upper = sum(row["status"] == "small_cases_passed" for row in cases)
                evaluation[group] = dict(
                    cases=cases,
                    pass_upper_bound=upper / len(tasks),
                    parsed=sum(row["status"] not in {"syntax", "missing"} for row in cases),
                    distinct=len(set(row["submission"] for row in cases)),
                )
        finally:
            browser.close()
    out = ROOT / "results" / ("program_" + ("n1_review" if review else name) + ".json")
    out.write_text(json.dumps(evaluation, ensure_ascii=False, indent=2), encoding="utf8")
    if not review and name in ("n1_delta", "n1_phases", "n1_variety", "n1_linked", "n1_duplex"):
        from .program_provenance import inspect

        inspect(name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "name",
        choices=(
            "n1_program",
            "n1_grounded",
            "n1_composition",
            "n1_breadth",
            "n1_algorithms",
            "n1_planning",
            "n1_replay",
            "n1_pairs",
            "n1_delta",
            "n1_phases",
            "n1_variety",
            "n1_linked",
            "n1_duplex",
        ),
    )
    parser.add_argument("--review", action="store_true")
    audit(**vars(parser.parse_args()))
