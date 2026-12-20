"""Regression against five individually reviewed, immutable outputs. No general execution endpoint."""

import hashlib
import json
from pathlib import Path

from .code_challenge import TASKS, parse, prompt

REVIEWED = {
    0: ("5a2a89cc851701aff7004e8451fa9e25383766d699e73bc7028451e8cd81d8a0", ([5], 3), 1),
    4: ("0ab1cb45b65dc54155ab75671cb4173bb186d0c4f9949b993a34bcbd58f2ac69", ("ab", "ba"), False),
    6: ("f2ddfa8a8ea55ae4b13c13991d11db838ba076bd9b8afd05d3204f70b3e803c1", ("foo", ["foo"]), [0]),
    8: ("67462b214d9d71862703ff45527cfb3ac2f3a632af947fe2e5212e7a487d59f4", ([1, 4], 1), 3),
    9: ("d509ba0957bef05dc87d3b8ff91f9daef84c512c58742b5c4a3a4ec898e63dcc", ([1], 1, 1), 1),
}


def run():
    folder = Path(__file__).with_name("results")
    report = json.loads((folder / "code_python40.json").read_text(encoding="utf8"))
    tests = []
    for i, (t, case) in enumerate(zip(TASKS, report["cases"], strict=True)):
        assert case["question"] == prompt(t)
        src = case["answer"]
        if parse(src) != "requires_judge":
            tests.append(dict(id=i, failure=parse(src)))
            continue
        sha, args, expected = REVIEWED[i]
        if hashlib.sha256(src.encode()).hexdigest() != sha:
            raise ValueError("Unreviewed code")
        ns = {}
        try:
            exec(compile(src, "<reviewed>", "exec"), ns)
            actual = ns["solve"](*args)
        except (TypeError, ImportError, IndexError, NameError) as e:
            actual = type(e).__name__
        assert actual != expected
        tests.append(dict(id=i, args=args, expected=expected, actual=actual))
    summary = dict(adapter_sha=report["sha256"], counterexamples=tests, failed=len(tests))
    (folder / "code_counterexamples.json").write_text(json.dumps(summary, indent=2), encoding="utf8")
    print("failures", len(tests))


if __name__ == "__main__":
    run()
