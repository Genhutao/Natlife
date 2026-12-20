"""Verify the same specialist routing used by the local Galaxy entry point."""

import argparse
import json
from pathlib import Path

from .continual import digest
from .galaxy_runtime import ADAPTERS, Galaxy
from .transfer_eval import evaluate


def report(context, skills, social, threads, name):
    runtime = Galaxy(context=context, skills=skills, social=social, threads=threads)
    out = {
        "model": "Galaxy v0.1",
        "adapters": {
            key: dict(path=str(value), sha256=digest(value)) for key, value in runtime.adapters.items()
        },
    }
    dest = Path("natlife/results") / f"release_{name}.json"
    for suite in ("persona", "dialogue", "real", "transfer"):
        result = evaluate(runtime, suite)
        out[suite] = result
        for row in result["cases"]:
            inputs = row.get("messages") or [dict(role="user", content=row["query"])]
            row["specialist"] = runtime.prepare(inputs)[0]
        print(suite, result["passed"], result["successes"], flush=True)
        dest.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf8")
    out["audits"] = {str(path): client.fw.finish_audit() for path, client in runtime.clients.items()}
    dest.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("name")
    for key, default in (("context", "galaxy24"), ("skills", "skills36"), ("social", "social_balanced")):
        parser.add_argument("--" + key, type=Path, default=ADAPTERS / (default + ".pt"))
    parser.add_argument("--threads", type=int, default=4)
    report(**vars(parser.parse_args()))
