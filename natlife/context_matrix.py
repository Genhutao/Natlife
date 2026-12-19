"""Run both existing context suites, batching independent conversations only."""

import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor, Future
from pathlib import Path
from queue import Empty, Queue

from . import context_eval, context_eval_v2
from .batch_decode import greedy, client_for
from .continual import digest
from .context_eval import GenerationResult
from .distill import messages_to_prompt_ids


class Batch:
    def __init__(self, fw):
        self.fw = fw
        self.pending = Queue()
        self.failure = None

    def chat(self, messages, *, max_tokens):
        future = Future()
        self.pending.put((messages, max_tokens, future))
        while True:
            if self.failure:
                raise self.failure
            try:
                return future.result(timeout=0.5)
            except TimeoutError:
                continue

    def serve(self):
        prompts = []
        while True:
            try:
                messages, n, future = self.pending.get(timeout=0.08)
            except Empty:
                break
            prompts.append((messages_to_prompt_ids(self.fw.tokenizer, messages), n, future))
        prompts.sort(key=lambda t: len(t[0]))
        while prompts:
            batch = [prompts.pop(0)]
            while prompts and len(batch) < 12 and (len(prompts[0][0]) * (len(batch) + 1) <= 3600):
                batch.append(prompts.pop(0))
            start = time.perf_counter()
            answers = greedy(self.fw, [x[0] for x in batch], max(x[1] for x in batch))
            for (p, n, f), a in zip(batch, answers, strict=True):
                text = self.fw.tokenizer.decode(a[:n]).strip()
                f.set_result(
                    GenerationResult(text, len(p), len(a[:n]), round(time.perf_counter() - start, 3), {})
                )


def matrix(name, adapter, *, patch_only=False, threads=3):
    client = client_for(adapter, threads)
    batch = Batch(client.fw)
    configs = [
        ("star", context_eval, (0, 4, 8, 16, 24)),
        ("cloud", context_eval_v2, (0, 8, 16, 24, 32, 48)),
    ]
    strategies = ("patch_memory",) if patch_only else context_eval.STRATEGIES
    futures = []
    results = {}
    start = time.monotonic()
    with ThreadPoolExecutor(max_workers=64) as pool:
        for label, mod, dist in configs:
            result = dict(
                model=name,
                backend="adhara-batched",
                note="latency per shared batch, not a single-stream benchmark",
                adapter=str(adapter),
                sha256=digest(adapter) if adapter else None,
                continuation=dict(strategies={}),
                forgetting=dict(distances=dist, strategies={}),
                concept=dict(strategies={}),
            )
            results[label] = result
            for s in strategies:
                for kind in ("continuation", "concept", "forgetting"):
                    result[kind]["strategies"][s] = {}
                    for n in dist if kind == "forgetting" else (None,):
                        future = pool.submit(
                            getattr(mod, "run_" + kind),
                            batch,
                            name,
                            strategies=[s],
                            **({} if n is None else dict(distances=(n,))),
                        )
                        futures.append((future, result, kind, s))
        try:
            while any(not t[0].done() for t in futures):
                batch.serve()
            for f, result, kind, s in futures:
                result[kind]["strategies"][s].update(f.result()["strategies"][s])
        except BaseException as exc:
            batch.failure = exc
            raise
    audit = client.fw.finish_audit()
    for label, report in results.items():
        summary = context_eval.summarize(report)
        report.update(
            summary=summary, audit=audit, total_matrix_seconds=round(time.monotonic() - start, 2)
        )
        path = Path("natlife/results") / f"context_{label}_{name}.json"
        path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf8")
        print(label, {k: v["patch_memory"] for k, v in summary.items()})
        print(
            [
                q["response"]
                for kind in ("continuation", "concept")
                for q in report[kind]["strategies"]["patch_memory"]["queries"]
            ]
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("name")
    p.add_argument("--adapter", type=Path)
    p.add_argument("--patch-only", action="store_true")
    p.add_argument("--threads", type=int, default=3)
    matrix(**vars(p.parse_args()))
