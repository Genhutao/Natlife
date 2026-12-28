"""Single-user, versioned LoRA updates from explicitly checked interaction results.

Each directory is one skill scope. No writes to the shared Adhara checkpoint.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
from pathlib import Path
import random
import threading
import unicodedata
from uuid import uuid4

import torch

from .batch_decode import chat_many, client_for
from .continual import digest
from .paper_fit import fit


def normalize(s):
    return "".join(unicodedata.normalize("NFKC", s).casefold().split()).rstrip("。.")


def measure(adapter, cases, threads):
    client = client_for(adapter, threads=threads)
    prompts = [[dict(role="user", content=c["query"])] for c in cases]
    outputs = chat_many(client, prompts, limit=32)
    return [
        dict(
            query=c["query"],
            target=c["target"],
            response=a,
            passed=normalize(a) == normalize(c["target"]),
        )
        for c, a in zip(cases, outputs, strict=True)
    ]


def improved(before, after, holdout):
    if not (len(before) == len(after) > holdout >= 4):
        return False
    old = sum(c["passed"] for c in before[:holdout])
    new = sum(c["passed"] for c in after[:holdout])
    keep = all(not x["passed"] or y["passed"] for x, y in zip(before, after))
    return keep and new >= 0.75 * holdout and new > old and any(c["passed"] for c in before[holdout:])


class Experience:
    """Single-writer personal learner. Verified corrections are the only labels."""

    def __init__(self, directory, base, *, controls, threads=3, ceiling=40):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.file = self.directory / "state.json"
        self.lock = threading.RLock()
        self.training = threading.Lock()
        self.threads = threads
        self.ceiling = ceiling
        self.controls = controls
        self.state = dict(
            active=str(Path(base).resolve()),
            sha256=digest(base),
            pending=[],
            used=[],
            history=[],
            canary=None,
        )
        if self.file.exists():
            self.state = json.loads(self.file.read_text(encoding="utf8"))
            if digest(self.state["active"]) != self.state["sha256"]:
                raise ValueError("active weights changed outside this scope")

    def _commit(self):
        tmp = self.file.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.state, ensure_ascii=False, indent=2), encoding="utf8")
        tmp.replace(self.file)

    def route(self, request_id):
        with self.lock:
            canary = self.state["canary"]
            if (
                canary
                and int(hashlib.sha256(request_id.encode()).hexdigest(), 16) % 100 < canary["percent"]
            ):
                return canary["path"]
            return self.state["active"]

    def observe(self, query, output, target, *, verified, version=None):
        """version is the exact adapter used to generate this output."""
        if not verified or not normalize(query) or not normalize(target):
            return False
        with self.lock:
            s = self.state
            success = normalize(output) == normalize(target)
            trial = s["canary"]
            key = normalize(query)
            if trial and version == trial["path"] and key not in s["used"] + trial["seen"]:
                trial["seen"].append(key)
                if not success:
                    self._rollback("failed_canary")
                elif len(trial["seen"]) >= 4:
                    s["history"].append(dict(event="promote", parent=s["active"], path=version))
                    s.update(active=version, sha256=trial["sha256"], canary=None)
                else:
                    trial["percent"] = 50
            elif (
                version == s["active"]
                and not trial
                and s["history"]
                and s["history"][-1]["event"] == "promote"
                and not success
            ):
                self._rollback("regression")
            if (
                not success
                and key not in s["used"]
                and not any(normalize(x["query"]) == key for x in s["pending"] + self.controls)
            ):
                s["pending"].append(dict(query=query, output=output, target=target))
            self._commit()
            return True

    def _rollback(self, reason):
        s = self.state
        if not s["canary"]:
            previous = s["history"][-1]["parent"]
            s.update(active=previous, sha256=digest(previous))
        s["history"].append(dict(event="rollback", reason=reason, restored=s["active"]))
        s["canary"] = None

    async def on_idle(self, interrupted):
        return await asyncio.to_thread(self.review, interrupted)

    def review(self, interrupted=lambda: False):
        if not self.training.acquire(blocking=False):
            return None
        try:
            with self.lock:
                s = self.state
                if s["canary"] or len(s["pending"]) < 16:
                    return None
                parent = s["active"]
                rows = s["pending"][:64]
                mark = len(s["history"])
            random.Random(173 + mark).shuffle(rows)
            n = max(4, len(rows) // 4)
            test = rows[:n] + self.controls
            train = rows[n:]
            if interrupted():
                raise InterruptedError
            before = measure(parent, test, self.threads)
            if interrupted():
                raise InterruptedError
            folder = self.directory / uuid4().hex
            folder.mkdir()
            data = folder / "corrections.jsonl"
            out = folder / "candidate.pt"
            samples = [
                dict(messages=[dict(role="user", content=c["query"])], target=c["target"]) for c in train
            ]
            # Include prior skill examples for replay, never the held-out controls.
            for h in reversed(s["history"][:mark]):
                if h["event"] == "promote":
                    prior = Path(h["path"]).with_name("corrections.jsonl")
                    samples.extend(
                        json.loads(line) for line in prior.read_text(encoding="utf8").splitlines()[:8]
                    )
                    break
            data.write_text(
                "".join(json.dumps(x, ensure_ascii=False) + "\n" for x in samples), encoding="utf8"
            )
            rank = int(torch.load(parent, map_location="cpu", weights_only=True)["r"])
            metrics = fit(
                data,
                out,
                parent=parent,
                rank=max(rank, min(rank + 4, self.ceiling)),
                epochs=4,
                lr=6e-5,
                batch_size=4,
                threads=self.threads,
                interrupted=interrupted,
            )
            if interrupted():
                raise InterruptedError
            after = measure(out, test, self.threads)
            ok = improved(before, after, n)
            event = dict(
                event="canary" if ok else "reject",
                before=before,
                after=after,
                heldout=n,
                parent=parent,
                parent_rank=rank,
                metrics=metrics,
            )
            with self.lock:
                if interrupted() or s["active"] != parent or len(s["history"]) != mark:
                    raise InterruptedError
                s["used"].extend(normalize(r["query"]) for r in rows)
                s["pending"] = s["pending"][len(rows) :]
                s["history"].append(event)
                if ok:
                    s["canary"] = dict(path=str(out.resolve()), sha256=digest(out), percent=10, seen=[])
                self._commit()
            return event
        finally:
            self.training.release()
