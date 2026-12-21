"""Produce standalone and cross-writer answers from one public statement.

Both branches lock exactly one answer. No prior answers are loaded. No
candidate is executed or tested during generation. In the combined branch
all AST joins are made exclusively between current model outputs.
"""

import warnings
from dataclasses import dataclass

import torch

from .construct_decode import search
from .construct_flow import read_before_write
from .construct_structure import code_shape
from .induction_codec import encode_arguments, function
from .induction_rank import load_rater
from .induction_weave import restore_names, weave
from .program_model import lex


class MicroWriter:
    """Expose the same next-token interface to the parent's static grammar."""

    def __init__(self, model, codec):
        self.words = codec.words
        self.write_tokens = model.write_tokens


def names_for(pointer, count):
    """Require high-confidence, injective mentions before restoring source names."""
    if len(pointer) < count:
        return []
    result = []
    mass = torch.stack(list(pointer.values())).softmax(-1)
    for i in range(1, count + 1):
        p, j = mass[:, i].max(0)
        if p < 0.75:
            return []
        result.append(list(pointer)[int(j)])
    return result if len(set(result)) == count else []


def clean(raw):
    if len(raw) > 5600 or not raw.strip():
        return None
    try:
        if len(lex(raw)) > 384:
            return None
        form = encode_arguments(raw)
        if not form or not code_shape(form).valid or read_before_write(form):
            return None
        if not code_shape(raw).valid or read_before_write(raw):
            return None
        return form
    except (ValueError, IndexError, RecursionError, OverflowError):
        return None


@dataclass
class Candidate:
    form: str
    text: str
    source: str
    score: float = 0.0


class Population:
    def __init__(self):
        self.members = {}
        self.rejected = 0
        self.duplicates = 0

    def add(self, text, ended, source):
        form = clean(text) if ended else None
        if not form:
            self.rejected += 1
            return
        if form in self.members:
            self.duplicates += 1
            return
        self.members[form] = Candidate(form, text, source)

    def rate(self, rater, prepared, i):
        if not self.members:
            return []
        scores = rater.score(prepared, i, list(self.members))
        for c, value in zip(self.members.values(), scores.tolist(), strict=True):
            c.score = value
        return sorted(self.members.values(), key=lambda c: -c.score)


def answer(candidates, info, table, alternative):
    if not candidates:
        return alternative[0], bool(alternative[1]), dict(info, chosen="unfiltered", viable=0)
    best = candidates[0]
    text = best.text
    if best.source != "lexical":
        shape = function(best.form)
        guessed = names_for(table, len(shape.args.args))
        text = restore_names(best.form, guessed)
    score_delta = best.score - candidates[1].score if len(candidates) > 1 else None
    diag = dict(
        info,
        chosen=best.source,
        viable=len(candidates),
        score=round(best.score, 5),
        gap=round(score_delta, 5) if score_delta is not None else None,
        assigned_names=text != best.text,
    )
    return text, True, diag


class Composer:
    def __init__(self, rater, previous, width=16):
        self.rater = rater
        self.previous = previous
        self.micro = MicroWriter(rater.net, rater.codec)
        self.width = width

    def local_proposals(self, prepared):
        memory = prepared[0]
        group = search(self.micro, memory, self.width, 256)
        # A second pass uses the identical writer and question, marginalising
        # the predicted vocabulary prior. It is never a second submission.
        weakened = list(memory)
        weakened[4] = torch.zeros_like(memory[4])
        loose = search(self.micro, tuple(weakened), max(4, self.width // 2), 256)
        return group, loose

    def old_proposals(self, texts):
        from .construct_model import bags
        from .construct_structure import question_grams
        from .duplex_review import summary
        from .timeline import batch_text

        model = self.previous
        writer = model.duplex.writer
        memory, _, plan = writer.read_parts(*batch_text(texts))
        code = summary(memory)
        q = model.model.question(code, bags([question_grams(t) for t in texts]))
        beam = search(writer, memory, model.width, 384)
        greedy = writer.generate(texts, limit=384)
        raw = []
        for i, (proposals, one) in enumerate(zip(beam, greedy, strict=True)):
            local = tuple(x[i : i + 1] for x in memory)
            leader = model.choose(code[i : i + 1], q[i : i + 1], local, plan[i : i + 1], proposals, 384)
            raw.append([leader[:2], one, *proposals])
        return raw

    @torch.inference_mode()
    def generate(self, texts):
        if not texts or len(texts) > 4:
            raise ValueError("invalid batch size")
        prepared = self.rater.read(texts)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", SyntaxWarning)
            proposals, free = self.local_proposals(prepared)
            previous = self.old_proposals(texts) if self.previous else None
            for i, (primary, loose) in enumerate(zip(proposals, free, strict=True)):
                names = prepared[1][2][i]
                pool = Population()
                for group, label in ((primary, "micro"), (loose, "ablated")):
                    for text, end in group:
                        pool.add(text, end, label)
                individual = pool.rate(self.rater, prepared, i)
                stats = dict(
                    beam=len(primary),
                    alternative=len(loose),
                    rejected=pool.rejected,
                    duplicates=pool.duplicates,
                )
                result = answer(individual, stats, names, primary[0])
                if previous is None:
                    yield result, None
                    continue
                for text, end in previous[i]:
                    pool.add(text, end, "lexical")
                parents = pool.rate(self.rater, prepared, i)
                before = len(parents)
                for text in weave([v.form for v in parents[:18]], max_joins=28):
                    pool.add(text, True, "weave")
                children = pool.rate(self.rater, prepared, i)
                details = dict(
                    stats,
                    old=len(previous[i]),
                    parents=before,
                    added=len(children) - before,
                    duplicates=pool.duplicates,
                    rejected=pool.rejected,
                    changed=bool(
                        children and (not individual or children[0].form != individual[0].form)
                    ),
                )
                yield result, answer(children, details, names, previous[i][0])


def load_composer():
    from .construct_decode import load_construct

    previous, meta = load_construct()
    rater, report = load_rater()
    return Composer(rater, previous), dict(
        weights=report["sha256"],
        writer=report["parent"],
        interface=report["roles"],
        previous=meta["sha256"],
        training=report["training"],
        prior_stream=meta["stream"],
    )
