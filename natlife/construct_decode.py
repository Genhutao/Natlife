"""Constrained neural decoding, static diagnostics and learned local edits.

No training program, example, reference code or interpreter is available to decoding.
"""

import ast
import json
import warnings
from dataclasses import dataclass
from functools import lru_cache

import torch
from torch.nn import functional as F

from .compositional_code import load_contextual
from .concept_train import ROOT
from .construct_flow import read_before_write
from .construct_model import Construction, bags, graphs
from .construct_structure import CONDITIONS, OPERATORS, code_shape, neighborhoods, question_grams
from .continual import digest
from .duplex_review import rank, summary
from .program_model import BOS, EOS, PAD, UNK, lex
from .timeline import batch_text


def possible_line(prefix, next_indent):
    """Check a completed physical line in the same single-line style as the lexical corpus."""
    if not prefix.strip():
        return False
    if next_indent is not None:
        line = prefix.rsplit("\n", 1)[-1]
        indent = len(line) - len(line.lstrip(" "))
        if line.rstrip().endswith(":"):
            if next_indent <= indent:
                return False
            prefix += "\n" + " " * next_indent + "pass"
        elif next_indent > indent:
            return False
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", SyntaxWarning)
        try:
            tree = ast.parse(prefix)
        except (SyntaxError, ValueError, OverflowError, RecursionError):
            return False
    return next_indent is not None or any(
        isinstance(n, ast.FunctionDef) and n.name == "solve" for n in tree.body
    )


def search(writer, memory, width, limit):
    """Run a batched neural beam. Only a line boundary triggers the Python parser."""
    size = memory[0].size(0)
    words = writer.words
    vocab = len(words)
    bundle = tuple(x.repeat_interleave(width, 0) for x in memory)
    previous = torch.full((size * width, 1), BOS, dtype=torch.long)
    logp = torch.full((size, width), -torch.inf)
    logp[:, 0] = 0.
    state = None
    done = torch.zeros(size, width, dtype=torch.bool)
    prefixes = [[""] * width for _ in range(size)]
    legal = lru_cache(maxsize=4096)(possible_line)
    for _ in range(limit):
        logits, h = writer.write_tokens(bundle, previous, state)
        step = logits[:, 0].log_softmax(-1).view(size, width, vocab)
        step[:, :, [PAD, BOS, UNK]] = -torch.inf
        step.masked_fill_(done[:, :, None], -torch.inf)
        step[:, :, PAD].masked_fill_(done, 0.)
        joint = step + logp[:, :, None]
        scores, choices = joint.flatten(1).topk(min(4 * width, vocab), -1)
        all_prefixes, picked, ended, cost = [], [], [], []
        for old, indices, values in zip(prefixes, choices.tolist(), scores.tolist(), strict=True):
            accepted, invalid = [], []
            for index, value in zip(indices, values, strict=True):
                if value == -float("inf"):
                    break
                origin, token = divmod(index, vocab)
                text = old[origin]
                word = words[token]
                if token == EOS and not legal(text, None):
                    invalid.append((index, text, True, value - 12.))
                    continue
                if word.startswith("\n") and not legal(text, len(word) - 1):
                    invalid.append((index, text + word, False, value - 12.))
                    continue
                finish = token in (EOS, PAD)
                accepted.append((index, text if finish else text + word, finish, value))
                if len(accepted) == width:
                    break
            # If all high probability beams fail, keep the writer's own hypotheses for diagnosis.
            accepted.extend(invalid[:width - len(accepted)])
            if not accepted:
                raise RuntimeError("empty live beam")
            while len(accepted) < width:
                i, text, stop, _ = accepted[0]
                accepted.append((i, text, stop, -float("inf")))
            ids, seq, stop, val = zip(*accepted, strict=True)
            all_prefixes.append(seq)
            picked.append(ids)
            ended.append(stop)
            cost.append(val)
        prefixes = all_prefixes
        choice = torch.tensor(picked)
        done = torch.tensor(ended)
        logp = torch.tensor(cost)
        if done.all():
            break
        location = (choice // vocab + width * torch.arange(size)[:, None]).flatten()
        state = tuple(t.index_select(1, location) for t in h)
        previous = choice.remainder(vocab).reshape(-1, 1)
    legal.cache_clear()
    return [list(zip(row, flags, strict=True)) for row, flags in zip(prefixes, done.tolist(), strict=True)]


@dataclass
class Draft:
    text: str
    ended: bool
    tokens: list
    shape: object
    edit: str = ""


def substitutions(draft, scores, words, index):
    """Propose bound names or high confidence operator replacements from masked probabilities."""
    tokens = lex(draft.text)
    unresolved, guesses = {}, []
    for row, (position, role) in enumerate(draft.shape.slots):
        raw = tokens[position]
        word = raw.strip()
        if role == "reference" and word in draft.shape.unresolved:
            unresolved.setdefault(word, []).append((row, position))
        elif role in ("condition", "operator") and not draft.shape.unresolved:
            confidence, choice = scores[row].max(0)
            alt = words[int(choice)]
            group = CONDITIONS if role == "condition" else OPERATORS
            gain = float(confidence - scores[row, draft.tokens[position]])
            if (gain > 4.2 and float(confidence) > -0.075 and alt.strip() in group
                    and alt.strip() != word and raw.startswith(" ") == alt.startswith(" ")):
                guesses.append((gain, position, alt))
    if unresolved:
        revised = list(tokens)
        for rows in unresolved.values():
            choices = []
            for target in draft.shape.bindings:
                names = [(" " if tokens[pos].startswith(" ") else "") + target for _, pos in rows]
                if all(w in index for w in names):
                    score = sum(float(scores[j, index[w]]) for (j, _), w in zip(rows, names, strict=True))
                    choices.append((score, target, names))
            if choices:
                _, _, names = max(choices)
                for (_, pos), name in zip(rows, names, strict=True):
                    revised[pos] = name
        if tokens != revised:
            yield "".join(revised), "binding"
    for _, pos, alternative in sorted(guesses, reverse=True)[:2]:
        trial = list(tokens)
        trial[pos] = alternative
        yield "".join(trial), "operator"



class Construct:
    def __init__(self, duplex, model, width=16):
        self.duplex = duplex.eval()
        self.model = model.eval()
        self.width = width
        self.index = {w: i for i, w in enumerate(duplex.writer.words)}

    def draft(self, source, ended, edit=""):
        ids = [self.index.get(tok, UNK) for tok in lex(source)]
        shape = code_shape(source)
        if not shape.errors and read_before_write(source):
            shape.errors = ("read_before_write",)
        return Draft(source, ended, ids, shape, edit)

    def local_scores(self, query, drafts):
        patches = [neighborhoods(c.tokens, c.shape.slots) for c in drafts]
        joined = [p for row in patches for p in row]
        if not joined:
            return [None] * len(patches)
        data = torch.tensor(joined)
        scores = torch.cat([self.model.predict(query, section[None])[0].log_softmax(-1)
                            for section in data.split(384)])
        return scores.split([len(row) for row in patches])

    def choose(self, context, query, memory, plan, proposals, limit):
        writer = self.duplex.writer
        choices = {}
        for text, ended in proposals:
            if text not in choices:
                choices[text] = self.draft(text, ended)
        initial = list(choices.values())
        local = self.local_scores(query, initial)
        for draft, logits in zip(initial, local, strict=True):
            if logits is None or draft.shape.errors or not draft.ended:
                continue
            for text, edit in substitutions(draft, logits, writer.words, self.index):
                if text in choices:
                    continue
                changed = self.draft(text, True, edit)
                if len(changed.tokens) < limit and changed.shape.valid and UNK not in changed.tokens:
                    choices[text] = changed
        candidates = list(choices.values())
        # Static validity has precedence over statistical ranking, without rewriting a failed beam.
        valid = [c for c in candidates if c.ended and c.shape.valid]
        pool = valid or candidates
        shape = self.model.alignment(query, graphs([c.shape.graph for c in pool]))[0]
        number = self.model.arity(query).log_softmax(-1)[0]
        support = []
        for c, lp in zip(pool, self.local_scores(query, pool), strict=True):
            amount = len(c.shape.slots)
            value = -2.
            if amount:
                targets = torch.tensor([c.tokens[i] for i, _ in c.shape.slots])
                value = float(lp[torch.arange(amount), targets].clamp_min(-10.).sum()) / amount ** 0.7
            argc = len(c.shape.args)
            support.append(0.23 * value + (0.20 * float(number[argc - 1]) if 1 <= argc <= 8 else -3.))
        width = max(len(c.tokens) + 2 for c in pool)
        rows = [[BOS, *c.tokens] + ([EOS] if c.ended else []) for c in pool]
        code = torch.tensor([r + [PAD] * (width - len(r)) for r in rows])
        joint = []
        for x in code.split(8):
            shared = tuple(k.expand(len(x), *k.shape[1:]) for k in memory)
            output = writer.write_tokens(shared, x[:, :-1])[0].log_softmax(-1)
            labels = x[:, 1:]
            prob = output.gather(-1, labels.unsqueeze(-1)).squeeze(-1)
            joint.append(prob.masked_fill(labels.eq(PAD), 0).sum(1))
        credible, arity, _, agree = self.duplex.reader(code, context)
        complete = torch.tensor([[c.ended for c in pool]])
        neural = rank(torch.cat(joint)[None], complete, code.ne(PAD).sum(1)[None],
                      credible, agree, plan[:, :8], arity)[0]
        total = neural + 0.23 * shape + torch.tensor(support)
        best = pool[int(total.argmax())]
        diag = dict(generated=len(initial), edits=len(candidates) - len(initial), viable=len(valid),
                    selected_edit=best.edit, errors=best.shape.errors, unresolved=best.shape.unresolved,
                    selected_arity=len(best.shape.args), changed_by_heads=int(neural.argmax()) != int(total.argmax()))
        return best.text, best.ended, diag

    @torch.inference_mode()
    def generate(self, questions, limit=384):
        if not questions or limit < 1 or not 1 <= self.width < len(self.index):
            raise ValueError("invalid search")
        result = []
        writer = self.duplex.writer
        for start in range(0, len(questions), 4):
            texts = questions[start:start + 4]
            memory, _, plan = writer.read_parts(*batch_text(texts))
            ctx = summary(memory)
            query = self.model.question(ctx, bags([question_grams(t) for t in texts]))
            proposals = search(writer, memory, self.width, limit)
            for i, candidates in enumerate(proposals):
                one = tuple(k[i:i+1] for k in memory)
                result.append(self.choose(ctx[i:i+1], query[i:i+1], one, plan[i:i+1], candidates, limit))
        return result


def load_construct():
    report = json.loads((ROOT / "results/construct_train.json").read_text(encoding="utf8"))
    path = ROOT / "adapters/construct_n1.pt"
    parent = ROOT / "adapters/n1_duplex.pt"
    if digest(path) != report["sha256"] or digest(parent) != report["parent"]:
        raise ValueError("model digest changed")
    if any(digest(ROOT / p) != sha for p, sha in report["files"].items()):
        raise ValueError("training source changed")
    ck = torch.load(path, weights_only=True, map_location="cpu")
    if ck["parent"] != report["parent"] or ck["architecture"] != "construct-v1":
        raise ValueError("architecture or parent mismatch")
    duplex = load_contextual(parent)
    net = Construction(len(duplex.writer.words), duplex.writer.writer.hidden_size)
    net.load_state_dict(ck["model"])
    return Construct(duplex, net), report
