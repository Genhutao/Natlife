"""Fuse local instructional evidence with a constrained neural writer and neural edits."""

import torch

from .construct_decode import Construct, load_construct, search
from .construct_model import bags, graphs
from .construct_projection import load_projection
from .construct_structure import question_grams
from .duplex_review import summary
from .program_model import BOS, EOS, PAD
from .timeline import batch_text


class ProjectedConstruct(Construct):
    def __init__(self, base, projection):
        super().__init__(base.duplex, base.model, base.width)
        self.projection = projection

    def projected_choice(self, memory, q, x, proposals, leader, greedy):
        """Rerank viable beams, keeping both the learned edit and the original greedy path alive."""
        texts = {}
        for text, ended in [*proposals, leader[:2], greedy]:
            if ended and text not in texts:
                draft = self.draft(text, ended)
                if draft.shape.valid:
                    texts[text] = draft
        if not texts:
            return leader
        candidates = list(texts.values())
        profile = self.projection.compare(x, list(texts))[0] * self.projection.factor
        graph = self.model.alignment(q, graphs([c.shape.graph for c in candidates]))[0]
        argc = self.model.arity(q).log_softmax(-1)[0]
        local = []
        for c, lp in zip(candidates, self.local_scores(q, candidates), strict=True):
            n = len(c.shape.slots)
            lexical = -2.
            if n:
                ids = torch.tensor([c.tokens[i] for i, _ in c.shape.slots])
                lexical = float(lp[torch.arange(n), ids].clamp_min(-10.).sum()) / n ** 0.7
            arity = len(c.shape.args)
            local.append(lexical + (float(argc[arity - 1]) if 1 <= arity <= 8 else -10.))
        width = max(len(c.tokens) for c in candidates)
        code = torch.tensor([[BOS, *c.tokens, EOS] + [PAD] * (width - len(c.tokens)) for c in candidates])
        lm = []
        for row in code.split(8):
            repeated = tuple(k.expand(len(row), *k.shape[1:]) for k in memory)
            logits = self.duplex.writer.write_tokens(repeated, row[:, :-1])[0].log_softmax(-1)
            ground = row[:, 1:]
            logp = logits.gather(-1, ground.unsqueeze(-1)).squeeze(-1)
            lm.append(logp.masked_fill(ground.eq(PAD), 0).sum(1) / ground.ne(PAD).sum(1).pow(0.7))
        prior = torch.cat(lm) + 0.10 * graph + 0.20 * torch.tensor(local)
        winner = int((prior + profile).argmax())
        best = candidates[winner]
        diag = dict(leader[2])
        diag.update(viable=len(candidates), selected_arity=len(best.shape.args),
                    selected_edit=diag["selected_edit"] if best.text == leader[0] else "",
                    errors=best.shape.errors, unresolved=best.shape.unresolved,
                    chose_greedy=best.text == greedy[0], changed_from_construct=best.text != leader[0],
                    changed_by_heads=winner != int(torch.cat(lm).argmax()),
                    changed_by_projection=winner != int(prior.argmax()))
        return best.text, best.ended, diag

    @torch.inference_mode()
    def generate(self, questions, limit=384):
        if not questions or limit < 1:
            raise ValueError("empty batch or limit")
        writer = self.duplex.writer
        answers = []
        for start in range(0, len(questions), 4):
            texts = questions[start:start + 4]
            memory, _, plan = writer.read_parts(*batch_text(texts))
            ctx = summary(memory)
            semantic = self.model.question(ctx, bags([question_grams(t) for t in texts]))
            local_text = self.projection.encode(texts)
            beam = search(writer, memory, self.width, limit)
            greedy = writer.generate(texts, limit=limit)
            for i, proposals in enumerate(beam):
                data = tuple(part[i:i + 1] for part in memory)
                q = semantic[i:i + 1]
                leader = self.choose(ctx[i:i + 1], q, data, plan[i:i + 1], proposals, limit)
                answers.append(self.projected_choice(data, q, local_text[i:i + 1], proposals, leader, greedy[i]))
        return answers


def load_blend():
    base, stats = load_construct()
    transfer, meta = load_projection(stats["sha256"])
    return ProjectedConstruct(base, transfer), stats, meta
