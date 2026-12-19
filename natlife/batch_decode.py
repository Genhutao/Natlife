"""Greedy CPU evaluation of variable-length Adhara prompts with shared weight reads.

The prefill uses the upstream model. Decode is a single token at each row's
own position with explicit masking of right padding and local windows.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from .adhara_lora import fold_for_inference
from .context_eval import AdharaClient
from .distill import messages_to_prompt_ids


def client_for(adapter, threads=4):
    client = AdharaClient(lora_path=adapter, threads=threads)
    fold_for_inference(client.fw.model)
    client.fw.digest_before = client.fw.state_digest()
    client.fw.live_digest_before = client.fw.live_digest()
    return client


def _decode_one(model, tokens, pos, cache, affect, mods, rope, step):
    x = model.tok_emb(tokens[:, None])
    batch = len(pos)
    cos, sin = [m[pos][:, None, None, :] for m in rope]
    sign = cos.new_tensor([-1.0, 1.0]).repeat(cos.shape[-1] // 2)
    width = cache[0][0].size(2) + 1
    idx = torch.arange(width)
    valid = (idx < (pos - step)[:, None]) | (idx >= width - 1 - step)
    ages = torch.where(idx < width - 1 - step, pos[:, None] - idx, width - 1 - idx)

    def rotate(t):
        z = t.view(batch, 1, -1, cos.size(-1)).transpose(1, 2)
        return z * cos + z.unflatten(-1, (-1, 2)).flip(-1).flatten(-2) * sign * sin

    for layer, block in enumerate(model.blocks):
        a = block.attn
        shift, scale, sh2, sc2, sh3, sc3 = mods[layer]
        h = block._modulate(block.norm1(x), shift, scale)
        q, k, v = a.qkv_proj(h).split([a.q_dim, a.kv_dim, a.kv_dim], dim=-1)
        q, k = rotate(q), rotate(k)
        v = v.view(batch, 1, a.n_kv_heads, a.head_dim).transpose(1, 2)
        k = torch.cat((cache[layer][0], k), dim=2)
        v = torch.cat((cache[layer][1], v), dim=2)
        cache[layer] = (k, v)
        mask = valid if not a.window_size else valid & (ages < a.window_size)
        attn = F.scaled_dot_product_attention(
            q,
            k.repeat_interleave(a.n_rep, 1),
            v.repeat_interleave(a.n_rep, 1),
            attn_mask=mask[:, None, None, :],
        )
        x = x + a.o_proj(attn.transpose(1, 2).reshape(batch, 1, -1))
        h = block._modulate(block.norm2(x), sh2, sc2)
        mem, _ = block.memory(h, affect, use_live_memory=False)
        x = block._memory_residual(x, mem, sh3, sc3)
    return model.lm_head(model.final_norm(x)[:, 0])


@torch.no_grad()
def greedy(fw, prompts, limit=48):
    from neural.tokenizer import EOS_ID, SEP_ID, USER_ID, PAD_ID

    model = fw.model
    assert not model.training
    lengths = torch.tensor([len(p) for p in prompts])
    max_len = int(lengths.max())
    for p in prompts:
        fw._check_prompt(p, limit)
    # The upstream implementation trims local caches and changes RoPE
    # buckets on longer inputs. Use native generation for those batches.
    if max_len + limit > model.config.max_seq_len or any(
        (0 < b.attn.window_size < max_len) or len(b.ffn.micro_experts) for b in model.blocks
    ):
        return [
            model.generate(
                p, max_new_tokens=limit, temperature=0.0, repetition_penalty=1.0, use_live_memory=False
            )["new_token_ids"]
            for p in prompts
        ]
    ids = torch.nn.utils.rnn.pad_sequence(
        [torch.tensor(p) for p in prompts], batch_first=True, padding_value=PAD_ID
    )
    keep = model.lm_head.register_forward_pre_hook(
        lambda _, xs: (xs[0][torch.arange(len(lengths)), lengths - 1],)
    )
    try:
        out = model(ids, use_live_memory=False)
    finally:
        keep.remove()
    logits = out["logits"]
    cache = list(out["present_kv"])
    affect = model._normalize_affect(None, len(prompts), ids.device, logits.dtype)
    emb = model.affect_encoder(affect)
    mods = [b.affect_mod(emb).chunk(6, -1) for b in model.blocks]
    rope = model._get_rope(max_len + limit, 0, ids.device)
    answers = [[] for _ in prompts]
    done = set()
    for i in range(limit):
        logits[:, PAD_ID] = -torch.inf
        tok = logits.argmax(-1)
        for j, t in enumerate(tok.tolist()):
            if t in (EOS_ID, USER_ID, SEP_ID):
                done.add(j)
            elif j not in done:
                answers[j].append(t)
        if len(done) == len(prompts) or i + 1 == limit:
            break
        logits = _decode_one(model, tok, lengths + i, cache, affect, mods, rope, i)
    return answers


def chat_many(client, messages, limit=48, batch_size=10):
    fw = client.fw
    prompts = [messages_to_prompt_ids(fw.tokenizer, m) for m in messages]
    order = sorted(range(len(messages)), key=lambda i: len(prompts[i]))
    answers = [""] * len(messages)
    for start in range(0, len(order), batch_size):
        batch = order[start : start + batch_size]
        tokens = greedy(fw, [prompts[i] for i in batch], limit)
        for index, ids in zip(batch, tokens):
            answers[index] = fw.tokenizer.decode(ids).strip()
    return answers
