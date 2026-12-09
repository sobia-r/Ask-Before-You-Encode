"""Model pieces shared by the push baseline (Phase 2) and the pull model (Phase 3).

- PreviewAdapter: one cheap preview vector -> one LLM token.
- BudgetProjector: 64 learned latents read the frozen encoder features with
  cross-attention; latents only see earlier latents (causal), so the first K
  outputs are identical whatever K is. One forward gives every budget at once,
  and Matryoshka training (random K per slot) teaches the prefix to carry the most.
- MultimodalLM: Qwen2.5 + LoRA with those modules; multimodal embeddings replace
  placeholder tokens in the input in order.
"""
from types import SimpleNamespace

import torch
import torch.nn as nn
import torch.nn.functional as F

K_MAX = 64
BUDGETS = (8, 16, 32, 64)


class PreviewAdapter(nn.Module):
    def __init__(self, d_in, d_llm):
        super().__init__()
        self.net = nn.Sequential(nn.LayerNorm(d_in), nn.Linear(d_in, d_llm), nn.GELU(), nn.Linear(d_llm, d_llm))

    def forward(self, x):  # (n, d_in) -> (n, d_llm)
        return self.net(x)


class LatentBlock(nn.Module):
    def __init__(self, d, heads):
        super().__init__()
        self.n1, self.n2, self.n3 = nn.LayerNorm(d), nn.LayerNorm(d), nn.LayerNorm(d)
        self.self_attn = nn.MultiheadAttention(d, heads, batch_first=True)
        self.cross_attn = nn.MultiheadAttention(d, heads, batch_first=True)
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))

    def forward(self, z, mem, mem_pad, causal):
        h = self.n1(z)
        z = z + self.self_attn(h, h, h, attn_mask=causal, need_weights=False)[0]
        z = z + self.cross_attn(self.n2(z), mem, mem, key_padding_mask=mem_pad, need_weights=False)[0]
        return z + self.mlp(self.n3(z))


class BudgetProjector(nn.Module):
    """Encoder features (n, T, d_enc) -> (n, K_MAX, d_llm); take [:, :K] for budget K."""

    def __init__(self, d_enc, d_llm, d=512, heads=8, layers=2, n_latents=K_MAX):
        super().__init__()
        self.inp = nn.Sequential(nn.LayerNorm(d_enc), nn.Linear(d_enc, d))
        self.latents = nn.Parameter(torch.randn(n_latents, d) * 0.02)
        self.q_film = nn.Linear(d_llm, 2 * d)  # optional question conditioning (pull model)
        nn.init.zeros_(self.q_film.weight)
        nn.init.zeros_(self.q_film.bias)
        self.blocks = nn.ModuleList(LatentBlock(d, heads) for _ in range(layers))
        self.out = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d_llm))
        self.register_buffer("causal", torch.triu(torch.ones(n_latents, n_latents, dtype=torch.bool), 1), persistent=False)

    def forward(self, feats, pad_mask=None, q=None):
        mem = self.inp(feats)
        z = self.latents.unsqueeze(0).expand(len(feats), -1, -1)
        if q is not None:
            scale, shift = self.q_film(q).unsqueeze(1).chunk(2, -1)
            z = z * (1 + scale) + shift
        for blk in self.blocks:
            z = blk(z, mem, pad_mask, self.causal)
        return self.out(z)


class MultimodalLM(nn.Module):
    def __init__(self, llm, d_img_prev, d_aud_prev, d_img_enc=768, d_aud_enc=512):
        super().__init__()
        self.llm = llm
        d = llm.config.hidden_size
        self.img_prev = PreviewAdapter(d_img_prev, d)
        self.aud_prev = PreviewAdapter(d_aud_prev, d)
        self.img_proj = BudgetProjector(d_img_enc, d)
        self.aud_proj = BudgetProjector(d_aud_enc, d)
        # New tokens are rescaled to the typical norm of Qwen's word embeddings. Without this, freshly
        # initialised projector outputs are far larger than text embeddings and the LLM learns to ignore them.
        with torch.no_grad():
            text_norm = llm.get_input_embeddings().weight.float().norm(dim=-1).median()
        self.register_buffer("text_norm", text_norm.reshape(()), persistent=False)
        self.mm_scale = nn.Parameter(torch.ones(()))

    def trainable_modules(self):
        return [self.img_prev, self.aud_prev, self.img_proj, self.aud_proj]

    def mm_embeddings(self, mm):
        """mm: dict of tensors describing every multimodal token in the batch, in placeholder order.

        mm["img_prev"] (a, d) and mm["aud_prev"] (b, d): preview vectors.
        mm["img_full"] (c, 196, 768), mm["img_k"] (c,): photos to encode at budget K.
        mm["aud_full"] (e, 375, 512), mm["aud_pad"] (e, 375) bool, mm["aud_k"] (e,).
        mm["order"]: list of (kind, row) giving, per placeholder group, which source fills it.
        Returns (n_placeholders, d) in order.
        """
        parts = {}
        if len(mm["img_prev"]):
            parts["img_prev"] = self.img_prev(mm["img_prev"])
        if len(mm["aud_prev"]):
            parts["aud_prev"] = self.aud_prev(mm["aud_prev"])
        if len(mm["img_full"]):
            parts["img_full"] = self.img_proj(mm["img_full"])
        if len(mm["aud_full"]):
            parts["aud_full"] = self.aud_proj(mm["aud_full"], pad_mask=mm["aud_pad"])
        out = []
        for kind, row, k in mm["order"]:
            if kind.endswith("prev"):
                out.append(parts[kind][row:row + 1])
            else:
                out.append(parts[kind][row, :k])
        if not out:
            return None
        x = torch.cat(out)
        return F.normalize(x.float(), dim=-1) * (self.text_norm * self.mm_scale)

    def forward(self, input_ids, attention_mask, labels, mm, placeholder_id):
        emb = self.llm.get_input_embeddings()(input_ids)
        mm_emb = self.mm_embeddings(mm)
        if mm_emb is not None:
            pos = (input_ids == placeholder_id).nonzero(as_tuple=True)
            assert len(pos[0]) == len(mm_emb), (len(pos[0]), len(mm_emb))
            emb = emb.clone()
            emb[pos] = mm_emb.to(emb.dtype)
        # Vocabulary scores only where the loss needs them (answer tokens). Scoring every position
        # of every sequence over 152k words took ~3 GB per batch and ran the T4 out of memory.
        base = self.llm.get_base_model() if hasattr(self.llm, "get_base_model") else self.llm
        h = base.model(inputs_embeds=emb, attention_mask=attention_mask, use_cache=False).last_hidden_state
        target = labels[:, 1:]
        keep = target != -100
        logits = base.lm_head(h[:, :-1][keep])
        return SimpleNamespace(loss=F.cross_entropy(logits.float(), target[keep]))


def matryoshka_k(rng, allow_zero=True):
    """Budget for one slot during budget-randomized training: 0 means preview only."""
    choices = (0,) + BUDGETS if allow_zero else BUDGETS
    return rng.choice(choices)
