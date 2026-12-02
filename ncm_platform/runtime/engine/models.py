from dataclasses import asdict, dataclass
import math
import random
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class NCMConfig:
    domain_name: str = "pool_a_py_gd"
    seq_len: int = 256
    vocab_size: int = 8192
    scales: Tuple[int, ...] = (2, 4, 8, 16, 32, 64, 128, 256)
    dim: int = 256
    codebook_size: int = 1024
    vq_layers: int = 4
    gen_layers: int = 6
    causal_layers: int = 4
    nhead: int = 8
    commitment_beta: float = 0.25

    def to_dict(self) -> Dict:
        d = asdict(self)
        d["scales"] = list(self.scales)
        return d

    @classmethod
    def from_dict(cls, data: Dict) -> "NCMConfig":
        valid_fields = {f.name for f in cls.__dataclass_fields__.values()}
        cfg_data = {k: v for k, v in data.items() if k in valid_fields}
        if "scales" in cfg_data and isinstance(cfg_data["scales"], list):
            cfg_data["scales"] = tuple(cfg_data["scales"])
        return cls(**cfg_data)


class EMACodebook(nn.Module):
    def __init__(
        self,
        num_codes: int,
        dim: int,
        decay: float = 0.99,
        eps: float = 1e-5,
        threshold: float = 1.0,
    ):
        super().__init__()
        self.num_codes = num_codes
        self.decay = decay
        self.eps = eps
        self.threshold = threshold

        # Unit-variance init matching post-LayerNorm residuals; low initial cluster_size revives dead codes on Step 1
        embed = torch.randn(num_codes, dim)
        self.register_buffer("weight", embed)
        self.register_buffer("cluster_size", torch.full((num_codes,), 0.05))
        self.register_buffer("embed_avg", embed.clone() * 0.05)

    def forward(self, res_down: torch.Tensor, beta: float = 0.25, dead_threshold: Optional[float] = None):
        B, l_k, D = res_down.shape
        flat_x = res_down.reshape(-1, D).float()
        dists = torch.cdist(flat_x, self.weight.float())
        r_k = torch.argmin(dists, dim=-1)
        encodings = F.one_hot(r_k, self.num_codes).float()
        e_k = F.embedding(r_k, self.weight).view(B, l_k, D).to(res_down.dtype)

        if self.training:
            with torch.no_grad():
                batch_cluster = encodings.sum(0)
                batch_sum = encodings.t() @ flat_x
                self.cluster_size.mul_(self.decay).add_(batch_cluster, alpha=1.0 - self.decay)
                self.embed_avg.mul_(self.decay).add_(batch_sum, alpha=1.0 - self.decay)

                expected_per_code = flat_x.size(0) / max(1, self.num_codes)
                eff_thresh = min(0.05, 0.25 * expected_per_code) if dead_threshold is None else dead_threshold
                dead_mask = self.cluster_size < eff_thresh
                if dead_mask.any():
                    num_dead = int(dead_mask.sum().item())
                    rand_idx = torch.randint(0, flat_x.size(0), (num_dead,), device=flat_x.device)
                    sampled = flat_x[rand_idx] + torch.randn_like(flat_x[rand_idx]) * 1e-3
                    self.weight[dead_mask] = sampled
                    self.cluster_size[dead_mask] = eff_thresh
                    self.embed_avg[dead_mask] = sampled * eff_thresh

                n = self.cluster_size.sum()
                smoothed = (self.cluster_size + self.eps) / (n + self.num_codes * self.eps) * n
                self.weight.copy_(self.embed_avg / smoothed.unsqueeze(1))

        commit_loss = beta * F.mse_loss(res_down.float(), e_k.detach().float())
        e_k_ste = res_down + (e_k - res_down).detach()
        return e_k_ste, r_k.view(B, l_k), commit_loss


def compute_codebook_perplexity(code_indices: torch.Tensor, codebook_size: int) -> float:
    """Computes effective codebook utilization (perplexity) from flat code index tensor."""
    flat = code_indices.reshape(-1)
    if flat.numel() == 0:
        return 0.0
    counts = torch.bincount(flat, minlength=codebook_size).float()
    probs = counts / counts.sum().clamp_min(1.0)
    nz = probs[probs > 0]
    entropy = -(nz * torch.log(nz)).sum().item()
    return float(math.exp(entropy))


class NCMTokenizerVQVAE(nn.Module):
    """
    Stage 1 Multiscale Residual VQ-VAE (v3):
    - Spatially aligned `F.interpolate(..., mode="nearest")` + per-scale channel `Linear(dim, dim)` upsampling.
    - Post-downsample `LayerNorm` before each codebook so coarse scales maintain unit variance.
    """

    def __init__(self, cfg: NCMConfig):
        super().__init__()
        self.cfg = cfg
        self.token_emb = nn.Embedding(cfg.vocab_size, cfg.dim)
        self.pos_emb = nn.Embedding(cfg.seq_len, cfg.dim)

        enc_layer = nn.TransformerEncoderLayer(
            cfg.dim, cfg.nhead, cfg.dim * 4, batch_first=True, norm_first=True
        )
        dec_layer = nn.TransformerEncoderLayer(
            cfg.dim, cfg.nhead, cfg.dim * 4, batch_first=True, norm_first=True
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=cfg.vq_layers, enable_nested_tensor=False)
        self.decoder = nn.TransformerEncoder(dec_layer, num_layers=cfg.vq_layers, enable_nested_tensor=False)
        self.to_logits = nn.Linear(cfg.dim, cfg.vocab_size)

        self.codebooks = nn.ModuleList([EMACodebook(cfg.codebook_size, cfg.dim) for _ in cfg.scales])
        self.upsample_proj = nn.ModuleList([nn.Linear(cfg.dim, cfg.dim) for _ in cfg.scales])

    def downsample(self, x: torch.Tensor, target_len: int) -> torch.Tensor:
        if x.size(1) == target_len:
            return x
        return F.adaptive_avg_pool1d(x.transpose(1, 2), target_len).transpose(1, 2)

    def upsample(self, x_k: torch.Tensor, level_idx: int) -> torch.Tensor:
        if self.cfg.scales[level_idx] != self.cfg.seq_len:
            x_k = F.interpolate(
                x_k.transpose(1, 2), size=self.cfg.seq_len, mode="nearest"
            ).transpose(1, 2)
        return self.upsample_proj[level_idx](x_k)

    def encode_and_quantize(self, target_tokens: torch.Tensor, use_nested_dropout: bool = True):
        B, L = target_tokens.shape
        pos = torch.arange(L, device=target_tokens.device).unsqueeze(0)
        z = self.encoder(self.token_emb(target_tokens) + self.pos_emb(pos))
        z = F.layer_norm(z, (z.size(-1),))

        z_hat = torch.zeros_like(z)
        codes_list: List[torch.Tensor] = []
        z_hat_history: List[torch.Tensor] = []
        commit_loss = torch.zeros((), device=target_tokens.device, dtype=torch.float32)

        num_levels = len(self.cfg.scales)
        if self.training and use_nested_dropout and num_levels > 1 and random.random() < 0.10:
            active_k = random.randint(1, num_levels - 1)
        else:
            active_k = num_levels

        for k in range(num_levels):
            z_hat_history.append(z_hat.detach().clone())
            res_down = self.downsample(z - z_hat, self.cfg.scales[k])
            res_down = F.layer_norm(res_down, (res_down.size(-1),))
            e_k_ste, r_k, c_loss = self.codebooks[k](
                res_down, self.cfg.commitment_beta, dead_threshold=None
            )
            commit_loss = commit_loss + c_loss
            if k < active_k:
                z_hat = z_hat + self.upsample(e_k_ste, k)
            codes_list.append(r_k)

        commit_loss = commit_loss / max(1, num_levels)
        return z_hat, codes_list, z_hat_history, commit_loss

    def decode_latents(self, z_hat: torch.Tensor) -> torch.Tensor:
        pos = torch.arange(z_hat.size(1), device=z_hat.device).unsqueeze(0)
        return self.to_logits(self.decoder(z_hat + self.pos_emb(pos)))


class CachedCausalBlock(nn.Module):
    """
    Pre-norm causal Transformer decoder block with incremental self-attention KV-cache
    and pre-computed cross-attention memory K/V for fast O(1)/token autoregressive decoding.
    """

    def __init__(self, dim: int, nhead: int, dropout: float = 0.1):
        super().__init__()
        self.dim = dim
        self.nhead = nhead
        self.head_dim = dim // nhead
        self.dropout_p = dropout

        self.norm1 = nn.LayerNorm(dim)
        self.self_qkv = nn.Linear(dim, dim * 3)
        self.self_out = nn.Linear(dim, dim)

        self.norm2 = nn.LayerNorm(dim)
        self.cross_q = nn.Linear(dim, dim)
        self.cross_kv = nn.Linear(dim, dim * 2)
        self.cross_out = nn.Linear(dim, dim)

        self.norm3 = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(
            nn.Linear(dim, dim * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim * 4, dim),
            nn.Dropout(dropout),
        )

    def _split_heads(self, x: torch.Tensor) -> torch.Tensor:
        B, T, D = x.shape
        return x.view(B, T, self.nhead, self.head_dim).transpose(1, 2)

    def _merge_heads(self, x: torch.Tensor) -> torch.Tensor:
        B, H, T, Hd = x.shape
        return x.transpose(1, 2).contiguous().view(B, T, H * Hd)

    def precompute_memory_kv(self, memory: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        kv = self.cross_kv(memory)
        k, v = kv.chunk(2, dim=-1)
        return self._split_heads(k), self._split_heads(v)

    def forward(
        self,
        x: torch.Tensor,
        memory: Optional[torch.Tensor] = None,
        mem_kv: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        self_kv: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        is_causal: bool = True,
    ) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        # 1. Causal self-attention with optional KV-cache
        h = self.norm1(x)
        q, k, v = self.self_qkv(h).chunk(3, dim=-1)
        q, k, v = self._split_heads(q), self._split_heads(k), self._split_heads(v)
        if self_kv is not None:
            k = torch.cat([self_kv[0], k], dim=2)
            v = torch.cat([self_kv[1], v], dim=2)
            # Single-step decode attends to all cached keys (no causal mask needed for 1 query)
            attn_out = F.scaled_dot_product_attention(q, k, v, is_causal=False)
        else:
            attn_out = F.scaled_dot_product_attention(
                q, k, v, dropout_p=self.dropout_p if self.training else 0.0, is_causal=is_causal
            )
        x = x + self.self_out(self._merge_heads(attn_out))

        # 2. Cross-attention to (z_hat + cond_memory)
        h2 = self.norm2(x)
        cq = self._split_heads(self.cross_q(h2))
        if mem_kv is None:
            assert memory is not None
            ck, cv = self.precompute_memory_kv(memory)
        else:
            ck, cv = mem_kv
        cross_out = F.scaled_dot_product_attention(
            cq, ck, cv, dropout_p=self.dropout_p if self.training else 0.0, is_causal=False
        )
        x = x + self.cross_out(self._merge_heads(cross_out))

        # 3. FFN
        x = x + self.ffn(self.norm3(x))
        return x, (k, v)


class NCMGenerator(nn.Module):
    """
    Stage 2 Specialist Generator (v4 — Hybrid NCM Planner + KV-Cached Causal Token Decoder):
    1. `cond_encoder`: Encodes full-resolution conditioning prompt (`cond_tokens`) without pooling blur.
    2. `transformer` (TransformerDecoder): Parallel multiscale NCM latent planner cross-attending to full `cond_memory`.
    3. `causal_blocks` (4-layer KV-cached CachedCausalBlock): Fast collision-free causal token decoder.
    """

    def __init__(self, cfg: NCMConfig):
        super().__init__()
        self.cfg = cfg
        self.cond_emb = nn.Embedding(cfg.vocab_size, cfg.dim)
        self.level_emb = nn.Embedding(len(cfg.scales), cfg.dim)
        self.pos_emb = nn.Embedding(cfg.seq_len, cfg.dim)

        cond_enc_layer = nn.TransformerEncoderLayer(
            cfg.dim, cfg.nhead, cfg.dim * 4, dropout=0.1, batch_first=True, norm_first=True
        )
        self.cond_encoder = nn.TransformerEncoder(cond_enc_layer, num_layers=2, enable_nested_tensor=False)

        plan_layer = nn.TransformerDecoderLayer(
            cfg.dim, cfg.nhead, cfg.dim * 4, dropout=0.1, batch_first=True, norm_first=True
        )
        self.transformer = nn.TransformerDecoder(plan_layer, num_layers=cfg.gen_layers)
        self.heads = nn.ModuleList([nn.Linear(cfg.dim, cfg.codebook_size) for _ in cfg.scales])

        self.causal_blocks = nn.ModuleList([
            CachedCausalBlock(cfg.dim, cfg.nhead, dropout=0.1) for _ in range(cfg.causal_layers)
        ])
        self.plan_gate = nn.Parameter(torch.tensor(0.5))
        self.causal_norm = nn.LayerNorm(cfg.dim)
        self.to_token_logits = nn.Linear(cfg.dim, cfg.vocab_size)

    def encode_condition(self, cond_tokens: torch.Tensor) -> torch.Tensor:
        B, L = cond_tokens.shape
        pos = torch.arange(L, device=cond_tokens.device).unsqueeze(0)
        return self.cond_encoder(self.cond_emb(cond_tokens) + self.pos_emb(pos))

    def forward_level(
        self,
        z_hat_prev: torch.Tensor,
        cond_tokens: torch.Tensor,
        level_idx: int,
        vq: NCMTokenizerVQVAE,
        cond_memory: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        B = cond_tokens.size(0)
        l_k = self.cfg.scales[level_idx]
        mem = self.encode_condition(cond_tokens) if cond_memory is None else cond_memory
        q = vq.downsample(z_hat_prev, l_k)
        pos = torch.arange(l_k, device=q.device).unsqueeze(0)
        lvl = torch.full((B, l_k), level_idx, device=q.device, dtype=torch.long)
        hidden = self.transformer(q + self.pos_emb(pos) + self.level_emb(lvl), mem)
        return self.heads[level_idx](hidden)

    def _build_causal_memory(self, z_hat: torch.Tensor, cond_memory: torch.Tensor) -> torch.Tensor:
        pos = torch.arange(z_hat.size(1), device=z_hat.device).unsqueeze(0)
        z_anchored = F.layer_norm(z_hat + self.pos_emb(pos), (self.cfg.dim,))
        return F.layer_norm(cond_memory + self.plan_gate * z_anchored, (self.cfg.dim,))

    def forward_causal_tokens(
        self,
        input_tokens: torch.Tensor,
        z_hat: torch.Tensor,
        cond_memory: torch.Tensor,
    ) -> torch.Tensor:
        B, T = input_tokens.shape
        pos = torch.arange(T, device=input_tokens.device).unsqueeze(0)
        x = self.cond_emb(input_tokens) + self.pos_emb(pos)
        memory = self._build_causal_memory(z_hat, cond_memory)
        for blk in self.causal_blocks:
            x, _ = blk(x, memory=memory, is_causal=True)
        return self.to_token_logits(self.causal_norm(x))

    @staticmethod
    def _sample_top_p(logits: torch.Tensor, temperature: float, top_p: float = 0.90, top_k_prefilter: int = 64) -> torch.Tensor:
        scaled = logits / max(temperature, 1e-5)
        k = min(top_k_prefilter, scaled.size(-1))
        top_vals, top_idx = torch.topk(scaled, k, dim=-1)
        if 0.0 < top_p < 1.0:
            probs = F.softmax(top_vals, dim=-1)
            cumulative_probs = torch.cumsum(probs, dim=-1)
            remove = cumulative_probs > top_p
            remove[..., 1:] = remove[..., :-1].clone()
            remove[..., 0] = False
            top_vals = top_vals.masked_fill(remove, -1e9)
        final_probs = F.softmax(top_vals, dim=-1)
        chosen_local = torch.multinomial(final_probs, 1)
        return top_idx.gather(-1, chosen_local).squeeze(-1)

    @torch.inference_mode()
    def generate_causal_tokens(
        self,
        cond_tokens: torch.Tensor,
        z_hat: torch.Tensor,
        cond_memory: torch.Tensor,
        temperature: float = 0.0,
        eos_id: int = 2,
        top_p: float = 0.90,
        greedy_first_row: bool = True,
        repetition_penalty: float = 1.0,
    ) -> torch.Tensor:
        B, L = cond_tokens.shape
        device = cond_tokens.device
        memory = self._build_causal_memory(z_hat, cond_memory)

        masked = cond_tokens == 0
        if not masked.any():
            return cond_tokens.clone()
        first_mask = int(masked.float().argmax(dim=1).min().item())
        start_pos = max(1, first_mask)

        # Compute last fixed conditioning position per row so <EOS> is never emitted before an infill suffix
        fixed_mask = cond_tokens != 0
        idx_grid = torch.arange(L, device=device).unsqueeze(0).expand(B, L)
        last_fixed_pos = torch.where(fixed_mask, idx_grid, torch.zeros_like(idx_grid)).max(dim=1).values

        # Precompute cross-attention K/V once across all 4 layers
        mem_kvs = [blk.precompute_memory_kv(memory) for blk in self.causal_blocks]

        # Prefill KV-cache on prefix tokens [0 .. start_pos - 1] in a single parallel pass
        tokens = cond_tokens.clone()
        pos_pre = torch.arange(start_pos, device=device).unsqueeze(0)
        x = self.cond_emb(tokens[:, :start_pos]) + self.pos_emb(pos_pre)
        self_kvs: List[Tuple[torch.Tensor, torch.Tensor]] = []
        for idx, blk in enumerate(self.causal_blocks):
            x, kv = blk(x, mem_kv=mem_kvs[idx], self_kv=None, is_causal=True)
            self_kvs.append(kv)

        finished = torch.zeros(B, dtype=torch.bool, device=device)

        for t in range(start_pos, L):
            if finished.all():
                break
            next_logits = self.to_token_logits(self.causal_norm(x[:, -1, :]))
            if repetition_penalty > 1.0 and t > start_pos:
                win_start = max(start_pos, t - 16)
                recent = tokens[:, win_start:t]
                next_logits = next_logits.clone()
                for b_idx in range(B):
                    uniq = torch.unique(recent[b_idx])
                    vals = next_logits[b_idx, uniq]
                    next_logits[b_idx, uniq] = torch.where(
                        vals > 0, vals / repetition_penalty, vals * repetition_penalty
                    )
            before_suffix = t < last_fixed_pos
            if before_suffix.any():
                next_logits = next_logits.clone()
                next_logits[before_suffix, eos_id] = -1e9

            if temperature <= 1e-5:
                next_tok = torch.argmax(next_logits, dim=-1)
            else:
                next_tok = self._sample_top_p(next_logits, temperature=temperature, top_p=top_p)
                if greedy_first_row and B > 1:
                    next_tok[0] = torch.argmax(next_logits[0], dim=-1)

            next_tok = torch.where(finished, torch.full_like(next_tok, 1), next_tok)
            is_fixed = cond_tokens[:, t] != 0
            chosen = torch.where(is_fixed, cond_tokens[:, t], next_tok)
            tokens[:, t] = chosen
            can_finish = (~is_fixed) & (~before_suffix) & (chosen == eos_id)
            finished = finished | can_finish

            if t + 1 < L and not finished.all():
                pos_t = torch.full((1, 1), t, dtype=torch.long, device=device)
                x = self.cond_emb(chosen.unsqueeze(1)) + self.pos_emb(pos_t)
                for idx, blk in enumerate(self.causal_blocks):
                    x, kv = blk(x, mem_kv=mem_kvs[idx], self_kv=self_kvs[idx], is_causal=False)
                    self_kvs[idx] = kv

        known = cond_tokens != 0
        tokens[known] = cond_tokens[known]
        return tokens
