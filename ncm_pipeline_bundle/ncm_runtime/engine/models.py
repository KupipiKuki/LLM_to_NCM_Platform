from dataclasses import dataclass
from typing import Tuple
import random
import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class NCMConfig:
    seq_len: int = 256
    vocab_size: int = 8192
    scales: Tuple[int, ...] = (2, 4, 8, 16, 32, 64, 128, 256)
    dim: int = 256
    codebook_size: int = 2048
    vq_layers: int = 4
    gen_layers: int = 6
    nhead: int = 8
    commitment_beta: float = 0.25


class EMACodebook(nn.Module):
    def __init__(self, num_codes: int, dim: int, decay: float = 0.99, eps: float = 1e-5, threshold: float = 1.0):
        super().__init__()
        self.num_codes = num_codes
        self.decay = decay
        self.eps = eps
        self.threshold = threshold

        embed = torch.randn(num_codes, dim)
        self.register_buffer("weight", embed)
        self.register_buffer("cluster_size", torch.ones(num_codes))
        self.register_buffer("embed_avg", embed.clone())

    def forward(self, res_down: torch.Tensor, beta: float = 0.25):
        B, l_k, D = res_down.shape
        flat_x = res_down.reshape(-1, D)
        dists = torch.cdist(flat_x, self.weight)
        r_k = torch.argmin(dists, dim=-1)
        encodings = F.one_hot(r_k, self.num_codes).float()
        e_k = F.embedding(r_k, self.weight).view(B, l_k, D)

        if self.training:
            with torch.no_grad():
                batch_cluster = encodings.sum(0)
                batch_sum = encodings.t() @ flat_x
                self.cluster_size.mul_(self.decay).add_(batch_cluster, alpha=1.0 - self.decay)
                self.embed_avg.mul_(self.decay).add_(batch_sum, alpha=1.0 - self.decay)

                dead_mask = self.cluster_size < self.threshold
                if dead_mask.any():
                    num_dead = int(dead_mask.sum().item())
                    rand_idx = torch.randint(0, flat_x.size(0), (num_dead,), device=flat_x.device)
                    sampled = flat_x[rand_idx] + torch.randn_like(flat_x[rand_idx]) * 1e-3
                    self.weight[dead_mask] = sampled
                    self.embed_avg[dead_mask] = sampled
                    self.cluster_size[dead_mask] = self.threshold

                n = self.cluster_size.sum()
                smoothed = (self.cluster_size + self.eps) / (n + self.num_codes * self.eps) * n
                self.weight.copy_(self.embed_avg / smoothed.unsqueeze(1))

        commit_loss = beta * F.mse_loss(res_down, e_k.detach())
        e_k_ste = res_down + (e_k - res_down).detach()

        avg_probs = encodings.mean(0)
        perplexity = torch.exp(-torch.sum(avg_probs * torch.log(avg_probs + 1e-10)))
        return e_k_ste, r_k.view(B, l_k), commit_loss, perplexity


class NCMTokenizerVQVAE(nn.Module):
    def __init__(self, cfg: NCMConfig):
        super().__init__()
        self.cfg = cfg
        self.token_emb = nn.Embedding(cfg.vocab_size, cfg.dim)
        self.pos_emb = nn.Embedding(cfg.seq_len, cfg.dim)

        enc_layer = nn.TransformerEncoderLayer(cfg.dim, cfg.nhead, cfg.dim * 4, batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=cfg.vq_layers)
        self.decoder = nn.TransformerEncoder(enc_layer, num_layers=cfg.vq_layers)
        self.to_logits = nn.Linear(cfg.dim, cfg.vocab_size)

        self.codebooks = nn.ModuleList([EMACodebook(cfg.codebook_size, cfg.dim) for _ in cfg.scales])
        self.upsamplers = nn.ModuleList([
            nn.Linear(s, cfg.seq_len) if s != cfg.seq_len else nn.Identity() for s in cfg.scales
        ])

    def downsample(self, x: torch.Tensor, target_len: int) -> torch.Tensor:
        if x.size(1) == target_len:
            return x
        return F.adaptive_avg_pool1d(x.transpose(1, 2), target_len).transpose(1, 2)

    def upsample(self, x_k: torch.Tensor, level_idx: int) -> torch.Tensor:
        if self.cfg.scales[level_idx] == self.cfg.seq_len:
            return x_k
        return self.upsamplers[level_idx](x_k.transpose(1, 2)).transpose(1, 2)

    def encode_and_quantize(self, target_tokens: torch.Tensor, use_nested_dropout: bool = True):
        B, L = target_tokens.shape
        pos = torch.arange(L, device=target_tokens.device).unsqueeze(0)
        z = self.encoder(self.token_emb(target_tokens) + self.pos_emb(pos))

        z_hat = torch.zeros_like(z)
        codes_list, z_hat_history, perplexities = [], [], []
        commit_loss = 0.0

        num_levels = len(self.cfg.scales)
        active_k = random.randint(1, num_levels) if (self.training and use_nested_dropout) else num_levels

        for k in range(num_levels):
            z_hat_history.append(z_hat.detach().clone())
            res_down = self.downsample(z - z_hat, self.cfg.scales[k])
            e_k_ste, r_k, c_loss, perp = self.codebooks[k](res_down, self.cfg.commitment_beta)
            commit_loss = commit_loss + c_loss
            perplexities.append(perp)
            if k < active_k:
                z_hat = z_hat + self.upsample(e_k_ste, k)
            codes_list.append(r_k)

        return z_hat, codes_list, z_hat_history, commit_loss, perplexities

    def decode_latents(self, z_hat: torch.Tensor) -> torch.Tensor:
        pos = torch.arange(z_hat.size(1), device=z_hat.device).unsqueeze(0)
        return self.to_logits(self.decoder(z_hat + self.pos_emb(pos)))

    def forward(self, target_tokens: torch.Tensor):
        z_hat, _, _, commit_loss, perplexities = self.encode_and_quantize(target_tokens, use_nested_dropout=True)
        logits = self.decode_latents(z_hat)
        recon_loss = F.cross_entropy(logits.view(-1, self.cfg.vocab_size), target_tokens.view(-1))
        return logits, recon_loss + commit_loss, recon_loss, perplexities


class NCMGenerator(nn.Module):
    def __init__(self, cfg: NCMConfig):
        super().__init__()
        self.cfg = cfg
        self.cond_emb = nn.Embedding(cfg.vocab_size, cfg.dim)
        self.level_emb = nn.Embedding(len(cfg.scales), cfg.dim)
        self.pos_emb = nn.Embedding(cfg.seq_len, cfg.dim)

        layer = nn.TransformerEncoderLayer(cfg.dim, cfg.nhead, cfg.dim * 4, batch_first=True, norm_first=True)
        self.transformer = nn.TransformerEncoder(layer, num_layers=cfg.gen_layers)
        self.heads = nn.ModuleList([nn.Linear(cfg.dim, cfg.codebook_size) for _ in cfg.scales])

    def forward_level(self, z_hat_prev: torch.Tensor, cond_tokens: torch.Tensor, level_idx: int, vq: NCMTokenizerVQVAE):
        B = cond_tokens.size(0)
        l_k = self.cfg.scales[level_idx]
        x = vq.downsample(z_hat_prev + self.cond_emb(cond_tokens), l_k)
        pos = torch.arange(l_k, device=x.device).unsqueeze(0)
        lvl = torch.full((B, l_k), level_idx, device=x.device, dtype=torch.long)
        return self.heads[level_idx](self.transformer(x + self.pos_emb(pos) + self.level_emb(lvl)))
