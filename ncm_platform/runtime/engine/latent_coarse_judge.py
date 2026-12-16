"""Track 2: Dual-Head `LatentCoarseJudge`, Recall-First Calibration, & Pre-Sandbox Candidate Pruning.

Implements Phase 1–2 of the Latent Verifier roadmap:
  1. `LatentCoarseJudge` (PyTorch 2-layer Transformer Encoder, dim=256, nhead=4, ~1.5M params, ~5 MB VRAM):
     - Head A: Early-exit survival probability `p_pass` + auxiliary `ast_valid` logit
     - Head B: Latent specialist router logits over family experts
  2. `calibrate_recall_first_threshold`: calibrates `tau_prune` for >= 98% passing-trajectory recall
     and checks Stop Gate 2 (>= 98% recall at >= 40% prune rate).
  3. `prune_candidates_recall_first`: prunes doomed candidates below `tau_prune` while enforcing the
     hard safety floor `min_survivors = 2`.
  4. `dedupe_and_prune_before_sandbox`: zero-loss pre-sandbox candidate deduplication & AST-invalid
     filtering for `hf_lora` + `NCM_BWRAP_VERIFY=1` so duplicate candidates never spawn redundant
     Bubblewrap containers (0% Pass@1 regression).
"""

from __future__ import annotations

import ast
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

try:
    import torch
    import torch.nn as nn
except ImportError:  # pragma: no cover - allow pure-Python utilities in system Python without torch
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]


@dataclass(frozen=True)
class PreSandboxPrunePlan:
    unique_valid_indices: List[int]
    duplicate_to_canonical: Dict[int, int]
    syntax_invalid_errors: Dict[int, str]
    total_candidates: int

    @property
    def pruned_count(self) -> int:
        return len(self.duplicate_to_canonical) + len(self.syntax_invalid_errors)

    @property
    def prune_ratio(self) -> float:
        return round(self.pruned_count / max(1, self.total_candidates), 4)


def dedupe_and_prune_before_sandbox(candidates: Sequence[str]) -> PreSandboxPrunePlan:
    """Zero-loss pre-sandbox pruning for `hf_lora` candidates before spawning `bwrap` containers.

    1. Rejects empty / SyntaxError candidates without spawning a container.
    2. Deduplicates strictly byte-identical candidates (`norm_key = src`) so each unique AST-valid
       program is verified at most once and its verification outcome is mapped back to identical
       copies without ever stripping whitespace inside multiline string literals.
    """
    unique_valid_indices: List[int] = []
    duplicate_to_canonical: Dict[int, int] = {}
    syntax_invalid_errors: Dict[int, str] = {}
    seen_key_to_idx: Dict[str, int] = {}

    for idx, code in enumerate(candidates):
        src = code or ""
        if not src.strip():
            syntax_invalid_errors[idx] = "SyntaxError: empty candidate"
            continue
        try:
            ast.parse(src)
        except SyntaxError as exc:
            syntax_invalid_errors[idx] = f"SyntaxError: {exc.msg} (line {exc.lineno})"
            continue
        norm_key = src
        if norm_key in seen_key_to_idx:
            duplicate_to_canonical[idx] = seen_key_to_idx[norm_key]
        else:
            seen_key_to_idx[norm_key] = idx
            unique_valid_indices.append(idx)

    return PreSandboxPrunePlan(
        unique_valid_indices=unique_valid_indices,
        duplicate_to_canonical=duplicate_to_canonical,
        syntax_invalid_errors=syntax_invalid_errors,
        total_candidates=len(candidates),
    )


def _compute_binary_auroc(probs: Sequence[float], labels: Sequence[bool]) -> Optional[float]:
    """Exact binary ROC-AUC via average-rank Mann-Whitney U (pure Python, tie-aware)."""
    n = len(probs)
    pos = sum(1 for y in labels if y)
    neg = n - pos
    if pos == 0 or neg == 0:
        return None
    order = sorted(range(n), key=lambda i: float(probs[i]))
    ranks = [0.0] * n
    i = 0
    while i < n:
        j = i
        val = float(probs[order[i]])
        while j + 1 < n and float(probs[order[j + 1]]) == val:
            j += 1
        avg_rank = 0.5 * (i + j) + 1.0
        for k in range(i, j + 1):
            ranks[order[k]] = avg_rank
        i = j + 1
    pos_rank_sum = sum(ranks[idx] for idx, y in enumerate(labels) if y)
    u = pos_rank_sum - pos * (pos + 1) / 2.0
    return round(u / float(pos * neg), 6)


def calibrate_recall_first_threshold(
    probs: Sequence[float],
    labels: Sequence[bool],
    *,
    target_recall: float = 0.98,
    min_prune_rate_gate: float = 0.40,
) -> Dict[str, Any]:
    """Find the highest `tau_prune` that retains >= `target_recall` of passing trajectories."""
    n = len(probs)
    if n == 0 or len(labels) != n:
        raise ValueError("probs and labels must be non-empty sequences of equal length")
    auroc = _compute_binary_auroc(probs, labels)
    pairs = sorted(zip([float(p) for p in probs], [bool(y) for y in labels]), key=lambda x: x[0])
    total_pos = sum(1 for _, y in pairs if y)
    if total_pos == 0:
        return {
            "tau_prune": 0.0,
            "recall": 1.0,
            "prune_rate": 0.0,
            "auroc": auroc,
            "total_samples": n,
            "total_positives": 0,
            "stop_gate_2_passed": False,
        }

    # Candidate thresholds: 0.0 plus every unique score
    best_tau = 0.0
    best_recall = 1.0
    best_prune = 0.0
    unique_scores = sorted(set(p for p, _ in pairs))
    for tau in [0.0, *unique_scores]:
        kept_pos = sum(1 for p, y in pairs if y and p >= tau)
        pruned = sum(1 for p, _ in pairs if p < tau)
        rec = kept_pos / float(total_pos)
        pr = pruned / float(n)
        if rec >= target_recall and pr >= best_prune:
            best_tau = tau
            best_recall = rec
            best_prune = pr

    return {
        "tau_prune": round(best_tau, 6),
        "recall": round(best_recall, 6),
        "prune_rate": round(best_prune, 6),
        "auroc": auroc,
        "total_samples": n,
        "total_positives": total_pos,
        "stop_gate_2_passed": bool(best_recall >= target_recall and best_prune >= min_prune_rate_gate),
    }


def prune_candidates_recall_first(
    scores: Sequence[float],
    tau_prune: float,
    *,
    min_survivors: int = 2,
) -> Tuple[List[int], List[int]]:
    """Prune candidates scoring strictly below `tau_prune` while enforcing `min_survivors` floor."""
    n = len(scores)
    if n == 0:
        return [], []
    floor_k = min(max(1, int(min_survivors)), n)
    ranked = sorted(range(n), key=lambda i: float(scores[i]), reverse=True)
    survivors = [i for i in ranked if float(scores[i]) >= float(tau_prune)]
    if len(survivors) < floor_k:
        survivors = ranked[:floor_k]
    surv_set = set(survivors)
    pruned = [i for i in range(n) if i not in surv_set]
    return sorted(survivors), pruned


if nn is not None:

    class LatentCoarseJudge(nn.Module):
        """Dual-head 2-layer Transformer Encoder probe (~1.5M params, ~5 MB VRAM) for coarse trajectories."""

        def __init__(
            self,
            d_model: int = 256,
            nhead: int = 4,
            num_layers: int = 2,
            dim_feedforward: int = 1024,
            num_experts: int = 27,
            dropout: float = 0.1,
            input_dim: Optional[int] = None,
        ) -> None:
            super().__init__()
            self.d_model = d_model
            self.input_dim = int(input_dim) if input_dim is not None else d_model
            self.num_experts = num_experts
            self.in_proj = nn.Linear(self.input_dim, d_model) if self.input_dim != d_model else nn.Identity()
            enc_layer = nn.TransformerEncoderLayer(
                d_model=d_model,
                nhead=nhead,
                dim_feedforward=dim_feedforward,
                dropout=dropout,
                batch_first=True,
                activation="gelu",
                norm_first=True,
            )
            self.encoder = nn.TransformerEncoder(enc_layer, num_layers=num_layers, enable_nested_tensor=False)
            self.cond_proj = nn.Linear(d_model, d_model)
            self.entropy_proj = nn.Linear(2, d_model)
            self.attn_pool = nn.Linear(d_model, 1)
            self.norm = nn.LayerNorm(d_model)
            # Head A: Early-exit survival score (tests_passed) + auxiliary ast_valid logit
            self.pass_head = nn.Linear(d_model, 1)
            self.ast_head = nn.Linear(d_model, 1)
            # Head B: Latent specialist router over family experts
            self.router_head = nn.Linear(d_model, num_experts)

        def forward(
            self,
            z_coarse: "torch.Tensor",
            cond_emb: Optional["torch.Tensor"] = None,
            level_entropy: Optional["torch.Tensor"] = None,
        ) -> Dict[str, "torch.Tensor"]:
            """Forward pass on coarse trajectory `z_coarse` of shape `(B, L_k, input_dim)`."""
            h = self.encoder(self.in_proj(z_coarse))
            weights = torch.softmax(self.attn_pool(h), dim=1)
            pooled = (h * weights).sum(dim=1)
            if cond_emb is not None:
                pooled = pooled + self.cond_proj(cond_emb)
            if level_entropy is not None:
                pooled = pooled + self.entropy_proj(level_entropy)
            pooled = self.norm(pooled)
            pass_logit = self.pass_head(pooled).squeeze(-1)
            ast_logit = self.ast_head(pooled).squeeze(-1)
            router_logits = self.router_head(pooled)
            return {
                "pass_logit": pass_logit,
                "pass_prob": torch.sigmoid(pass_logit),
                "ast_logit": ast_logit,
                "router_logits": router_logits,
            }

        def parameter_count(self) -> int:
            return sum(p.numel() for p in self.parameters())


    def train_and_calibrate_coarse_judge(
        *,
        z_train: "torch.Tensor",
        ent_train: "torch.Tensor",
        pass_train: "torch.Tensor",
        ast_train: "torch.Tensor",
        expert_train: "torch.Tensor",
        z_cal: "torch.Tensor",
        ent_cal: "torch.Tensor",
        pass_cal: "torch.Tensor",
        num_experts: int = 27,
        epochs: int = 20,
        lr: float = 1e-3,
        batch_size: int = 64,
        target_recall: float = 0.98,
        device: str = "cpu",
        seed: int = 42,
    ) -> Tuple["LatentCoarseJudge", Dict[str, Any]]:
        """Train dual-head `LatentCoarseJudge` offline and calibrate recall-first `tau_prune` on disjoint calibration split."""
        torch.manual_seed(seed)
        input_dim = int(z_train.shape[-1])
        model = LatentCoarseJudge(d_model=256, nhead=4, num_layers=2, dim_feedforward=1024, num_experts=num_experts, input_dim=input_dim).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
        bce = nn.BCEWithLogitsLoss()
        ce = nn.CrossEntropyLoss()

        n = int(z_train.shape[0])
        model.train()
        final_loss = 0.0
        for _ in range(max(1, int(epochs))):
            perm = torch.randperm(n)
            for start in range(0, n, batch_size):
                idx = perm[start : start + batch_size]
                zb = z_train[idx].to(device)
                eb = ent_train[idx].to(device)
                pb = pass_train[idx].float().to(device)
                ab = ast_train[idx].float().to(device)
                xb = expert_train[idx].long().to(device)
                out = model(zb, level_entropy=eb)
                loss = bce(out["pass_logit"], pb) + 0.3 * bce(out["ast_logit"], ab) + 0.2 * ce(out["router_logits"], xb)
                opt.zero_grad()
                loss.backward()
                opt.step()
                final_loss = float(loss.item())

        model.eval()
        with torch.inference_mode():
            cal_out = model(z_cal.to(device), level_entropy=ent_cal.to(device))
            cal_probs = cal_out["pass_prob"].detach().cpu().tolist()
        cal_labels = [bool(x) for x in pass_cal.detach().cpu().tolist()]
        cal_report = calibrate_recall_first_threshold(cal_probs, cal_labels, target_recall=target_recall)
        cal_report["final_train_loss"] = round(final_loss, 6)
        cal_report["train_samples"] = n
        cal_report["cal_samples"] = len(cal_labels)
        cal_report["input_dim"] = input_dim
        cal_report["parameter_count"] = model.parameter_count()
        return model, cal_report


    def save_calibrated_judge(model: "LatentCoarseJudge", cal_report: Dict[str, Any], path: Any) -> None:
        from pathlib import Path as _Path
        p = _Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "schema_version": 1,
                "config": {
                    "d_model": model.d_model,
                    "input_dim": model.input_dim,
                    "num_experts": model.num_experts,
                },
                "state_dict": model.state_dict(),
                "calibration": cal_report,
            },
            str(p),
        )


    def load_calibrated_judge(path: Any, device: str = "cpu") -> Tuple["LatentCoarseJudge", Dict[str, Any]]:
        ckpt = torch.load(str(path), map_location=device, weights_only=True)
        cfg = ckpt["config"]
        model = LatentCoarseJudge(
            d_model=int(cfg["d_model"]),
            input_dim=int(cfg["input_dim"]),
            num_experts=int(cfg["num_experts"]),
        ).to(device)
        model.load_state_dict(ckpt["state_dict"])
        model.eval()
        return model, dict(ckpt.get("calibration") or {})
else:  # pragma: no cover
    LatentCoarseJudge = None  # type: ignore[assignment,misc]
    train_and_calibrate_coarse_judge = None  # type: ignore[assignment]
    save_calibrated_judge = None  # type: ignore[assignment]
    load_calibrated_judge = None  # type: ignore[assignment]
