import time
from typing import Dict, List, Optional
import torch
import torch.nn.functional as F
from .loader import NCMModelRoster
from .verifiers import verify_python_candidate, verify_gdscript_candidate


class WindowExceededError(ValueError):
    pass


class NCMInferenceEngine:
    """
    Phase 2 Core Inference Engine:
    - Batched K-step coarse-to-fine generation under torch.inference_mode().
    - Hard-clamps unmasked cond_tokens so signatures/prefixes are immutable.
    - Monitors level-K Shannon entropy for cross-domain infilling hand-offs.
    - Selects Best-of-N candidate passing sandbox AST & unit test verification.
    """
    def __init__(self, roster: NCMModelRoster):
        self.roster = roster
        self.entropy_threshold = roster.registry.get("entropy_branch_threshold", 3.2)

    def pack_header_condition(self, header: str, num_candidates: int = 1) -> torch.Tensor:
        seq_len = self.roster.cfg.seq_len
        header_ids = self.roster.tokenizer.encode(header).ids
        if len(header_ids) > seq_len - 24:
            raise WindowExceededError(f"Header ({len(header_ids)} tokens) exceeds max budget ({seq_len - 24}).")

        cond = torch.zeros((num_candidates, seq_len), dtype=torch.long, device=self.roster.device)
        cond[:, : len(header_ids)] = torch.tensor(header_ids, dtype=torch.long, device=self.roster.device)
        return cond

    def pack_infill_condition(self, prefix_code: str, suffix_code: str, span_tokens: int = 48, num_candidates: int = 1) -> torch.Tensor:
        seq_len = self.roster.cfg.seq_len
        pre_ids = self.roster.tokenizer.encode(prefix_code).ids
        suf_ids = self.roster.tokenizer.encode(suffix_code).ids
        total = len(pre_ids) + span_tokens + len(suf_ids)
        if total > seq_len - 4:
            raise WindowExceededError(f"Infill total ({total} tokens) exceeds window ({seq_len - 4}).")

        cond = torch.zeros((num_candidates, seq_len), dtype=torch.long, device=self.roster.device)
        cond[:, : len(pre_ids)] = torch.tensor(pre_ids, dtype=torch.long, device=self.roster.device)
        suf_start = len(pre_ids) + span_tokens
        cond[:, suf_start : suf_start + len(suf_ids)] = torch.tensor(suf_ids, dtype=torch.long, device=self.roster.device)
        return cond

    @torch.inference_mode()
    def _run_generator(self, expert: str, cond_tokens: torch.Tensor, temperature: float):
        gen = self.roster.experts[expert]
        vq = self.roster.vq
        B, L = cond_tokens.shape
        z_hat = torch.zeros(B, L, self.roster.cfg.dim, device=self.roster.device)
        final_entropy = None

        for k, l_k in enumerate(self.roster.cfg.scales):
            logits = gen.forward_level(z_hat, cond_tokens, k, vq)
            if temperature <= 1e-5:
                r_k = torch.argmax(logits, dim=-1)
            else:
                probs = F.softmax(logits / temperature, dim=-1)
                r_k = torch.multinomial(probs.view(-1, probs.size(-1)), 1).view(B, l_k)

            e_k = F.embedding(r_k, vq.codebooks[k].weight)
            z_hat = z_hat + vq.upsample(e_k, k)

            if k == len(self.roster.cfg.scales) - 1:
                probs = F.softmax(logits, dim=-1)
                log_probs = F.log_softmax(logits, dim=-1)
                final_entropy = -torch.sum(probs * log_probs, dim=-1)

        tokens = torch.argmax(vq.decode_latents(z_hat), dim=-1)
        known_mask = cond_tokens != 0
        tokens[known_mask] = cond_tokens[known_mask]
        return tokens, final_entropy

    def _decode_ids(self, token_row: List[int]) -> str:
        # 0=<MASK>, 1=<PAD>, 2=<EOS>
        if 2 in token_row:
            token_row = token_row[: token_row.index(2)]
        clean = [tid for tid in token_row if tid not in (0, 1)]
        return self.roster.tokenizer.decode(clean)

    def synthesize(
        self,
        expert: str,
        cond_tokens: torch.Tensor,
        unit_tests: Optional[List[str]] = None,
        temperature: float = 0.6,
    ) -> Dict:
        if expert not in self.roster.experts:
            raise KeyError(f"Unknown expert '{expert}'. Available: {list(self.roster.experts.keys())}")

        t0 = time.perf_counter()
        tokens, entropy = self._run_generator(expert, cond_tokens, temperature)
        branched_to = None

        # Cross-domain entropy branching check on best-candidate row 0
        fallback = self.roster.expert_meta[expert].get("fallback_expert")
        if fallback and fallback in self.roster.experts and entropy is not None:
            uncertain = (entropy > self.entropy_threshold) & (cond_tokens == 0)
            if uncertain.any():
                branch_cond = tokens.clone()
                branch_cond[uncertain] = 0
                solved, _ = self._run_generator(fallback, branch_cond, temperature=0.0)
                tokens[uncertain] = solved[uncertain]
                branched_to = fallback

        verifier_type = self.roster.expert_meta[expert]["verifier"]
        best_result = None

        for b in range(tokens.size(0)):
            code_str = self._decode_ids(tokens[b].tolist())
            if verifier_type == "python_ast_exec":
                ver = verify_python_candidate(code_str, unit_tests)
            else:
                ver = verify_gdscript_candidate(code_str)

            candidate_out = {
                "code": code_str,
                "ast_valid": ver["ast_valid"],
                "tests_passed": ver["tests_passed"],
                "error": ver["error"],
                "branched_to": branched_to,
                "mean_entropy": float(entropy[b].mean().item()) if entropy is not None else 0.0,
            }
            if ver["tests_passed"]:
                best_result = candidate_out
                break
            if best_result is None or (ver["ast_valid"] and not best_result["ast_valid"]):
                best_result = candidate_out

        best_result["latency_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
        return best_result
