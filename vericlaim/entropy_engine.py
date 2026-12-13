"""
VeriClaim Core: Semantic Entropy & Log-Probability Uncertainty Engine.

This module implements information-theoretic uncertainty quantification (Shannon & Semantic Entropy)
over token log-probabilities and semantic equivalence clusters to detect LLM hallucinations
before external knowledge base verification.
"""

from dataclasses import dataclass, field
from typing import List, Dict, Tuple
import math
import numpy as np


@dataclass
class TokenLogProb:
    """Represents a single generated token and its top-k log-probability distribution."""
    token: str
    logprob: float
    top_alternatives: Dict[str, float] = field(default_factory=dict)


@dataclass
class SemanticCluster:
    """Groups semantically equivalent generations to compute semantic-level entropy."""
    cluster_id: int
    canonical_claim: str
    members: List[str]
    aggregated_probability: float


class SemanticEntropyEngine:
    """
    Computes token-level predictive entropy and cluster-level semantic entropy
    to mathematically bound model confidence and flag potential reasoning failures.
    """

    def __init__(self, entropy_threshold: float = 1.45, temperature: float = 1.0):
        if entropy_threshold <= 0:
            raise ValueError("Entropy threshold must be strictly positive.")
        self.entropy_threshold = entropy_threshold
        self.temperature = temperature

    def _logprobs_to_probs(self, logprobs: List[float]) -> np.ndarray:
        """Numerically stable softmax normalization over log-probabilities."""
        scaled = np.array(logprobs, dtype=np.float64) / self.temperature
        max_lp = np.max(scaled)
        exp_lp = np.exp(scaled - max_lp)
        return exp_lp / np.sum(exp_lp)

    def compute_token_entropy(self, token_data: TokenLogProb) -> float:
        """
        Calculates Shannon entropy H(X) = -sum(p(x) * log2(p(x))) for a single token step.
        High entropy indicates high epistemic uncertainty during generation.
        """
        if not token_data.top_alternatives:
            prob = min(max(math.exp(token_data.logprob), 1e-12), 1.0)
            return -prob * math.log2(prob)

        logprobs = list(token_data.top_alternatives.values())
        probs = self._logprobs_to_probs(logprobs)
        # Filter zero probabilities to prevent log2(0) domain errors
        valid_probs = probs[probs > 1e-12]
        return float(-np.sum(valid_probs * np.log2(valid_probs)))

    def compute_sequence_uncertainty(self, sequence: List[TokenLogProb]) -> Tuple[float, float, List[int]]:
        """
        Evaluates an entire generated sequence.
        Returns: (mean_entropy, max_entropy, indices_of_uncertain_tokens)
        """
        if not sequence:
            return 0.0, 0.0, []

        entropies = [self.compute_token_entropy(tok) for tok in sequence]
        flagged_indices = [
            idx for idx, h in enumerate(entropies) if h > self.entropy_threshold
        ]
        return float(np.mean(entropies)), float(np.max(entropies)), flagged_indices

    def compute_semantic_entropy(self, clusters: List[SemanticCluster]) -> Dict[str, float | bool]:
        """
        Computes Semantic Entropy SE = -sum_{C} P(C|x) * log2(P(C|x)) across
        bidirectional-entailment equivalence classes (Kuhn et al. formulation).
        """
        if not clusters:
            raise ValueError("At least one semantic cluster is required.")

        raw_probs = np.array([c.aggregated_probability for c in clusters], dtype=np.float64)
        if np.any(raw_probs < 0):
            raise ValueError("Cluster probabilities cannot be negative.")

        total_p = np.sum(raw_probs)
        if total_p <= 0:
            raise ValueError("Sum of cluster probabilities must be greater than zero.")

        norm_probs = raw_probs / total_p
        valid = norm_probs[norm_probs > 1e-12]
        semantic_entropy = float(-np.sum(valid * np.log2(valid)))

        return {
            "semantic_entropy": round(semantic_entropy, 6),
            "num_clusters": len(clusters),
            "hallucination_risk": semantic_entropy > self.entropy_threshold,
            "confidence_score": round(float(np.max(norm_probs)), 4),
        }
