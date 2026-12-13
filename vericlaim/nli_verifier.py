"""
VeriClaim NLI Verifier: Atomic Claim Decomposition & Natural Language Inference Engine.

Decomposes LLM outputs into atomic propositions and evaluates bidirectional logical
entailment against retrieved ground-truth evidence to detect factual contradictions
and subtle reasoning fallacies.
"""

from dataclasses import dataclass
from enum import Enum
from typing import List, Dict, Optional
import re
import numpy as np


class EntailmentLabel(Enum):
    ENTAILMENT = "ENTAILMENT"
    CONTRADICTION = "CONTRADICTION"
    NEUTRAL = "NEUTRAL"


@dataclass
class AtomicClaim:
    """Represents a single isolated factual statement extracted from a longer response."""
    claim_id: int
    text: str
    entities: List[str]
    numerical_values: List[str]


@dataclass
class VerificationResult:
    """Holds the NLI probability distribution and final verdict for a single claim."""
    claim: AtomicClaim
    evidence: str
    label: EntailmentLabel
    probabilities: Dict[str, float]
    contradiction_score: float
    is_hallucination: bool


class ClaimDecomposer:
    """
    Splits complex multi-clause LLM outputs into atomic, verifiable statements
    while extracting key entities and quantitative assertions.
    """

    SPLIT_PATTERN = re.compile(r'(?<=[.!?])\s+|\s+(?:and|while|whereas|however|but)\s+', re.IGNORECASE)
    NUMBER_PATTERN = re.compile(r'\b\d+(?:[.,]\d+)?%?\b')
    ENTITY_PATTERN = re.compile(r'\b[A-ZÅÄÖ][a-zåäö]+(?:\s+[A-ZÅÄÖ][a-zåäö]+)*\b')

    def decompose(self, response_text: str) -> List[AtomicClaim]:
        raw_segments = [s.strip() for s in self.SPLIT_PATTERN.split(response_text) if len(s.strip()) > 6]
        claims: List[AtomicClaim] = []

        for idx, segment in enumerate(raw_segments, start=1):
            numbers = self.NUMBER_PATTERN.findall(segment)
            entities = self.ENTITY_PATTERN.findall(segment)
            claims.append(
                AtomicClaim(
                    claim_id=idx,
                    text=segment,
                    entities=list(dict.fromkeys(entities)),
                    numerical_values=numbers,
                )
            )
        return claims


class NLIVerificationEngine:
    """
    Evaluates logical consistency between retrieved evidence (premise) and an
    atomic LLM claim (hypothesis) using calibrated logit-to-probability scoring.
    """

    def __init__(self, contradiction_threshold: float = 0.65):
        if not 0.0 < contradiction_threshold < 1.0:
            raise ValueError("Contradiction threshold must be between 0 and 1.")
        self.contradiction_threshold = contradiction_threshold
        self.decomposer = ClaimDecomposer()

    @staticmethod
    def _softmax(logits: List[float]) -> np.ndarray:
        arr = np.array(logits, dtype=np.float64)
        exp_arr = np.exp(arr - np.max(arr))
        return exp_arr / np.sum(exp_arr)

    def _compute_lexical_overlap_logits(self, premise: str, hypothesis: str) -> List[float]:
        """
        Baseline deterministic heuristic fallback when transformer weights are offline.
        Computes directional token overlap and numerical mismatch penalties.
        Returns logits ordered as [ENTAILMENT, CONTRADICTION, NEUTRAL].
        """
        p_tokens = set(re.findall(r'\w+', premise.lower()))
        h_tokens = set(re.findall(r'\w+', hypothesis.lower()))

        p_nums = set(re.findall(r'\b\d+(?:[.,]\d+)?\b', premise))
        h_nums = set(re.findall(r'\b\d+(?:[.,]\d+)?\b', hypothesis))

        # Numerical conflict is a strong signal of factual hallucination
        if h_nums and p_nums and not h_nums.issubset(p_nums):
            return [-1.5, 2.8, -0.4]

        if not h_tokens:
            return [-2.0, -2.0, 2.0]

        overlap_ratio = len(p_tokens.intersection(h_tokens)) / len(h_tokens)

        if overlap_ratio >= 0.65:
            return [2.2, -1.8, -0.2]
        elif overlap_ratio <= 0.20:
            return [-1.2, -0.5, 1.9]
        return [0.3, -0.3, 0.8]

    def verify_claim(
        self,
        claim: AtomicClaim,
        evidence: str,
        model_logits: Optional[List[float]] = None,
    ) -> VerificationResult:
        """
        Evaluates a single AtomicClaim against a ground-truth evidence string.
        Accepts external cross-encoder logits [entailment, contradiction, neutral]
        or falls back to deterministic structural verification.
        """
        logits = model_logits if model_logits is not None else self._compute_lexical_overlap_logits(evidence, claim.text)
        probs = self._softmax(logits)

        prob_map = {
            EntailmentLabel.ENTAILMENT.value: round(float(probs[0]), 4),
            EntailmentLabel.CONTRADICTION.value: round(float(probs[1]), 4),
            EntailmentLabel.NEUTRAL.value: round(float(probs[2]), 4),
        }

        best_idx = int(np.argmax(probs))
        labels = [EntailmentLabel.ENTAILMENT, EntailmentLabel.CONTRADICTION, EntailmentLabel.NEUTRAL]
        verdict = labels[best_idx]
        contradiction_score = prob_map[EntailmentLabel.CONTRADICTION.value]

        return VerificationResult(
            claim=claim,
            evidence=evidence,
            label=verdict,
            probabilities=prob_map,
            contradiction_score=contradiction_score,
            is_hallucination=contradiction_score >= self.contradiction_threshold,
        )
