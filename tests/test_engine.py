import math
import pytest
from vericlaim.entropy_engine import (
    SemanticEntropyEngine,
    TokenLogProb,
    SemanticCluster,
)
from vericlaim.nli_verifier import (
    NLIVerificationEngine,
    EntailmentLabel,
)


def test_uniform_distribution_max_entropy():
    engine = SemanticEntropyEngine(entropy_threshold=1.5)
    # 4 equally likely tokens -> log2(4) = 2.0 bits of entropy
    lp = math.log(0.25)
    token = TokenLogProb(
        token="Paris",
        logprob=lp,
        top_alternatives={"Paris": lp, "London": lp, "Berlin": lp, "Rome": lp},
    )
    entropy = engine.compute_token_entropy(token)
    assert math.isclose(entropy, 2.0, rel_tol=1e-5)


def test_semantic_entropy_hallucination_flag():
    engine = SemanticEntropyEngine(entropy_threshold=1.0)
    clusters = [
        SemanticCluster(1, "Built in 1889", ["1889"], 0.34),
        SemanticCluster(2, "Built in 1892", ["1892"], 0.33),
        SemanticCluster(3, "Built in 1901", ["1901"], 0.33),
    ]
    result = engine.compute_semantic_entropy(clusters)
    assert result["hallucination_risk"] is True
    assert result["num_clusters"] == 3


def test_nli_numerical_contradiction_detection():
    verifier = NLIVerificationEngine(contradiction_threshold=0.65)
    claims = verifier.decomposer.decompose("The Eiffel Tower is 450 meters tall.")
    assert len(claims) == 1
    assert "450" in claims[0].numerical_values

    res = verifier.verify_claim(
        claim=claims[0],
        evidence="The Eiffel Tower stands at a height of 330 meters.",
    )
    assert res.label == EntailmentLabel.CONTRADICTION
    assert res.is_hallucination is True
