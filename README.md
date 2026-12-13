# VeriClaim Engine

An open-source automated verification engine combining **Semantic Entropy** and **Natural Language Inference (NLI)** to detect hallucinations and reasoning inconsistencies in Large Language Model (LLM) outputs.

## Overview

Large Language Models frequently generate plausible-sounding but factually unsupported claims. **VeriClaim Engine** addresses this through a two-stage verification pipeline:

1. **Semantic Entropy Estimation (`vericlaim/entropy_engine.py`):** Clusters sampled model responses by semantic equivalence and computes Shannon entropy over cluster probability distributions to quantify epistemic uncertainty.
2. **NLI Claim Verification (`vericlaim/nli_verifier.py`):** Evaluates individual claims against reference evidence using Natural Language Inference (*entailment*, *neutral*, *contradiction*) to flag unsupported assertions.

## Project Structure

```text
vericlaim-engine/
├── vericlaim/
│   ├── entropy_engine.py   # Semantic clustering and entropy calculation
│   └── nli_verifier.py     # NLI-based factual consistency verifier
├── tests/
│   └── test_engine.py      # Automated unit test suite
├── requirements.txt        # Python dependencies
└── LICENSE                 # MIT License
```

## Quickstart & Testing

Install dependencies and run the automated test suite:

```bash
pip install -r requirements.txt
python -m pytest
```

## Roadmap (Grant Development Milestones)

- [x] **Milestone 1:** Core semantic entropy calculation and NLI verification prototype
- [ ] **Milestone 2:** Multi-model sampling adapters and batch claim decomposition
- [ ] **Milestone 3:** Benchmarking against TruthfulQA and HaluEval datasets
- [ ] **Milestone 4:** Lightweight CLI and Python SDK release with full documentation

## License

Released under the [MIT License](LICENSE).
