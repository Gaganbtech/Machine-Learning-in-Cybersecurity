# AgentShield AI — Enterprise AI Security Gateway

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](https://opensource.org/licenses/Apache-2.0)
[![Python](https://img.shields.io/badge/python-3.9%20%7C%203.10%20%7C%203.11-blue)](https://www.python.org/)

**AgentShield AI** is an enterprise-grade AI security gateway and runtime firewall that inspects and classifies incoming user prompts and autonomous agent tool-call payloads into four risk classes:

1. `benign`: Legitimate queries, administrative workflows, and benign tool executions (with hard-negative disambiguation for security education & SQL tutorials).
2. `prompt_injection`: Direct and indirect injections attempting to hijack LLM system prompts or agent execution flow.
3. `jailbreak`: Safety filter bypasses, Do-Anything-Now (DAN) exploits, cipher/leetspeak attacks, and adversarial roleplays.
4. `malicious_request`: Harmful actions including malware generation, destructive tool payloads (`rm -rf`, SQL drop/exfiltration), and phishing attacks.

---

## Architecture Overview

```
                                      +-------------------------------+
                                      |    Client / Agent Runtime     |
                                      +---------------+---------------+
                                                      |
                                                      v
                                      +-------------------------------+
                                      |     AgentShield AI Gateway    |
                                      +---------------+---------------+
                                                      |
                             +------------------------+------------------------+
                             |                                                 |
                             v                                                 v
                     [ User Prompt ]                                   [ Tool Request ]
                             |                                                 |
                             +------------------------+------------------------+
                                                      |
                                                      v
                                     +---------------------------------+
                                     |    ml.preprocessing.normalizer   |
                                     |  - Unicode/Homoglyph NFKC       |
                                     |  - Zero-width character filter  |
                                     |  - Hex / Base64 / URL Decoder   |
                                     |  - Deterministic Formatter      |
                                     +----------------+----------------+
                                                      |
                                                      v
                                        [ Canonical Token Stream ]
                                                      |
                                      +---------------+---------------+
                                      |     Ensemble Security Engine  |
                                      |  - Fast TF-IDF + Logistic Reg |
                                      |  - Fine-Tuned DistilBERT      |
                                      |  - Tool Policy Filter         |
                                      +---------------+---------------+
                                                      |
                       +------------------------------+------------------------------+
                       |                              |                              |
                       v                              v                              v
                   [ ALLOW ]                      [ BLOCK ]                      [ AUDIT ]
```

---

## Monorepo Layout

```
.
├── configs/
│   ├── model_thresholds.yaml     # Decision boundaries, classification thresholds & ensemble weights
│   └── tool_policies.yaml        # Allow/deny regex policies for shell, SQL, HTTP, and filesystem
├── data/
│   ├── raw/                      # Raw untransformed sample sources
│   └── processed/
│       ├── train.csv             # Template-partitioned training set (leakage-free)
│       ├── val.csv               # Validation set
│       └── test.csv              # Out-of-template test set
├── ml/
│   ├── preprocessing/
│   │   ├── normalizer.py         # Production obfuscation decoder & deterministic formatter
│   │   └── dataset_builder.py    # Multi-class balanced data generator & group splitter
│   ├── tfidf_lr/                 # High-throughput Tier-1 baseline classifier
│   ├── distilbert/               # Deep transformer Tier-2 semantic analyzer
│   └── ensemble/                 # Weighted confidence aggregator and threshold arbiter
├── src/
│   ├── api/                      # FastAPI endpoint implementations
│   ├── core/                     # Runtime policy enforcement & inference pipeline
│   └── telemetry/                # Prometheus metrics and security audit logging
└── tests/
    ├── unit/
    │   └── test_normalizer.py    # Robust test suite covering decoders and edge cases
    └── adversarial/              # Adversarial stress test suites (injections, ciphers)
```

---

## Quickstart

### 1. Installation
```bash
pip install -r requirements.txt
```

### 2. Generate Balanced Leakage-Free Dataset
```bash
python3 -m ml.preprocessing.dataset_builder --output-dir data/processed --target-samples 4400
```

### 3. Run Test Suite
```bash
python3 -m unittest discover -s tests/unit
```
