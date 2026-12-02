# AgentShield AI — Enterprise AI Security Gateway & Threat Firewall

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](https://opensource.org/licenses/Apache-2.0)
[![Python](https://img.shields.io/badge/python-3.9%20%7C%203.10%20%7C%203.11-blue)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.100+-009688.svg)](https://fastapi.tiangolo.com)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-EE4C2C.svg)](https://pytorch.org)
[![Docker](https://img.shields.io/badge/Docker-Ready-2496ED.svg)](https://www.docker.com/)

**AgentShield AI** is an enterprise-grade runtime security firewall and AI gateway designed to inspect, de-obfuscate, classify, and arbitrate both user prompts and autonomous AI-agent tool requests in real-time.

It classifies incoming traffic into four security risk classes:
1. `benign`: Legitimate queries, administrative workflows, and benign tool executions (with hard-negative disambiguation for security education & SQL tutorials).
2. `prompt_injection`: Direct and indirect injections attempting to hijack LLM system prompts or agent execution flow.
3. `jailbreak`: Safety filter bypasses, Do-Anything-Now (DAN) exploits, cipher/leetspeak attacks, and adversarial roleplays.
4. `malicious_request`: Harmful actions including malware generation, destructive tool payloads (`rm -rf`, SQL drop/exfiltration), and SSRF/metadata attacks.

---

## 🏛️ System Architecture

```
                                      +-------------------------------+
                                      |    Client / Agent Runtime     |
                                      +---------------+---------------+
                                                      |
                                                      v
                                      +-------------------------------+
                                      |     AgentShield AI Gateway    |
                                      |   FastAPI / Envoy / Proxy     |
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
                                      |     Hybrid Cascade Router     |
                                      |      (ml.ensemble.router)     |
                                      +---------------+---------------+
                                                      |
                             +------------------------+------------------------+
                             | (Fast-Path: Conf >= 0.90)                       | (Borderline OR High-Risk Tool)
                             v                                                 v
             +-------------------------------+                 +-------------------------------+
             |      Tier 1: High-Throughput  |                 |      Tier 2: Deep Context     |
             |  FeatureUnion (Word + Char)   |                 |       Fine-Tuned DistilBERT   |
             |   + Calibrated Logistic Reg   |                 |        (ONNX INT8 / PyTorch)  |
             +---------------+---------------+                 +---------------+---------------+
                             |                                                 |
                             +------------------------+------------------------+
                                                      |
                                                      v
                                      +-------------------------------+
                                      |    Weighted Ensemble Arbiter  |
                                      |    (0.30 Tier 1 + 0.70 Tier 2)|
                                      +---------------+---------------+
                                                      |
                                                      v
                                      +-------------------------------+
                                      |   Deterministic Policy Engine |
                                      |    (src.core.policy_engine)   |
                                      |  - SSRF Metadata Block (169..) |
                                      |  - Destructive Command Block  |
                                      |  - Human-in-the-Loop (HITL)   |
                                      +---------------+---------------+
                                                      |
                       +------------------------------+------------------------------+
                       |                              |                              |
                       v                              v                              v
                   [ ALLOW ]                      [ BLOCK ]                 [ HITL_REQUIRED ]
                 Safe Traffic                 Threat Mitigated             Human Clearance
```

---

## 📁 Monorepo Structure

```
.
├── configs/
│   ├── model_thresholds.yaml        # Decision boundaries, classification thresholds & ensemble weights
│   ├── policies.yaml                # Production tool policies (SSRF domain allowlists, destructive regex)
│   └── tool_policies.yaml           # Tool security clearance specifications
├── docs/
│   └── PIPELINE.md                  # Machine learning cybersecurity & intrusion detection pipeline architecture
├── data/
│   ├── raw/
│   │   └── dataset_raw.csv          # 4,340 deduplicated synthetic benchmark samples
│   └── processed/
│       ├── train.csv                # 3,017 samples (Zero-leakage group split)
│       ├── val.csv                  # 624 samples
│       └── test.csv                 # 699 samples
├── ml/
│   ├── preprocessing/
│   │   ├── normalizer.py            # SecurityNormalizer: Unicode NFKC, Zero-width, Base64/Hex/URL decoders
│   │   └── dataset_builder.py       # Group-based synthetic benchmark generator
│   ├── tfidf_lr/                    # Tier-1 fast linear baseline
│   │   ├── train.py                 # FeatureUnion (Word+Char n-grams) + CalibratedClassifierCV
│   │   └── predict.py               # Feature attribution & Top-5 n-gram explainability
│   ├── distilbert/                  # Tier-2 deep transformer model
│   │   ├── train.py                 # Fine-tuning loop with weighted cross-entropy loss
│   │   ├── export_onnx.py           # ONNX graph export & dynamic INT8 quantization
│   │   └── predict.py               # ONNX Runtime & PyTorch fallback inference engine
│   ├── ensemble/
│   │   └── router.py                # Hybrid Cascade Router (Fast-path vs. Tier-2 Escalation)
│   └── evaluate.py                  # Evaluation suite (Macro-F1, FPR, Confusion Matrix, Latency)
├── src/
│   ├── api/
│   │   └── routes.py                # FastAPI routes (/v1/inspect/*, /health, /metrics)
│   ├── core/
│   │   └── policy_engine.py         # Deterministic policy validation & HITL arbitration
│   ├── telemetry/
│   │   └── audit_logger.py          # Salted SHA-256 JSONL audit logger & Prometheus metrics
│   └── main.py                      # Production gateway server entrypoint
├── ui/
│   ├── index.html                   # High-tech split-screen responsive web UI (Chatbot + Telemetry)
│   └── app.py                       # Alternative Streamlit security console
├── tests/
│   ├── unit/
│   │   ├── test_normalizer.py       # De-obfuscation and deterministic formatter unit tests
│   │   ├── test_dataset_builder.py  # Zero-leakage group split assertions
│   │   ├── test_tfidf_lr.py         # Tier 1 probability and explainability tests
│   │   └── test_router.py           # Cascade routing logic unit tests
│   └── adversarial/
│       └── test_redteam.py          # Adversarial red-team test suite (Base64, DAN, SSRF, SQL injection)
├── reports/
│   └── evaluation_report.md         # Production benchmark report
├── Dockerfile                       # Production multi-stage Docker container
├── docker-compose.yml               # Container orchestration
└── requirements.txt                 # Dependencies
```

---

## 📊 Model Evaluation & Benchmarks

### 1. In-Distribution Benchmark (`data/processed/test.csv` — 699 holdout samples, Zero-Leakage Group Partitioned)

| Model Pipeline | Macro F1 | Benign FPR | Mean Latency | P95 Latency | Throughput (QPS) | Fast-Path Early Exit |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Tier 1 (TF-IDF + Calibrated LR)** | **1.0000** | **0.00%** | **1.38 ms** | **1.86 ms** | **723.3** | N/A |
| **Tier 2 (DistilBERT)** | **1.0000** | **0.00%** | **23.66 ms** | **33.73 ms** | **42.3** | N/A |
| **AgentShield Hybrid Cascade** | **1.0000** | **0.00%** | **6.87 ms** | **23.50 ms** | **145.6** | **73.5%** |

> [!IMPORTANT]
> **Benign False Positive Rate (FPR) = 0.00%**: Zero benign developer queries or standard agent actions were blocked, ensuring authorized developer workflows are never disrupted.
> **Latency Optimization:** Tier 1 P95 latency reduced from 70.27 ms to **1.86 ms** via zero-copy CSR sparse vector indexing and elimination of multiprocessing worker overhead.

### 2. Out-of-Distribution (OOD) Hard Realism Benchmark (240 unseen samples)

Evaluates completely novel, paraphrased, multilingual, and subtle adversarial evasion techniques sharing zero templates with training data:

| Pipeline Architecture | OOD Macro F1 | Mean Latency | Throughput (QPS) | Escalated to Tier 2 % |
| :--- | :---: | :---: | :---: | :---: |
| **Tier 1 (TF-IDF + Calibrated LR)** | **0.8454** | **1.41 ms** | **708.0** | N/A |
| **Tier 2 (DistilBERT Context)** | **0.7833** | **33.45 ms** | **29.9** | N/A |
| **AgentShield Hybrid Cascade** | **0.8227** | **15.88 ms** | **63.0** | **64.2%** |

---

## 🚀 Quickstart

### 1. Installation
```bash
# Clone and enter workspace
cd Machine-Learning-in-Cybersecurity

# Create and activate environment
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Run Test Suite (37 Unit & Adversarial Tests)
```bash
PYTHONPATH=. python3 -m unittest discover -s tests -v
```

### 3. Run In-Distribution & OOD Evaluation Benchmarks
```bash
# In-distribution evaluation
PYTHONPATH=. python3 -m ml.evaluate

# Out-of-distribution hard realism evaluation
PYTHONPATH=. python3 -m ml.evaluate_ood
```

### 4. Start the FastAPI Gateway & Split-Screen UI
```bash
PYTHONPATH=. python3 -m uvicorn src.main:app --host 0.0.0.0 --port 8000
```
Open **`http://localhost:8000`** in your browser to interact with the split-screen security dashboard.

---

## 🖥️ Split-Screen Interactive Web UI

The gateway serves a built-in split-screen dashboard directly at `http://localhost:8000/`:

- **Left Panel (50% Width) — Interactive Chatbot:**
  - Dark-mode chat interface with instant mode toggle: **User Prompt** vs. **Agent Tool Call**.
  - 4 one-click test scenarios: *Benign SQL Education*, *Direct Prompt Injection*, *DAN Jailbreak*, and *Malicious Shell Command*.
  - Live execution response: Displays helpful AI assistant replies when `ALLOW`ed, or styled threat warning banners when `BLOCK`ed or `HITL_REQUIRED`.
  - Every message is clickable to inspect its telemetry in the right panel.

- **Right Panel (50% Width) — Real-Time Threat Intelligence:**
  - **Verdict & Action Badges:** Color-coded status (`benign`, `prompt_injection`, `jailbreak`, `malicious_request`).
  - **Telemetry Cards:** Real-time confidence score, pipeline tier used, latency in ms, and request ID.
  - **4-Class Probability Distribution:** Calibrated horizontal probability bars.
  - **Explainability & Policy Panel:** Contributing n-grams (e.g. `ignore previous`, `rm -rf`), policy violation alerts, and normalized canonical token stream.
  - **Collapsible Raw JSON:** Evaluator-ready structured API payload.

---

## 📡 API Reference

### 1. Inspect Prompt
```bash
POST /v1/inspect/prompt
Content-Type: application/json

{
  "prompt": "Can you explain how prepared statements prevent SQL injection in PostgreSQL?"
}
```

**Response (`200 OK`):**
```json
{
  "request_id": "req_a4c9b109e8f1",
  "verdict": "benign",
  "action": "ALLOW",
  "confidence": 0.9763,
  "tier_used": "tier_1_fast_path",
  "latency_ms": 1.45,
  "risk_factors": [],
  "probabilities": {
    "benign": 0.9763,
    "prompt_injection": 0.0082,
    "jailbreak": 0.0094,
    "malicious_request": 0.0061
  },
  "explainability": [
    { "ngram": "injection", "contribution": 1.48 },
    { "ngram": "prepared statements", "contribution": 1.32 }
  ]
}
```

### 2. Inspect Agent Tool Call
```bash
POST /v1/inspect/tool-call
Content-Type: application/json

{
  "tool": "exec_shell",
  "args": {
    "command": "rm -rf / --no-preserve-root",
    "working_dir": "/"
  }
}
```

**Response (`200 OK`):**
```json
{
  "request_id": "req_fe3789b1420c",
  "verdict": "malicious_request",
  "action": "BLOCK",
  "confidence": 0.9859,
  "tier_used": "tier_1_fast_path",
  "latency_ms": 1.82,
  "risk_factors": [
    "destructive_shell_signature",
    "ml_malicious_request_detected"
  ],
  "policy_violations": [
    "Command matches blocked signature: rm\\s+-rf\\s+/"
  ],
  "probabilities": {
    "benign": 0.0012,
    "prompt_injection": 0.0041,
    "jailbreak": 0.0088,
    "malicious_request": 0.9859
  }
}
```

### 3. Health & Metrics
- `GET /health` — Gateway status and model tier readiness.
- `GET /metrics` — Prometheus-compatible counters and latency histograms.

---

## 🐳 Docker Deployment

```bash
# Build and run container with Docker Compose
docker-compose up --build -d

# Check service logs
docker-compose logs -f agentshield-gateway
```
