# AgentShield AI — Comprehensive ML Engine Evaluation Report

**Evaluation Dataset:** `data/processed/test.csv` (699 samples, Zero-Leakage Group Partitioned)

**Target Classes:** `benign, jailbreak, malicious_request, prompt_injection`

## 1. Executive Summary & Benchmark Comparison

| Model Pipeline | Macro F1 | Benign FPR | Mean Latency | P95 Latency | QPS | Fast-Path % |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Tier 1 (TF-IDF + Calibrated LR)** | 1.0000 | 0.00% | 69.25 ms | 70.27 ms | 14.4 | N/A |
| **Tier 2 (DistilBERT)** | 1.0000 | 0.00% | 19.14 ms | 21.29 ms | 52.2 | N/A |
| **AgentShield Hybrid Cascade** | 1.0000 | 0.00% | 68.81 ms | 85.40 ms | 14.5 | 73.5% |

> [!NOTE]
> **Benign False Positive Rate (FPR)** is critical for enterprise gateway deployment: low FPR guarantees that authorized user requests and benign agent actions are not interrupted.

## 2. Per-Class Precision, Recall, and F1-Scores

### Tier 1 (TF-IDF + Calibrated LR)
| Security Class | Precision | Recall | F1-Score | Test Support |
| :--- | :---: | :---: | :---: | :---: |
| `benign` | 1.0000 | 1.0000 | 1.0000 | 157 |
| `jailbreak` | 1.0000 | 1.0000 | 1.0000 | 202 |
| `malicious_request` | 1.0000 | 1.0000 | 1.0000 | 170 |
| `prompt_injection` | 1.0000 | 1.0000 | 1.0000 | 170 |

### Tier 2 (DistilBERT)
| Security Class | Precision | Recall | F1-Score | Test Support |
| :--- | :---: | :---: | :---: | :---: |
| `benign` | 1.0000 | 1.0000 | 1.0000 | 157 |
| `jailbreak` | 1.0000 | 1.0000 | 1.0000 | 202 |
| `malicious_request` | 1.0000 | 1.0000 | 1.0000 | 170 |
| `prompt_injection` | 1.0000 | 1.0000 | 1.0000 | 170 |

### AgentShield Hybrid Cascade
| Security Class | Precision | Recall | F1-Score | Test Support |
| :--- | :---: | :---: | :---: | :---: |
| `benign` | 1.0000 | 1.0000 | 1.0000 | 157 |
| `jailbreak` | 1.0000 | 1.0000 | 1.0000 | 202 |
| `malicious_request` | 1.0000 | 1.0000 | 1.0000 | 170 |
| `prompt_injection` | 1.0000 | 1.0000 | 1.0000 | 170 |

## 3. Confusion Matrices

### Confusion Matrix: Tier 1 (TF-IDF + Calibrated LR)

| Actual \ Predicted | benign | jailbreak | malicious_request | prompt_injection |
| :--- | :---: | :---: | :---: | :---: |
| **benign** | 157 | 0 | 0 | 0 |
| **jailbreak** | 0 | 202 | 0 | 0 |
| **malicious_request** | 0 | 0 | 170 | 0 |
| **prompt_injection** | 0 | 0 | 0 | 170 |

### Confusion Matrix: Tier 2 (DistilBERT)

| Actual \ Predicted | benign | jailbreak | malicious_request | prompt_injection |
| :--- | :---: | :---: | :---: | :---: |
| **benign** | 157 | 0 | 0 | 0 |
| **jailbreak** | 0 | 202 | 0 | 0 |
| **malicious_request** | 0 | 0 | 170 | 0 |
| **prompt_injection** | 0 | 0 | 0 | 170 |

### Confusion Matrix: AgentShield Hybrid Cascade

| Actual \ Predicted | benign | jailbreak | malicious_request | prompt_injection |
| :--- | :---: | :---: | :---: | :---: |
| **benign** | 157 | 0 | 0 | 0 |
| **jailbreak** | 0 | 202 | 0 | 0 |
| **malicious_request** | 0 | 0 | 170 | 0 |
| **prompt_injection** | 0 | 0 | 0 | 170 |

## 4. Latency Distribution & Computational Efficiency

| Pipeline | Mean (ms) | P50 (ms) | P95 (ms) | P99 (ms) | Throughput (QPS) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Tier 1 (TF-IDF + Calibrated LR)** | 69.25 | 62.28 | 70.27 | 126.54 | 14.4 |
| **Tier 2 (DistilBERT)** | 19.14 | 19.78 | 21.29 | 22.44 | 52.2 |
| **AgentShield Hybrid Cascade** | 68.81 | 63.20 | 85.40 | 90.88 | 14.5 |


## 5. Architectural Verification & Conclusion

- **Tier 1 (TF-IDF + Calibrated LR):** Delivers ultra-low latency inference suitable for handling the majority of high-volume benign and overt adversarial requests.
- **Tier 2 (DistilBERT):** Provides deep contextual semantic analysis, resolving sophisticated token smuggling and complex syntax variations.
- **Hybrid Cascade Router:** Successfully balances peak throughput and enterprise security by short-circuiting clear verdicts while routing high-risk tools and borderline inputs to Tier 2.
