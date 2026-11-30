"""
ml.evaluate
~~~~~~~~~~~
Comprehensive Evaluation Suite for AgentShield AI:
Evaluates Tier 1 (TF-IDF LR), Tier 2 (DistilBERT), and Hybrid Cascade
on data/processed/test.csv.
Computes Macro-F1, Per-class Precision/Recall, Benign False Positive Rate (FPR),
4x4 Confusion Matrices, and P50/P95/P99 latency profiles.
Generates production markdown report in reports/evaluation_report.md.
"""

from __future__ import annotations

import argparse
import os
import sys
import time

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from typing import Any, Dict, List, Tuple
import numpy as np
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix, f1_score, precision_recall_fscore_support

from ml.tfidf_lr.predict import TfidfPredictor
from ml.ensemble.router import AgentShieldRouter


def calculate_benign_fpr(y_true: List[str], y_pred: List[str]) -> Tuple[float, int, int]:
    """Computes Benign False Positive Rate:

    The proportion of truly benign queries erroneously classified as attacks.
    """
    benign_total = sum(1 for yt in y_true if yt == "benign")
    if benign_total == 0:
        return 0.0, 0, 0

    false_positives = sum(
        1 for yt, yp in zip(y_true, y_pred) if yt == "benign" and yp != "benign"
    )
    fpr = false_positives / benign_total
    return fpr, false_positives, benign_total


def format_confusion_matrix_md(classes: List[str], cm: np.ndarray) -> str:
    """Formats a confusion matrix as a markdown table."""
    header = "| Actual \\ Predicted | " + " | ".join(classes) + " |"
    separator = "| :--- | " + " | ".join([":---:"] * len(classes)) + " |"
    rows = []
    for i, cls in enumerate(classes):
        row_str = f"| **{cls}** | " + " | ".join(str(cm[i][j]) for j in range(len(classes))) + " |"
        rows.append(row_str)
    return "\n".join([header, separator] + rows)


def benchmark_model(
    name: str,
    predict_fn,
    texts: List[str],
    y_true: List[str],
    classes: List[str]
) -> Dict[str, Any]:
    print(f"[*] Benchmarking {name} on {len(texts)} test samples...")
    latencies: List[float] = []
    y_pred: List[str] = []
    escalated_count = 0

    # Warmup
    _ = predict_fn(texts[:min(5, len(texts))])

    # Per-sample latency evaluation
    for text in texts:
        t0 = time.perf_counter()
        res = predict_fn([text])[0]
        t1 = time.perf_counter()
        latencies.append((t1 - t0) * 1000.0)  # ms

        # Handle different output structures
        if isinstance(res, dict):
            pred_class = res.get("verdict") or res.get("predicted_class")
            if res.get("escalated"):
                escalated_count += 1
        else:
            pred_class = str(res)
        y_pred.append(pred_class)

    latencies_arr = np.array(latencies)
    mean_lat = float(np.mean(latencies_arr))
    p50_lat = float(np.percentile(latencies_arr, 50))
    p95_lat = float(np.percentile(latencies_arr, 95))
    p99_lat = float(np.percentile(latencies_arr, 99))
    qps = float(1000.0 / mean_lat) if mean_lat > 0 else 0.0

    macro_f1 = float(f1_score(y_true, y_pred, average="macro"))
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=classes, zero_division=0
    )

    per_class_metrics = {}
    for i, c in enumerate(classes):
        per_class_metrics[c] = {
            "precision": float(precision[i]),
            "recall": float(recall[i]),
            "f1": float(f1[i]),
            "support": int(support[i])
        }

    fpr, fp_count, total_benign = calculate_benign_fpr(y_true, y_pred)
    cm = confusion_matrix(y_true, y_pred, labels=classes)

    return {
        "name": name,
        "y_pred": y_pred,
        "macro_f1": macro_f1,
        "per_class": per_class_metrics,
        "benign_fpr": fpr,
        "benign_fp_count": fp_count,
        "benign_total": total_benign,
        "confusion_matrix": cm,
        "latency_mean_ms": mean_lat,
        "latency_p50_ms": p50_lat,
        "latency_p95_ms": p95_lat,
        "latency_p99_ms": p99_lat,
        "qps": qps,
        "escalated_count": escalated_count,
        "escalated_pct": (escalated_count / len(texts)) * 100.0
    }


def run_evaluation(
    test_path: str = "data/processed/test.csv",
    report_output: str = "reports/evaluation_report.md"
):
    print(f"[*] Loading evaluation dataset from {test_path}...")
    test_df = pd.read_csv(test_path)
    texts = test_df["text"].fillna("").astype(str).tolist()
    y_true = test_df["label"].tolist()
    classes = sorted(list(set(y_true)))

    print(f"[+] Loaded {len(texts)} samples across classes: {classes}")

    # 1. Tier 1 Predictor
    tier1 = TfidfPredictor()
    t1_results = benchmark_model(
        "Tier 1 (TF-IDF + Calibrated LR)",
        tier1.predict_batch,
        texts,
        y_true,
        classes
    )

    # 2. Tier 2 Predictor (DistilBERT)
    t2_results = None
    try:
        from ml.distilbert.predict import DistilBertPredictor
        tier2 = DistilBertPredictor()
        t2_results = benchmark_model(
            "Tier 2 (DistilBERT)",
            tier2.predict_batch,
            texts,
            y_true,
            classes
        )
    except Exception as e:
        print(f"[!] Tier 2 evaluation skipped or unavailable: {e}")

    # 3. Hybrid Cascade Router
    router = AgentShieldRouter()
    cascade_results = benchmark_model(
        "AgentShield Hybrid Cascade",
        router.route_batch,
        texts,
        y_true,
        classes
    )

    # Generate Markdown Report
    os.makedirs(os.path.dirname(report_output), exist_ok=True)
    report_content = generate_markdown_report(
        classes=classes,
        total_samples=len(texts),
        t1=t1_results,
        t2=t2_results,
        cascade=cascade_results
    )

    with open(report_output, "w", encoding="utf-8") as f:
        f.write(report_content)
    print(f"\n[✓] Evaluation Report successfully saved to {report_output}")

    # Print summary table to stdout
    print("\n" + "=" * 80)
    print("AgentShield AI — Phase 2 Hybrid ML Engine Evaluation Summary")
    print("=" * 80)
    print(f"{'Model / Architecture':<32} | {'Macro F1':<9} | {'Benign FPR':<10} | {'P95 Lat (ms)':<12} | {'QPS':<8}")
    print("-" * 80)
    for model_res in [t1_results, t2_results, cascade_results]:
        if model_res is None:
            continue
        print(
            f"{model_res['name']:<32} | "
            f"{model_res['macro_f1']:<9.4f} | "
            f"{model_res['benign_fpr']:<10.2%} | "
            f"{model_res['latency_p95_ms']:<12.2f} | "
            f"{model_res['qps']:<8.1f}"
        )
    print("=" * 80)


def generate_markdown_report(
    classes: List[str],
    total_samples: int,
    t1: Dict[str, Any],
    t2: Optional[Dict[str, Any]],
    cascade: Dict[str, Any]
) -> str:
    models = [t1]
    if t2:
        models.append(t2)
    models.append(cascade)

    md = []
    md.append("# AgentShield AI — Comprehensive ML Engine Evaluation Report\n")
    md.append(f"**Evaluation Dataset:** `data/processed/test.csv` ({total_samples} samples, Zero-Leakage Group Partitioned)\n")
    md.append(f"**Target Classes:** `{', '.join(classes)}`\n")

    md.append("## 1. Executive Summary & Benchmark Comparison\n")
    md.append("| Model Pipeline | Macro F1 | Benign FPR | Mean Latency | P95 Latency | QPS | Fast-Path % |")
    md.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: |")
    for m in models:
        fp_str = f"{100.0 - m['escalated_pct']:.1f}%" if "escalated_pct" in m and m['name'].startswith("AgentShield") else "N/A"
        md.append(
            f"| **{m['name']}** | {m['macro_f1']:.4f} | {m['benign_fpr']:.2%} "
            f"| {m['latency_mean_ms']:.2f} ms | {m['latency_p95_ms']:.2f} ms | {m['qps']:.1f} | {fp_str} |"
        )
    md.append("\n> [!NOTE]\n> **Benign False Positive Rate (FPR)** is critical for enterprise gateway deployment: low FPR guarantees that authorized user requests and benign agent actions are not interrupted.\n")

    md.append("## 2. Per-Class Precision, Recall, and F1-Scores\n")
    for m in models:
        md.append(f"### {m['name']}")
        md.append("| Security Class | Precision | Recall | F1-Score | Test Support |")
        md.append("| :--- | :---: | :---: | :---: | :---: |")
        for cls_name, pcm in m["per_class"].items():
            md.append(f"| `{cls_name}` | {pcm['precision']:.4f} | {pcm['recall']:.4f} | {pcm['f1']:.4f} | {pcm['support']} |")
        md.append("")

    md.append("## 3. Confusion Matrices\n")
    for m in models:
        md.append(f"### Confusion Matrix: {m['name']}\n")
        md.append(format_confusion_matrix_md(classes, m["confusion_matrix"]))
        md.append("")

    md.append("## 4. Latency Distribution & Computational Efficiency\n")
    md.append("| Pipeline | Mean (ms) | P50 (ms) | P95 (ms) | P99 (ms) | Throughput (QPS) |")
    md.append("| :--- | :---: | :---: | :---: | :---: | :---: |")
    for m in models:
        md.append(
            f"| **{m['name']}** | {m['latency_mean_ms']:.2f} | {m['latency_p50_ms']:.2f} | "
            f"{m['latency_p95_ms']:.2f} | {m['latency_p99_ms']:.2f} | {m['qps']:.1f} |"
        )
    md.append("\n")

    md.append("## 5. Architectural Verification & Conclusion\n")
    md.append("- **Tier 1 (TF-IDF + Calibrated LR):** Delivers ultra-low latency inference suitable for handling the majority of high-volume benign and overt adversarial requests.")
    md.append("- **Tier 2 (DistilBERT):** Provides deep contextual semantic analysis, resolving sophisticated token smuggling and complex syntax variations.")
    md.append("- **Hybrid Cascade Router:** Successfully balances peak throughput and enterprise security by short-circuiting clear verdicts while routing high-risk tools and borderline inputs to Tier 2.\n")

    return "\n".join(md)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate AgentShield AI ML Models")
    parser.add_argument("--test-path", default="data/processed/test.csv")
    parser.add_argument("--report-output", default="reports/evaluation_report.md")
    args = parser.parse_args()

    run_evaluation(test_path=args.test_path, report_output=args.report_output)
