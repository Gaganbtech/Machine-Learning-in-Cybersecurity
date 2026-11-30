"""
ml.tfidf_lr.train
~~~~~~~~~~~~~~~~~
Tier 1 High-Throughput Baseline:
FeatureUnion (word n-grams [1, 3] + char n-grams [3, 5]) + Class-Weighted Logistic Regression
calibrated via CalibratedClassifierCV.
Artifact saved to models/tfidf_lr.joblib.
"""

from __future__ import annotations

import argparse
import os
import pandas as pd
import numpy as np
import joblib

from sklearn.pipeline import FeatureUnion
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import classification_report, f1_score


def train_tfidf_lr(
    train_path: str = "data/processed/train.csv",
    val_path: str = "data/processed/val.csv",
    output_path: str = "models/tfidf_lr.joblib",
    word_ngram_range: tuple = (1, 3),
    char_ngram_range: tuple = (3, 5),
    max_iter: int = 1000,
    random_state: int = 42
):
    print(f"[*] Loading training data from {train_path}...")
    train_df = pd.read_csv(train_path)
    val_df = pd.read_csv(val_path)

    X_train = train_df["text"].fillna("").astype(str).values
    y_train = train_df["label"].values

    X_val = val_df["text"].fillna("").astype(str).values
    y_val = val_df["label"].values

    classes = np.unique(y_train)
    print(f"[+] Loaded {len(X_train)} train samples, {len(X_val)} val samples. Classes: {list(classes)}")

    print("[*] Building FeatureUnion (word n-grams + character n-grams)...")
    feature_union = FeatureUnion(
        transformer_list=[
            (
                "word_tfidf",
                TfidfVectorizer(
                    ngram_range=word_ngram_range,
                    analyzer="word",
                    max_features=25000,
                    sublinear_tf=True,
                    lowercase=True,
                    strip_accents="unicode"
                ),
            ),
            (
                "char_tfidf",
                TfidfVectorizer(
                    ngram_range=char_ngram_range,
                    analyzer="char",
                    max_features=35000,
                    sublinear_tf=True,
                    lowercase=True
                ),
            ),
        ],
        n_jobs=None
    )

    print("[*] Fitting FeatureUnion vectorizer...")
    X_train_vec = feature_union.fit_transform(X_train)
    X_val_vec = feature_union.transform(X_val)
    print(f"[+] Total feature dimensions: {X_train_vec.shape[1]}")

    print("[*] Training class-weighted base Logistic Regression model...")
    base_lr = LogisticRegression(
        class_weight="balanced",
        max_iter=max_iter,
        C=2.0,
        solver="lbfgs",
        random_state=random_state,
        n_jobs=-1
    )
    base_lr.fit(X_train_vec, y_train)

    print("[*] Calibrating probabilities with CalibratedClassifierCV (Platt scaling)...")
    calibrated_clf = CalibratedClassifierCV(
        estimator=base_lr,
        method="sigmoid",
        cv="prefit"
    )
    calibrated_clf.fit(X_val_vec, y_val)

    # Evaluate on validation set
    y_val_pred = calibrated_clf.predict(X_val_vec)
    macro_f1 = f1_score(y_val, y_val_pred, average="macro")
    print("\n--- Validation Performance (Tier 1 TF-IDF LR) ---")
    print(classification_report(y_val, y_val_pred, digits=4))
    print(f"[✓] Validation Macro F1: {macro_f1:.4f}\n")

    # Extract and store feature names for explainability
    word_feature_names = feature_union.transformer_list[0][1].get_feature_names_out()
    char_feature_names = feature_union.transformer_list[1][1].get_feature_names_out()
    all_feature_names = np.concatenate([word_feature_names, char_feature_names])

    # Save artifact containing vectorizer, calibrated classifier, base classifier, and feature metadata
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    artifact = {
        "feature_union": feature_union,
        "calibrated_model": calibrated_clf,
        "base_model": base_lr,
        "feature_names": all_feature_names,
        "classes": list(calibrated_clf.classes_),
        "metadata": {
            "tier": 1,
            "architecture": "FeatureUnion[Tfidf(word 1-3) + Tfidf(char 3-5)] + CalibratedLogisticRegression",
            "macro_f1": float(macro_f1),
            "num_features": int(X_train_vec.shape[1])
        }
    }

    joblib.dump(artifact, output_path, compress=3)
    print(f"[✓] Tier 1 model artifact successfully serialized to {output_path}")
    return artifact


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train Tier 1 TF-IDF Logistic Regression")
    parser.add_argument("--train-path", default="data/processed/train.csv")
    parser.add_argument("--val-path", default="data/processed/val.csv")
    parser.add_argument("--output-path", default="models/tfidf_lr.joblib")
    args = parser.parse_args()

    train_tfidf_lr(
        train_path=args.train_path,
        val_path=args.val_path,
        output_path=args.output_path
    )
