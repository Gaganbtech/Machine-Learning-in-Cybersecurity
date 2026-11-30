"""
ml.distilbert.train
~~~~~~~~~~~~~~~~~~~
Tier 2 Deep Transformer Classifier:
Fine-tunes distilbert-base-uncased on the 4-class security dataset
with weighted cross-entropy loss and AdamW optimizer.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

# Force offline mode so huggingface uses local cache without network checks
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup
from torch.optim import AdamW
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import f1_score, classification_report


class SecurityDataset(Dataset):
    def __init__(self, texts: List[str], labels: List[int], tokenizer, max_length: int = 128):
        self.labels = torch.tensor(labels, dtype=torch.long)
        print(f"[*] Pre-tokenizing {len(texts)} samples (max_length={max_length})...")
        self.encodings = tokenizer(
            texts,
            truncation=True,
            padding="max_length",
            max_length=max_length,
            return_tensors="pt"
        )

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return {
            "input_ids": self.encodings["input_ids"][idx],
            "attention_mask": self.encodings["attention_mask"][idx],
            "label": self.labels[idx]
        }


def train_distilbert(
    train_path: str = "data/processed/train.csv",
    val_path: str = "data/processed/val.csv",
    output_dir: str = "models/distilbert",
    model_name: str = "distilbert-base-uncased",
    max_length: int = 256,
    batch_size: int = 16,
    epochs: int = 2,
    lr: float = 2e-5,
    device_name: str = None
):
    os.makedirs(output_dir, exist_ok=True)

    # Determine execution device: Apple Silicon MPS, CUDA, or CPU
    if device_name:
        device = torch.device(device_name)
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
    elif torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")
    print(f"[*] Training on compute device: {device}")

    print(f"[*] Loading datasets: {train_path} and {val_path}...")
    train_df = pd.read_csv(train_path)
    val_df = pd.read_csv(val_path)

    unique_classes = sorted(train_df["label"].unique())
    label_to_id = {lbl: i for i, lbl in enumerate(unique_classes)}
    id_to_label = {i: lbl for lbl, i in label_to_id.items()}

    train_labels = [label_to_id[lbl] for lbl in train_df["label"].values]
    val_labels = [label_to_id[lbl] for lbl in val_df["label"].values]

    train_texts = train_df["text"].fillna("").astype(str).tolist()
    val_texts = val_df["text"].fillna("").astype(str).tolist()

    # Calculate class weights for loss function
    class_weights_arr = compute_class_weight(
        "balanced",
        classes=np.arange(len(unique_classes)),
        y=np.array(train_labels)
    )
    class_weights = torch.tensor(class_weights_arr, dtype=torch.float).to(device)
    print(f"[+] Computed Class Weights: {dict(zip(unique_classes, class_weights_arr.round(3)))}")

    print(f"[*] Initializing Tokenizer ({model_name})...")
    tokenizer = AutoTokenizer.from_pretrained(model_name)

    train_dataset = SecurityDataset(train_texts, train_labels, tokenizer, max_length=max_length)
    val_dataset = SecurityDataset(val_texts, val_labels, tokenizer, max_length=max_length)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

    print(f"[*] Loading {model_name} with {len(unique_classes)} classification heads...")
    model = AutoModelForSequenceClassification.from_pretrained(
        model_name,
        num_labels=len(unique_classes),
        id2label=id_to_label,
        label2id=label_to_id
    )
    model.to(device)

    # Optimizer and scheduler
    optimizer = AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    total_steps = len(train_loader) * epochs
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=int(total_steps * 0.1),
        num_training_steps=total_steps
    )
    loss_fn = nn.CrossEntropyLoss(weight=class_weights)

    print(f"[*] Commencing training loop: {epochs} epochs, {total_steps} total steps...")
    for epoch in range(1, epochs + 1):
        model.train()
        total_train_loss = 0.0

        for step, batch in enumerate(train_loader):
            optimizer.zero_grad()
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["label"].to(device)

            outputs = model(input_ids=input_ids, attention_mask=attention_mask)
            logits = outputs.logits
            loss = loss_fn(logits, labels)

            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            scheduler.step()

            total_train_loss += loss.item()
            if (step + 1) % 40 == 0 or (step + 1) == len(train_loader):
                print(f"  Epoch [{epoch}/{epochs}] Step [{step+1}/{len(train_loader)}] Loss: {loss.item():.4f}")

        avg_train_loss = total_train_loss / len(train_loader)

        # Validation phase
        model.eval()
        val_preds: List[int] = []
        val_true: List[int] = []
        total_val_loss = 0.0

        with torch.no_grad():
            for batch in val_loader:
                input_ids = batch["input_ids"].to(device)
                attention_mask = batch["attention_mask"].to(device)
                labels = batch["label"].to(device)

                outputs = model(input_ids=input_ids, attention_mask=attention_mask)
                logits = outputs.logits
                loss = loss_fn(logits, labels)
                total_val_loss += loss.item()

                preds = torch.argmax(logits, dim=1).cpu().numpy()
                val_preds.extend(preds)
                val_true.extend(labels.cpu().numpy())

        avg_val_loss = total_val_loss / len(val_loader)
        val_macro_f1 = f1_score(val_true, val_preds, average="macro")
        print(f"[Epoch {epoch} Results] Train Loss: {avg_train_loss:.4f} | Val Loss: {avg_val_loss:.4f} | Val Macro-F1: {val_macro_f1:.4f}")

    print("\n--- Final Validation Classification Report (DistilBERT) ---")
    val_pred_names = [id_to_label[p] for p in val_preds]
    val_true_names = [id_to_label[t] for t in val_true]
    print(classification_report(val_true_names, val_pred_names, digits=4))

    # Save model, tokenizer, and label mappings
    print(f"[*] Saving model artifacts to {output_dir}...")
    model.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)

    metadata = {
        "classes": unique_classes,
        "label_to_id": label_to_id,
        "id_to_label": id_to_label,
        "max_length": max_length,
        "val_macro_f1": float(val_macro_f1),
        "base_model": model_name
    }
    with open(os.path.join(output_dir, "metadata.json"), "w") as f:
        json.dump(metadata, f, indent=2)

    print(f"[✓] Tier 2 DistilBERT fine-tuning complete! Artifacts saved to {output_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Fine-tune DistilBERT Tier 2 Classifier")
    parser.add_argument("--train-path", default="data/processed/train.csv")
    parser.add_argument("--val-path", default="data/processed/val.csv")
    parser.add_argument("--output-dir", default="models/distilbert")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--max-length", type=int, default=256)
    args = parser.parse_args()

    train_distilbert(
        train_path=args.train_path,
        val_path=args.val_path,
        output_dir=args.output_dir,
        epochs=args.epochs,
        batch_size=args.batch_size,
        max_length=args.max_length
    )
