"""
ml.distilbert.export_onnx
~~~~~~~~~~~~~~~~~~~~~~~~~
Exports fine-tuned DistilBERT PyTorch checkpoint to ONNX format with dynamic shapes
and applies dynamic INT8 quantization for sub-millisecond CPU inference.
Includes clean PyTorch fallback if ONNX dependencies are not present.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer


def export_onnx(
    model_dir: str = "models/distilbert",
    output_onnx_path: str = "models/distilbert/model.onnx",
    output_quant_path: str = "models/distilbert/model_quantized.onnx"
):
    print(f"[*] Loading PyTorch checkpoint from {model_dir}...")
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(model_dir)
    model.eval()

    # Load metadata
    meta_path = os.path.join(model_dir, "metadata.json")
    max_length = 256
    if os.path.exists(meta_path):
        with open(meta_path, "r") as f:
            metadata = json.load(f)
            max_length = metadata.get("max_length", 256)

    # Dummy inputs for ONNX tracing
    dummy_text = "[TYPE:PROMPT] Test prompt for ONNX graph generation"
    inputs = tokenizer(
        dummy_text,
        max_length=max_length,
        padding="max_length",
        truncation=True,
        return_tensors="pt"
    )

    input_names = ["input_ids", "attention_mask"]
    output_names = ["logits"]
    dynamic_axes = {
        "input_ids": {0: "batch_size", 1: "sequence_length"},
        "attention_mask": {0: "batch_size", 1: "sequence_length"},
        "logits": {0: "batch_size"}
    }

    print(f"[*] Exporting graph to ONNX: {output_onnx_path}...")
    onnx_exported = False
    try:
        torch.onnx.export(
            model,
            (inputs["input_ids"], inputs["attention_mask"]),
            output_onnx_path,
            input_names=input_names,
            output_names=output_names,
            dynamic_axes=dynamic_axes,
            opset_version=14,
            do_constant_folding=True
        )
        print(f"[✓] ONNX model exported successfully ({os.path.getsize(output_onnx_path) / (1024*1024):.2f} MB)")
        onnx_exported = True
    except Exception as e:
        print(f"[!] ONNX export encountered error: {e}. PyTorch native runtime will be retained as fallback.")

    # 1. If ONNX succeeded, attempt Dynamic INT8 Quantization via onnxruntime
    if onnx_exported:
        print(f"[*] Attempting dynamic INT8 quantization via onnxruntime.quantization...")
        try:
            from onnxruntime.quantization import quantize_dynamic, QuantType
            quantize_dynamic(
                model_input=output_onnx_path,
                model_output=output_quant_path,
                weight_type=QuantType.QInt8
            )
            print(f"[✓] Quantized INT8 ONNX model saved to {output_quant_path} ({os.path.getsize(output_quant_path) / (1024*1024):.2f} MB)")
        except ImportError:
            print("[!] onnxruntime not installed.")

    # 2. Dynamic INT8 quantization via PyTorch
    print("[*] Applying PyTorch native dynamic INT8 quantization...")
    try:
        quantized_pt = torch.quantization.quantize_dynamic(
            model, {torch.nn.Linear}, dtype=torch.qint8
        )
        pt_quant_path = os.path.join(model_dir, "pytorch_quantized.pt")
        torch.save(quantized_pt.state_dict(), pt_quant_path)
        print(f"[✓] PyTorch INT8 quantized weights saved to {pt_quant_path} ({os.path.getsize(pt_quant_path) / (1024*1024):.2f} MB)")
    except Exception as q_err:
        print(f"[!] PyTorch dynamic quantization skipped: {q_err}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Export DistilBERT to ONNX + INT8 Quantization")
    parser.add_argument("--model-dir", default="models/distilbert")
    parser.add_argument("--output-onnx", default="models/distilbert/model.onnx")
    parser.add_argument("--output-quant", default="models/distilbert/model_quantized.onnx")
    args = parser.parse_args()

    export_onnx(
        model_dir=args.model_dir,
        output_onnx_path=args.output_onnx,
        output_quant_path=args.output_quant
    )
