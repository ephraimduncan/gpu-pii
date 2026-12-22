"""Export Format-2 quantized INT8 weights and FP32 metadata for WebGPU inference."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from training.model import (
    CLASSES,
    CORE,
    DILATIONS,
    FEATURES,
    HALO,
    LABELS,
    VOCAB,
    WIDTH,
    WINDOW,
    Model,
    quantize_int8_rows,
)


def export_model(checkpoint_path: str, output_dir: str) -> dict:
    saved = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    width = int(saved.get("width", WIDTH))
    assert width % 4 == 0, f"width must be divisible by 4, got {width}"
    model = Model(width=width, dropout=0.0).eval()
    model.load_state_dict(saved["state_dict"])

    tensors: dict[str, dict] = {}
    parts: list[bytes] = []
    byte_offset = 0

    def add_bytes(name: str, data: bytes, shape: list[int], dtype: str) -> None:
        nonlocal byte_offset
        assert byte_offset % 4 == 0, f"unaligned tensor {name} at byte {byte_offset}"
        tensors[name] = {"dtype": dtype, "shape": shape, "byteOffset": byte_offset, "byteLength": len(data)}
        parts.append(data)
        byte_offset += len(data)
        pad = (4 - (byte_offset % 4)) % 4
        if pad:
            parts.append(b"\x00" * pad)
            byte_offset += pad

    def add_f32(name: str, tensor: torch.Tensor) -> None:
        arr = tensor.detach().cpu().numpy().astype("<f4")
        add_bytes(name, arr.tobytes(), list(arr.shape), "float32")

    def add_i8(name: str, tensor_i8: torch.Tensor) -> None:
        arr = tensor_i8.detach().cpu().numpy().astype(np.int8)
        add_bytes(name, arr.tobytes(), list(arr.shape), "int8")

    # 1. Packed INT8 weights section (all contiguous at the start for one storage buffer slice)
    emb_q, emb_scale = quantize_int8_rows(model.embedding.weight.detach())
    add_i8("embedding", emb_q)

    conv_scales = []
    for i, conv in enumerate(model.convs):
        # Transpose [out, in, k] -> [out, k, in] so input channels are contiguous vec4s on GPU.
        w_oki = conv.weight.detach().permute(0, 2, 1).contiguous()
        q, scale = quantize_int8_rows(w_oki)
        add_i8(f"conv{i}Weight", q)
        conv_scales.append(scale)

    i8_bytes = byte_offset

    # 2. FP32 scales, norms, biases, classifier, and CRF section
    add_f32("embeddingScale", emb_scale)
    add_f32("embedNormWeight", model.embed_norm.weight)
    for i, (conv, norm, scale) in enumerate(zip(model.convs, model.norms, conv_scales)):
        add_f32(f"conv{i}Scale", scale)
        add_f32(f"conv{i}Bias", conv.bias)
        add_f32(f"norm{i}Weight", norm.weight)
    add_f32("classifierWeight", model.classifier.weight)
    add_f32("classifierBias", model.classifier.bias)
    add_f32("crfStart", model.crf_start)
    add_f32("crfTrans", model.crf_trans)
    add_f32("crfEnd", model.crf_end)

    binary = b"".join(parts)
    sha = hashlib.sha256(binary).hexdigest()
    manifest = {
        "format": 2,
        "precision": "int8",
        "architecture": {
            "vocabSize": VOCAB,
            "embeddingSize": width,
            "hiddenSize": width,
            "featureCount": FEATURES,
            "convKernelSize": 3,
            "convDilations": DILATIONS,
            "classCount": CLASSES,
            "windowSize": WINDOW,
            "coreSize": CORE,
            "haloSize": HALO,
        },
        "labels": ["O"] + [f"{tag}-{label}" for label in LABELS for tag in ("B", "I")],
        "i8ByteLength": i8_bytes,
        "byteLength": len(binary),
        "sha256": sha,
        "tensors": tensors,
    }
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    (output / "model.bin").write_bytes(binary)
    (output / "model.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return {"bytes": len(binary), "i8Bytes": i8_bytes, "sha256": sha, "width": width, "epoch": saved["epoch"]}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default="artifacts/model.pt")
    parser.add_argument("--output", default="public")
    args = parser.parse_args()
    info = export_model(args.checkpoint, args.output)
    print(json.dumps(info))


if __name__ == "__main__":
    main()
