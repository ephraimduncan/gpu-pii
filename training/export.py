"""Export unchanged FP32 tensors for browser inference."""
import argparse
import hashlib
import json
from pathlib import Path

import torch

from training.model import DILATIONS, LABELS, Model, VOCAB, WIDTH


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default="artifacts/model.pt")
    parser.add_argument("--output", default="public")
    args = parser.parse_args()
    saved = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    model = Model().eval()
    model.load_state_dict(saved["state_dict"])
    tensors, parts, offset = {}, [], 0
    names = [("embedding", model.embedding.weight)]
    for i, conv in enumerate(model.convs):
        names += [(f"conv{i}Weight", conv.weight), (f"conv{i}Bias", conv.bias)]
    names += [("classifierWeight", model.classifier.weight), ("classifierBias", model.classifier.bias)]
    for name, tensor in names:
        array = tensor.detach().numpy().astype("<f4")
        tensors[name] = {"shape": list(array.shape), "offset": offset}
        offset += array.size
        parts.append(array.tobytes())
    binary = b"".join(parts)
    manifest = {"format": 1, "architecture": {"vocabSize": VOCAB, "embeddingSize": WIDTH, "hiddenSize": WIDTH,
                  "featureCount": 6, "convKernelSize": 3, "convDilations": DILATIONS, "classCount": 17,
                  "windowSize": 512, "coreSize": 450, "haloSize": 31},
                "labels": ["O"] + [tag + "-" + label for label in LABELS for tag in ("B", "I")],
                "byteLength": len(binary), "sha256": hashlib.sha256(binary).hexdigest(), "tensors": tensors}
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    (output / "model.bin").write_bytes(binary)
    (output / "model.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps({"bytes": len(binary), "sha256": manifest["sha256"], "parameters": offset, "epoch": saved["epoch"]}))


if __name__ == "__main__":
    main()
