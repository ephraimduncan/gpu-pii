"""Export unchanged FP32 tensors and browser parity fixtures."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from training.model import DILATIONS, LABELS, Model, VOCAB, WIDTH, prepare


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
    texts = ["", "🙂 Dr. Zoë O’Neill wrote to zoe@example.com.\r\nDOB: 1991-04-03.",
             "Call +1 (415) 555-0134 ext. 82. SSN: 123-45-6789. Card: 4111 1111 1111 1111.",
             "Send it to 42 Maple Street, Apt 3\nBoston, MA 02110. Host [2001:db8::1]:443; local 10.0.0.1.",
             "The meeting is on 1991-04-03 in Paris. Price: $19.95. Ticket 123456789. e\u0301 中文\t<svg onload=alert(1)>",
             "note " * 222 + "Email: boundary@example.com. " + "note " * 240 + "Email: final@example.net."]
    fixtures = []
    with torch.inference_mode():
        for text in texts:
            features, ranges = prepare(text)
            logits = model(torch.from_numpy(features[None]))[0].numpy() if len(features) else np.empty((0, 17))
            utf16 = lambda n: len(text[:n].encode("utf-16-le", errors="surrogatepass")) // 2
            fixtures.append({"text": text, "features": features.reshape(-1).tolist(),
                             "ranges": [{"start": utf16(a), "end": utf16(b)} for a, b in ranges],
                             "logits": logits.reshape(-1).tolist(), "labels": logits.argmax(-1).tolist() if len(features) else []})
    (output / "parity.json").write_text(json.dumps(fixtures) + "\n")
    print(json.dumps({"bytes": len(binary), "sha256": manifest["sha256"], "parameters": offset, "epoch": saved["epoch"]}))


if __name__ == "__main__":
    main()
