"""Train from random parameters. Select only on held-out validation entities."""
import argparse
import hashlib
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from training.evaluate import infer_records, load_records, score
from training.generate import augment_training, mix_training
from training.model import Model, prepare, targets, windows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=72)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--seed", type=int, default=1729)
    parser.add_argument("--lr", type=float, default=0.002)
    parser.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    parser.add_argument("--train", default="data/train.jsonl")
    parser.add_argument("--validation", default="data/validation.jsonl")
    parser.add_argument("--output", default="artifacts/model.pt")
    parser.add_argument("--report", default="reports/training.json")
    parser.add_argument("--augment", type=int, default=16000)
    parser.add_argument("--mix", type=int, default=12000)
    args = parser.parse_args()
    torch.set_num_threads(6)
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    np.random.seed(args.seed)
    rng = random.Random(args.seed)
    records, validation = load_records(args.train), load_records(args.validation)
    extra = augment_training(args.augment, args.seed + 1)
    extra += mix_training(records + extra, args.mix, args.seed + 2)
    records += extra
    samples = []
    for record in records:
        features, ranges = prepare(record["text"])
        y = targets(record, ranges)
        for part, begin, end, start in windows(features):
            part_y = np.full(len(part), -100, dtype=np.int64)
            part_y[begin:end] = y[start:start + end - begin]
            if np.any(part_y != -100):
                samples.append((part, part_y))
    model = Model().to(args.device)
    initial = hashlib.sha256(b"".join(t.detach().cpu().numpy().tobytes() for t in model.parameters())).hexdigest()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    weights = torch.ones(17, device=args.device)
    weights[0] = 0.35
    loss_fn = nn.CrossEntropyLoss(weight=weights, ignore_index=-100)
    report = {"arguments": vars(args), "torch": torch.__version__, "initial_parameters_sha256": initial,
              "initialization": "random scratch, no imported parameters", "training_documents": len(records),
              "validation_documents": len(validation), "training_windows": len(samples),
              "data_sha256": {p: hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in (args.train, args.validation)}, "epochs": []}
    report["augmentation_sha256"] = hashlib.sha256(json.dumps(extra, sort_keys=True).encode()).hexdigest()
    best, best_epoch = -1, 0
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.report).parent.mkdir(parents=True, exist_ok=True)
    for epoch in range(1, args.epochs + 1):
        started = time.perf_counter()
        model.train()
        rng.shuffle(samples)
        # Nearby lengths share a batch without discarding or concatenating documents.
        blocks = [sorted(samples[i:i + args.batch_size * 20], key=lambda s: len(s[0]))
                  for i in range(0, len(samples), args.batch_size * 20)]
        batches = [block[i:i + args.batch_size] for block in blocks for i in range(0, len(block), args.batch_size)]
        rng.shuffle(batches)
        loss_sum = 0
        for batch in batches:
            length = max(len(x) for x, _ in batch)
            x = np.zeros((len(batch), length, 6), dtype=np.int64)
            y = np.full((len(batch), length), -100, dtype=np.int64)
            lengths = []
            for row, (features, labels) in enumerate(batch):
                x[row, :len(features)] = features
                y[row, :len(labels)] = labels
                lengths.append(len(features))
            optimizer.zero_grad(set_to_none=True)
            logits = model(torch.from_numpy(x).to(args.device), torch.tensor(lengths, device=args.device))
            loss = loss_fn(logits.reshape(-1, 17), torch.from_numpy(y).to(args.device).reshape(-1))
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            loss_sum += loss.item()
        measured = score(validation, infer_records(model, validation, args.device))
        value = measured["macro_f1"]
        summary = {"epoch": epoch, "loss": loss_sum / len(batches), "validation_macro_f1": value,
                   "validation_micro": measured["micro"], "categories": measured["categories"],
                   "seconds": time.perf_counter() - started}
        report["epochs"].append(summary)
        if value > best:
            best, best_epoch = value, epoch
            torch.save({"state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                        "epoch": epoch, "seed": args.seed, "validation_macro_f1": value,
                        "initial_parameters_sha256": initial}, args.output)
        report["selected_epoch"] = best_epoch
        Path(args.report).write_text(json.dumps(report, indent=2) + "\n")
        print(json.dumps(summary), flush=True)
        for group in optimizer.param_groups:
            group["lr"] = args.lr * (0.25 + 0.75 * (1 - epoch / args.epochs))


if __name__ == "__main__":
    main()
