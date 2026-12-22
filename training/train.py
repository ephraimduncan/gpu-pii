"""Two-stage scratch training: fast CE pretraining followed by joint CRF + INT8 QAT."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import copy
import hashlib
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from training.evaluate import infer_records, load_records, score
from training.generate import augment_training, mix_training
from training.model import CLASSES, FEATURES, WIDTH, Model, prepare, targets, windows


def _prepare_chunk(chunk: list[dict]) -> list[tuple[np.ndarray, np.ndarray]]:
    out = []
    for record in chunk:
        features, ranges = prepare(record["text"])
        y = targets(record, ranges)
        for part, begin, end, start in windows(features):
            part_y = np.full(len(part), -100, dtype=np.int64)
            part_y[begin:end] = y[start:start + end - begin]
            # Guarantee every unmasked I-label has a valid or marginalized predecessor for CRF.
            for idx in range(len(part_y)):
                val = int(part_y[idx])
                if val > 0 and val % 2 == 0:
                    if idx == 0 or int(part_y[idx - 1]) not in (-100, val - 1, val):
                        part_y[idx] = -100
            if np.any(part_y != -100):
                out.append((part, part_y))
    return out


def build_samples(records: list[dict], workers: int = 6) -> list[tuple[np.ndarray, np.ndarray]]:
    if len(records) < 4000 or workers <= 1:
        return _prepare_chunk(records)
    chunk_size = (len(records) + workers - 1) // workers
    chunks = [records[i:i + chunk_size] for i in range(0, len(records), chunk_size)]
    samples = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for part in pool.map(_prepare_chunk, chunks):
            samples.extend(part)
    return samples


def make_batches(samples, batch_size: int, rng: random.Random):
    order = list(range(len(samples)))
    rng.shuffle(order)
    blocks = [
        sorted(order[i:i + batch_size * 24], key=lambda idx: len(samples[idx][0]))
        for i in range(0, len(order), batch_size * 24)
    ]
    batches = [block[i:i + batch_size] for block in blocks for i in range(0, len(block), batch_size)]
    rng.shuffle(batches)
    return batches


def update_ema(ema: Model, model: Model, decay: float) -> None:
    with torch.no_grad():
        for p_ema, p in zip(ema.parameters(), model.parameters()):
            p_ema.mul_(decay).add_(p, alpha=1.0 - decay)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--width", type=int, default=WIDTH)
    parser.add_argument("--dropout", type=float, default=0.10)
    parser.add_argument("--ce-epochs", type=int, default=10)
    parser.add_argument("--qat-epochs", type=int, default=4)
    parser.add_argument("--resume", default=None)
    parser.add_argument("--batch-size", type=int, default=192)
    parser.add_argument("--crf-batch-size", type=int, default=128)
    parser.add_argument("--seed", type=int, default=1729)
    parser.add_argument("--lr", type=float, default=0.004)
    parser.add_argument("--qat-lr", type=float, default=0.0008)
    parser.add_argument("--ema-decay", type=float, default=0.992)
    parser.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    parser.add_argument("--train", default="data/train.jsonl")
    parser.add_argument("--validation", default="data/validation.jsonl")
    parser.add_argument("--output", default="artifacts/model.pt")
    parser.add_argument("--report", default="reports/training.json")
    parser.add_argument("--augment", type=int, default=28000)
    parser.add_argument("--mix", type=int, default=32000)
    args = parser.parse_args()

    torch.set_num_threads(6)
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    np.random.seed(args.seed)
    rng = random.Random(args.seed)

    t_load = time.perf_counter()
    records = load_records(args.train)
    validation = load_records(args.validation)
    extra = augment_training(args.augment, args.seed + 1)
    extra += mix_training(records + extra, args.mix, args.seed + 2)
    records += extra
    samples = build_samples(records)
    print(json.dumps({
        "stage": "data_ready",
        "train_docs": len(records),
        "val_docs": len(validation),
        "windows": len(samples),
        "seconds": round(time.perf_counter() - t_load, 2),
    }), flush=True)

    model = Model(width=args.width, dropout=args.dropout).to(args.device)
    if args.resume:
        resumed = torch.load(args.resume, map_location="cpu", weights_only=True)
        model.load_state_dict(resumed["state_dict"])
    ema = copy.deepcopy(model).to(args.device)
    initial = hashlib.sha256(b"".join(t.detach().cpu().numpy().tobytes() for t in model.parameters())).hexdigest()

    weights = torch.ones(CLASSES, device=args.device)
    weights[0] = 0.4
    ce_fn = nn.CrossEntropyLoss(weight=weights, ignore_index=-100)
    ce_unweighted = nn.CrossEntropyLoss(ignore_index=-100)

    report = {
        "arguments": vars(args),
        "torch": torch.__version__,
        "width": args.width,
        "initial_parameters_sha256": initial,
        "initialization": "random scratch, no imported parameters",
        "training_documents": len(records),
        "validation_documents": len(validation),
        "training_windows": len(samples),
        "epochs": [],
    }
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.report).parent.mkdir(parents=True, exist_ok=True)

    # Stage 1: Fast FP32 CE pretraining
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    best_ce = -1.0
    best_ce_state = None
    step = 0

    use_amp = args.device == "mps"
    grad_scale = 256.0 if use_amp else 1.0

    for epoch in range(1, args.ce_epochs + 1):
        started = time.perf_counter()
        model.train()
        model.quantized = False
        batches = make_batches(samples, args.batch_size, rng)
        loss_sum = 0.0
        for batch in batches:
            step += 1
            length = max(len(samples[idx][0]) for idx in batch)
            x = np.zeros((len(batch), length, FEATURES), dtype=np.int64)
            y = np.full((len(batch), length), -100, dtype=np.int64)
            lengths = []
            for row, idx in enumerate(batch):
                features, labels = samples[idx]
                x[row, :len(features)] = features
                y[row, :len(labels)] = labels
                lengths.append(len(features))
            xt = torch.from_numpy(x).to(args.device)
            yt = torch.from_numpy(y).to(args.device)
            lt = torch.tensor(lengths, device=args.device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("mps", dtype=torch.float16, enabled=use_amp):
                logits = model(xt, lt)
            loss = ce_fn(logits.float().reshape(-1, CLASSES), yt.reshape(-1))
            (loss * grad_scale).backward()
            if grad_scale != 1.0:
                inv_scale = 1.0 / grad_scale
                for p in model.parameters():
                    if p.grad is not None:
                        p.grad.mul_(inv_scale)
            nn.utils.clip_grad_norm_(model.parameters(), 3.0)
            optimizer.step()
            if step % 4 == 0:
                update_ema(ema, model, min(args.ema_decay, (1 + step // 4) / (10 + step // 4)))
            loss_sum += loss.item()
        update_ema(ema, model, args.ema_decay)

        # Cosine schedule with 1-epoch warmup
        progress = epoch / max(1, args.ce_epochs)
        lr = args.lr * (0.08 + 0.92 * 0.5 * (1.0 + math.cos(math.pi * progress)))
        for group in optimizer.param_groups:
            group["lr"] = lr

        ema.quantized = False
        measured = score(validation, infer_records(ema, validation, args.device, use_crf=False))
        val_macro = measured["macro_f1"]
        summary = {
            "epoch": epoch,
            "stage": "ce",
            "loss": round(loss_sum / len(batches), 5),
            "validation_macro_f1": round(val_macro, 6),
            "validation_micro_f1": round(measured["micro"]["f1"], 6),
            "seconds": round(time.perf_counter() - started, 2),
        }
        report["epochs"].append(summary)
        if val_macro > best_ce:
            best_ce = val_macro
            best_ce_state = {k: v.detach().cpu().clone() for k, v in ema.state_dict().items()}
        print(json.dumps(summary), flush=True)

    # Load best Stage-1 EMA weights before Stage-2 CRF + INT8 QAT fine-tuning
    if best_ce_state is not None:
        model.load_state_dict(best_ce_state)
        ema.load_state_dict(best_ce_state)

    # Stage 2: Joint Linear-Chain CRF + INT8 Quantization-Aware Training
    crf_params = [model.crf_start, model.crf_trans, model.crf_end]
    crf_ids = {id(p) for p in crf_params}
    backbone_params = [p for p in model.parameters() if id(p) not in crf_ids]
    optimizer = torch.optim.AdamW(
        [
            {"params": backbone_params, "lr": args.qat_lr, "weight_decay": 0.005},
            {"params": crf_params, "lr": args.qat_lr * 10.0, "weight_decay": 0.0},
        ]
    )

    best_qat = -1.0
    best_epoch = args.ce_epochs
    qat_step = 0

    for q_epoch in range(1, args.qat_epochs + 1):
        epoch = args.ce_epochs + q_epoch
        started = time.perf_counter()
        model.train()
        model.quantized = True
        batches = make_batches(samples, args.crf_batch_size, rng)
        loss_sum = 0.0
        for batch in batches:
            qat_step += 1
            length = max(len(samples[idx][0]) for idx in batch)
            x = np.zeros((len(batch), length, FEATURES), dtype=np.int64)
            y = np.full((len(batch), length), -100, dtype=np.int64)
            lengths = []
            for row, idx in enumerate(batch):
                features, labels = samples[idx]
                x[row, :len(features)] = features
                y[row, :len(labels)] = labels
                lengths.append(len(features))
            xt = torch.from_numpy(x).to(args.device)
            yt = torch.from_numpy(y).to(args.device)
            lt = torch.tensor(lengths, device=args.device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("mps", dtype=torch.float16, enabled=use_amp):
                logits = model(xt, lt)
            logits_f = logits.float()
            crf_l = model.crf_loss(logits_f, yt, lt)
            ce_l = ce_unweighted(logits_f.reshape(-1, CLASSES), yt.reshape(-1))
            loss = crf_l + 0.10 * ce_l
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
            if qat_step % 4 == 0:
                update_ema(ema, model, min(0.985, (1 + qat_step // 4) / (8 + qat_step // 4)))
            loss_sum += loss.item()
        update_ema(ema, model, 0.985)

        progress = q_epoch / max(1, args.qat_epochs)
        decay_factor = 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * progress))
        optimizer.param_groups[0]["lr"] = args.qat_lr * decay_factor
        optimizer.param_groups[1]["lr"] = args.qat_lr * 10.0 * decay_factor

        # Evaluate BOTH raw model and EMA under exact INT8 quantization + CRF
        best_candidate_score = -1.0
        best_candidate_state = None
        best_measured = None
        for cand in (ema, model):
            cand.quantized = True
            m = score(validation, infer_records(cand, validation, args.device, use_crf=True))
            if m["macro_f1"] > best_candidate_score:
                best_candidate_score = m["macro_f1"]
                best_candidate_state = {k: v.detach().cpu().clone() for k, v in cand.state_dict().items()}
                best_measured = m

        summary = {
            "epoch": epoch,
            "stage": "qat_crf",
            "loss": round(loss_sum / len(batches), 5),
            "validation_macro_f1": round(best_candidate_score, 6),
            "validation_micro_f1": round(best_measured["micro"]["f1"], 6),
            "seconds": round(time.perf_counter() - started, 2),
        }
        report["epochs"].append(summary)
        if best_candidate_score > best_qat:
            best_qat = best_candidate_score
            best_epoch = epoch
            torch.save({
                "state_dict": best_candidate_state,
                "epoch": epoch,
                "width": args.width,
                "quantized": True,
                "seed": args.seed,
                "validation_macro_f1": best_candidate_score,
                "initial_parameters_sha256": initial,
            }, args.output)
        report["selected_epoch"] = best_epoch
        Path(args.report).write_text(json.dumps(report, indent=2) + "\n")
        print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
