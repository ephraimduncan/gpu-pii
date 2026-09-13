"""Scratch-initialized token CNN and the browser feature contract."""
import unicodedata

import numpy as np
import torch
from torch import nn

LABELS = ["PERSON", "EMAIL", "PHONE", "ADDRESS", "DATE_OF_BIRTH", "US_SSN", "PAYMENT_CARD", "IP_ADDRESS"]
WIDTH = 96
VOCAB = 8744
DILATIONS = [1, 2, 4, 8, 16]
HALO = sum(DILATIONS)
CORE = 450


class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding = nn.Embedding(VOCAB, WIDTH)
        self.convs = nn.ModuleList(nn.Conv1d(WIDTH, WIDTH, 3, padding=d, dilation=d) for d in DILATIONS)
        self.classifier = nn.Linear(WIDTH, 17)
        nn.init.normal_(self.embedding.weight, std=0.12)

    def forward(self, features, lengths=None):
        if self.training:
            # Random word hashes simulate unseen vocabulary without changing token shapes.
            features = features.clone()
            replace = (features[:, :, 5] == 8736) & (torch.rand(features.shape[:2], device=features.device) < 0.1)
            features[:, :, 0] = torch.where(replace, torch.randint(8192, features.shape[:2], device=features.device), features[:, :, 0])
        embedded = self.embedding(features)
        x = embedded.sum(dim=2).relu().transpose(1, 2)
        mask = None
        if lengths is not None:
            mask = (torch.arange(features.shape[1], device=features.device)[None, :] < lengths[:, None])[:, None, :]
            x = x * mask
        for conv in self.convs:
            x = (x + nn.functional.dropout(conv(x), p=0.15, training=self.training)).relu()
            if mask is not None:
                x = x * mask
        return self.classifier(x.transpose(1, 2))


def prepare(text):
    ranges, values = [], []
    i = 0
    while i < len(text):
        start, kind = i, char_kind(text[i])
        i += 1
        if kind in (0, 1, 2):
            while i < len(text) and char_kind(text[i]) == kind:
                i += 1
        elif text[start:i] == "\r" and i < len(text) and text[i] == "\n":
            i += 1
        token = text[start:i]
        letters = [c for c in token if "A" <= c <= "Z" or "a" <= c <= "z"]
        if kind == 0:
            shape = 3
            if letters:
                if all("a" <= c <= "z" for c in letters):
                    shape = 0
                elif all("A" <= c <= "Z" for c in letters):
                    shape = 1
                elif "A" <= letters[0] <= "Z" and all("a" <= c <= "z" for c in letters[1:]):
                    shape = 2
        else:
            shape = {1: 4, 2: 5, 3: 6, 4: 7}[kind]
        h = 2166136261
        for c in token:
            cp = ord(c)
            if 65 <= cp <= 90:
                cp += 32
            elif 48 <= cp <= 57:
                cp = 48
            h = ((h ^ cp) * 16777619) & 0xffffffff
        values.append([h % 8192, 8192 + shape, 8208 + min(ord(token[0]), 255),
                       8464 + min(ord(token[-1]), 255), 8720 + min(len(token), 15), 8736 + kind])
        ranges.append((start, i))
    return np.asarray(values, dtype=np.int64).reshape(-1, 6), ranges


def char_kind(c):
    if unicodedata.category(c)[0] in "LM":
        return 0
    if "0" <= c <= "9":
        return 1
    if c in " \t":
        return 2
    if c in "\r\n":
        return 3
    return 4


def targets(record, ranges):
    y = np.zeros(len(ranges), dtype=np.int64)
    spans = sorted(record["spans"], key=lambda s: s["start"])
    for span in spans:
        label = LABELS.index(span["label"])
        hit = [i for i, (a, b) in enumerate(ranges) if a < span["end"] and b > span["start"]]
        if not hit:
            continue
        if ranges[hit[0]][0] != span["start"] or ranges[hit[-1]][1] != span["end"]:
            y[hit] = -100
            continue
        y[hit] = 2 + label * 2
        y[hit[0]] = 1 + label * 2
    for span in record.get("ignore", []):
        for i, (a, b) in enumerate(ranges):
            if a < span["end"] and b > span["start"]:
                y[i] = -100
    return y


def viterbi(logits):
    """Select the highest-scoring BIO path with valid I-label transitions."""
    count, classes = logits.shape
    scores = np.full(classes, -np.inf, dtype=np.float64)
    scores[0] = 0
    history = np.empty((count, classes), dtype=np.uint8)
    inside = np.arange(2, classes, 2)
    labels = np.empty(count, dtype=np.int64)
    for index, row in enumerate(logits):
        previous = np.full(classes, scores.argmax(), dtype=np.uint8)
        previous[inside] = np.where(scores[inside - 1] >= scores[inside], inside - 1, inside)
        history[index] = previous
        scores = row.astype(np.float64) + scores[previous]
    best = scores.argmax()
    for index in range(count - 1, -1, -1):
        labels[index] = best
        best = history[index, best]
    return labels


def decode(ranges, labels):
    spans = []
    current = None
    for (start, end), value in zip(ranges, labels):
        value = int(value)
        if value == 0:
            current = None
            continue
        label = LABELS[(value - 1) // 2]
        if current is not None and value % 2 == 0 and current["label"] == label and current["end"] == start:
            current["end"] = end
        else:
            current = {"start": start, "end": end, "label": label}
            spans.append(current)
    return spans


def windows(features):
    for start in range(0, len(features), CORE):
        end = min(start + CORE, len(features))
        left, right = max(0, start - HALO), min(len(features), end + HALO)
        yield features[left:right], start - left, end - left, start
