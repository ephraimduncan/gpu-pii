"""Format-2 scratch-trained INT8-quantizable dilated CNN + CRF model and feature contract."""
import unicodedata

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

LABELS = ["PERSON", "EMAIL", "PHONE", "ADDRESS", "DATE_OF_BIRTH", "US_SSN", "PAYMENT_CARD", "IP_ADDRESS"]
CLASSES = 17
FEATURES = 8
VOCAB = 7792
WIDTH = 64
DILATIONS = [1, 2, 4, 8, 16, 32]
HALO = sum(DILATIONS)
WINDOW = 512
CORE = WINDOW - 2 * HALO

_FNV_OFFSET = 2166136261
_FNV_SALT = 2166136261 ^ 0x9E3779B9
_FNV_PRIME = 16777619

_ASCII_KIND = [4] * 128
for _c in range(65, 91):
    _ASCII_KIND[_c] = 0
for _c in range(97, 123):
    _ASCII_KIND[_c] = 0
for _c in range(48, 58):
    _ASCII_KIND[_c] = 1
_ASCII_KIND[32] = 2
_ASCII_KIND[9] = 2
_ASCII_KIND[10] = 3
_ASCII_KIND[13] = 3


def quantize_int8_rows(tensor: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Return symmetric per-row INT8 values in [-127, 127] and FP32 row scales."""
    flat = tensor.reshape(tensor.shape[0], -1)
    scale = flat.abs().amax(dim=1, keepdim=True).clamp(min=1e-8) / 127.0
    q = torch.clamp(torch.round(flat / scale), -127.0, 127.0)
    return q.to(torch.int8).reshape_as(tensor), scale.squeeze(1)


def fake_quant_int8(tensor: torch.Tensor) -> torch.Tensor:
    """Straight-through symmetric per-row INT8 fake quantization."""
    flat = tensor.reshape(tensor.shape[0], -1)
    scale = flat.abs().amax(dim=1, keepdim=True).clamp(min=1e-8) / 127.0
    q = torch.clamp(torch.round(flat / scale), -127.0, 127.0)
    deq = (q * scale).reshape_as(tensor)
    return tensor + (deq - tensor).detach()


class RMSNorm(nn.Module):
    def __init__(self, width: int, eps: float = 1e-5):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(width))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        out = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps) * self.weight.float()
        return out.to(x.dtype)


class Model(nn.Module):
    def __init__(self, width: int = WIDTH, dropout: float = 0.12):
        super().__init__()
        self.width = width
        self.dropout = dropout
        self.quantized = False
        self.embedding = nn.Embedding(VOCAB, width)
        self.embed_norm = RMSNorm(width)
        self.convs = nn.ModuleList(
            nn.Conv1d(width, width, 3, padding=d, dilation=d) for d in DILATIONS
        )
        self.norms = nn.ModuleList(RMSNorm(width) for _ in DILATIONS)
        self.classifier = nn.Linear(width, CLASSES)
        self.crf_start = nn.Parameter(torch.zeros(CLASSES))
        self.crf_trans = nn.Parameter(torch.zeros(CLASSES, CLASSES))
        self.crf_end = nn.Parameter(torch.zeros(CLASSES))

        valid_start = torch.ones(CLASSES, dtype=torch.bool)
        valid_trans = torch.ones(CLASSES, CLASSES, dtype=torch.bool)
        for curr in range(2, CLASSES, 2):
            valid_start[curr] = False
            valid_trans[:, curr] = False
            valid_trans[curr - 1, curr] = True
            valid_trans[curr, curr] = True
        self.register_buffer("valid_start", valid_start, persistent=False)
        self.register_buffer("valid_trans", valid_trans, persistent=False)

        nn.init.normal_(self.embedding.weight, std=0.1)
        for conv in self.convs:
            nn.init.kaiming_normal_(conv.weight, nonlinearity="relu")
            nn.init.zeros_(conv.bias)

    def masked_crf(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        start = self.crf_start.masked_fill(~self.valid_start, -1e4)
        trans = self.crf_trans.masked_fill(~self.valid_trans, -1e4)
        return start, trans, self.crf_end

    def forward(self, features: torch.Tensor, lengths: torch.Tensor | None = None) -> torch.Tensor:
        if self.training:
            # Randomly perturb whole-word hashes on letter tokens so unseen words rely on affixes and context.
            features = features.clone()
            is_letter = features[:, :, 7] < 7728
            drop1 = is_letter & (torch.rand(features.shape[:2], device=features.device) < 0.15)
            drop2 = is_letter & (torch.rand(features.shape[:2], device=features.device) < 0.15)
            features[:, :, 0] = torch.where(drop1, torch.randint(4096, features.shape[:2], device=features.device), features[:, :, 0])
            features[:, :, 1] = torch.where(drop2, 4096 + torch.randint(2048, features.shape[:2], device=features.device), features[:, :, 1])

        emb_w = fake_quant_int8(self.embedding.weight) if self.quantized else self.embedding.weight
        x = F.embedding(features, emb_w).sum(dim=2)
        x = self.embed_norm(x)

        mask = None
        if lengths is not None:
            mask = (torch.arange(features.shape[1], device=features.device)[None, :] < lengths[:, None]).unsqueeze(-1)
            x = x * mask

        seq_len = features.shape[1]
        for conv, norm in zip(self.convs, self.norms):
            d = conv.dilation[0]
            h = F.silu(x)
            if mask is not None:
                h = h * mask
            p = F.pad(h, (0, 0, d, d))
            cat = torch.cat((p[:, :seq_len], h, p[:, 2 * d:]), dim=-1)
            w = fake_quant_int8(conv.weight) if self.quantized else conv.weight
            w_lin = w.permute(0, 2, 1).reshape(self.width, 3 * self.width)
            y = F.linear(cat, w_lin, conv.bias)
            if self.training and self.dropout > 0:
                y = F.dropout(y, p=self.dropout, training=True)
            x = norm(x + y)
            if mask is not None:
                x = x * mask

        return self.classifier(F.silu(x))

    def crf_loss(self, emissions: torch.Tensor, labels: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        """Exact partial-label Linear-Chain CRF negative log-likelihood via parallel matmul scan."""
        start, trans, end = self.masked_crf()
        log_z = _crf_log_partition(emissions, trans, start, end, lengths)
        # At ignored positions (-100), allow all classes so the numerator marginalizes cleanly.
        unmasked = labels != -100
        safe_labels = labels.clamp(min=0)
        allowed = torch.zeros_like(emissions, dtype=torch.bool)
        allowed.scatter_(2, safe_labels.unsqueeze(2), True)
        allowed = allowed | (~unmasked).unsqueeze(2)
        log_gold = _crf_log_partition(emissions, trans, start, end, lengths, allowed)
        loss = (log_z - log_gold).clamp(min=0.0)
        denom = unmasked.sum().clamp(min=1).float()
        return loss.sum() / denom


def _log_matmul(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    ma = a.amax(dim=-1, keepdim=True)
    mb = b.amax(dim=-2, keepdim=True)
    ea = torch.exp((a - ma).clamp(min=-40.0))
    eb = torch.exp((b - mb).clamp(min=-40.0))
    return torch.log(torch.matmul(ea, eb).clamp(min=1e-30)) + ma + mb


def _crf_log_partition(
    emissions: torch.Tensor,
    trans: torch.Tensor,
    start: torch.Tensor,
    end: torch.Tensor,
    lengths: torch.Tensor,
    allowed: torch.Tensor | None = None,
) -> torch.Tensor:
    bsz, seq_len, classes = emissions.shape
    device = emissions.device
    em = emissions if allowed is None else emissions.masked_fill(~allowed, -1e4)
    if seq_len == 1:
        return torch.logsumexp(start.unsqueeze(0) + em[:, 0] + end.unsqueeze(0), dim=1)

    steps = seq_len - 1
    mat = trans.view(1, 1, classes, classes) + em[:, 1:].unsqueeze(-2)
    active = (torch.arange(1, seq_len, device=device).unsqueeze(0) < lengths.unsqueeze(1)).view(bsz, steps, 1, 1)
    eye = torch.full((classes, classes), -1e4, device=device, dtype=em.dtype)
    eye.fill_diagonal_(0.0)
    mat = torch.where(active, mat, eye.view(1, 1, classes, classes))

    while mat.shape[1] > 1:
        if mat.shape[1] % 2 == 1:
            mat = torch.cat([mat, eye.view(1, 1, classes, classes).expand(bsz, 1, classes, classes)], dim=1)
        mat = _log_matmul(mat[:, 0::2], mat[:, 1::2])

    alpha0 = start.unsqueeze(0) + em[:, 0]
    alpha_end = torch.logsumexp(alpha0.unsqueeze(2) + mat[:, 0], dim=1)
    return torch.logsumexp(alpha_end + end.unsqueeze(0), dim=1)


def char_kind(c: str) -> int:
    cp = ord(c)
    if cp < 128:
        return _ASCII_KIND[cp]
    cat = unicodedata.category(c)
    return 0 if cat[0] in ("L", "M") else 4


def prepare(text: str) -> tuple[np.ndarray, list[tuple[int, int]]]:
    """Segment text mechanically and compute 8 sparse feature IDs per token."""
    ranges: list[tuple[int, int]] = []
    values: list[list[int]] = []
    n = len(text)
    i = 0
    ascii_kind = _ASCII_KIND
    uc_cat = unicodedata.category

    while i < n:
        start = i
        ch0 = text[i]
        cp0 = ord(ch0)
        kind = ascii_kind[cp0] if cp0 < 128 else (0 if uc_cat(ch0)[0] in ("L", "M") else 4)
        i += 1
        if kind < 3:
            while i < n:
                ch = text[i]
                cp = ord(ch)
                k = ascii_kind[cp] if cp < 128 else (0 if uc_cat(ch)[0] in ("L", "M") else 4)
                if k != kind:
                    break
                i += 1
        elif cp0 == 13 and i < n and text[i] == "\n":
            i += 1

        token = text[start:i]
        length = i - start

        h1 = _FNV_OFFSET
        h2 = _FNV_SALT
        hp = _FNV_OFFSET
        hs = _FNV_OFFSET
        suf_start = length - 3 if length > 3 else 0

        for idx, ch in enumerate(token):
            cp = ord(ch)
            low = cp + 32 if (65 <= cp <= 90 or 192 <= cp <= 214 or 216 <= cp <= 222) else cp
            folded = 48 if 48 <= low <= 57 else low
            h1 = ((h1 ^ folded) * _FNV_PRIME) & 0xFFFFFFFF
            h2 = ((h2 ^ folded) * _FNV_PRIME) & 0xFFFFFFFF
            if idx < 3:
                hp = ((hp ^ low) * _FNV_PRIME) & 0xFFFFFFFF
            if idx >= suf_start:
                hs = ((hs ^ low) * _FNV_PRIME) & 0xFFFFFFFF

        if kind == 0:
            case_count = 0
            all_lower = True
            all_upper = True
            first_upper = False
            rest_lower = True
            has_non_ascii = False
            all_hex = length <= 4
            for ch in token:
                cp = ord(ch)
                if cp < 128:
                    upper = 65 <= cp <= 90
                    lower = 97 <= cp <= 122
                    if all_hex and not (65 <= cp <= 70 or 97 <= cp <= 102):
                        all_hex = False
                else:
                    has_non_ascii = True
                    all_hex = False
                    cat = uc_cat(ch)
                    upper = cat == "Lu"
                    lower = cat == "Ll"
                if not upper and not lower:
                    continue
                if case_count == 0:
                    first_upper = upper
                elif upper:
                    rest_lower = False
                if not lower:
                    all_lower = False
                if not upper:
                    all_upper = False
                case_count += 1
            if case_count == 0:
                base = 3
            elif all_lower:
                base = 0
            elif all_upper:
                base = 1
            elif first_upper and rest_lower:
                base = 2
            else:
                base = 3
            shape_cls = (8 + base) if has_non_ascii else ((4 + base) if all_hex else base)
        elif kind == 1:
            if length <= 2:
                val = int(token)
                shape_cls = 12 if val <= 12 else (13 if val <= 31 else 14)
            elif length == 3:
                shape_cls = 15 if int(token) <= 255 else 16
            elif length == 4:
                val = int(token)
                shape_cls = 17 if 1900 <= val <= 2022 else (18 if 2023 <= val <= 2099 else 19)
            elif length == 5:
                shape_cls = 20
            elif length <= 8:
                shape_cls = 21
            elif length == 9:
                shape_cls = 22
            elif length <= 14:
                shape_cls = 23
            elif length <= 16:
                shape_cls = 24
            else:
                shape_cls = 25
        elif kind == 2:
            shape_cls = 26
        elif kind == 3:
            shape_cls = 27
        else:
            shape_cls = 28

        cp_last = ord(token[-1])
        values.append([
            h1 & 4095,
            4096 + (h2 & 2047),
            6144 + (hp & 511),
            6656 + (hs & 511),
            7168 + (cp0 if cp0 < 255 else 255),
            7424 + (cp_last if cp_last < 255 else 255),
            7680 + shape_cls,
            7712 + kind * 16 + (length if length < 15 else 15),
        ])
        ranges.append((start, i))

    return np.asarray(values, dtype=np.int64).reshape(-1, FEATURES), ranges


def targets(record: dict, ranges: list[tuple[int, int]]) -> np.ndarray:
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


def viterbi(
    logits: np.ndarray,
    crf_start: np.ndarray | None = None,
    crf_trans: np.ndarray | None = None,
    crf_end: np.ndarray | None = None,
) -> np.ndarray:
    """Select the highest-scoring valid BIO sequence using learned CRF transitions."""
    count, classes = logits.shape
    if count == 0:
        return np.empty(0, dtype=np.int64)

    if crf_start is None:
        start = np.zeros(classes, dtype=np.float64)
        start[2::2] = -np.inf
    else:
        start = crf_start.astype(np.float64, copy=True)
        start[2::2] = -np.inf

    if crf_trans is None:
        trans = np.zeros((classes, classes), dtype=np.float64)
        for curr in range(2, classes, 2):
            trans[:, curr] = -np.inf
            trans[curr - 1, curr] = 0.0
            trans[curr, curr] = 0.0
    else:
        trans = crf_trans.astype(np.float64, copy=True)
        for curr in range(2, classes, 2):
            prev_b = trans[curr - 1, curr]
            prev_i = trans[curr, curr]
            trans[:, curr] = -np.inf
            trans[curr - 1, curr] = prev_b
            trans[curr, curr] = prev_i

    end = np.zeros(classes, dtype=np.float64) if crf_end is None else crf_end.astype(np.float64)

    scores = start + logits[0].astype(np.float64)
    history = np.empty((count, classes), dtype=np.uint8)
    for t in range(1, count):
        cand = scores[:, None] + trans
        prev = cand.argmax(axis=0)
        history[t] = prev
        scores = cand[prev, np.arange(classes)] + logits[t].astype(np.float64)

    best = int((scores + end).argmax())
    labels = np.empty(count, dtype=np.int64)
    for t in range(count - 1, -1, -1):
        labels[t] = best
        best = int(history[t, best]) if t > 0 else 0
    return labels


def decode(ranges: list[tuple[int, int]], labels: np.ndarray) -> list[dict]:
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


def windows(features: np.ndarray):
    for start in range(0, len(features), CORE):
        end = min(start + CORE, len(features))
        left, right = max(0, start - HALO), min(len(features), end + HALO)
        yield features[left:right], start - left, end - left, start
