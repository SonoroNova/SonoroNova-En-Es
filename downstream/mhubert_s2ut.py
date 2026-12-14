#!/usr/bin/env python3
"""
mHuBERT-UnitY Direct Speech-to-Speech Translation Study (Experiments A & B).

Validates SonoroNova-ES end-to-end on natural human speech (FLEURS EN->ES and
Europarl-ST EN->ES) without any LLM, pretrained MT, or pretrained ASR model:

  * Frontend: Frozen self-supervised mHuBERT (95M, unlabeled speech only; 0
    text/translation labels) extracting 50 Hz layer-11 representations.
  * Pass 1: 2x Conv-GLU subsampler + 6-layer Transformer encoder (with aux
    Spanish subword CTC) + 4-layer Spanish BPE decoder.
  * Pass 2: UnitY-CTC speech-unit generator (16x transposed-conv upsampler +
    3-layer cross-attending Transformer + CTC over 1,000 mHuBERT Spanish units
    extracted from SonoroNova's synthesized Spanish waveforms `spa_audio`),
    synthesized to 16 kHz Spanish audio via frozen CodeHiFiGANVocoder.

Experiments:
  * Experiment A (Scaling Curve): Nested 10h c 25h c 50h c 100h c 250h subsets
    from the full Tier 1-3 SonoroNova release.
  * Experiment B (Quality-Tier Ablation): Matched 50h budgets comparing
    Tier-3-only vs Unfiltered (All Tiers 1-3, shared with scale-50h) vs Tier-1-only
    across 3 training seeds (42, 43, 44).
"""
from __future__ import annotations

import os
import sys
import types

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

# Prevent broken user-site tensorboard/tensorflow from crashing fairseq import.
sys.modules.setdefault(
    "torch.utils.tensorboard", types.SimpleNamespace(SummaryWriter=None)
)

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from functools import partial
import hashlib
import json
import math
import os
from pathlib import Path
import random
import shutil
import subprocess
import tempfile
import time
from typing import Sequence

import joblib
import numpy as np
import pandas as pd
import sentencepiece as spm
import soundfile as sf
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from config import HUBERT_CKPT, HUBERT_LAYER, KMEANS_CKPT, KMEANS_CLUSTERS, VOCODER_DIR
from data import load_benchmark_ids
from metrics import corpus_scores, paired_bootstrap

HERE = Path(__file__).resolve().parent
SONORONOVA_CSV = HERE / "manifests" / "sonoronova_release.csv"
BENCHMARK_CSV = HERE.parent / "eval" / "eval_results_Kokoro_output_MiLMMT-46-12B-v0.1.csv"
EP_DEV_TSV = HERE / "data" / "epst_en_es_dev.tsv"
EP_TEST_TSV = HERE / "data" / "epst_en_es_test.tsv"
FLEURS_TEST_TSV = HERE / "data" / "fleurs_eval" / "fleurs_en_es_test.tsv"

DATA_DIR = HERE / "data" / "mhubert_s2ut"
STUDY_DIR = HERE / "results" / "mhubert_s2ut" / "study_v1"

SAMPLE_RATE = 16_000
PAD, BOS, EOS, UNK = 0, 1, 2, 3
UNIT_OFFSET = 4

SCALE_ARMS = (
    ("scale-10h", 10.0, (1, 2, 3)),
    ("scale-25h", 25.0, (1, 2, 3)),
    ("scale-50h", 50.0, (1, 2, 3)),   # identical manifest to alltiers-50h
    ("scale-100h", 100.0, (1, 2, 3)),
    ("scale-250h", 250.0, (1, 2, 3)),
)

TIER_ARMS = (
    ("tier3-50h", 50.0, (3,)),
    ("scale-50h", 50.0, (1, 2, 3)),   # shared All-Tiers 50h arm
    ("tier1-50h", 50.0, (1,)),
)

ALL_ARM_SPECS = OrderedDict_specs = [
    ("scale-10h", 10.0, (1, 2, 3)),
    ("scale-25h", 25.0, (1, 2, 3)),
    ("scale-50h", 50.0, (1, 2, 3)),
    ("scale-100h", 100.0, (1, 2, 3)),
    ("scale-250h", 250.0, (1, 2, 3)),
    ("tier3-50h", 50.0, (3,)),
    ("tier1-50h", 50.0, (1,)),
]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def digest(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2))
    tmp.replace(path)


def normalized_source(text: str) -> str:
    import unicodedata

    folded = unicodedata.normalize("NFKC", str(text)).casefold()
    return " ".join("".join(c if c.isalnum() else " " for c in folded).split())


def dedupe_units(units: Sequence[int]) -> list[int]:
    out: list[int] = []
    for u in units:
        u_int = int(u)
        if not out or u_int != out[-1]:
            out.append(u_int)
    return out


def ctc_collapse_to_vocoder_units(pred_ids: Sequence[int]) -> list[int]:
    """Standard CTC collapse (merge repeats, drop blanks < UNIT_OFFSET), then
    deduplicate adjacent identical units for CodeHiFiGANVocoder dur_prediction."""
    collapsed: list[int] = []
    prev = -1
    for raw in pred_ids:
        tok = int(raw)
        if tok != prev:
            if tok >= UNIT_OFFSET:
                collapsed.append(tok)
            prev = tok
    return dedupe_units(collapsed)


_RESAMPLER_CACHE: dict[int, nn.Module] = {}


def load_waveform_16k(path: str | Path) -> np.ndarray:
    import torchaudio

    wav, sr = sf.read(str(path), dtype="float32")
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    if sr != SAMPLE_RATE:
        resampler = _RESAMPLER_CACHE.get(sr)
        if resampler is None:
            resampler = torchaudio.transforms.Resample(orig_freq=sr, new_freq=SAMPLE_RATE)
            _RESAMPLER_CACHE[sr] = resampler
        wav = resampler(torch.from_numpy(wav)).numpy()
    return wav.astype(np.float32, copy=False)


# ---------------------------------------------------------------------------
# Frozen mHuBERT + GPU k-means quantization
# ---------------------------------------------------------------------------
def load_mhubert(ckpt_path: Path = HUBERT_CKPT, device: str = "cuda") -> nn.Module:
    from fairseq import checkpoint_utils

    if not ckpt_path.is_file():
        raise FileNotFoundError(f"mHuBERT checkpoint missing: {ckpt_path}")
    orig_load = torch.load
    torch.load = partial(orig_load, weights_only=False)
    try:
        models, _, _ = checkpoint_utils.load_model_ensemble_and_task([str(ckpt_path)])
    finally:
        torch.load = orig_load
    model = models[0].to(device).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model


@torch.no_grad()
def extract_hubert_multilayer(
    hubert: nn.Module, wav_t: torch.Tensor, wav_pad: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Extract all 12 Transformer layers of frozen mHuBERT: (B, T, 12, 768), (B, T)."""
    feats = hubert.forward_features(wav_t)
    feats = feats.transpose(1, 2)
    feats = hubert.layer_norm(feats)
    fpad = hubert.forward_padding_mask(feats, wav_pad)
    if hubert.post_extract_proj is not None:
        feats = hubert.post_extract_proj(feats)
    _, layer_results = hubert.encoder.extract_features(
        feats, padding_mask=fpad, min_layer=0
    )
    stacked = torch.stack([lr[0].transpose(0, 1) for lr in layer_results], dim=2)
    if fpad is None:
        fpad = torch.zeros(stacked.shape[:2], dtype=torch.bool, device=wav_t.device)
    return stacked, fpad


class TorchKMeansQuantizer:
    """Exact nearest-centroid lookup on GPU matching sklearn MiniBatchKMeans."""

    def __init__(self, kmeans_path: Path = KMEANS_CKPT, device: str = "cuda"):
        if not kmeans_path.is_file():
            raise FileNotFoundError(f"k-means quantizer missing: {kmeans_path}")
        km = joblib.load(kmeans_path)
        centers = np.asarray(km.cluster_centers_, dtype=np.float32)
        if centers.shape[0] != KMEANS_CLUSTERS:
            raise ValueError(f"Expected {KMEANS_CLUSTERS} clusters, got {centers.shape}")
        self.centers = torch.from_numpy(centers).to(device)  # (K, D)
        self.center_norm_sq = (self.centers ** 2).sum(dim=-1)  # (K,)

    @torch.no_grad()
    def predict(self, feats: torch.Tensor) -> torch.Tensor:
        """feats: (..., D) float tensor -> (...) int64 cluster IDs in [0, K-1]."""
        x = feats.float()
        x_sq = (x ** 2).sum(dim=-1, keepdim=True)
        dist_sq = x_sq - 2.0 * torch.matmul(x, self.centers.t()) + self.center_norm_sq
        return dist_sq.argmin(dim=-1)


# ---------------------------------------------------------------------------
# Architecture: Compact mHuBERT-UnitY Direct S2ST
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class UnitYArch:
    hubert_dim: int = 768
    hubert_num_layers: int = 12
    hubert_layer: int = HUBERT_LAYER
    vocab_text: int = 1024
    vocab_units: int = KMEANS_CLUSTERS + UNIT_OFFSET  # 1004
    conv_channels: int = 768   # halved to 384 by GLU across 2 stride-2 blocks (4x subsample -> 12.5 Hz)
    encoder_dim: int = 384
    encoder_ffn: int = 1536
    encoder_layers: int = 6
    encoder_heads: int = 6
    text_decoder_dim: int = 384
    text_decoder_ffn: int = 1536
    text_decoder_layers: int = 4
    text_decoder_heads: int = 6
    unit_upsample: int = 16    # two stride-4 ConvTranspose1d blocks
    unit_dim: int = 384
    unit_ffn: int = 1536
    unit_layers: int = 3
    unit_heads: int = 6
    dropout: float = 0.1
    spec_time_mask_prob: float = 0.05
    spec_time_mask_len: int = 10
    spec_feat_mask_prob: float = 0.05
    spec_feat_mask_len: int = 32
    pass2_grad_scale: float = 0.2


@dataclass(frozen=True)
class TrainCfg:
    steps: int = 3600
    max_batch_sec: float = 125.0
    max_utterances: int = 20
    grad_accum: int = 2        # ~240s (~24 utterances) / optimizer step
    lr: float = 8e-4
    warmup_steps: int = 360
    weight_decay: float = 0.01
    clip_norm: float = 5.0
    label_smoothing: float = 0.1
    enc_ctc_weight: float = 0.3
    unit_ctc_weight: float = 1.0
    eval_every: int = 900
    bf16: bool = True


class SinusoidalPositionalEncoding(nn.Module):
    def __init__(self, dim: int, max_len: int = 12_000):
        super().__init__()
        pe = torch.zeros(max_len, dim)
        pos = torch.arange(max_len, dtype=torch.float32).unsqueeze(1)
        div = torch.exp(
            torch.arange(0, dim, 2, dtype=torch.float32) * (-math.log(10_000.0) / dim)
        )
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe.unsqueeze(0), persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.pe[:, : x.size(1)].to(x.dtype)


def lengths_to_pad_mask(lengths: torch.Tensor, max_len: int) -> torch.Tensor:
    ar = torch.arange(max_len, device=lengths.device).unsqueeze(0)
    return ar >= lengths.unsqueeze(1)


def apply_feature_specaugment(
    x: torch.Tensor,
    pad_mask: torch.Tensor,
    time_prob: float,
    time_len: int,
    feat_prob: float,
    feat_len: int,
) -> torch.Tensor:
    """Lightweight continuous-feature masking (inspired by wav2vec2/HuBERT)."""
    if time_prob <= 0 and feat_prob <= 0:
        return x
    b, t, d = x.shape
    out = x.clone()
    if time_prob > 0 and t > time_len:
        n_masks = max(1, int(t * time_prob / max(time_len, 1)))
        starts = torch.randint(0, max(1, t - time_len), (b, n_masks), device=x.device)
        t_mask = torch.zeros((b, t), dtype=torch.bool, device=x.device)
        for offset in range(time_len):
            t_mask.scatter_(1, (starts + offset).clamp(max=t - 1), True)
        t_mask = t_mask & (~pad_mask)
        out = out.masked_fill(t_mask.unsqueeze(-1), 0.0)
    if feat_prob > 0 and d > feat_len:
        n_fmasks = max(1, int(d * feat_prob / max(feat_len, 1)))
        fstarts = torch.randint(0, max(1, d - feat_len), (b, n_fmasks), device=x.device)
        f_mask = torch.zeros((b, d), dtype=torch.bool, device=x.device)
        for offset in range(feat_len):
            f_mask.scatter_(1, (fstarts + offset).clamp(max=d - 1), True)
        out = out.masked_fill(f_mask.unsqueeze(1), 0.0)
    return out


class Conv4xSubsampler(nn.Module):
    """50 Hz (768d) -> 12.5 Hz (encoder_dim) via two stride-2 Conv1d + GLU blocks."""

    def __init__(self, in_dim: int, channels: int, out_dim: int):
        super().__init__()
        mid = channels // 2
        self.in_norm = nn.LayerNorm(in_dim)
        self.conv1 = nn.Conv1d(in_dim, channels, kernel_size=5, stride=2, padding=2)
        self.glu1 = nn.GLU(dim=1)
        self.norm1 = nn.LayerNorm(mid)
        self.conv2 = nn.Conv1d(mid, channels, kernel_size=5, stride=2, padding=2)
        self.glu2 = nn.GLU(dim=1)
        self.proj = nn.Linear(mid, out_dim)

    def forward(
        self, x: torch.Tensor, pad_mask: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        lengths = (~pad_mask).sum(dim=1)
        x = self.in_norm(x).masked_fill(pad_mask.unsqueeze(-1), 0.0)
        x = self.glu1(self.conv1(x.transpose(1, 2))).transpose(1, 2)
        len1 = torch.div(lengths + 1, 2, rounding_mode="floor").clamp(min=1, max=x.size(1))
        mask1 = lengths_to_pad_mask(len1, x.size(1))
        x = self.norm1(x).masked_fill(mask1.unsqueeze(-1), 0.0)
        x = self.glu2(self.conv2(x.transpose(1, 2))).transpose(1, 2)
        x = self.proj(x)
        out_lengths = torch.div(len1 + 1, 2, rounding_mode="floor").clamp(
            min=1, max=x.size(1)
        )
        out_mask = lengths_to_pad_mask(out_lengths, x.size(1))
        x = x.masked_fill(out_mask.unsqueeze(-1), 0.0)
        return x, out_mask


class Pass1TextDecoder(nn.Module):
    """Autoregressive Spanish subword decoder returning logits and hidden states."""

    def __init__(self, arch: UnitYArch):
        super().__init__()
        dim = arch.text_decoder_dim
        self.embed = nn.Embedding(arch.vocab_text, dim, padding_idx=PAD)
        self.pos = SinusoidalPositionalEncoding(dim)
        self.drop = nn.Dropout(arch.dropout)
        self.enc_proj = (
            nn.Linear(arch.encoder_dim, dim)
            if arch.encoder_dim != dim
            else nn.Identity()
        )
        layer = nn.TransformerDecoderLayer(
            d_model=dim,
            nhead=arch.text_decoder_heads,
            dim_feedforward=arch.text_decoder_ffn,
            dropout=arch.dropout,
            batch_first=True,
            norm_first=True,
        )
        self.decoder = nn.TransformerDecoder(
            layer, num_layers=arch.text_decoder_layers, norm=nn.LayerNorm(dim)
        )
        self.out_proj = nn.Linear(dim, arch.vocab_text, bias=False)
        self.out_proj.weight = self.embed.weight  # weight tying
        self.scale = math.sqrt(dim)

    def forward(
        self,
        tgt_in: torch.Tensor,
        memory: torch.Tensor,
        memory_pad_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        x = self.drop(self.pos(self.embed(tgt_in) * self.scale))
        t = tgt_in.size(1)
        causal = torch.triu(
            torch.ones(t, t, dtype=torch.bool, device=tgt_in.device), diagonal=1
        )
        tgt_pad_mask = tgt_in.eq(PAD)
        hidden = self.decoder(
            tgt=x,
            memory=self.enc_proj(memory),
            tgt_mask=causal,
            tgt_key_padding_mask=tgt_pad_mask,
            memory_key_padding_mask=memory_pad_mask,
        )
        logits = self.out_proj(hidden)
        return logits, hidden


class Pass2UnitGeneratorCTC(nn.Module):
    """Non-autoregressive 16x upsampler + cross-attending Transformer + CTC."""

    def __init__(self, arch: UnitYArch):
        super().__init__()
        if arch.unit_upsample != 16:
            raise ValueError("Pass2UnitGeneratorCTC expects 16x (4x4) upsampling")
        d_in = arch.text_decoder_dim
        d_u = arch.unit_dim
        self.up1 = nn.ConvTranspose1d(d_in, d_u, kernel_size=8, stride=4, padding=2)
        self.norm1 = nn.LayerNorm(d_u)
        self.up2 = nn.ConvTranspose1d(d_u, d_u, kernel_size=8, stride=4, padding=2)
        self.norm2 = nn.LayerNorm(d_u)
        self.pos = SinusoidalPositionalEncoding(d_u)
        self.mem_proj = nn.Linear(arch.encoder_dim, d_u)
        layer = nn.TransformerDecoderLayer(
            d_model=d_u,
            nhead=arch.unit_heads,
            dim_feedforward=arch.unit_ffn,
            dropout=arch.dropout,
            batch_first=True,
            norm_first=True,
        )
        self.refine = nn.TransformerDecoder(
            layer, num_layers=arch.unit_layers, norm=nn.LayerNorm(d_u)
        )
        self.unit_head = nn.Linear(d_u, arch.vocab_units)

    def forward(
        self,
        h_text: torch.Tensor,
        text_lengths: torch.Tensor,
        memory: torch.Tensor,
        memory_pad_mask: torch.Tensor,
        min_up_len: int = 0,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        text_pad = lengths_to_pad_mask(text_lengths, h_text.size(1))
        x = h_text.masked_fill(text_pad.unsqueeze(-1), 0.0)
        x = F.gelu(self.norm1(self.up1(x.transpose(1, 2)).transpose(1, 2)))
        x = F.gelu(self.norm2(self.up2(x.transpose(1, 2)).transpose(1, 2)))
        up_lengths = (text_lengths * 16).clamp(min=1, max=x.size(1))

        # Safety guard for unusually dense unit sequences in training.
        if min_up_len > x.size(1):
            scale = float(min_up_len) / float(x.size(1))
            x = F.interpolate(
                x.transpose(1, 2), size=min_up_len, mode="linear", align_corners=False
            ).transpose(1, 2)
            up_lengths = torch.clamp(
                (up_lengths.float() * scale).long(), min=1, max=min_up_len
            )

        up_pad_mask = lengths_to_pad_mask(up_lengths, x.size(1))
        x = self.pos(x.masked_fill(up_pad_mask.unsqueeze(-1), 0.0))
        out = self.refine(
            tgt=x,
            memory=self.mem_proj(memory),
            tgt_mask=None,  # bidirectional refinement for CTC
            tgt_key_padding_mask=up_pad_mask,
            memory_key_padding_mask=memory_pad_mask,
        )
        return self.unit_head(out), up_lengths


class UnitYS2STModel(nn.Module):
    """Trainable UnitY S2ST network sitting atop frozen mHuBERT features."""

    def __init__(self, arch: UnitYArch | None = None):
        super().__init__()
        self.arch = arch or UnitYArch()
        a = self.arch

        self.hubert_layer_weights = nn.Parameter(torch.zeros(a.hubert_num_layers))
        self.subsample = Conv4xSubsampler(a.hubert_dim, a.conv_channels, a.encoder_dim)
        self.enc_pos = SinusoidalPositionalEncoding(a.encoder_dim)
        self.enc_drop = nn.Dropout(a.dropout)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=a.encoder_dim,
            nhead=a.encoder_heads,
            dim_feedforward=a.encoder_ffn,
            dropout=a.dropout,
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(
            enc_layer,
            num_layers=a.encoder_layers,
            norm=nn.LayerNorm(a.encoder_dim),
            enable_nested_tensor=False,
        )
        self.enc_ctc_head = nn.Linear(a.encoder_dim, a.vocab_text)
        self.text_decoder = Pass1TextDecoder(a)
        self.unit_generator = Pass2UnitGeneratorCTC(a)
        self._reset_parameters()

    def _reset_parameters(self) -> None:
        for name, p in self.named_parameters():
            if p.dim() > 1:
                if "embed" in name or "out_proj" in name:
                    nn.init.normal_(p, mean=0.0, std=self.arch.text_decoder_dim ** -0.5)
                    if "embed" in name:
                        with torch.no_grad():
                            p[PAD].zero_()
                else:
                    nn.init.xavier_uniform_(p)

    def num_trainable_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def encode(
        self, hubert_feats: torch.Tensor, hubert_pad_mask: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if hubert_feats.dim() == 4:
            normed = F.layer_norm(hubert_feats.float(), (self.arch.hubert_dim,))
            weights = F.softmax(self.hubert_layer_weights.float(), dim=0).view(1, 1, -1, 1)
            hubert_feats = (normed * weights).sum(dim=2).to(hubert_feats.dtype)
        if self.training:
            hubert_feats = apply_feature_specaugment(
                hubert_feats,
                hubert_pad_mask,
                self.arch.spec_time_mask_prob,
                self.arch.spec_time_mask_len,
                self.arch.spec_feat_mask_prob,
                self.arch.spec_feat_mask_len,
            )
        x, enc_pad_mask = self.subsample(hubert_feats, hubert_pad_mask)
        x = self.enc_drop(self.enc_pos(x))
        memory = self.encoder(x, src_key_padding_mask=enc_pad_mask)
        return memory, enc_pad_mask

    def forward(
        self,
        hubert_feats: torch.Tensor,
        hubert_pad_mask: torch.Tensor,
        tgt_text_in: torch.Tensor,
        text_in_lengths: torch.Tensor,
        min_unit_up_len: int = 0,
    ) -> dict[str, torch.Tensor]:
        memory, enc_pad_mask = self.encode(hubert_feats, hubert_pad_mask)
        enc_lengths = (~enc_pad_mask).sum(dim=1)
        enc_ctc_logits = self.enc_ctc_head(memory)

        text_logits, h_text = self.text_decoder(tgt_text_in, memory, enc_pad_mask)
        g = self.arch.pass2_grad_scale
        h_bridged = g * h_text + (1.0 - g) * h_text.detach()
        unit_logits, unit_up_lengths = self.unit_generator(
            h_bridged,
            text_in_lengths,
            memory,
            enc_pad_mask,
            min_up_len=min_unit_up_len,
        )
        return {
            "text_logits": text_logits,
            "enc_ctc_logits": enc_ctc_logits,
            "enc_lengths": enc_lengths,
            "unit_logits": unit_logits,
            "unit_up_lengths": unit_up_lengths,
        }

    @torch.no_grad()
    def infer_batch(
        self,
        hubert_feats: torch.Tensor,
        hubert_pad_mask: torch.Tensor,
        beam_size: int = 4,
        max_text_tokens: int = 140,
        len_penalty: float = 0.8,
    ) -> tuple[list[list[int]], list[list[int]]]:
        """End-to-end two-pass decoding: returns (pred_text_ids, pred_vocoder_units)."""
        self.eval()
        memory, enc_pad_mask = self.encode(hubert_feats, hubert_pad_mask)
        bsz = hubert_feats.size(0)
        device = hubert_feats.device

        if beam_size <= 1:
            seqs = torch.full((bsz, 1), BOS, dtype=torch.long, device=device)
            done = torch.zeros(bsz, dtype=torch.bool, device=device)
            for _ in range(max_text_tokens):
                logits, _ = self.text_decoder(seqs, memory, enc_pad_mask)
                nxt = logits[:, -1].argmax(dim=-1)
                nxt = torch.where(done, torch.full_like(nxt, PAD), nxt)
                seqs = torch.cat([seqs, nxt.unsqueeze(1)], dim=1)
                done |= nxt.eq(EOS)
                if bool(done.all()):
                    break
            pred_texts: list[list[int]] = []
            for row in seqs[:, 1:].tolist():
                toks = []
                for tok in row:
                    if tok in (EOS, PAD):
                        break
                    toks.append(int(tok))
                pred_texts.append(toks)
        else:
            pred_texts = self._beam_decode_pass1(
                memory, enc_pad_mask, beam_size=beam_size,
                max_tokens=max_text_tokens, len_penalty=len_penalty,
            )

        # Build Pass-2 input matching training format: [BOS] + pred_tokens
        in_seqs = [[BOS] + toks for toks in pred_texts]
        in_lens = torch.tensor([len(s) for s in in_seqs], dtype=torch.long, device=device)
        max_in = int(in_lens.max().item())
        tgt_in = torch.full((bsz, max_in), PAD, dtype=torch.long, device=device)
        for i, s in enumerate(in_seqs):
            tgt_in[i, : len(s)] = torch.tensor(s, dtype=torch.long, device=device)

        _, h_text = self.text_decoder(tgt_in, memory, enc_pad_mask)
        unit_logits, unit_up_lens = self.unit_generator(
            h_text, in_lens, memory, enc_pad_mask
        )
        raw_preds = unit_logits.argmax(dim=-1).tolist()
        pred_units = [
            ctc_collapse_to_vocoder_units(raw_preds[i][: int(unit_up_lens[i].item())])
            for i in range(bsz)
        ]
        return pred_texts, pred_units

    def _beam_decode_pass1(
        self,
        memory: torch.Tensor,
        enc_pad_mask: torch.Tensor,
        beam_size: int,
        max_tokens: int,
        len_penalty: float = 0.8,
    ) -> list[list[int]]:
        """Standard Wu et al. (2016) batch beam search with trigram blocking."""
        bsz, mem_len, mem_dim = memory.shape
        vocab = self.arch.vocab_text
        device = memory.device
        max_len_norm = ((5.0 + max_tokens) / 6.0) ** len_penalty

        mem_exp = (
            memory.unsqueeze(1)
            .expand(bsz, beam_size, mem_len, mem_dim)
            .reshape(bsz * beam_size, mem_len, mem_dim)
        )
        mask_exp = (
            enc_pad_mask.unsqueeze(1)
            .expand(bsz, beam_size, mem_len)
            .reshape(bsz * beam_size, mem_len)
        )

        seqs = torch.full((bsz * beam_size, 1), BOS, dtype=torch.long, device=device)
        scores = torch.zeros((bsz, beam_size), dtype=torch.float32, device=device)
        scores[:, 1:] = -1e9
        finished: list[list[tuple[float, list[int]]]] = [[] for _ in range(bsz)]

        for step in range(max_tokens):
            logits, _ = self.text_decoder(seqs, mem_exp, mask_exp)
            log_probs = F.log_softmax(logits[:, -1].float(), dim=-1)  # (B*K, V)
            log_probs[:, PAD] = -1e9
            log_probs[:, BOS] = -1e9
            if step < 2:
                log_probs[:, EOS] = -1e9

            # Standard no_repeat_ngram_size = 3 blocking
            if seqs.size(1) >= 3:
                seqs_cpu = seqs.tolist()
                for row_idx, s_row in enumerate(seqs_cpu):
                    gen = s_row[1:]
                    if len(gen) >= 2:
                        prefix = (gen[-2], gen[-1])
                        banned = [
                            gen[j + 2]
                            for j in range(len(gen) - 2)
                            if (gen[j], gen[j + 1]) == prefix
                        ]
                        if banned:
                            log_probs[row_idx, banned] = -1e9

            log_probs = log_probs.view(bsz, beam_size, vocab)
            cand_scores = (scores.unsqueeze(-1) + log_probs).view(bsz, -1)
            top_scores, top_idx = cand_scores.topk(2 * beam_size, dim=-1)

            next_seqs: list[list[int]] = []
            next_scores = torch.full((bsz, beam_size), -1e9, dtype=torch.float32, device=device)
            seqs_list = seqs.tolist()
            norm_factor = ((5.0 + step + 1) / 6.0) ** len_penalty

            for b in range(bsz):
                alive_count = 0
                for rank in range(2 * beam_size):
                    sc = float(top_scores[b, rank].item())
                    if sc <= -1e8:
                        continue
                    idx = int(top_idx[b, rank].item())
                    k_idx = idx // vocab
                    tok = idx % vocab
                    prev_tokens = seqs_list[b * beam_size + k_idx]
                    if tok == EOS:
                        if rank < beam_size:
                            finished[b].append((sc / norm_factor, prev_tokens[1:]))
                    else:
                        if alive_count < beam_size:
                            next_seqs.append(prev_tokens + [tok])
                            next_scores[b, alive_count] = sc
                            alive_count += 1
                    if alive_count == beam_size and rank >= beam_size - 1:
                        break
                while alive_count < beam_size:
                    next_seqs.append([BOS] + [PAD] * (step + 1))
                    alive_count += 1

            seqs = torch.tensor(next_seqs, dtype=torch.long, device=device)
            scores = next_scores

            all_done = True
            for b in range(bsz):
                best_alive_raw = float(scores[b, 0].item())
                if best_alive_raw <= -1e8:
                    continue
                if len(finished[b]) < beam_size:
                    all_done = False
                    break
                best_fin = max(s for s, _ in finished[b])
                if best_alive_raw / max_len_norm > best_fin:
                    all_done = False
                    break
            if all_done:
                break

        results: list[list[int]] = []
        seqs_final = seqs.tolist()
        for b in range(bsz):
            if finished[b]:
                best_hyp = max(finished[b], key=lambda item: item[0])[1]
            else:
                best_hyp = seqs_final[b * beam_size][1:]
            clean = [int(t) for t in best_hyp if t not in (PAD, BOS, EOS)]
            results.append(clean)
        return results


def compute_unity_loss(
    outputs: dict[str, torch.Tensor],
    tgt_text_out: torch.Tensor,
    tgt_text_raw: torch.Tensor,
    tgt_text_raw_lengths: torch.Tensor,
    tgt_units: torch.Tensor,
    tgt_unit_lengths: torch.Tensor,
    cfg: TrainCfg,
) -> tuple[torch.Tensor, dict[str, float]]:
    text_logits = outputs["text_logits"]
    loss_text = F.cross_entropy(
        text_logits.reshape(-1, text_logits.size(-1)),
        tgt_text_out.reshape(-1),
        ignore_index=PAD,
        label_smoothing=cfg.label_smoothing,
    )

    enc_ctc_logits = outputs["enc_ctc_logits"]
    enc_lengths = outputs["enc_lengths"]
    valid_enc = enc_lengths >= tgt_text_raw_lengths
    if bool(valid_enc.any()):
        sub_logits = enc_ctc_logits[valid_enc].float().log_softmax(dim=-1).transpose(0, 1)
        sub_enc_len = enc_lengths[valid_enc]
        sub_tgt_len = tgt_text_raw_lengths[valid_enc]
        flat_text = torch.cat(
            [tgt_text_raw[i, : int(tgt_text_raw_lengths[i].item())]
             for i in torch.nonzero(valid_enc, as_tuple=False).flatten()]
        )
        loss_enc_ctc = F.ctc_loss(
            sub_logits, flat_text, sub_enc_len, sub_tgt_len,
            blank=PAD, zero_infinity=True,
        )
    else:
        loss_enc_ctc = text_logits.sum() * 0.0

    unit_logits = outputs["unit_logits"]
    unit_up_lengths = outputs["unit_up_lengths"]
    flat_units = torch.cat(
        [tgt_units[i, : int(tgt_unit_lengths[i].item())] for i in range(tgt_units.size(0))]
    )
    loss_unit_ctc = F.ctc_loss(
        unit_logits.float().log_softmax(dim=-1).transpose(0, 1),
        flat_units,
        unit_up_lengths,
        tgt_unit_lengths,
        blank=PAD,
        zero_infinity=True,
    )

    total = (
        loss_text
        + cfg.enc_ctc_weight * loss_enc_ctc
        + cfg.unit_ctc_weight * loss_unit_ctc
    )
    parts = {
        "loss": float(total.detach()),
        "text_loss": float(loss_text.detach()),
        "enc_ctc_loss": float(loss_enc_ctc.detach()),
        "unit_ctc_loss": float(loss_unit_ctc.detach()),
    }
    return total, parts


# ---------------------------------------------------------------------------
# Data Preparation: Splits + Shared Spanish BPE + Batched GPU Spanish Units
# ---------------------------------------------------------------------------
def validate_and_sample_hours(
    df: pd.DataFrame, hours: float, seed: int
) -> tuple[pd.DataFrame, dict]:
    shuffled = df.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    retained_idx: list[int] = []
    failures: Counter = Counter()
    eng_sec = 0.0
    spa_sec = 0.0
    checked = 0
    target_sec = hours * 3600.0

    def check_pair(row):
        try:
            e_info = sf.info(str(row.eng_audio))
            s_info = sf.info(str(row.spa_audio))
        except Exception as exc:
            return f"header_error:{type(exc).__name__}", 0.0, 0.0
        if e_info.frames < 400 or s_info.frames < 400:
            return "empty_or_tiny_frames", e_info.duration, s_info.duration
        if not (1.0 <= e_info.duration <= 20.0):
            return "eng_duration_outside_1_20s", e_info.duration, s_info.duration
        if abs(e_info.duration - float(row.eng_duration_sec)) > 0.2:
            return "eng_duration_metadata_mismatch", e_info.duration, s_info.duration
        if not (0.5 <= s_info.duration <= 26.0):
            return "spa_duration_outside_0.5_26s", e_info.duration, s_info.duration
        return None, e_info.duration, s_info.duration

    with ThreadPoolExecutor(max_workers=8) as pool:
        for start in range(0, len(shuffled), 4096):
            chunk = shuffled.iloc[start : start + 4096]
            for offset, (err, edur, sdur) in enumerate(
                pool.map(check_pair, chunk.itertuples(index=False))
            ):
                checked += 1
                if err is not None:
                    failures[err] += 1
                    continue
                idx = start + offset
                retained_idx.append(idx)
                eng_sec += edur
                spa_sec += sdur
                if eng_sec >= target_sec:
                    out = shuffled.iloc[retained_idx].copy().reset_index(drop=True)
                    return out, {
                        "checked": checked,
                        "retained": len(out),
                        "eng_hours": round(eng_sec / 3600.0, 4),
                        "spa_hours": round(spa_sec / 3600.0, 4),
                        "failures": dict(failures),
                    }
    raise ValueError(
        f"Only {eng_sec / 3600.0:.2f} valid hours found for requested {hours} h"
    )


def extract_spanish_units_gpu(
    unique_df: pd.DataFrame, out_parquet: Path, batch_size: int = 16
) -> dict:
    """Batched GPU extraction of deduplicated mHuBERT L11 km1000 target units."""
    if out_parquet.is_file():
        cached = pd.read_parquet(out_parquet)
        needed = set(unique_df["id"].astype(str))
        have = set(cached["id"].astype(str))
        if needed.issubset(have):
            print(
                f"Reusing complete Spanish unit table ({len(cached):,} rows) at {out_parquet}",
                flush=True,
            )
            return {"rows": len(cached), "sha256": digest(out_parquet), "reused": True}

    device = "cuda" if torch.cuda.is_available() else "cpu"
    hubert = load_mhubert(HUBERT_CKPT, device=device)
    quantizer = TorchKMeansQuantizer(KMEANS_CKPT, device=device)

    # Sort by duration to minimize batch padding waste.
    work = unique_df[["id", "spa_audio", "eng_duration_sec"]].copy()
    work["id"] = work["id"].astype(str)
    work = work.sort_values("eng_duration_sec").reset_index(drop=True)

    partial_parquet = out_parquet.with_suffix(".partial.parquet")
    records: list[dict] = []
    done_ids: set[str] = set()
    if partial_parquet.is_file():
        prev_df = pd.read_parquet(partial_parquet)
        records = prev_df.to_dict("records")
        done_ids = {str(r["id"]) for r in records}
        work = work[~work["id"].isin(done_ids)].reset_index(drop=True)
        print(f"  resuming Spanish unit extraction with {len(records):,} already cached", flush=True)

    total_needed = len(records) + len(work)
    t0 = time.time()
    cursor = 0
    last_log = len(records)
    with ThreadPoolExecutor(max_workers=8) as io_pool:
        while cursor < len(work):
            est_dur = max(float(work.iloc[cursor]["eng_duration_sec"]), 2.0)
            dyn_bsz = max(4, min(batch_size, int(130.0 / est_dur)))
            sub = work.iloc[cursor : cursor + dyn_bsz]
            cursor += len(sub)

            wavs = list(io_pool.map(load_waveform_16k, sub["spa_audio"].tolist()))
            lens = [len(w) for w in wavs]
            max_len = max(lens)
            # Sub-chunk further if actual Spanish wavs exceed 160s padded total
            step_sz = max(1, min(len(wavs), int((150.0 * SAMPLE_RATE) / max(max_len, 1))))
            for s_idx in range(0, len(wavs), step_sz):
                w_chunk = wavs[s_idx : s_idx + step_sz]
                id_chunk = sub["id"].tolist()[s_idx : s_idx + step_sz]
                c_max = max(len(w) for w in w_chunk)
                batch_wav = torch.zeros((len(w_chunk), c_max), dtype=torch.float32)
                pad_mask = torch.ones((len(w_chunk), c_max), dtype=torch.bool)
                for i, w in enumerate(w_chunk):
                    batch_wav[i, : len(w)] = torch.from_numpy(w)
                    pad_mask[i, : len(w)] = False

                batch_wav = batch_wav.to(device, non_blocking=True)
                pad_mask = pad_mask.to(device, non_blocking=True)
                with torch.inference_mode(), torch.amp.autocast(
                    "cuda", enabled=(device == "cuda"), dtype=torch.float16
                ):
                    feats, feat_pad = hubert.extract_features(
                        source=batch_wav,
                        padding_mask=pad_mask,
                        mask=False,
                        output_layer=HUBERT_LAYER,
                    )
                cluster_ids = quantizer.predict(feats)  # (B, T')
                if feat_pad is None:
                    valid_lens = [feats.size(1)] * len(w_chunk)
                else:
                    valid_lens = (~feat_pad).sum(dim=1).tolist()

                cluster_cpu = cluster_ids.cpu().tolist()
                for row_id, seq, vlen in zip(id_chunk, cluster_cpu, valid_lens):
                    units = [u + UNIT_OFFSET for u in dedupe_units(seq[: int(vlen)])]
                    if not units:
                        raise ValueError(f"Empty Spanish unit sequence for {row_id}")
                    records.append(
                        {"id": row_id, "tgt_units": " ".join(map(str, units)), "n_units": len(units)}
                    )

            done = len(records)
            if done - last_log >= 8192 or cursor == len(work):
                dt = time.time() - t0
                newly_done = max(1, done - len(done_ids))
                rate = newly_done / max(dt, 1e-6)
                eta = (total_needed - done) / max(rate, 1e-6)
                print(
                    f"  extracted Spanish units: {done:,}/{total_needed:,} "
                    f"({rate:.0f} utt/s, ETA {eta/60:.1f}m)",
                    flush=True,
                )
                temporary = partial_parquet.with_suffix(".tmp")
                pd.DataFrame(records).to_parquet(temporary, index=False)
                temporary.replace(partial_parquet)
                last_log = done
                if device == "cuda":
                    torch.cuda.empty_cache()

    out_parquet.parent.mkdir(parents=True, exist_ok=True)
    temporary = out_parquet.with_suffix(".tmp")
    pd.DataFrame(records).to_parquet(temporary, index=False)
    temporary.replace(out_parquet)
    partial_parquet.unlink(missing_ok=True)
    del hubert
    if device == "cuda":
        torch.cuda.empty_cache()
    return {
        "rows": len(records),
        "wall_seconds": round(time.time() - t0, 1),
        "sha256": digest(out_parquet),
        "reused": False,
    }


def prepare_data(args) -> None:
    out_dir = Path(args.data_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    benchmark_ids = load_benchmark_ids(BENCHMARK_CSV)
    if len(benchmark_ids) < 1300:
        raise ValueError(f"Unexpected benchmark ID count: {len(benchmark_ids)}")

    # Collect held-out English texts from Europarl dev/test + FLEURS test.
    held_en: set[str] = set()
    ep_root = Path.home() / "europarl-st" / "v1.1" / "en" / "es"
    for split in ("dev", "test"):
        held_en.update(
            normalized_source(line)
            for line in (ep_root / split / "segments.en").read_text().splitlines()
        )
    fleurs_df = pd.read_csv(FLEURS_TEST_TSV, sep="\t")
    held_en.update(fleurs_df["text_en"].fillna("").map(normalized_source))

    df = pd.read_csv(SONORONOVA_CSV)
    total_rows = len(df)
    df["id"] = df["id"].astype(str)
    in_bench = df["id"].isin(benchmark_ids)
    df = df.loc[~in_bench].copy()
    excluded_bench = int(in_bench.sum())

    in_held_text = df["text_en"].fillna("").map(normalized_source).isin(held_en)
    df = df.loc[~in_held_text].copy()
    excluded_text = int(in_held_text.sum())

    df["eng_duration_sec"] = pd.to_numeric(df["eng_duration_sec"], errors="coerce")
    df["quality_tier"] = pd.to_numeric(df["quality_tier"], errors="coerce")
    df = df.dropna(
        subset=["eng_audio", "spa_audio", "spa_text", "eng_duration_sec", "quality_tier"]
    )
    df = df[
        (df["eng_duration_sec"] >= 1.0)
        & (df["eng_duration_sec"] <= 20.0)
        & (df["spa_text"].astype(str).str.strip().ne(""))
    ].copy()

    # 1. Build nested scaling pool up to max_scale_hours (250h) from all tiers 1-3.
    max_scale_h = max(h for _, h, _ in SCALE_ARMS)
    print(f"Validating nested scaling pool up to {max_scale_h} h ...", flush=True)
    scale_max_df, scale_val = validate_and_sample_hours(df, max_scale_h, seed=args.seed)

    manifests_meta: dict[str, dict] = {}
    all_selected_frames: list[pd.DataFrame] = [scale_max_df]

    cum_sec = scale_max_df["eng_duration_sec"].cumsum()
    for name, hours, _ in SCALE_ARMS:
        if hours == max_scale_h:
            sub = scale_max_df.copy()
        else:
            target = hours * 3600.0
            n_keep = int((cum_sec <= target).sum())
            if n_keep < len(scale_max_df):
                n_keep += 1
            sub = scale_max_df.iloc[:n_keep].copy().reset_index(drop=True)
        p = out_dir / f"{name}.tsv"
        sub.to_csv(p, sep="\t", index=False)
        manifests_meta[name] = {
            "path": str(p),
            "rows": len(sub),
            "hours": round(float(sub["eng_duration_sec"].sum() / 3600.0), 4),
            "speakers": int(sub["speaker_id"].nunique()),
            "tier_counts": {
                str(int(k)): int(v) for k, v in sub["quality_tier"].value_counts().items()
            },
            "cascade_counts": {
                f"{r.ttt_model}__{r.tts_model}": int(c)
                for (r, c) in sub.groupby(["ttt_model", "tts_model"]).size().items()
            } if False else {
                f"{k[0]}__{k[1]}": int(v)
                for k, v in sub.groupby(["ttt_model", "tts_model"]).size().to_dict().items()
            },
            "sha256": digest(p),
        }
        print(
            f"  {name:14s}: {len(sub):>6,} utts, "
            f"{manifests_meta[name]['hours']:.2f} h, "
            f"{manifests_meta[name]['speakers']} spk",
            flush=True,
        )

    # 2. Build Tier-1-only 50h and Tier-3-only 50h splits (scale-50h is All-Tiers 50h).
    tier_validations: dict[str, dict] = {"scale_pool": scale_val}
    for name, hours, tiers in TIER_ARMS:
        if name == "scale-50h":
            continue
        pool_df = df[df["quality_tier"].astype(int).isin(tiers)].copy()
        print(f"Validating {name} (tiers={tiers}, {hours} h) ...", flush=True)
        sub, val_info = validate_and_sample_hours(pool_df, hours, seed=args.seed)
        tier_validations[name] = val_info
        all_selected_frames.append(sub)
        p = out_dir / f"{name}.tsv"
        sub.to_csv(p, sep="\t", index=False)
        manifests_meta[name] = {
            "path": str(p),
            "rows": len(sub),
            "hours": round(float(sub["eng_duration_sec"].sum() / 3600.0), 4),
            "speakers": int(sub["speaker_id"].nunique()),
            "tier_counts": {
                str(int(k)): int(v) for k, v in sub["quality_tier"].value_counts().items()
            },
            "cascade_counts": {
                f"{k[0]}__{k[1]}": int(v)
                for k, v in sub.groupby(["ttt_model", "tts_model"]).size().to_dict().items()
            },
            "sha256": digest(p),
        }
        print(
            f"  {name:14s}: {len(sub):>6,} utts, "
            f"{manifests_meta[name]['hours']:.2f} h, "
            f"{manifests_meta[name]['speakers']} spk",
            flush=True,
        )

    # Verify nestedness + zero benchmark leakage across every saved split.
    prev_ids: set[str] = set()
    for name, _, _ in SCALE_ARMS:
        s_ids = set(pd.read_csv(out_dir / f"{name}.tsv", sep="\t")["id"].astype(str))
        if not prev_ids.issubset(s_ids):
            raise AssertionError(f"Scaling split {name} violated strict nesting")
        if s_ids & benchmark_ids:
            raise AssertionError(f"LEAKAGE detected in {name}")
        prev_ids = s_ids
    for name in ("tier1-50h", "tier3-50h"):
        t_ids = set(pd.read_csv(out_dir / f"{name}.tsv", sep="\t")["id"].astype(str))
        if t_ids & benchmark_ids:
            raise AssertionError(f"LEAKAGE detected in {name}")

    # 3. Fit shared Spanish SentencePiece BPE (vocab=1024) strictly on training texts.
    union_df = (
        pd.concat(all_selected_frames, ignore_index=True)
        .drop_duplicates(subset=["id"])
        .sort_values("id")
        .reset_index(drop=True)
    )
    spm_prefix = out_dir / "spm_es_1024"
    if not spm_prefix.with_suffix(".model").is_file():
        corpus_txt = out_dir / "spm_train_es.txt"
        corpus_txt.write_text(
            "\n".join(union_df["spa_text"].astype(str).str.strip().tolist()) + "\n"
        )
        spm.SentencePieceTrainer.train(
            input=str(corpus_txt),
            model_prefix=str(spm_prefix),
            vocab_size=1024,
            model_type="bpe",
            character_coverage=0.9995,
            pad_id=PAD,
            bos_id=BOS,
            eos_id=EOS,
            unk_id=UNK,
            num_threads=8,
            train_extremely_large_corpus=False,
        )
        corpus_txt.unlink(missing_ok=True)
    spm_model_path = spm_prefix.with_suffix(".model")

    # 4. Build fixed 256-utterance Europarl-ST dev probe for checkpoint selection.
    dev_df = pd.read_csv(EP_DEV_TSV, sep="\t")
    rng = np.random.default_rng(1042)
    probe_idx = sorted(rng.choice(len(dev_df), min(256, len(dev_df)), replace=False))
    dev_probe_path = out_dir / "epst_dev_probe256.tsv"
    dev_df.iloc[probe_idx].to_csv(dev_probe_path, sep="\t", index=False)

    # 5. Extract target Spanish mHuBERT discrete units on GPU once for all unique rows.
    units_parquet = out_dir / "spanish_units.parquet"
    print(f"Extracting Spanish discrete units for {len(union_df):,} unique utterances ...", flush=True)
    unit_meta = extract_spanish_units_gpu(
        union_df, units_parquet, batch_size=args.unit_batch_size
    )

    report = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "seed": args.seed,
        "sonoronova_total_rows": total_rows,
        "excluded_benchmark_rows": excluded_bench,
        "excluded_held_source_text_rows": excluded_text,
        "unique_selected_utterances": len(union_df),
        "manifests": manifests_meta,
        "validations": tier_validations,
        "spm_model": {"path": str(spm_model_path), "sha256": digest(spm_model_path)},
        "spanish_units": {"path": str(units_parquet), **unit_meta},
        "dev_probe": {
            "path": str(dev_probe_path),
            "rows": len(probe_idx),
            "sha256": digest(dev_probe_path),
        },
        "external_tests": {
            "fleurs_en_es_test": {
                "path": str(FLEURS_TEST_TSV),
                "rows": len(fleurs_df),
                "sha256": digest(FLEURS_TEST_TSV),
            },
            "europarl_st_test": {
                "path": str(EP_TEST_TSV),
                "rows": len(pd.read_csv(EP_TEST_TSV, sep="\t")),
                "sha256": digest(EP_TEST_TSV),
            },
        },
    }
    write_json(out_dir / "preparation.json", report)
    print("Preparation complete ->", out_dir / "preparation.json", flush=True)


# ---------------------------------------------------------------------------
# Dataset & Collation
# ---------------------------------------------------------------------------
class SonoroNovaS2STDataset(Dataset):
    def __init__(self, manifest_tsv: Path, units_parquet: Path, spm_model: Path):
        df = pd.read_csv(manifest_tsv, sep="\t")
        df["id"] = df["id"].astype(str)
        units_df = pd.read_parquet(units_parquet, columns=["id", "tgt_units"])
        units_df["id"] = units_df["id"].astype(str)
        merged = df.merge(units_df, on="id", how="inner")
        if len(merged) != len(df):
            raise ValueError(
                f"Missing Spanish units for {len(df) - len(merged)} rows in {manifest_tsv}"
            )
        self.eng_paths = merged["eng_audio"].astype(str).tolist()
        self.durations = merged["eng_duration_sec"].astype(float).tolist()
        self.sp = spm.SentencePieceProcessor(model_file=str(spm_model))
        self.text_ids: list[list[int]] = []
        self.unit_ids: list[np.ndarray] = []
        for txt, u_str in zip(
            merged["spa_text"].astype(str).tolist(),
            merged["tgt_units"].astype(str).tolist(),
        ):
            toks = self.sp.encode(txt.strip(), out_type=int)[:180]
            if not toks:
                toks = [UNK]
            units = np.fromstring(u_str, sep=" ", dtype=np.int16)
            if not units.size or units.min() < UNIT_OFFSET or units.max() >= KMEANS_CLUSTERS + UNIT_OFFSET:
                raise ValueError(f"Invalid acoustic units in {manifest_tsv}")
            self.text_ids.append(toks)
            self.unit_ids.append(units)

    def __len__(self) -> int:
        return len(self.eng_paths)

    def __getitem__(self, idx: int):
        wav = load_waveform_16k(self.eng_paths[idx])
        return wav, self.text_ids[idx], self.unit_ids[idx]


class AudioBudgetBatchSampler:
    """Length-bucketed batch sampler bounding padded audio seconds per microbatch."""

    def __init__(
        self,
        durations: Sequence[float],
        max_batch_sec: float = 125.0,
        max_utterances: int = 20,
        seed: int = 42,
        skip_batches: int = 0,
    ):
        self.durations = list(durations)
        self.max_batch_sec = max_batch_sec
        self.max_utterances = max_utterances
        self.seed = seed
        self.epoch = 0
        self.skip_batches = skip_batches

    def __iter__(self):
        while True:
            batches = self._next_epoch()
            if self.skip_batches < len(batches):
                start = self.skip_batches
                self.skip_batches = 0
                yield from batches[start:]
                return
            if not batches:
                return
            self.skip_batches -= len(batches)

    def _next_epoch(self):
        rng = np.random.default_rng(self.seed + self.epoch * 1009)
        self.epoch += 1
        jittered = np.asarray(self.durations) + rng.uniform(-0.35, 0.35, size=len(self.durations))
        order = np.argsort(jittered).tolist()

        batches: list[list[int]] = []
        cur: list[int] = []
        cur_max = 0.0
        for idx in order:
            dur = float(self.durations[idx])
            next_max = max(cur_max, dur)
            if cur and (
                len(cur) >= self.max_utterances
                or next_max * (len(cur) + 1) > self.max_batch_sec
            ):
                batches.append(cur)
                cur = [idx]
                cur_max = dur
            else:
                cur.append(idx)
                cur_max = next_max
        if cur:
            batches.append(cur)
        rng.shuffle(batches)
        return batches

    def __len__(self) -> int:
        total_sec = sum(self.durations)
        return max(1, int(math.ceil(total_sec / (0.8 * self.max_batch_sec))))


def collate_s2st(batch):
    wavs, texts, units = zip(*batch)
    bsz = len(wavs)
    wav_lens = [len(w) for w in wavs]
    max_wav = max(wav_lens)
    wav_tensor = torch.zeros((bsz, max_wav), dtype=torch.float32)
    wav_pad = torch.ones((bsz, max_wav), dtype=torch.bool)
    for i, w in enumerate(wavs):
        wav_tensor[i, : len(w)] = torch.from_numpy(w)
        wav_pad[i, : len(w)] = False

    # Text teacher forcing: in = [BOS] + y, out = y + [EOS]
    in_lens = torch.tensor([len(t) + 1 for t in texts], dtype=torch.long)
    raw_lens = torch.tensor([len(t) for t in texts], dtype=torch.long)
    max_in = int(in_lens.max().item())
    max_raw = int(raw_lens.max().item())
    txt_in = torch.full((bsz, max_in), PAD, dtype=torch.long)
    txt_out = torch.full((bsz, max_in), PAD, dtype=torch.long)
    txt_raw = torch.full((bsz, max_raw), PAD, dtype=torch.long)
    for i, t in enumerate(texts):
        seq_in = [BOS] + list(t)
        seq_out = list(t) + [EOS]
        txt_in[i, : len(seq_in)] = torch.tensor(seq_in, dtype=torch.long)
        txt_out[i, : len(seq_out)] = torch.tensor(seq_out, dtype=torch.long)
        txt_raw[i, : len(t)] = torch.tensor(t, dtype=torch.long)

    u_lens = torch.tensor([len(u) for u in units], dtype=torch.long)
    max_u = int(u_lens.max().item())
    unit_tensor = torch.full((bsz, max_u), PAD, dtype=torch.long)
    for i, u in enumerate(units):
        unit_tensor[i, : len(u)] = torch.tensor(u, dtype=torch.long)

    return (
        wav_tensor,
        wav_pad,
        txt_in,
        txt_out,
        in_lens,
        txt_raw,
        raw_lens,
        unit_tensor,
        u_lens,
    )


# ---------------------------------------------------------------------------
# Fast ASR + Vocoder Evaluation
# ---------------------------------------------------------------------------
def load_faster_whisper_local(device: str = "cuda"):
    from faster_whisper import WhisperModel

    hub = Path.home() / ".cache/huggingface/hub/models--Systran--faster-whisper-large-v3/snapshots"
    snaps = sorted(hub.glob("*"))
    model_ref = str(snaps[0]) if snaps else "Systran/faster-whisper-large-v3"
    compute_type = "float16" if device == "cuda" else "int8"
    return WhisperModel(model_ref, device=device, compute_type=compute_type)


def transcribe_wavs_whisper(whisper_model, wav_paths: Sequence[Path]) -> list[str]:
    hyps: list[str] = []
    for p in wav_paths:
        segments, _ = whisper_model.transcribe(
            str(p),
            language="es",
            task="transcribe",
            beam_size=1,
            without_timestamps=True,
            vad_filter=False,
        )
        hyps.append(" ".join(seg.text.strip() for seg in segments).strip())
    return hyps


def load_spanish_vocoder(device: str = "cuda"):
    from fairseq.models.text_to_speech.vocoder import CodeHiFiGANVocoder

    ckpt = VOCODER_DIR / "g_00500000"
    cfg_path = VOCODER_DIR / "config.json"
    cfg = json.loads(cfg_path.read_text())
    vocoder = CodeHiFiGANVocoder(str(ckpt), cfg).to(device).eval()
    sr = int(cfg.get("sampling_rate", SAMPLE_RATE))
    return vocoder, sr


def synthesize_units_to_dir(
    vocoder, sr: int, unit_seqs: Sequence[Sequence[int]], out_dir: Path, device: str
) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []
    for i, units in enumerate(unit_seqs):
        ids = [int(u) - UNIT_OFFSET for u in units if int(u) >= UNIT_OFFSET]
        out_path = out_dir / f"{i:06d}.wav"
        if not ids:
            sf.write(out_path, np.zeros(int(0.15 * sr), dtype="float32"), sr)
            paths.append(out_path)
            continue
        with torch.inference_mode():
            code = torch.tensor(ids, dtype=torch.long, device=device).view(1, -1)
            wav = vocoder({"code": code}, dur_prediction=True).detach().cpu().numpy()
        sf.write(out_path, wav.squeeze().astype("float32"), sr)
        paths.append(out_path)
    return paths


def extended_text_metrics(hyps: Sequence[str], refs: Sequence[str]) -> dict:
    import sacrebleu

    base = corpus_scores(hyps, refs)
    bleu_lc_m = sacrebleu.metrics.BLEU(lowercase=True)
    bleu_lc = bleu_lc_m.corpus_score(list(hyps), [list(refs)])
    return {
        **base,
        "bleu_lc": round(float(bleu_lc.score), 4),
        "bleu_lc_signature": str(bleu_lc_m.get_signature()),
    }


@torch.no_grad()
def evaluate_pass1_dev(
    model: UnitYS2STModel,
    hubert: nn.Module,
    sp: spm.SentencePieceProcessor,
    dev_tsv: Path,
    device: str = "cuda",
    batch_size: int = 8,
    beam_size: int = 2,
) -> dict:
    """Fast in-training validation on Europarl-ST dev probe (no test-set access)."""
    was_training = model.training
    model.eval()
    df = pd.read_csv(dev_tsv, sep="\t")
    audios = df["audio"].astype(str).tolist()
    refs = df["reference"].astype(str).tolist()
    hyps: list[str] = []

    for start in range(0, len(audios), batch_size):
        chunk = audios[start : start + batch_size]
        wavs = [load_waveform_16k(p) for p in chunk]
        max_w = max(len(w) for w in wavs)
        w_t = torch.zeros((len(wavs), max_w), dtype=torch.float32, device=device)
        w_pad = torch.ones((len(wavs), max_w), dtype=torch.bool, device=device)
        for i, w in enumerate(wavs):
            w_t[i, : len(w)] = torch.from_numpy(w)
            w_pad[i, : len(w)] = False
        with torch.amp.autocast("cuda", enabled=(device == "cuda"), dtype=torch.bfloat16):
            feats, fpad = extract_hubert_multilayer(hubert, w_t, w_pad)
            pred_toks, _ = model.infer_batch(feats, fpad, beam_size=beam_size)
        for toks in pred_toks:
            hyps.append(sp.decode(toks).strip())

    if was_training:
        model.train()
    return extended_text_metrics(hyps, refs)


def evaluate_checkpoint_full(
    checkpoint_path: Path,
    spm_model_path: Path,
    test_tsv: Path,
    test_name: str,
    out_dir: Path,
    hubert: nn.Module | None = None,
    vocoder_tuple: tuple | None = None,
    whisper_model=None,
    beam_size: int = 4,
    batch_size: int = 8,
    keep_samples: int = 5,
    device: str = "cuda",
) -> dict:
    """Full end-to-end S2ST evaluation: English audio -> Spanish audio -> Whisper ASR -> BLEU/chrF++."""
    out_dir.mkdir(parents=True, exist_ok=True)
    state = torch.load(checkpoint_path, map_location=device, weights_only=True)
    arch = UnitYArch(**state["arch"])
    model = UnitYS2STModel(arch).to(device)
    model.load_state_dict(state["model"])
    model.eval()

    sp = spm.SentencePieceProcessor(model_file=str(spm_model_path))
    own_hubert = hubert is None
    if own_hubert:
        hubert = load_mhubert(HUBERT_CKPT, device=device)
    if vocoder_tuple is None:
        vocoder, sr = load_spanish_vocoder(device=device)
    else:
        vocoder, sr = vocoder_tuple
    if whisper_model is None:
        whisper_model = load_faster_whisper_local(device=device)

    df = pd.read_csv(test_tsv, sep="\t")
    audios = df["audio"].astype(str).tolist()
    refs = df["reference"].astype(str).tolist()
    groups = df["speech_id"].astype(str).tolist() if "speech_id" in df.columns else None

    pass1_hyps: list[str] = []
    all_unit_seqs: list[list[int]] = []
    t0 = time.time()

    for start in range(0, len(audios), batch_size):
        chunk = audios[start : start + batch_size]
        wavs = [load_waveform_16k(p) for p in chunk]
        max_w = max(len(w) for w in wavs)
        w_t = torch.zeros((len(wavs), max_w), dtype=torch.float32, device=device)
        w_pad = torch.ones((len(wavs), max_w), dtype=torch.bool, device=device)
        for i, w in enumerate(wavs):
            w_t[i, : len(w)] = torch.from_numpy(w)
            w_pad[i, : len(w)] = False

        with torch.inference_mode(), torch.amp.autocast(
            "cuda", enabled=(device == "cuda"), dtype=torch.bfloat16
        ):
            feats, fpad = extract_hubert_multilayer(hubert, w_t, w_pad)
            pred_toks, pred_units = model.infer_batch(
                feats, fpad, beam_size=beam_size
            )

        for toks in pred_toks:
            pass1_hyps.append(sp.decode(toks).strip())
        all_unit_seqs.extend(pred_units)

    with tempfile.TemporaryDirectory(prefix="s2ut_wav_") as tmp_wav_dir:
        tmp_dir = Path(tmp_wav_dir)
        wav_paths = synthesize_units_to_dir(vocoder, sr, all_unit_seqs, tmp_dir, device)
        if keep_samples > 0:
            sample_dir = out_dir / "audio_samples"
            sample_dir.mkdir(exist_ok=True)
            for idx in range(min(keep_samples, len(wav_paths))):
                shutil.copy2(wav_paths[idx], sample_dir / f"sample_{idx:03d}.wav")
        asr_hyps = transcribe_wavs_whisper(whisper_model, wav_paths)

    s2st_scores = extended_text_metrics(asr_hyps, refs)
    s2st_scores["metric"] = "asr_bleu"
    pass1_scores = extended_text_metrics(pass1_hyps, refs)
    pass1_scores["metric"] = "pass1_text_bleu"
    empty_units = sum(1 for u in all_unit_seqs if len(u) == 0)

    pred_df = pd.DataFrame(
        {
            "audio": audios,
            "reference": refs,
            "speech_id": groups if groups is not None else [str(i) for i in range(len(refs))],
            "asr_hypothesis": asr_hyps,
            "pass1_hypothesis": pass1_hyps,
            "unit_count": [len(u) for u in all_unit_seqs],
            "pred_units": [" ".join(map(str, u)) for u in all_unit_seqs],
        }
    )
    pred_df.to_csv(out_dir / "predictions.tsv", sep="\t", index=False)

    result = {
        "arm": state.get("arm", checkpoint_path.stem),
        "seed": state.get("seed"),
        "selected_step": state.get("step"),
        "test_set": test_name,
        "test_manifest": str(test_tsv),
        "test_manifest_sha256": digest(test_tsv),
        "checkpoint": str(checkpoint_path),
        "checkpoint_sha256": digest(checkpoint_path),
        "beam_size": beam_size,
        "asr_model": "Systran/faster-whisper-large-v3",
        "vocoder": str(VOCODER_DIR / "g_00500000"),
        "empty_unit_predictions": empty_units,
        "mean_unit_length": round(float(np.mean([len(u) for u in all_unit_seqs])), 2),
        "wall_seconds": round(time.time() - t0, 1),
        "s2st": s2st_scores,
        "pass1_s2t": pass1_scores,
    }
    write_json(out_dir / "evaluation.json", result)
    if own_hubert:
        del hubert
    return result


# ---------------------------------------------------------------------------
# Training Loop with RNG-Preserving Dev Selection & Compact Checkpointing
# ---------------------------------------------------------------------------
def cosine_warmup_lr(step: int, warmup: int, max_steps: int, peak_lr: float) -> float:
    if step <= warmup:
        return peak_lr * float(step) / float(max(1, warmup))
    progress = float(step - warmup) / float(max(1, max_steps - warmup))
    progress = min(max(progress, 0.0), 1.0)
    return peak_lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * progress)))


def save_inference_checkpoint(
    path: Path,
    model: UnitYS2STModel,
    arch: UnitYArch,
    cfg: TrainCfg,
    arm: str,
    seed: int,
    step: int,
    extra: dict | None = None,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    state_bf16 = {k: v.detach().cpu().to(torch.bfloat16) for k, v in model.state_dict().items()}
    payload = {
        "model": state_bf16,
        "arch": asdict(arch),
        "train_cfg": asdict(cfg),
        "arm": arm,
        "seed": seed,
        "step": step,
        **(extra or {}),
    }
    tmp = path.with_suffix(".tmp.pt")
    torch.save(payload, tmp)
    tmp.replace(path)


def train_arm(
    arm: str,
    seed: int,
    manifest_tsv: Path,
    units_parquet: Path,
    spm_model_path: Path,
    dev_probe_tsv: Path,
    out_dir: Path,
    cfg: TrainCfg,
    arch: UnitYArch,
    hubert: nn.Module | None = None,
    device: str = "cuda",
) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_path = out_dir / "train_summary.json"
    best_ckpt_path = out_dir / "best.pt"
    resume_ckpt_path = out_dir / "last_resume.pt"
    if summary_path.is_file() and best_ckpt_path.is_file():
        print(f"Skipping completed training run: {arm} (seed={seed})", flush=True)
        return json.loads(summary_path.read_text())

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.cuda.reset_peak_memory_stats()

    ds = SonoroNovaS2STDataset(manifest_tsv, units_parquet, spm_model_path)
    sp = spm.SentencePieceProcessor(model_file=str(spm_model_path))
    own_hubert = hubert is None
    if own_hubert:
        hubert = load_mhubert(HUBERT_CKPT, device=device)

    model = UnitYS2STModel(arch).to(device)
    opt = torch.optim.AdamW(
        model.parameters(), lr=cfg.lr, betas=(0.9, 0.98), weight_decay=cfg.weight_decay
    )

    start_step = 0
    best_dev_bleu_lc = -1.0
    best_step = 0
    dev_history: list[dict] = []
    utterances_seen = 0
    audio_seconds_seen = 0.0
    resume_rng = None

    if resume_ckpt_path.is_file():
        rstate = torch.load(resume_ckpt_path, map_location="cpu", weights_only=False)
        model.load_state_dict(rstate["model"])
        opt.load_state_dict(rstate["optimizer"])
        start_step = int(rstate["step"])
        best_dev_bleu_lc = float(rstate["best_dev_bleu_lc"])
        best_step = int(rstate["best_step"])
        dev_history = list(rstate["dev_history"])
        utterances_seen = int(rstate["utterances_seen"])
        audio_seconds_seen = float(rstate["audio_seconds_seen"])
        resume_rng = rstate.get("rng")
        del rstate
        print(f"Resumed {arm} seed={seed} from step {start_step}", flush=True)

    batch_sampler = AudioBudgetBatchSampler(
        ds.durations,
        max_batch_sec=cfg.max_batch_sec,
        max_utterances=cfg.max_utterances,
        seed=seed if resume_rng is not None else seed + start_step * 997,
        skip_batches=start_step * cfg.grad_accum if resume_rng is not None else 0,
    )
    loader = DataLoader(
        ds,
        batch_sampler=batch_sampler,
        num_workers=4,
        generator=torch.Generator().manual_seed(seed),
        pin_memory=(device == "cuda"),
        collate_fn=collate_s2st,
    )
    if resume_rng is not None:
        random.setstate(resume_rng["python"])
        np.random.set_state(resume_rng["numpy"])
        torch.set_rng_state(resume_rng["cpu"])
        if resume_rng["cuda"] is not None:
            torch.cuda.set_rng_state_all(resume_rng["cuda"])

    log_fh = open(out_dir / "train.jsonl", "a" if start_step > 0 else "w")
    t0 = time.time()
    step = start_step
    micro_idx = 0
    accum_parts: Counter = Counter()
    opt.zero_grad(set_to_none=True)
    model.train()

    print(
        f"Training {arm} (seed={seed}): trainable_params={model.num_trainable_parameters()/1e6:.2f}M, "
        f"rows={len(ds):,}, steps={cfg.steps}",
        flush=True,
    )

    while step < cfg.steps:
        for batch in loader:
            if step >= cfg.steps:
                break
            (
                wav_t,
                wav_pad,
                txt_in,
                txt_out,
                in_lens,
                txt_raw,
                raw_lens,
                unit_t,
                u_lens,
            ) = batch
            utterances_seen += wav_t.size(0)
            audio_seconds_seen += float((~wav_pad).sum().item()) / SAMPLE_RATE

            wav_t = wav_t.to(device, non_blocking=True)
            wav_pad = wav_pad.to(device, non_blocking=True)
            txt_in = txt_in.to(device, non_blocking=True)
            txt_out = txt_out.to(device, non_blocking=True)
            in_lens = in_lens.to(device, non_blocking=True)
            txt_raw = txt_raw.to(device, non_blocking=True)
            raw_lens = raw_lens.to(device, non_blocking=True)
            unit_t = unit_t.to(device, non_blocking=True)
            u_lens = u_lens.to(device, non_blocking=True)

            with torch.no_grad(), torch.amp.autocast(
                "cuda", enabled=(cfg.bf16 and device == "cuda"), dtype=torch.bfloat16
            ):
                feats, fpad = extract_hubert_multilayer(hubert, wav_t, wav_pad)

            min_up = int(u_lens.max().item()) + 8
            with torch.amp.autocast(
                "cuda", enabled=(cfg.bf16 and device == "cuda"), dtype=torch.bfloat16
            ):
                outputs = model(feats, fpad, txt_in, in_lens, min_unit_up_len=min_up)
                loss, parts = compute_unity_loss(
                    outputs, txt_out, txt_raw, raw_lens, unit_t, u_lens, cfg
                )
                scaled_loss = loss / float(cfg.grad_accum)

            if not torch.isfinite(scaled_loss):
                raise FloatingPointError(f"Non-finite loss in {arm} seed={seed} at step {step+1}")
            scaled_loss.backward()
            for k, v in parts.items():
                accum_parts[k] += v / float(cfg.grad_accum)
            micro_idx += 1

            if micro_idx < cfg.grad_accum:
                continue

            step += 1
            lr = cosine_warmup_lr(step, cfg.warmup_steps, cfg.steps, cfg.lr)
            for group in opt.param_groups:
                group["lr"] = lr
            gnorm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.clip_norm))
            opt.step()
            opt.zero_grad(set_to_none=True)

            rec = {
                "step": step,
                "lr": round(lr, 8),
                "grad_norm": round(gnorm, 4),
                **{k: round(float(v), 4) for k, v in accum_parts.items()},
                "elapsed_sec": round(time.time() - t0, 1),
            }
            log_fh.write(json.dumps(rec) + "\n")
            if step % 200 == 0 or step == 1 or step == cfg.steps:
                log_fh.flush()
                print(
                    f"  [{arm} s{seed}] step {step:>5}/{cfg.steps} | "
                    f"loss={rec['loss']:.3f} (txt={rec['text_loss']:.3f}, "
                    f"u_ctc={rec['unit_ctc_loss']:.3f}) | lr={lr:.2e} | {rec['elapsed_sec']:.0f}s",
                    flush=True,
                )

            micro_idx = 0
            accum_parts = Counter()

            if step % cfg.eval_every == 0 or step == cfg.steps:
                # Preserve RNG states across dev evaluation
                py_state = random.getstate()
                np_state = np.random.get_state()
                cpu_rng = torch.get_rng_state()
                cuda_rng = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None

                dev_scores = evaluate_pass1_dev(
                    model, hubert, sp, dev_probe_tsv, device=device, batch_size=8, beam_size=2
                )
                dev_entry = {"step": step, "utterances_seen": utterances_seen,
                             "source_hours_seen": round(audio_seconds_seen / 3600, 3), **dev_scores}
                dev_history.append(dev_entry)
                print(
                    f"    -> dev probe step {step}: BLEU_lc={dev_scores['bleu_lc']:.2f}, "
                    f"chrF++={dev_scores['chrf2']:.2f}",
                    flush=True,
                )
                if dev_scores["bleu_lc"] > best_dev_bleu_lc:
                    best_dev_bleu_lc = float(dev_scores["bleu_lc"])
                    best_step = step
                    save_inference_checkpoint(
                        best_ckpt_path,
                        model,
                        arch,
                        cfg,
                        arm,
                        seed,
                        step,
                        extra={"dev_probe": dev_scores},
                    )

                # Save resumable state while run is still in progress
                if step < cfg.steps:
                    temporary = resume_ckpt_path.with_suffix(".tmp")
                    torch.save(
                        {
                            "model": model.state_dict(),
                            "optimizer": opt.state_dict(),
                            "step": step,
                            "best_dev_bleu_lc": best_dev_bleu_lc,
                            "best_step": best_step,
                            "dev_history": dev_history,
                            "utterances_seen": utterances_seen,
                            "audio_seconds_seen": audio_seconds_seen,
                            "rng": {"python": py_state, "numpy": np_state,
                                    "cpu": cpu_rng, "cuda": cuda_rng},
                        },
                        temporary,
                    )
                    temporary.replace(resume_ckpt_path)

                random.setstate(py_state)
                np.random.set_state(np_state)
                torch.set_rng_state(cpu_rng)
                if cuda_rng is not None:
                    torch.cuda.set_rng_state_all(cuda_rng)
                model.train()

    log_fh.close()
    save_inference_checkpoint(
        out_dir / "final.pt",
        model,
        arch,
        cfg,
        arm,
        seed,
        step,
        extra={"dev_probe": dev_history[-1] if dev_history else {}},
    )
    peak_gb = (
        round(torch.cuda.max_memory_reserved() / (1024 ** 3), 3)
        if device == "cuda" and torch.cuda.is_available()
        else 0.0
    )
    summary = {
        "arm": arm,
        "seed": seed,
        "steps": step,
        "selected_best_step": best_step,
        "best_dev_probe_bleu_lc": round(best_dev_bleu_lc, 4),
        "dev_history": dev_history,
        "trainable_params": model.num_trainable_parameters(),
        "utterances_seen": utterances_seen,
        "source_hours_seen": round(audio_seconds_seen / 3600.0, 3),
        "peak_reserved_gib": peak_gb,
        "wall_seconds": round(time.time() - t0, 1),
        "manifest_sha256": digest(manifest_tsv),
        "best_checkpoint": str(best_ckpt_path),
        "best_checkpoint_sha256": digest(best_ckpt_path),
    }
    write_json(summary_path, summary)
    resume_ckpt_path.unlink(missing_ok=True)
    if own_hubert:
        del hubert
    return summary


# ---------------------------------------------------------------------------
# Full Study Queue + Statistical Aggregation (Experiments A & B)
# ---------------------------------------------------------------------------
def aggregate_study_results(study_dir: Path, seeds: list[int]) -> dict:
    """Compute multi-seed means, SDs, and per-seed paired cluster bootstrap CIs."""
    test_sets = ("fleurs_en_es_test", "europarl_st_test")
    arms = [name for name, _, _ in ALL_ARM_SPECS]

    condition_summaries: list[dict] = []
    for test_name in test_sets:
        # Also include step-0 untrained baseline
        zero_eval_p = study_dir / "eval" / f"step0__{test_name}" / "evaluation.json"
        if zero_eval_p.is_file():
            z = json.loads(zero_eval_p.read_text())
            condition_summaries.append(
                {
                    "test_set": test_name,
                    "arm": "untrained-0h",
                    "seeds": [],
                    "mean_asr_bleu": z["s2st"]["bleu"],
                    "sd_asr_bleu": 0.0,
                    "mean_asr_bleu_lc": z["s2st"]["bleu_lc"],
                    "sd_asr_bleu_lc": 0.0,
                    "mean_asr_chrf2": z["s2st"]["chrf2"],
                    "sd_asr_chrf2": 0.0,
                    "mean_pass1_bleu_lc": z["pass1_s2t"]["bleu_lc"],
                    "sd_pass1_bleu_lc": 0.0,
                }
            )

        for arm in arms:
            per_seed = []
            for seed in seeds:
                p = study_dir / "eval" / f"{arm}-seed{seed}__{test_name}" / "evaluation.json"
                if p.is_file():
                    per_seed.append(json.loads(p.read_text()))
            if not per_seed:
                continue
            condition_summaries.append(
                {
                    "test_set": test_name,
                    "arm": arm,
                    "seeds": [r["seed"] for r in per_seed],
                    "selected_steps": [r["selected_step"] for r in per_seed],
                    "mean_asr_bleu": round(
                        float(np.mean([r["s2st"]["bleu"] for r in per_seed])), 4
                    ),
                    "sd_asr_bleu": round(
                        float(np.std([r["s2st"]["bleu"] for r in per_seed], ddof=1 if len(per_seed) > 1 else 0)), 4
                    ),
                    "mean_asr_bleu_lc": round(
                        float(np.mean([r["s2st"]["bleu_lc"] for r in per_seed])), 4
                    ),
                    "sd_asr_bleu_lc": round(
                        float(np.std([r["s2st"]["bleu_lc"] for r in per_seed], ddof=1 if len(per_seed) > 1 else 0)), 4
                    ),
                    "mean_asr_chrf2": round(
                        float(np.mean([r["s2st"]["chrf2"] for r in per_seed])), 4
                    ),
                    "sd_asr_chrf2": round(
                        float(np.std([r["s2st"]["chrf2"] for r in per_seed], ddof=1 if len(per_seed) > 1 else 0)), 4
                    ),
                    "mean_pass1_bleu_lc": round(
                        float(np.mean([r["pass1_s2t"]["bleu_lc"] for r in per_seed])), 4
                    ),
                    "sd_pass1_bleu_lc": round(
                        float(np.std([r["pass1_s2t"]["bleu_lc"] for r in per_seed], ddof=1 if len(per_seed) > 1 else 0)), 4
                    ),
                }
            )

    # Paired cluster-bootstrap contrasts for Scaling (Exp A) and Tiers (Exp B)
    planned_contrasts = [
        # Exp A: adjacent scaling increments + full 10h->250h span
        ("scale-10h", "scale-25h", "exp_a_scaling"),
        ("scale-25h", "scale-50h", "exp_a_scaling"),
        ("scale-50h", "scale-100h", "exp_a_scaling"),
        ("scale-100h", "scale-250h", "exp_a_scaling"),
        ("scale-10h", "scale-250h", "exp_a_total_gain"),
        # Exp B: quality-tier ablation at matched 50h budget
        ("tier3-50h", "scale-50h", "exp_b_alltiers_vs_tier3"),
        ("scale-50h", "tier1-50h", "exp_b_tier1_vs_alltiers"),
        ("tier3-50h", "tier1-50h", "exp_b_tier1_vs_tier3"),
    ]
    contrasts_out: list[dict] = []
    for test_name in test_sets:
        for arm_a, arm_b, family in planned_contrasts:
            seed_boots = []
            for seed in seeds:
                pa = study_dir / "eval" / f"{arm_a}-seed{seed}__{test_name}" / "predictions.tsv"
                pb = study_dir / "eval" / f"{arm_b}-seed{seed}__{test_name}" / "predictions.tsv"
                if not (pa.is_file() and pb.is_file()):
                    continue
                dfa = pd.read_csv(pa, sep="\t")
                dfb = pd.read_csv(pb, sep="\t")
                boot = paired_bootstrap(
                    dfa["asr_hypothesis"].fillna("").tolist(),
                    dfb["asr_hypothesis"].fillna("").tolist(),
                    dfa["reference"].astype(str).tolist(),
                    n_boot=1000,
                    seed=42 + seed,
                    groups=dfa["speech_id"].astype(str).tolist(),
                    lowercase=True,
                )
                seed_boots.append({"seed": seed, **boot})
            if seed_boots:
                deltas = [b["delta"] for b in seed_boots]
                contrasts_out.append(
                    {
                        "test_set": test_name,
                        "family": family,
                        "control_a": arm_a,
                        "treatment_b": arm_b,
                        "mean_delta_asr_bleu_lc": round(float(np.mean(deltas)), 4),
                        "sd_delta_asr_bleu_lc": round(
                            float(np.std(deltas, ddof=1 if len(deltas) > 1 else 0)), 4
                        ),
                        "positive_seeds": sum(1 for d in deltas if d > 0),
                        "significant_95ci_seeds": sum(
                            1 for b in seed_boots if b["ci_lo"] > 0
                        ),
                        "per_seed": seed_boots,
                    }
                )

    pd.DataFrame(condition_summaries).to_csv(study_dir / "summary_table.csv", index=False)
    analysis = {
        "completed_utc": datetime.now(timezone.utc).isoformat(),
        "conditions": condition_summaries,
        "contrasts": contrasts_out,
    }
    write_json(study_dir / "analysis.json", analysis)
    return analysis


def run_study(args) -> None:
    study_dir = Path(args.study_dir).resolve()
    data_dir = Path(args.data_dir).resolve()
    study_dir.mkdir(parents=True, exist_ok=True)

    if args.detach:
        cmd = [
            sys.executable,
            str(Path(__file__).resolve()),
            "study",
            "--data-dir",
            str(data_dir),
            "--study-dir",
            str(study_dir),
            "--steps",
            str(args.steps),
            "--eval-every",
            str(args.eval_every),
            "--seeds",
            *[str(s) for s in args.seeds],
        ]
        with open(study_dir / "console.log", "a") as log_fh:
            proc = subprocess.Popen(
                cmd,
                cwd=HERE,
                stdin=subprocess.DEVNULL,
                stdout=log_fh,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
        write_json(
            study_dir / "job.json",
            {
                "pid": proc.pid,
                "command": cmd,
                "started_utc": datetime.now(timezone.utc).isoformat(),
            },
        )
        print(f"Launched detached study PID {proc.pid} -> {study_dir / 'console.log'}", flush=True)
        return

    import fcntl

    lock_fh = open(study_dir / ".queue.lock", "w")
    fcntl.flock(lock_fh, fcntl.LOCK_EX | fcntl.LOCK_NB)

    arch = UnitYArch()
    cfg = TrainCfg(steps=args.steps, eval_every=args.eval_every)
    spm_model_path = data_dir / "spm_es_1024.model"
    units_parquet = data_dir / "spanish_units.parquet"
    dev_probe_tsv = data_dir / "epst_dev_probe256.tsv"

    protocol = {
        "study": "mhubert_unity_s2st_scaling_and_tier_validation_v1",
        "experiments": {
            "exp_a_scaling": [name for name, _, _ in SCALE_ARMS],
            "exp_b_tiers_50h": ["tier3-50h", "scale-50h (alltiers-50h)", "tier1-50h"],
        },
        "seeds": args.seeds,
        "arch": asdict(arch),
        "train_cfg": asdict(cfg),
        "selection_rule": "highest lowercase BLEU on fixed 256-item Europarl-ST dev probe; test sets untouched until all training finishes",
        "primary_metric": "ASR-BLEU (lowercase and mixed-case sacreBLEU) + ASR-chrF++ via pinned Systran/faster-whisper-large-v3 on synthesized Spanish audio",
        "script_sha256": digest(Path(__file__).resolve()),
        "preparation_sha256": digest(data_dir / "preparation.json"),
    }
    write_json(study_dir / "protocol.json", protocol)

    status = {
        "state": "running_training",
        "started_utc": datetime.now(timezone.utc).isoformat(),
        "completed_train": [],
        "completed_eval": [],
    }
    write_json(study_dir / "status.json", status)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    hubert = load_mhubert(HUBERT_CKPT, device=device)

    # Save untouched step-0 checkpoint for baseline anchor
    step0_ckpt = study_dir / "runs" / "step0" / "best.pt"
    if not step0_ckpt.is_file():
        torch.manual_seed(42)
        m0 = UnitYS2STModel(arch).to(device)
        save_inference_checkpoint(step0_ckpt, m0, arch, cfg, "untrained-0h", 42, 0)
        del m0

    test_suites = [
        ("fleurs_en_es_test", FLEURS_TEST_TSV),
        ("europarl_st_test", EP_TEST_TSV),
    ]

    def run_eval_wave(jobs: list[tuple[str, Path]]) -> None:
        vocoder_tuple = load_spanish_vocoder(device=device)
        whisper_model = load_faster_whisper_local(device=device)
        try:
            for run_tag, ckpt_path in jobs:
                for test_name, test_tsv in test_suites:
                    eval_tag = f"{run_tag}__{test_name}"
                    eval_out = study_dir / "eval" / eval_tag
                    if not (eval_out / "evaluation.json").is_file():
                        status["state"] = "running_evaluation"
                        status["current"] = f"eval:{eval_tag}"
                        status["updated_utc"] = datetime.now(timezone.utc).isoformat()
                        write_json(study_dir / "status.json", status)
                        res = evaluate_checkpoint_full(
                            checkpoint_path=ckpt_path,
                            spm_model_path=spm_model_path,
                            test_tsv=test_tsv,
                            test_name=test_name,
                            out_dir=eval_out,
                            hubert=hubert,
                            vocoder_tuple=vocoder_tuple,
                            whisper_model=whisper_model,
                            beam_size=4,
                            batch_size=8,
                            device=device,
                        )
                        print(
                            f"  [EVAL {eval_tag}] ASR-BLEU_lc={res['s2st']['bleu_lc']:.2f}, "
                            f"ASR-chrF++={res['s2st']['chrf2']:.2f}, "
                            f"Pass1-BLEU_lc={res['pass1_s2t']['bleu_lc']:.2f}",
                            flush=True,
                        )
                    if eval_tag not in status["completed_eval"]:
                        status["completed_eval"].append(eval_tag)
                    write_json(study_dir / "status.json", status)
        finally:
            del whisper_model, vocoder_tuple
            if device == "cuda":
                torch.cuda.empty_cache()

    # Evaluate untouched step-0 baseline first
    run_eval_wave([("step0", step0_ckpt)])

    # Execute locked protocol wave-by-seed, refreshing summary_table.csv after each seed
    completed_seeds: list[int] = []
    for seed in args.seeds:
        status["state"] = "running_training"
        seed_eval_jobs: list[tuple[str, Path]] = []
        for arm_name, _, _ in ALL_ARM_SPECS:
            run_tag = f"{arm_name}-seed{seed}"
            status["current"] = f"train:{run_tag}"
            status["updated_utc"] = datetime.now(timezone.utc).isoformat()
            write_json(study_dir / "status.json", status)

            train_arm(
                arm=arm_name,
                seed=seed,
                manifest_tsv=data_dir / f"{arm_name}.tsv",
                units_parquet=units_parquet,
                spm_model_path=spm_model_path,
                dev_probe_tsv=dev_probe_tsv,
                out_dir=study_dir / "runs" / run_tag,
                cfg=cfg,
                arch=arch,
                hubert=hubert,
                device=device,
            )
            if run_tag not in status["completed_train"]:
                status["completed_train"].append(run_tag)
            write_json(study_dir / "status.json", status)
            seed_eval_jobs.append((run_tag, study_dir / "runs" / run_tag / "best.pt"))

        run_eval_wave(seed_eval_jobs)
        completed_seeds.append(seed)
        analysis = aggregate_study_results(study_dir, completed_seeds)
        print(f"=== Completed wave through seeds {completed_seeds} ===", flush=True)
        print(pd.DataFrame(analysis["conditions"]).to_string(index=False), flush=True)

    analysis = aggregate_study_results(study_dir, args.seeds)
    status["state"] = "complete"
    status.pop("current", None)
    status["finished_utc"] = datetime.now(timezone.utc).isoformat()
    write_json(study_dir / "status.json", status)
    print("Study complete! Summary written to", study_dir / "analysis.json", flush=True)
    print(pd.DataFrame(analysis["conditions"]).to_string(index=False), flush=True)


# ---------------------------------------------------------------------------
# Pilot & Smoke Commands
# ---------------------------------------------------------------------------
def run_pilot(args) -> None:
    """Fast end-to-end learning & VRAM verification on scale-25h before full study."""
    data_dir = Path(args.data_dir).resolve()
    out_dir = HERE / "results" / "mhubert_s2ut" / "pilot_25h"
    if out_dir.exists() and args.fresh:
        shutil.rmtree(out_dir)

    arch = UnitYArch()
    cfg = TrainCfg(steps=args.steps, eval_every=max(250, args.steps // 3))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    hubert = load_mhubert(HUBERT_CKPT, device=device)

    summary = train_arm(
        arm="pilot-scale-25h",
        seed=99,
        manifest_tsv=data_dir / "scale-25h.tsv",
        units_parquet=data_dir / "spanish_units.parquet",
        spm_model_path=data_dir / "spm_es_1024.model",
        dev_probe_tsv=data_dir / "epst_dev_probe256.tsv",
        out_dir=out_dir,
        cfg=cfg,
        arch=arch,
        hubert=hubert,
        device=device,
    )
    print("Pilot training summary:", json.dumps(summary, indent=2), flush=True)


def run_smoke() -> None:
    """Fast CPU/CUDA architecture, loss, beam-search, and CTC-collapse verification."""
    print("[smoke] mhubert_s2ut UnitY S2ST verification")
    arch = UnitYArch(
        vocab_text=64,
        vocab_units=36,
        encoder_dim=128,
        encoder_ffn=256,
        encoder_layers=2,
        encoder_heads=4,
        conv_channels=256,
        text_decoder_dim=128,
        text_decoder_ffn=256,
        text_decoder_layers=2,
        text_decoder_heads=4,
        unit_dim=96,
        unit_ffn=192,
        unit_layers=2,
        unit_heads=4,
    )
    cfg = TrainCfg(steps=4, grad_accum=1, lr=1e-3, warmup_steps=1)
    model = UnitYS2STModel(arch)
    feats = torch.randn(2, 120, arch.hubert_num_layers, arch.hubert_dim)
    fpad = lengths_to_pad_mask(torch.tensor([120, 96]), 120)
    txt_in = torch.tensor([[BOS, 5, 8, 12, 9], [BOS, 6, 11, PAD, PAD]])
    txt_out = torch.tensor([[5, 8, 12, 9, EOS], [6, 11, EOS, PAD, PAD]])
    in_lens = torch.tensor([5, 3])
    txt_raw = torch.tensor([[5, 8, 12, 9], [6, 11, PAD, PAD]])
    raw_lens = torch.tensor([4, 2])
    units = torch.tensor(
        [[6, 9, 14, 7, 19, 8, 11, 5], [10, 12, 6, 15, 9, PAD, PAD, PAD]]
    )
    u_lens = torch.tensor([8, 5])

    out = model(feats, fpad, txt_in, in_lens, min_unit_up_len=20)
    loss, parts = compute_unity_loss(out, txt_out, txt_raw, raw_lens, units, u_lens, cfg)
    assert torch.isfinite(loss), f"non-finite smoke loss: {parts}"
    loss.backward()
    pred_t, pred_u = model.infer_batch(feats, fpad, beam_size=3, max_text_tokens=12)
    assert len(pred_t) == 2 and len(pred_u) == 2
    assert ctc_collapse_to_vocoder_units([5, 5, 0, 5, 7, 7, 0, 8]) == [5, 7, 8]
    print(f"  loss={parts['loss']:.3f}, params={model.num_trainable_parameters():,} -> OK")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_smoke = sub.add_parser("smoke")

    p_prep = sub.add_parser("prepare")
    p_prep.add_argument("--data-dir", default=str(DATA_DIR))
    p_prep.add_argument("--seed", type=int, default=2026)
    p_prep.add_argument("--unit-batch-size", type=int, default=16)

    p_pilot = sub.add_parser("pilot")
    p_pilot.add_argument("--data-dir", default=str(DATA_DIR))
    p_pilot.add_argument("--steps", type=int, default=1500)
    p_pilot.add_argument("--fresh", action="store_true")

    p_study = sub.add_parser("study")
    p_study.add_argument("--data-dir", default=str(DATA_DIR))
    p_study.add_argument("--study-dir", default=str(STUDY_DIR))
    p_study.add_argument("--steps", type=int, default=3600)
    p_study.add_argument("--eval-every", type=int, default=900)
    p_study.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    p_study.add_argument("--detach", action="store_true")

    args = parser.parse_args()
    if args.cmd == "smoke":
        run_smoke()
    elif args.cmd == "prepare":
        prepare_data(args)
    elif args.cmd == "pilot":
        run_pilot(args)
    elif args.cmd == "study":
        run_study(args)


if __name__ == "__main__":
    main()
