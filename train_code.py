#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
C안: reference-normal(앞 90초) 기반 streaming change/apnea detector 학습 코드

핵심 아이디어
- 현재 보유 train 데이터는 true continuous normal->apnea stream이 아니라
  baseN.csv / apneaN.csv 가 분리되어 있음.
- 따라서 학습 시에는 같은 subject/session의 baseN을 reference stream으로 사용하고,
  그 뒤에 query(normal continuation or apnea continuation)를 이어붙인 synthetic stream을 구성.
- 모델은 boundary(= reference 종료 지점) 이후의 window를 보고
  "이후 상태가 normal continuation인지 apnea continuation인지"를 분류하도록 학습.
- test 시에는 단일 연속 파일의 앞 90초를 reference로 사용하고,
  그 이후 전체를 streaming window로 추론.

이 코드는 기존 v1.1의 beat feature 추출 로직을 최대한 보존하면서,
multitask forecasting 대신 test 목적에 직접 맞는 binary streaming classifier로 단순화했다.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.signal import butter, filtfilt, find_peaks
from sklearn.metrics import roc_auc_score, f1_score, precision_score, recall_score, accuracy_score
from sklearn.model_selection import GroupKFold

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

FS = 25.0               # 샘플링 주파수
RANDOM_STATE = 42
SHORT_GAP_THRESH = 3    # NaN을 보간할 최대 연속 길이
BEAT_FEATURES = ["FO_SP_s", "Downstroke_vel", "HR_bpm", "RR_s", "QI"]

# RR 타당성 범위 (30~200 bpm에 대응).
RR_MIN_SEC = 0.30
RR_MAX_SEC = 2.00

#---------------------------------------------------
# 기본 설정 & 유틸리티
#---------------------------------------------------
def ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)


def set_seed(seed: int = RANDOM_STATE):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

# 폴더명 앞 두 토큰만 잘라서 person ID로 만듦 -> GroupKFold에서 같은 사람의 데이터가 train/val에 동시에 들어가지 않도록
def extract_person_id(subject_folder: str) -> str:
    parts = subject_folder.split("_")
    return f"{parts[0]}_{parts[1]}" if len(parts) >= 2 else subject_folder

#---------------------------------------------------
# PPG 신호처리: Fiducial 검출
#---------------------------------------------------
@dataclass
class Fiducials:
    FO: Optional[int]
    SP: Optional[int]
    DN: Optional[int]
    DP: Optional[int]

# 0.5~8 Hz 대역통과 필터
def butter_bandpass(low: float, high: float, fs: float, order: int = 3):
    nyq = 0.5 * fs
    low_n = max(1e-6, low / nyq)
    high_n = min(0.999, high / nyq)
    return butter(order, [low_n, high_n], btype="band")


def bandpass_filter(x: np.ndarray, fs: float, low: float = 0.5, high: float = 8.0, order: int = 3) -> np.ndarray:
    b, a = butter_bandpass(low, high, fs, order)
    return filtfilt(b, a, x)

# peak detection 임계값을 일관되게 쓰기 위함
def normalize_minmax(x: np.ndarray) -> np.ndarray:
    mn, mx = np.nanmin(x), np.nanmax(x)
    return (x - mn) / (mx - mn) if (mx - mn) > 1e-12 else np.zeros_like(x)


def zero_crossings(x: np.ndarray) -> np.ndarray:
    s = np.sign(x)
    return np.where(np.diff(s) != 0)[0]

# peak detection에서 얼마나 두드러져야 진짜 peak로 인정할지의 임계값을 IQR에 비례해서 적응적으로 정함
def adaptive_prominence(y: np.ndarray, base_prom: float = 0.03) -> float:
    q1, q3 = np.nanquantile(y, [0.25, 0.75])
    iqr = max(1e-6, float(q3 - q1))
    return base_prom * iqr


def detect_sp(ppg_norm: np.ndarray, fs: float, min_rr_sec: float = 0.45, base_prom: float = 0.03) -> np.ndarray:
    min_distance = int(min_rr_sec * fs)
    prom = adaptive_prominence(ppg_norm, base_prom)
    peaks, _ = find_peaks(ppg_norm, distance=max(1, min_distance), prominence=prom)
    return peaks.astype(int)

# peak 위치를 0.08초 위도우 안의 진짜 최대값으로 보정
def refine_sp_indices(ppg_norm: np.ndarray, peaks: np.ndarray, fs: float, window_sec: float = 0.08) -> np.ndarray:
    if window_sec <= 0.0 or peaks.size == 0:
        return peaks
    w = max(1, int(window_sec * fs))
    n = len(ppg_norm)
    refined = []
    for pk in peaks:
        i1, i2 = max(0, pk - w), min(n, pk + w + 1)
        refined.append(i1 + int(np.nanargmax(ppg_norm[i1:i2])))
    return np.array(refined, dtype=int)


def find_onset_before_peak(ppg_norm, ppg_diff, i_peak, fs, search_sec=0.6):
    i0 = int(max(0, i_peak - search_sec * fs))
    seg = ppg_diff[i0:i_peak + 1]
    zc = zero_crossings(seg)
    cand = [i0 + k for k in zc if k < len(seg)-1 and seg[k] < 0 <= seg[k + 1]]
    if cand:
        return int(cand[-1])
    return int(i0 + int(np.nanargmin(ppg_norm[i0:i_peak + 1])))


def find_notch_after_peak(ppg_norm, i_peak, fs, search_lo=0.06, search_hi=0.40):
    i1 = i_peak + int(search_lo * fs)
    i2 = min(len(ppg_norm) - 1, i_peak + int(search_hi * fs))
    if i1 >= i2:
        return None
    inv = -ppg_norm[i1:i2]
    mins, _ = find_peaks(inv, prominence=0.005)
    return int(i1 + mins[0]) if mins.size > 0 else None


def _check_fiducial_order(fid: Fiducials) -> bool:
    points = [(n, v) for n, v in [("FO", fid.FO), ("SP", fid.SP), ("DN", fid.DN), ("DP", fid.DP)] if v is not None]
    order = ["FO", "SP", "DN", "DP"]
    prev = -1
    for name, _ in sorted(points, key=lambda x: x[1]):
        curr = order.index(name)
        if curr <= prev:
            return False
        prev = curr
    return True

# 물리적으로 말이 안 되는 fiducial 제거
def clean_fiducials(fid: Fiducials, fs: float) -> Fiducials:
    c = Fiducials(FO=fid.FO, SP=fid.SP, DN=fid.DN, DP=fid.DP)
    if c.FO is not None and c.SP is not None and (c.SP - c.FO) / fs < 0.08:
        c.FO = None
    if c.SP is not None and c.DN is not None and (c.DN - c.SP) / fs < 0.05:
        c.DN = None
    if c.DN is not None and c.DP is not None and (c.DP - c.DN) / fs < 0.04:
        c.DP = None
    if not _check_fiducial_order(c):
        c.DP = None
        if not _check_fiducial_order(c):
            c.DN = None
    return c

# DN 검증 과정
def _is_local_minimum(ppg, idx, window_samples=3):
    if idx is None:
        return False
    start, end = max(0, idx - window_samples), min(len(ppg), idx + window_samples + 1)
    return ppg[idx] <= np.min(ppg[start:end]) * 1.05


def quality_index(fid: Fiducials, feats: Dict, ppg_norm: np.ndarray, fs: float, rr_s: float = np.nan) -> float:
    if fid.FO is None or fid.SP is None or not _check_fiducial_order(fid):
        return 0.0
    score = 1.0
    amp_sp = feats.get("Amp_SP", np.nan)
    if math.isnan(amp_sp) or amp_sp <= 0:
        score -= 0.4
    t_fo_sp = feats.get("FO_SP_time_s", np.nan)
    if not (0.1 <= t_fo_sp <= 0.6):
        score -= 0.3
    t_sp_dn = feats.get("SP_DN_time_s", np.nan)
    if not math.isnan(t_sp_dn) and not (0.05 <= t_sp_dn <= 0.5):
        score -= 0.1
    if math.isnan(feats.get("Downstroke_vel", np.nan)):
        score -= 0.05
    if fid.DN is not None and not _is_local_minimum(ppg_norm, fid.DN, int(0.04 * fs)):
        score -= 0.2
    # RR 타당성 체크: beat 자체(FO/SP/DN) 모양이 멀쩡해도, 이전 SP와의 간격이
    # 생리적으로 말이 안 되면(missed beat로 RR이 너무 길거나, spurious peak로 너무 짧음)
    # 이 SP를 그대로 믿을 수 없다는 뜻이므로 QI를 깎는다.
    if np.isfinite(rr_s) and not (RR_MIN_SEC <= rr_s <= RR_MAX_SEC):
        score -= 0.4
    return max(0.0, float(score))

# 전체 beat 추출 파이프라인
def process_raw_to_beat_table(raw: np.ndarray, fs: float = FS) -> pd.DataFrame:
    raw = np.asarray(raw, dtype=float)
    raw = raw[np.isfinite(raw)]
    if len(raw) < int(fs * 5):
        return pd.DataFrame()

    ppg = bandpass_filter(raw, fs=fs, low=0.5, high=8.0)
    ppg_norm = normalize_minmax(ppg)
    diff = np.gradient(ppg_norm) * fs

    sp_idx = detect_sp(ppg_norm, fs, min_rr_sec=0.45, base_prom=0.03)
    sp_idx = refine_sp_indices(ppg_norm, sp_idx, fs, window_sec=0.08)
    if len(sp_idx) < 5:
        return pd.DataFrame()

    rows = []
    prev_sp = None
    for i, sp in enumerate(sp_idx):
        fo = find_onset_before_peak(ppg_norm, diff, sp, fs)
        dn = find_notch_after_peak(ppg_norm, sp, fs)
        fid = clean_fiducials(Fiducials(FO=fo, SP=sp, DN=dn, DP=None), fs)

        def tdiff(a, b):
            return max(0.0, (b - a) / fs) if (a is not None and b is not None) else np.nan

        fo_sp_s = tdiff(fid.FO, fid.SP)
        sp_dn_s = tdiff(fid.SP, fid.DN)
        amp_sp = float(ppg_norm[fid.SP] - ppg_norm[fid.FO]) if (fid.FO is not None and fid.SP is not None) else np.nan
        dn_v = float(np.nanmin(diff[fid.SP: fid.DN + 1])) if (fid.SP is not None and fid.DN is not None and fid.DN > fid.SP) else np.nan

        raw_feats = {
            "FO_SP_time_s": fo_sp_s,
            "SP_DN_time_s": sp_dn_s,
            "Amp_SP": amp_sp,
            "Downstroke_vel": dn_v,
        }

        # RR을 먼저 계산해서 QI 판정에 반영한다 (missed beat / spurious peak 탐지).
        # prev_sp는 "타당성 범위를 벗어났던 직전 RR"과 무관하게 항상 실제 검출된 SP 위치로
        # 갱신한다 — 그래야 다음 beat의 RR이 잘못 누적되어 계속 깨지는 걸 막을 수 있다.
        rr_raw = np.nan if prev_sp is None else (fid.SP - prev_sp) / fs
        rr_valid = (not np.isfinite(rr_raw)) or (RR_MIN_SEC <= rr_raw <= RR_MAX_SEC)
        hr_bpm = 60.0 / rr_raw if (rr_valid and np.isfinite(rr_raw) and rr_raw > 0) else np.nan
        rr_s = rr_raw if rr_valid else np.nan   # 타당성 범위 밖이면 값 자체를 버려서 시퀀스에 안 들어가게 함
        prev_sp = fid.SP

        qi = quality_index(fid, raw_feats, ppg_norm, fs, rr_s=rr_raw)

        rows.append({
            "FO_SP_s": fo_sp_s,
            "Downstroke_vel": dn_v,
            "HR_bpm": hr_bpm,
            "RR_s": rr_s,
            "QI": qi,
            "sp_sample": int(fid.SP),
            "beat_idx": i,
        })
    return pd.DataFrame(rows)

# csv에서 value 컬럼만 읽어서 위 함수 호출
def process_file_to_beat_table(csv_path: str, fs: float = FS) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    if "value" not in df.columns:
        raise ValueError(f"'value' column not found: {csv_path}")
    raw = df["value"].astype(float).to_numpy()
    return process_raw_to_beat_table(raw, fs=fs)

#---------------------------------------------------
# 결측 처리 & 시퀀스화
#---------------------------------------------------
# 3개 이하로 연속된 NaN만 선형 보간 (4개 이상 길게 비면 그대로 둠)
def impute_column_short(col: np.ndarray, thresh: int = SHORT_GAP_THRESH) -> np.ndarray:
    col = col.copy().astype(float)
    n = len(col)
    i = 0
    while i < n:
        if not np.isfinite(col[i]):
            j = i
            while j < n and not np.isfinite(col[j]):
                j += 1
            gap_len = j - i
            if gap_len <= thresh:
                v_left = col[i - 1] if i > 0 and np.isfinite(col[i - 1]) else 0.0
                v_right = col[j] if j < n and np.isfinite(col[j]) else 0.0
                for k in range(gap_len):
                    col[i + k] = v_left + (v_right - v_left) * (k + 1) / (gap_len + 1)
            i = j
        else:
            i += 1
    return col


def impute_beat_table(beat_df: pd.DataFrame, feature_cols: List[str], thresh: int = SHORT_GAP_THRESH) -> pd.DataFrame:
    df = beat_df.copy()
    for col in feature_cols:
        df[col] = impute_column_short(df[col].to_numpy(float), thresh)
    return df

# 모델 입력 형태로 변환
def beat_table_to_seq(beat_df: pd.DataFrame) -> np.ndarray:
    if beat_df.empty or len(beat_df) < 5:
        return np.empty((0, len(BEAT_FEATURES)), dtype=np.float32)
    beat_df = impute_beat_table(beat_df, BEAT_FEATURES, thresh=SHORT_GAP_THRESH)
    return beat_df[BEAT_FEATURES].to_numpy(dtype=np.float32)


def file_to_beat_sequence(csv_path: str, fs: float = FS) -> np.ndarray:
    return beat_table_to_seq(process_file_to_beat_table(csv_path, fs=fs))

#---------------------------------------------------
# Reference 기반 정규화
#---------------------------------------------------
# reference 구간의 feature별 평균/표준편차 계산
def compute_baseline_stats(base_seq: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    mu = np.nanmean(base_seq, axis=0)
    sd = np.nanstd(base_seq, axis=0)
    sd = np.where(sd > 1e-6, sd, 1.0)
    return mu, sd

# 주어진 시퀀스를 reference의 mu, sd로 z-score 정규화
def normalize_seq(seq: np.ndarray, mu: np.ndarray, sd: np.ndarray) -> np.ndarray:
    out = (seq - mu[None, :]) / sd[None, :]
    return np.where(np.isfinite(out), out, 0.0).astype(np.float32)

#---------------------------------------------------
# 데이터셋 스캔
#---------------------------------------------------
def session_num_from_name(name: str) -> Optional[int]:
    m = re.search(r"(base|apnea)(\d+)\.csv$", name)
    return int(m.group(2)) if m else None


def scan_subject_sessions(data_root: str) -> List[Dict]:
    root = Path(data_root)
    specs = []
    for subj_dir in sorted(root.iterdir()):
        raw_dir = subj_dir / "raw"
        if not raw_dir.is_dir():
            continue
        bases: Dict[int, Path] = {}
        apneas: Dict[int, Path] = {}
        for fp in raw_dir.glob("*.csv"):
            nm = fp.name.lower()
            num = session_num_from_name(nm)
            if num is None:
                continue
            if nm.startswith("base"):
                bases[num] = fp
            elif nm.startswith("apnea"):
                apneas[num] = fp
        if not bases or not apneas:
            continue
        person_id = extract_person_id(subj_dir.name)
        for sess_num in sorted(set(bases).intersection(apneas)):
            ref_path = bases[sess_num]
            apnea_path = apneas[sess_num]
            other_normal_paths = [bases[k] for k in sorted(bases) if k != sess_num]
            if not other_normal_paths:
                other_normal_paths = [ref_path]
            specs.append({
                "subject_folder": subj_dir.name,
                "person_id": person_id,
                "session_num": sess_num,
                "ref_path": str(ref_path),
                "apnea_path": str(apnea_path),
                "normal_paths": [str(p) for p in other_normal_paths],
            })
    return specs

#---------------------------------------------------
# Dataset 클래스 & 모델
#---------------------------------------------------
@dataclass
class TrainSample:
    x: np.ndarray # 20x5 윈도우
    y: float      # 0 또는 1
    group_id: str
    meta: Dict


class WindowDataset(Dataset):
    def __init__(self, samples: List[TrainSample], augment: bool = False):
        self.samples = samples
        self.augment = augment

    def __len__(self):
        return len(self.samples)

    def _augment(self, x: np.ndarray) -> np.ndarray:
        out = x.copy()
        # feature-wise mild scale
        if random.random() < 0.5:
            scale = np.ones((1, out.shape[1]), dtype=np.float32)
            scale[:, :4] = np.random.uniform(0.95, 1.05, size=(1, 4))
            out = out * scale
        # gaussian noise
        if random.random() < 0.7:
            noise = np.random.normal(0.0, 0.03, size=out.shape).astype(np.float32)
            out = out + noise
        # random feature dropout only for unstable non-QI features
        if random.random() < 0.2:
            feat_idx = random.choice([0, 1, 2, 3])
            out[:, feat_idx] = 0.0
        return out

    def __getitem__(self, idx):
        s = self.samples[idx]
        x = self._augment(s.x) if self.augment else s.x
        return torch.from_numpy(x), torch.tensor(s.y, dtype=torch.float32), s.meta

class CausalTransformerBinary(nn.Module):
    def __init__(self, input_dim: int = 5, d_model: int = 64, nhead: int = 4, num_layers: int = 2, dropout: float = 0.2, context_len: int = 20):
        super().__init__()
        self.input_proj = nn.Linear(input_dim, d_model) # Linear 5 -> 64
        self.pos_emb = nn.Embedding(context_len, d_model) # 각 시점에 위치 정보 더하기
        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=d_model * 4,
            dropout=dropout,
            batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=num_layers)
        causal = torch.triu(torch.full((context_len, context_len), float("-inf")), diagonal=1)
        self.register_buffer("causal_mask", causal)
        self.head = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        n = x.shape[1]
        pos = torch.arange(n, device=x.device)
        h = self.input_proj(x) + self.pos_emb(pos)
        h = self.encoder(h, mask=self.causal_mask)
        h_last = h[:, -1, :]
        return self.head(h_last).squeeze(-1)

#---------------------------------------------------
# 학습 샘플 구성 (핵심 로직)
#---------------------------------------------------
def build_train_samples(data_root: str, context_len: int, step: int, fs: float = FS) -> List[TrainSample]:
    specs = scan_subject_sessions(data_root)
    samples: List[TrainSample] = []

    for spec in specs:
        ref_seq = file_to_beat_sequence(spec["ref_path"], fs=fs)
        if len(ref_seq) < context_len + 5:
            continue
        mu, sd = compute_baseline_stats(ref_seq)
        ref_norm = normalize_seq(ref_seq, mu, sd)
        boundary = len(ref_norm)

        # normal continuations
        for normal_path in spec["normal_paths"]:
            q = file_to_beat_sequence(normal_path, fs=fs)
            if len(q) < 5:
                continue
            qn = normalize_seq(q, mu, sd)
            stream = np.concatenate([ref_norm, qn], axis=0)
            for t in range(max(context_len, boundary), len(stream) + 1, step):
                x = stream[t - context_len:t]
                samples.append(TrainSample(
                    x=x.astype(np.float32),
                    y=0.0,
                    group_id=spec["person_id"],
                    meta={
                        "subject_folder": spec["subject_folder"],
                        "session_num": spec["session_num"],
                        "stream_type": "normal_continuation",
                        "ref_path": spec["ref_path"],
                        "query_path": normal_path,
                        "t_end": t,
                        "boundary": boundary,
                    }
                ))

        # apnea continuations
        qa = file_to_beat_sequence(spec["apnea_path"], fs=fs)
        if len(qa) >= 5:
            qan = normalize_seq(qa, mu, sd)
            stream = np.concatenate([ref_norm, qan], axis=0)
            for t in range(max(context_len, boundary), len(stream) + 1, step):
                x = stream[t - context_len:t]
                samples.append(TrainSample(
                    x=x.astype(np.float32),
                    y=1.0,
                    group_id=spec["person_id"],
                    meta={
                        "subject_folder": spec["subject_folder"],
                        "session_num": spec["session_num"],
                        "stream_type": "apnea_continuation",
                        "ref_path": spec["ref_path"],
                        "query_path": spec["apnea_path"],
                        "t_end": t,
                        "boundary": boundary,
                    }
                ))

    return samples

#---------------------------------------------------
# 학습 루프
#---------------------------------------------------
def collate_fn(batch):
    xs = torch.stack([b[0] for b in batch], dim=0)
    ys = torch.stack([b[1] for b in batch], dim=0)
    metas = [b[2] for b in batch]
    return xs, ys, metas

# 0.1~0.9 사이 81개 threshold를 그리드로 돌려서 F1을 최대화하는 threshold 선택
def tune_threshold(y_true: np.ndarray, y_prob: np.ndarray) -> Tuple[float, float]:
    best_thr, best_f1 = 0.5, -1.0
    for thr in np.linspace(0.1, 0.9, 81):
        pred = (y_prob >= thr).astype(int)
        f1 = f1_score(y_true, pred, zero_division=0)
        if f1 > best_f1:
            best_f1 = f1
            best_thr = float(thr)
    return best_thr, best_f1

# 검증 루프
def evaluate(model, loader, device, threshold: Optional[float] = None):
    model.eval()
    ys, probs = [], []
    with torch.no_grad():
        for x, y, _ in loader:
            x = x.to(device)
            logit = model(x)
            prob = torch.sigmoid(logit).cpu().numpy()
            probs.append(prob)
            ys.append(y.numpy())
    if not ys:
        return None
    y_true = np.concatenate(ys).astype(int)
    y_prob = np.concatenate(probs)
    auc = roc_auc_score(y_true, y_prob) if len(np.unique(y_true)) >= 2 else np.nan
    if threshold is None:
        threshold, _ = tune_threshold(y_true, y_prob)
    y_pred = (y_prob >= threshold).astype(int)
    metrics = {
        "threshold": float(threshold),
        "auc": float(auc) if np.isfinite(auc) else float("nan"),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
    }
    return metrics, y_true, y_prob

# 한 fold의 전체 학습
def train_one_fold(train_samples: List[TrainSample], val_samples: List[TrainSample], args, fold_idx: int, device: torch.device):
    train_ds = WindowDataset(train_samples, augment=True)
    val_ds = WindowDataset(val_samples, augment=False)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=0, collate_fn=collate_fn)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=0, collate_fn=collate_fn)

    pos = sum(s.y for s in train_samples)   # train 샘플 중 y=1 (apnea)의 개수
    neg = len(train_samples) - pos          # y=0 (normal)의 개수
    # 예: neg=3000, pos=1000 → pos_weight = 3.0
    pos_weight = torch.tensor([(neg / max(pos, 1.0))], dtype=torch.float32, device=device)

    model = CausalTransformerBinary(
        input_dim=len(BEAT_FEATURES),
        d_model=args.d_model,
        nhead=args.nhead,
        num_layers=args.num_layers,
        dropout=args.dropout,
        context_len=args.context_len,
    ).to(device)

    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, args.epochs))

    best = {"f1": -1.0}
    patience_count = 0
    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        for x, y, _ in train_loader:
            x = x.to(device)
            y = y.to(device)
            optimizer.zero_grad()
            logit = model(x)
            loss = criterion(logit, y)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            total_loss += float(loss.item()) * x.size(0)
        scheduler.step()

        eval_out = evaluate(model, val_loader, device, threshold=None)
        if eval_out is None:
            continue
        metrics, _, _ = eval_out
        train_loss = total_loss / max(len(train_ds), 1)
        print(f"[fold {fold_idx}] epoch={epoch:03d} loss={train_loss:.4f} auc={metrics['auc']:.4f} f1={metrics['f1']:.4f} thr={metrics['threshold']:.3f}")

        if metrics["f1"] > best["f1"]:
            best = {
                "epoch": epoch,
                **metrics,
                "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
            }
            patience_count = 0
        else:
            patience_count += 1
            if patience_count >= args.patience:
                break

    return best


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_root", type=str, required=True)
    parser.add_argument("--outdir", type=str, default="outputs_c_stream_change")
    parser.add_argument("--context_len", type=int, default=20)
    parser.add_argument("--step", type=int, default=1)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--d_model", type=int, default=64)
    parser.add_argument("--nhead", type=int, default=4)
    parser.add_argument("--num_layers", type=int, default=2)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--n_splits", type=int, default=5)
    parser.add_argument("--seed", type=int, default=RANDOM_STATE)
    args = parser.parse_args()

    ensure_dir(args.outdir)
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    samples = build_train_samples(args.data_root, context_len=args.context_len, step=args.step, fs=FS)
    if not samples:
        raise RuntimeError("No training samples were built. Check data_root and CSV structure.")

    groups = np.array([s.group_id for s in samples])
    y = np.array([int(s.y) for s in samples])
    X_idx = np.arange(len(samples))

    unique_groups = np.unique(groups)
    n_splits = min(args.n_splits, len(unique_groups))
    if n_splits < 2:
        raise RuntimeError("Need at least 2 unique person groups for GroupKFold.")

    gkf = GroupKFold(n_splits=n_splits)
    fold_results = []
    best_overall = None

    for fold_idx, (tr_idx, va_idx) in enumerate(gkf.split(X_idx, y, groups), start=1):
        train_samples = [samples[i] for i in tr_idx]
        val_samples = [samples[i] for i in va_idx]
        best = train_one_fold(train_samples, val_samples, args, fold_idx, device)
        fold_results.append({k: v for k, v in best.items() if k != "state_dict"})
        if best_overall is None or best["f1"] > best_overall["f1"]:
            best_overall = best

    with open(os.path.join(args.outdir, "cv_results.json"), "w", encoding="utf-8") as f:
        json.dump(fold_results, f, ensure_ascii=False, indent=2)

    ckpt = {
        "model_state": best_overall["state_dict"],
        "config": {
            "context_len": args.context_len,
            "d_model": args.d_model,
            "nhead": args.nhead,
            "num_layers": args.num_layers,
            "dropout": args.dropout,
            "features": BEAT_FEATURES,
            "fs": FS,
            "threshold": best_overall["threshold"],
            "method": "C_stream_synthetic_ref90",
            "note": "Trained on synthetic streams: ref baseN + query(base continuation/apnea)",
        },
    }
    torch.save(ckpt, os.path.join(args.outdir, "best_c_stream_change_model.pt"))

    summary = {
        "num_samples": len(samples),
        "num_groups": int(len(unique_groups)),
        "best_overall": {k: v for k, v in best_overall.items() if k != "state_dict"},
    }
    with open(os.path.join(args.outdir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print("Saved:", os.path.join(args.outdir, "best_c_stream_change_model.pt"))
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()