#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Realtime-style C안 test code

수정 포인트
- 앞 90초 calibration으로 ref_mu/ref_sd 계산
- 이후 query 구간은 실시간 sample/packet처럼 순차 처리
- 새 beat가 생길 때마다 최근 context_len=20 beat로 모델 추론
- 긴 결측/저품질 window도 skip하지 않음
- train과 동일하게 NaN/inf는 normalize 후 0으로 처리되어 모델에 들어감

v2.0 청크 단위 평가 + test_root 자동 수집 + cali 우선 calibration

[입력 수집] --test_root
- test_root 아래 모든 폴더(raw/ 제외)를 돌면서 '*ppg_green*.csv' 를 찾는다.
  * 같은 폴더(같은 prefix)에 '*ppg_green_part1.csv' 가 있으면 -> part1 만 test (part2 이상은 무시)
  * part 파일 없이 '*ppg_green.csv' 만 있으면 -> 그 파일을 test
  * part2 등만 있고 part1/원본이 없으면 -> 건너뜀(경고)
- test 파일이 들어있는 폴더 이름(예: 0709_phr_s)과 똑같은 폴더를 --gt_root
  (예: watch7_pyppgdb_algorithm) 아래에서 찾아 그 안의 cali/base/apnea 조각을 GT로 사용
- 조각은 timestamp + raw value exact match로 test 파일 안에 정렬되므로,
  test 파일과 겹치는 시간대의 조각만 자동으로 GT가 된다 (part1에 없는 조각은 자동 제외)
- --input_csv 로 파일을 직접 줄 수도 있다 (기존 방식)

[calibration] --calib_mode auto (기본), 파일당 1개
- GT 폴더에 cali*.csv 가 있고 test 파일 안에서 정렬되면 -> cali 구간으로 calibration
- cali 가 없거나 정렬 실패 -> 시간상 첫 번째 base 구간으로 calibration
- base 도 없으면 -> 파일 앞 --ref_seconds 초
- calibration 이 끝난 시점부터 파일 끝까지 하나의 스트림으로 추론/평가
- --calib_max_seconds 를 주면 선택된 구간의 앞 N초만 사용

[평가] 청크(window) 단위 (beat 단위 평가 대신)
- 청크 길이 chunk_sec(기본 12초), slide step chunk_step_sec(기본 6초), calibration 끝부터 생성
- 진짜 apnea = [apnea start + apnea_grace_sec(기본 15초), apnea end]
  (start ~ start+15초에 걸친 청크는 평가 제외)
- 평가 구간 = base 구간 + 진짜 apnea 구간 + 각 apnea 종료 후 post_apnea_sec(기본 6초, 정답 0)
  청크의 모든 sample이 평가 구간 안에 있을 때만 채점
- 정답: 청크 안 진짜 apnea sample 비율 >= 50% -> 1, 아니면 0
- 예측: 청크 안 beat(SP 시각 기준) pred_label 과반수 투표 (apnea 비율 >= 50% -> 1)
- 지표: 청크 단위 TP/TN/FP/FN, accuracy, precision, recall, specificity, F1, balanced accuracy
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import os
import re
from collections import deque
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.signal import butter, filtfilt, find_peaks

import torch
import torch.nn as nn

import matplotlib.pyplot as plt
import matplotlib

# 한글 폰트 설정 (Windows)
plt.rcParams['font.family'] = 'Malgun Gothic'
plt.rcParams['axes.unicode_minus'] = False

FS = 25.0
SHORT_GAP_THRESH = 3
BEAT_FEATURES = ["FO_SP_s", "Downstroke_vel", "HR_bpm", "RR_s", "QI"]

# calibration(offline)과 query(realtime)에 동일하게 적용하는 RR sanity check 기준
REF_QUERY_MIN_RR_SEC = 0.30
REF_QUERY_MAX_RR_SEC = 2.00


# ============================================================
# 기본 유틸
# ============================================================

def ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)


def butter_bandpass(low: float, high: float, fs: float, order: int = 3):
    nyq = 0.5 * fs
    low_n = max(1e-6, low / nyq)
    high_n = min(0.999, high / nyq)
    return butter(order, [low_n, high_n], btype="band")


def bandpass_filter(x: np.ndarray, fs: float, low: float = 0.5, high: float = 8.0, order: int = 3) -> np.ndarray:
    b, a = butter_bandpass(low, high, fs, order)

    if len(x) < 30:
        return x.astype(float)

    return filtfilt(b, a, x)


def robust_minmax(x: np.ndarray, p_low: float = 1.0, p_high: float = 99.0) -> np.ndarray:
    x = np.asarray(x, dtype=float)

    lo = np.nanpercentile(x, p_low)
    hi = np.nanpercentile(x, p_high)

    if not np.isfinite(lo) or not np.isfinite(hi) or abs(hi - lo) < 1e-12:
        return np.zeros_like(x, dtype=float)

    y = (x - lo) / (hi - lo)
    return np.clip(y, 0.0, 1.0)


def zero_crossings(x: np.ndarray) -> np.ndarray:
    s = np.sign(x)
    return np.where(np.diff(s) != 0)[0]


def adaptive_prominence(y: np.ndarray, base_prom: float = 0.03) -> float:
    q1, q3 = np.nanquantile(y, [0.25, 0.75])
    iqr = max(1e-6, float(q3 - q1))
    return base_prom * iqr


def detect_sp(ppg_norm: np.ndarray, fs: float, min_rr_sec: float = 0.45, base_prom: float = 0.03) -> np.ndarray:
    min_distance = int(min_rr_sec * fs)
    prom = adaptive_prominence(ppg_norm, base_prom)
    peaks, _ = find_peaks(ppg_norm, distance=max(1, min_distance), prominence=prom)
    return peaks.astype(int)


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


@dataclass
class Fiducials:
    FO: Optional[int]
    SP: Optional[int]
    DN: Optional[int]
    DP: Optional[int]


def find_onset_before_peak(ppg_norm, ppg_diff, i_peak, fs, search_sec=0.6):
    i0 = int(max(0, i_peak - search_sec * fs))
    seg = ppg_diff[i0:i_peak + 1]
    zc = zero_crossings(seg)

    cand = [
        i0 + k
        for k in zc
        if k < len(seg) - 1 and seg[k] < 0 <= seg[k + 1]
    ]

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
    points = [
        (n, v)
        for n, v in [("FO", fid.FO), ("SP", fid.SP), ("DN", fid.DN), ("DP", fid.DP)]
        if v is not None
    ]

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

def _is_local_minimum(ppg, idx, window_samples=3):
    if idx is None:
        return False

    start = max(0, idx - window_samples)
    end = min(len(ppg), idx + window_samples + 1)

    return ppg[idx] <= np.min(ppg[start:end]) * 1.05


def quality_index(fid: Fiducials, feats: Dict, ppg_norm: np.ndarray, fs: float) -> float:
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
    return max(0.0, float(score))


# ============================================================
# calibration 90초용 offline beat feature 추출
# ============================================================

def process_raw_to_beat_table_offline(
    raw: np.ndarray,
    fs: float = FS,
    min_rr_sec: float = REF_QUERY_MIN_RR_SEC,
    max_rr_sec: float = REF_QUERY_MAX_RR_SEC,
) -> pd.DataFrame:
    raw = np.asarray(raw, dtype=float)
    raw = raw[np.isfinite(raw)]

    if len(raw) < int(fs * 5):
        return pd.DataFrame()

    ppg = bandpass_filter(raw, fs=fs, low=0.5, high=8.0)
    ppg_norm = robust_minmax(ppg)
    diff = np.gradient(ppg_norm) * fs

    sp_idx = detect_sp(ppg_norm, fs, min_rr_sec=0.45, base_prom=0.03)
    sp_idx = refine_sp_indices(ppg_norm, sp_idx, fs, window_sec=0.08)

    if len(sp_idx) < 5:
        return pd.DataFrame()

    rows = []
    prev_sp = None
    beat_idx = 0

    for sp in sp_idx:
        fo = find_onset_before_peak(ppg_norm, diff, sp, fs)
        dn = find_notch_after_peak(ppg_norm, sp, fs)
        fid = clean_fiducials(Fiducials(FO=fo, SP=sp, DN=dn, DP=None), fs)

        def tdiff(a, b):
            return max(0.0, (b - a) / fs) if (a is not None and b is not None) else np.nan

        fo_sp_s = tdiff(fid.FO, fid.SP)

        amp_sp = (
            float(ppg_norm[fid.SP] - ppg_norm[fid.FO])
            if (fid.FO is not None and fid.SP is not None)
            else np.nan
        )

        dn_v = (
            float(np.nanmin(diff[fid.SP: fid.DN + 1]))
            if (fid.SP is not None and fid.DN is not None and fid.DN > fid.SP)
            else np.nan
        )

        qi = quality_index(
            fid,
            {
                "FO_SP_time_s": fo_sp_s,
                "Amp_SP": amp_sp,
                "Downstroke_vel": dn_v,
            },
            ppg_norm,
            fs,
        )

        rr_s = np.nan if prev_sp is None else (fid.SP - prev_sp) / fs

        # RR sanity check: RealtimeBeatExtractor._extract_new_beats()와 동일한 기준.
        # calibration이 이 체크를 안 거치면 ref_mu/ref_sd가 query와 다른 기준으로
        # 계산되어 normalize 단계에서부터 어긋난다.
        if prev_sp is not None:
            if not np.isfinite(rr_s):
                rr_s = np.nan
            elif rr_s < min_rr_sec:
                # spurious peak로 간주 -> 이 beat 자체를 버림 (prev_sp도 갱신하지 않음)
                continue
            elif rr_s > max_rr_sec:
                # missed beat로 간주 -> RR/HR만 무효화, beat 자체(모양 feature)는 유지
                rr_s = np.nan

        hr_bpm = 60.0 / rr_s if (np.isfinite(rr_s) and rr_s > 0) else np.nan
        prev_sp = fid.SP

        rows.append({
            "FO_SP_s": fo_sp_s,
            "Downstroke_vel": dn_v,
            "HR_bpm": hr_bpm,
            "RR_s": rr_s,
            "QI": qi,
            "sp_sample": int(fid.SP),
            "beat_idx": beat_idx,
        })
        beat_idx += 1

    return pd.DataFrame(rows)


# ============================================================
# train과 비슷한 짧은 결측 보간
# ============================================================

def impute_column_short(col: np.ndarray, thresh: int = SHORT_GAP_THRESH) -> np.ndarray:
    """
    train 코드와 동일한 방향:
    - 1~3 beat 결측: 앞/뒤 값 기반 선형 보간
    - 4 beat 이상 결측: NaN 유지
    """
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


def beat_table_to_seq_for_ref(beat_df: pd.DataFrame) -> np.ndarray:
    if beat_df.empty or len(beat_df) < 5:
        return np.empty((0, len(BEAT_FEATURES)), dtype=np.float32)

    df = beat_df.copy()

    for col in BEAT_FEATURES:
        df[col] = impute_column_short(df[col].to_numpy(float), SHORT_GAP_THRESH)

    return df[BEAT_FEATURES].to_numpy(dtype=np.float32)


def compute_baseline_stats(base_seq: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    mu = np.nanmean(base_seq, axis=0)
    sd = np.nanstd(base_seq, axis=0)
    sd = np.where(sd > 1e-6, sd, 1.0)
    return mu, sd


def normalize_feature_vector(feat_vec: np.ndarray, mu: np.ndarray, sd: np.ndarray) -> np.ndarray:
    """
    train 코드의 normalize_seq와 동일한 핵심:
    - z-score
    - NaN/inf/-inf는 0으로 치환
    """
    out = (feat_vec - mu) / sd
    return np.where(np.isfinite(out), out, 0.0).astype(np.float32)


class CausalFeatureImputer:
    """
    실시간용 짧은 결측 처리.

    주의:
    - 진짜 실시간에서는 미래값을 모르기 때문에 train의 선형보간을 즉시 재현하기 어려움.
    - 여기서는 1~3 beat 결측은 직전 정상값 forward fill.
    - 4 beat 이상 결측은 NaN 유지.
    - 이후 normalize_feature_vector에서 NaN은 0으로 들어감.
    """

    def __init__(self, feature_cols: List[str], max_gap: int = 3):
        self.feature_cols = feature_cols
        self.max_gap = max_gap
        self.last_valid = {c: np.nan for c in feature_cols}
        self.gap_count = {c: 0 for c in feature_cols}

    def transform_one(self, feat: Dict) -> Dict:
        out = dict(feat)

        for c in self.feature_cols:
            v = out.get(c, np.nan)

            if np.isfinite(v):
                self.last_valid[c] = float(v)
                self.gap_count[c] = 0
            else:
                self.gap_count[c] += 1

                if np.isfinite(self.last_valid[c]) and self.gap_count[c] <= self.max_gap:
                    out[c] = self.last_valid[c]
                else:
                    out[c] = np.nan

        return out


# ============================================================
# 모델
# ============================================================

class CausalTransformerBinary(nn.Module):
    def __init__(
        self,
        input_dim: int,
        d_model: int,
        nhead: int,
        num_layers: int,
        dropout: float,
        context_len: int,
    ):
        super().__init__()

        self.input_proj = nn.Linear(input_dim, d_model)
        self.pos_emb = nn.Embedding(context_len, d_model)

        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=d_model * 4,
            dropout=dropout,
            batch_first=True,
        )

        self.encoder = nn.TransformerEncoder(layer, num_layers=num_layers)

        causal = torch.triu(
            torch.full((context_len, context_len), float("-inf")),
            diagonal=1,
        )
        self.register_buffer("causal_mask", causal)

        self.head = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, 1),
        )

    def forward(self, x):
        n = x.shape[1]
        pos = torch.arange(n, device=x.device)

        h = self.input_proj(x) + self.pos_emb(pos)
        h = self.encoder(h, mask=self.causal_mask)

        return self.head(h[:, -1, :]).squeeze(-1)


# ============================================================
# smoothing + hysteresis
# ============================================================

class RealtimeSmoother:
    def __init__(self, win: int = 5):
        self.win = max(1, int(win))
        self.q = deque(maxlen=self.win)

    def update(self, p: float) -> float:
        self.q.append(float(p))
        return float(np.mean(self.q))


class RealtimeHysteresis:
    def __init__(self, hi: float, lo: float, min_run: int):
        self.hi = float(hi)
        self.lo = float(lo)
        self.min_run = int(min_run)

        self.state = 0
        self.hi_count = 0
        self.lo_count = 0

    def update(self, p_smooth: float) -> int:
        if self.state == 0:
            if p_smooth >= self.hi:
                self.hi_count += 1
            else:
                self.hi_count = 0

            if self.hi_count >= self.min_run:
                self.state = 1
                self.hi_count = 0
                self.lo_count = 0

        else:
            if p_smooth <= self.lo:
                self.lo_count += 1
            else:
                self.lo_count = 0

            if self.lo_count >= self.min_run:
                self.state = 0
                self.hi_count = 0
                self.lo_count = 0

        return int(self.state)


# ============================================================
# 실시간 beat extractor
# ============================================================

class RealtimeBeatExtractor:
    """
    CSV를 실시간 sample stream처럼 처리하기 위한 beat extractor.

    - 최근 rolling_seconds raw buffer 유지
    - buffer에 bandpass + robust minmax 적용
    - SP peak detection
    - 이미 처리한 SP는 제외
    - safe_margin_seconds 만큼 최근 구간은 peak 확정 보류
    """

    def __init__(
            self,
            fs: float = FS,
            rolling_seconds: float = 20.0,
            safe_margin_seconds: float = 1.0,
            min_rr_sec: float = 0.45,
            max_rr_sec: float = 1.5,
    ):
        self.fs = fs
        self.rolling_n = int(rolling_seconds * fs)
        self.safe_margin_n = int(safe_margin_seconds * fs)

        self.min_rr_sec = float(min_rr_sec)
        self.max_rr_sec = float(max_rr_sec)

        self.raw_buffer = deque(maxlen=self.rolling_n)
        self.global_sample_idx = -1
        self.buffer_start_global_idx = 0

        self.last_processed_sp_global: Optional[int] = None
        self.prev_sp_global: Optional[int] = None
        self.beat_idx = 0

    def feed_sample(self, value: float) -> List[Dict]:
        self.global_sample_idx += 1
        self.raw_buffer.append(float(value))
        self.buffer_start_global_idx = self.global_sample_idx - len(self.raw_buffer) + 1

        return self._extract_new_beats()

    def feed_packet(self, values: np.ndarray) -> List[Dict]:
        new_beats = []

        for v in values:
            new_beats.extend(self.feed_sample(float(v)))

        return new_beats

    def _extract_new_beats(self) -> List[Dict]:
        if len(self.raw_buffer) < int(self.fs * 5):
            return []

        raw = np.asarray(self.raw_buffer, dtype=float)

        if not np.all(np.isfinite(raw)):
            raw = raw[np.isfinite(raw)]

        if len(raw) < int(self.fs * 5):
            return []

        ppg = bandpass_filter(raw, fs=self.fs, low=0.5, high=8.0)
        ppg_norm = robust_minmax(ppg)
        diff = np.gradient(ppg_norm) * self.fs

        sp_local = detect_sp(ppg_norm, self.fs, min_rr_sec=0.45, base_prom=0.03)
        sp_local = refine_sp_indices(ppg_norm, sp_local, self.fs, window_sec=0.08)

        if len(sp_local) == 0:
            return []

        new_rows = []
        latest_allowed_local = len(raw) - 1 - self.safe_margin_n

        for sp in sp_local:
            if sp > latest_allowed_local:
                continue

            sp_global = self.buffer_start_global_idx + int(sp)

            if self.last_processed_sp_global is not None and sp_global <= self.last_processed_sp_global:
                continue

            fo = find_onset_before_peak(ppg_norm, diff, int(sp), self.fs)
            dn = find_notch_after_peak(ppg_norm, int(sp), self.fs)
            fid = clean_fiducials(Fiducials(FO=fo, SP=int(sp), DN=dn, DP=None), self.fs)

            def tdiff(a, b):
                return max(0.0, (b - a) / self.fs) if (a is not None and b is not None) else np.nan

            fo_sp_s = tdiff(fid.FO, fid.SP)

            amp_sp = (
                float(ppg_norm[fid.SP] - ppg_norm[fid.FO])
                if (fid.FO is not None and fid.SP is not None)
                else np.nan
            )

            dn_v = (
                float(np.nanmin(diff[fid.SP: fid.DN + 1]))
                if (fid.SP is not None and fid.DN is not None and fid.DN > fid.SP)
                else np.nan
            )

            qi = quality_index(
                fid,
                {
                    "FO_SP_time_s": fo_sp_s,
                    "Amp_SP": amp_sp,
                    "Downstroke_vel": dn_v,
                },
                ppg_norm,
                self.fs,
            )

            rr_s = (
                np.nan
                if self.prev_sp_global is None
                else (sp_global - self.prev_sp_global) / self.fs
            )

            # ✅ RR sanity check: 너무 가까운 가짜 peak / 너무 먼 peak 제거
            if self.prev_sp_global is not None:
                if not np.isfinite(rr_s):
                    rr_s = np.nan

                elif rr_s < self.min_rr_sec:
                    continue

                elif rr_s > self.max_rr_sec:
                    rr_s = np.nan

            hr_bpm = 60.0 / rr_s if (np.isfinite(rr_s) and rr_s > 0) else np.nan

            row = {
                "FO_SP_s": fo_sp_s,
                "Downstroke_vel": dn_v,
                "HR_bpm": hr_bpm,
                "RR_s": rr_s,
                "QI": qi,
                "sp_sample": int(sp_global),
                "beat_idx": self.beat_idx,
            }

            self.beat_idx += 1
            self.prev_sp_global = sp_global
            self.last_processed_sp_global = sp_global

            new_rows.append(row)

        return new_rows


# ============================================================
# 실시간 detector
# ============================================================

class RealtimeApneaDetector:
    def __init__(
        self,
        model: nn.Module,
        context_len: int,
        ref_mu: np.ndarray,
        ref_sd: np.ndarray,
        threshold_from_train: float,
        hi: Optional[float] = None,
        lo: Optional[float] = None,
        smooth_win: int = 5,
        min_run: int = 3,
        device: str = "cpu",
    ):
        self.model = model.to(device)
        self.model.eval()

        self.context_len = int(context_len)
        self.ref_mu = ref_mu.astype(np.float32)
        self.ref_sd = ref_sd.astype(np.float32)

        self.threshold_from_train = float(threshold_from_train)
        self.hi = float(hi) if hi is not None else max(0.55, self.threshold_from_train)
        self.lo = float(lo) if lo is not None else min(0.45, self.threshold_from_train - 0.1)

        self.smoother = RealtimeSmoother(win=smooth_win)
        self.hysteresis = RealtimeHysteresis(hi=self.hi, lo=self.lo, min_run=min_run)

        self.imputer = CausalFeatureImputer(BEAT_FEATURES, max_gap=SHORT_GAP_THRESH)

        self.beat_window = deque(maxlen=self.context_len)
        self.raw_feature_window = deque(maxlen=self.context_len)

        self.device = device

    def prefill_with_ref(self, ref_seq: np.ndarray):
        """
        ref 마지막 (context_len - 1) beat를 정규화 후 beat_window에 push.
        첫 query beat가 들어오면 [ref 19개 + 새 beat 1개] = 20개로 즉시 추론 가능.
        ref_seq는 정규화 전 raw feature (N, 5).
        """
        if len(ref_seq) == 0:
            return

        take = min(self.context_len - 1, len(ref_seq))
        tail = ref_seq[-take:]

        for raw_vec in tail:
            norm_vec = normalize_feature_vector(
                raw_vec.astype(np.float32),
                self.ref_mu,
                self.ref_sd,
            )
            self.beat_window.append(norm_vec)

    def update_with_beat(self, beat_feat: Dict) -> Optional[Dict]:
        """
        train과 동일한 방향으로:
        - 짧은 결측은 causal ffill
        - 긴 결측은 NaN 유지
        - normalize_feature_vector에서 NaN/inf는 0으로 치환
        - low_quality_skip 없이 무조건 추론 진행
        """
        imputed_feat = self.imputer.transform_one(beat_feat)

        raw_vec = np.array([imputed_feat[c] for c in BEAT_FEATURES], dtype=np.float32)

        norm_vec = normalize_feature_vector(raw_vec, self.ref_mu, self.ref_sd)

        self.raw_feature_window.append(imputed_feat)
        self.beat_window.append(norm_vec)

        time_sec = float(beat_feat["sp_sample"]) / FS

        if len(self.beat_window) < self.context_len:
            return {
                "time_sec": time_sec,
                "p_apnea": np.nan,
                "p_apnea_smooth": np.nan,
                "pred_label": None,
                "status": "warming_up",
            }

        x = np.stack(list(self.beat_window), axis=0).astype(np.float32)
        x_t = torch.from_numpy(x[None, :, :]).to(self.device)

        with torch.no_grad():
            logit = self.model(x_t)
            p = torch.sigmoid(logit).cpu().numpy()[0].item()

        p_smooth = self.smoother.update(float(p))
        label = self.hysteresis.update(p_smooth)

        return {
            "time_sec": time_sec,
            "p_apnea": float(p),
            "p_apnea_smooth": float(p_smooth),
            "pred_label": int(label),
            "status": "ok",
        }


# ============================================================
# segment / plot
# ============================================================

def segments_from_labels(times_sec: np.ndarray, labels: np.ndarray) -> List[Dict]:
    valid = np.isfinite(times_sec) & np.isfinite(labels)
    times_sec = times_sec[valid]
    labels = labels[valid].astype(int)

    segments = []

    if len(labels) == 0:
        return segments

    start = 0
    curr = labels[0]

    for i in range(1, len(labels)):
        if labels[i] != curr:
            segments.append({
                "label": int(curr),
                "start_sec": float(times_sec[start]),
                "end_sec": float(times_sec[i - 1]),
            })
            start = i
            curr = labels[i]

    segments.append({
        "label": int(curr),
        "start_sec": float(times_sec[start]),
        "end_sec": float(times_sec[-1]),
    })

    return segments


def plot_realtime_result(
    raw: np.ndarray,
    pred_df: pd.DataFrame,
    seg_df: pd.DataFrame,
    summary: Dict,
    out_png: str,
    ref_seconds: float,
):
    t = np.arange(len(raw)) / FS

    fig = plt.figure(figsize=(16, 9))

    ax1 = plt.subplot(2, 1, 1)
    ax1.plot(t, raw, linewidth=1.0)
    ax1.axvspan(0, ref_seconds, alpha=0.15, color="green", label="Calibration reference")

    for _, row in seg_df.iterrows():
        s = float(row["start_sec"])
        e = float(row["end_sec"])
        lab = int(row["label"])

        if lab == 1:
            ax1.axvspan(s, e, alpha=0.25, color="red", label="Predicted apnea")
        else:
            ax1.axvspan(s, e, alpha=0.08, color="blue", label="Predicted normal")

    onset_sec = summary.get("apnea_onset_sec", None)

    if onset_sec is not None:
        ax1.axvline(
            float(onset_sec),
            color="red",
            linestyle="--",
            linewidth=2,
            label=f"Detected onset: {onset_sec:.1f}s",
        )

    ax1.set_title("Realtime-style apnea detection on raw PPG")
    ax1.set_xlabel("Time (s)")
    ax1.set_ylabel("PPG value")

    handles, labels = ax1.get_legend_handles_labels()
    uniq = {}

    for h, l in zip(handles, labels):
        if l not in uniq:
            uniq[l] = h

    ax1.legend(uniq.values(), uniq.keys(), loc="upper right")

    ax2 = plt.subplot(2, 1, 2)

    ok_df = pred_df[pred_df["status"] == "ok"].copy()

    if len(ok_df):
        ax2.plot(ok_df["time_sec"], ok_df["p_apnea"], linewidth=1.0, alpha=0.5, label="p_apnea")
        ax2.plot(ok_df["time_sec"], ok_df["p_apnea_smooth"], linewidth=2.0, label="p_apnea_smooth")

    ax2.axhline(float(summary["hi"]), color="red", linestyle="--", linewidth=1.5, label=f"hi={summary['hi']:.2f}")
    ax2.axhline(float(summary["lo"]), color="orange", linestyle="--", linewidth=1.5, label=f"lo={summary['lo']:.2f}")

    if onset_sec is not None:
        ax2.axvline(float(onset_sec), color="red", linestyle="--", linewidth=2)

    ax2.set_title("Realtime apnea probability")
    ax2.set_xlabel("Time (s)")
    ax2.set_ylabel("Probability")
    ax2.set_ylim(-0.05, 1.05)
    ax2.legend(loc="upper right")

    plt.tight_layout()
    plt.savefig(out_png, dpi=200, bbox_inches="tight")
    plt.close(fig)


# ============================================================
# Ground-truth 정렬 + 평가 (실제 숨참은 구간 vs 모델 예측 비교)
# ============================================================
#
# base{n}.csv / apnea{n}.csv 는 원본 스트림(=--input_csv)에서 잘라낸 조각이므로
# timestamp(초 단위 문자열)만으로는 25Hz 데이터 안에서 어디서 시작하는지 특정할 수
# 없다. 그래서 (1) timestamp로 후보 구간을 좁히고, (2) 그 구간 안에서 raw value
# 시퀀스를 그대로 비교(exact match)해서 정확한 sample offset을 찾는다.
# 이렇게 찾은 offset을 FS로 나누면 pipeline이 쓰는 것과 동일한 time_sec 기준의
# 실제(ground-truth) 무호흡 구간을 얻을 수 있다.

def load_timestamped_csv(path: str) -> Tuple[pd.Series, np.ndarray]:
    df = pd.read_csv(path, encoding="utf-8-sig")
    df.columns = [c.strip() for c in df.columns]

    if "timestamp" not in df.columns or "value" not in df.columns:
        raise ValueError(f"{path}: 'timestamp'/'value' 컬럼이 필요합니다.")

    ts = pd.to_datetime(df["timestamp"])
    val = df["value"].astype(float).to_numpy()
    return ts, val


def find_offset_in_stream(
    full_ts: pd.Series,
    full_val: np.ndarray,
    gt_ts: pd.Series,
    gt_val: np.ndarray,
    match_len: int = 30,
    search_pad_sec: float = 2.0,
) -> Optional[int]:
    """
    gt_val(잘라낸 조각)이 full_val(원본 스트림) 어디서 시작하는지 sample index를 찾는다.

    1) gt 조각의 첫 timestamp 근처(+-search_pad_sec)에 있는 index들을 후보로 좁힌다.
    2) 각 후보에서 앞쪽 match_len개 값이 gt_val 앞쪽과 정확히 일치하는지 확인한다.
    3) 실패하면 match_len을 줄여가며 재시도하고, 그래도 실패하면 None을 반환한다
       (해당 event가 이 input_csv 구간에 없는 경우 — 예: part1.csv에 apnea4/5가 없는 경우).
    """
    if len(gt_val) == 0:
        return None

    first_ts = gt_ts.iloc[0]
    pad = pd.Timedelta(seconds=search_pad_sec)
    mask = (full_ts >= first_ts - pad) & (full_ts <= first_ts + pad)
    cand_idx = np.where(mask.to_numpy())[0]

    if len(cand_idx) == 0:
        return None

    for k in (match_len, 15, 8, 5, 3):
        k = min(k, len(gt_val))
        if k <= 0:
            continue

        target = gt_val[:k]

        for c in cand_idx:
            if c + k > len(full_val):
                continue
            if np.allclose(full_val[c:c + k], target, atol=1e-6):
                return int(c)

    return None


@dataclass
class GTEvent:
    name: str
    t_start: float          # apnea 구간 시작 (sec, input_csv 기준)
    t_end: float            # apnea 구간 끝 (sec, input_csv 기준)
    base_t_start: Optional[float] = None   # 직전 base(정상호흡) 시작
    base_t_end: Optional[float] = None     # 직전 base(정상호흡) 끝


def _numeric_suffix(path: str) -> int:
    m = re.search(r"(\d+)", os.path.basename(path))
    return int(m.group(1)) if m else -1


@dataclass
class GTSegment:
    """beat 단위 평가에 쓰는 정답 구간 하나 (base -> 0, apnea -> 1)."""
    name: str               # 예: "base1", "apnea1"
    label: int              # base=0, apnea=1
    t_start: float          # sec, input_csv 기준
    t_end: float            # sec, input_csv 기준


def _align_gt_file(
    path: str,
    full_ts: pd.Series,
    full_val: np.ndarray,
    match_len: int,
    search_pad_sec: float,
) -> Optional[Tuple[float, float]]:
    gt_ts, gt_val = load_timestamped_csv(path)
    off = find_offset_in_stream(full_ts, full_val, gt_ts, gt_val, match_len, search_pad_sec)

    if off is None:
        return None

    return off / FS, (off + len(gt_val) - 1) / FS


CALI_FILE_RE = re.compile(r"^cali(?:b|bration)?\d*\.csv$", re.IGNORECASE)
GT_FILE_RE = re.compile(r"^(cali(?:b|bration)?\d*|base\d+|apnea\d+)\.csv$", re.IGNORECASE)


def _list_gt_files(gt_dir: str, kind: str) -> Dict[int, str]:
    """gt_dir 안의 base{n}.csv / apnea{n}.csv 를 {n: path} 로 (대소문자 무시)."""
    pat = re.compile(rf"^{kind}(\d+)\.csv$", re.IGNORECASE)
    out: Dict[int, str] = {}
    try:
        names = sorted(os.listdir(gt_dir))
    except OSError:
        return out
    for f in names:
        m = pat.match(f)
        if m:
            out[int(m.group(1))] = os.path.join(gt_dir, f)
    return out


def find_calibration_segment(
    input_csv: str,
    gt_dir: str,
    match_len: int = 30,
    search_pad_sec: float = 2.0,
) -> Optional[GTSegment]:
    """
    gt_dir 안의 cali*.csv 를 input_csv 안에서 정렬한다.
    여러 개면 input_csv 안에서 찾아지는 것 중 시간상 가장 앞의 것을 사용.
    없거나 하나도 정렬되지 않으면 None.
    """
    try:
        names = sorted(os.listdir(gt_dir))
    except OSError:
        return None

    cali_files = [os.path.join(gt_dir, f) for f in names if CALI_FILE_RE.match(f)]
    if not cali_files:
        return None

    full_ts, full_val = load_timestamped_csv(input_csv)
    found: List[GTSegment] = []

    for p in cali_files:
        name = os.path.splitext(os.path.basename(p))[0]
        aligned = _align_gt_file(p, full_ts, full_val, match_len, search_pad_sec)
        if aligned is None:
            print(f"[GT] '{name}' -> input_csv 안에서 찾지 못했습니다. 건너뜁니다.")
            continue
        print(f"[GT] '{name}' 정렬 완료: {aligned[0]:.1f}s ~ {aligned[1]:.1f}s "
              f"(duration {aligned[1] - aligned[0]:.1f}s)")
        found.append(GTSegment(name=name, label=-1, t_start=aligned[0], t_end=aligned[1]))

    return min(found, key=lambda s: s.t_start) if found else None


def build_ground_truth(
    input_csv: str,
    gt_dir: str,
    match_len: int = 30,
    search_pad_sec: float = 2.0,
) -> Tuple[List[GTSegment], List[GTEvent]]:
    """
    base{n}.csv / apnea{n}.csv 를 input_csv 안에서 각각 독립적으로 정렬한다.
    (cali 는 find_calibration_segment 에서 따로 처리 -> 평가 구간에는 들어가지 않음)

    반환:
    - segments: 청크 평가용 (base -> 0, apnea -> 1), 시간순 정렬
    - events  : event 단위 평가용 apnea 이벤트 (직전 base 시간 포함)
    """
    full_ts, full_val = load_timestamped_csv(input_csv)

    apnea_files = _list_gt_files(gt_dir, "apnea")
    base_files = _list_gt_files(gt_dir, "base")

    segments: List[GTSegment] = []
    events: List[GTEvent] = []
    base_times: Dict[int, Tuple[float, float]] = {}

    for idx in sorted(base_files):
        name = f"base{idx}" if idx >= 0 else os.path.basename(base_files[idx])
        aligned = _align_gt_file(base_files[idx], full_ts, full_val, match_len, search_pad_sec)

        if aligned is None:
            print(f"[GT] '{name}' -> input_csv 안에서 찾지 못했습니다 (다른 파트일 수 있음). 건너뜁니다.")
            continue

        base_times[idx] = aligned
        segments.append(GTSegment(name=name, label=0, t_start=aligned[0], t_end=aligned[1]))
        print(f"[GT] '{name}' 정렬 완료: {aligned[0]:.1f}s ~ {aligned[1]:.1f}s "
              f"(duration {aligned[1] - aligned[0]:.1f}s)")

    for idx in sorted(apnea_files):
        name = f"apnea{idx}" if idx >= 0 else os.path.basename(apnea_files[idx])
        aligned = _align_gt_file(apnea_files[idx], full_ts, full_val, match_len, search_pad_sec)

        if aligned is None:
            print(f"[GT] '{name}' -> input_csv 안에서 찾지 못했습니다 (다른 파트일 수 있음). 건너뜁니다.")
            continue

        t_start, t_end = aligned
        segments.append(GTSegment(name=name, label=1, t_start=t_start, t_end=t_end))

        b = base_times.get(idx)
        events.append(GTEvent(
            name=name, t_start=t_start, t_end=t_end,
            base_t_start=b[0] if b else None, base_t_end=b[1] if b else None,
        ))
        print(f"[GT] '{name}' 정렬 완료: {t_start:.1f}s ~ {t_end:.1f}s "
              f"(duration {t_end - t_start:.1f}s)")

    segments.sort(key=lambda s: s.t_start)

    # base/apnea 구간끼리 겹치면 경고 (겹치는 beat는 평가에서 제외됨)
    for a, b in zip(segments, segments[1:]):
        if b.t_start <= a.t_end:
            print(f"[GT][경고] '{a.name}'({a.t_start:.1f}~{a.t_end:.1f}s) 와 "
                  f"'{b.name}'({b.t_start:.1f}~{b.t_end:.1f}s) 구간이 겹칩니다. "
                  f"겹치는 beat는 평가에서 제외합니다.")

    return segments, events


def evaluate_event_level(
    gt_events: List[GTEvent],
    seg_df: pd.DataFrame,
    onset_tolerance_sec: float = 0.0,
) -> Tuple[List[Dict], Dict]:
    """
    event(=실제 무호흡 1회) 단위 평가:
    - 탐지 여부(detected)
    - onset delay: 예측이 실제 시작보다 얼마나 늦게(빠르게) 잡았는지
    - coverage: 실제 구간 중 몇 %가 apnea로 예측됐는지
    """
    pred_apnea = seg_df[seg_df["label"] == 1] if len(seg_df) else pd.DataFrame(columns=["start_sec", "end_sec"])

    rows = []
    matched_pred_idx = set()

    for ev in gt_events:
        overlaps = pred_apnea[
            (pred_apnea["start_sec"] <= ev.t_end + onset_tolerance_sec)
            & (pred_apnea["end_sec"] >= ev.t_start - onset_tolerance_sec)
        ]

        detected = len(overlaps) > 0
        onset_delay = None
        coverage = 0.0

        if detected:
            matched_pred_idx.update(overlaps.index.tolist())
            onset_pred = float(overlaps["start_sec"].min())
            onset_delay = onset_pred - ev.t_start

            covered = 0.0
            for _, r in overlaps.iterrows():
                s = max(ev.t_start, float(r["start_sec"]))
                e = min(ev.t_end, float(r["end_sec"]))
                covered += max(0.0, e - s)

            duration = max(1e-6, ev.t_end - ev.t_start)
            coverage = float(np.clip(covered / duration, 0.0, 1.0))

        rows.append({
            "event": ev.name,
            "true_start_sec": ev.t_start,
            "true_end_sec": ev.t_end,
            "true_duration_sec": ev.t_end - ev.t_start,
            "detected": detected,
            "onset_delay_sec": onset_delay,
            "coverage_ratio": coverage,
        })

    false_positive_segs = pred_apnea[~pred_apnea.index.isin(matched_pred_idx)]

    n_true = len(gt_events)
    n_detected = sum(1 for r in rows if r["detected"])
    delays = [r["onset_delay_sec"] for r in rows if r["onset_delay_sec"] is not None]

    summary = {
        "num_true_events": n_true,
        "num_detected_events": n_detected,
        "num_missed_events": n_true - n_detected,
        "event_recall": (n_detected / n_true) if n_true else None,
        "mean_onset_delay_sec": float(np.mean(delays)) if delays else None,
        "mean_coverage_ratio": float(np.mean([r["coverage_ratio"] for r in rows])) if rows else None,
        "num_false_positive_segments": int(len(false_positive_segs)),
        "false_positive_total_duration_sec": float(
            (false_positive_segs["end_sec"] - false_positive_segs["start_sec"]).sum()
        ) if len(false_positive_segs) else 0.0,
    }

    return rows, summary


def _binary_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict:
    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    tn = int(np.sum((y_true == 0) & (y_pred == 0)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))
    n = tp + tn + fp + fn

    precision = tp / (tp + fp) if (tp + fp) > 0 else None
    recall = tp / (tp + fn) if (tp + fn) > 0 else None
    specificity = tn / (tn + fp) if (tn + fp) > 0 else None
    accuracy = (tp + tn) / n if n > 0 else None

    if precision is not None and recall is not None:
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    else:
        f1 = None

    balanced_acc = (
        (recall + specificity) / 2 if (recall is not None and specificity is not None) else None
    )

    return {
        "TP": tp, "TN": tn, "FP": fp, "FN": fn,
        "accuracy": accuracy,
        "precision": precision,
        "recall_sensitivity": recall,
        "specificity": specificity,
        "f1_score": f1,
        "balanced_accuracy": balanced_acc,
    }


def build_sample_gt(
    gt_segments: List[GTSegment],
    n_samples: int,
    ref_seconds: float,
    apnea_grace_sec: float = 15.0,
    post_apnea_sec: float = 6.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    sample(25Hz) 단위 정답/평가가능 여부 배열을 만든다.

    반환:
    - gt     : 0/1 정답 (eval=False 인 sample은 의미 없음)
    - evalok : 평가에 포함되는 sample 여부
    - reason : 제외 사유 ("" = 포함)

    규칙
    - base 구간                                  -> 정답 0, 평가 포함
    - apnea 구간 [start, start+grace)            -> 평가 제외 (apnea_grace)
    - apnea 구간 [start+grace, end]              -> 정답 1, 평가 포함
    - apnea 종료 후 (end, end+post_apnea_sec]    -> 정답 0, 평가 포함 (다른 구간이 없는 곳만)
    - base/apnea 구간끼리 겹치는 곳              -> 평가 제외 (overlap_gt)
    - calibration (앞 ref_seconds)               -> 평가 제외
    - 그 외                                       -> 평가 제외 (outside_gt)
    """
    idx = np.arange(n_samples)
    gt = np.zeros(n_samples, dtype=np.int8)
    hit = np.zeros(n_samples, dtype=np.int16)
    grace = np.zeros(n_samples, dtype=bool)
    tail = np.zeros(n_samples, dtype=bool)

    def _rng(t0: float, t1: float) -> np.ndarray:
        # [t0, t1] (양 끝 포함) 에 해당하는 sample mask
        return (idx >= int(round(t0 * FS))) & (idx <= int(round(t1 * FS)))

    for seg in gt_segments:
        m = _rng(seg.t_start, seg.t_end)
        hit += m.astype(np.int16)

        if seg.label == 1:
            gt[m] = 1
            grace |= m & (idx < int(round((seg.t_start + apnea_grace_sec) * FS)))
            if post_apnea_sec > 0:
                tail |= (idx > int(round(seg.t_end * FS))) & (idx <= int(round((seg.t_end + post_apnea_sec) * FS)))

    reason = np.full(n_samples, "", dtype=object)
    reason[hit == 0] = "outside_gt"

    # apnea 종료 후 꼬리 구간: 아무 GT 구간도 없는 곳만 정답 0 으로 포함
    tail_only = tail & (hit == 0)
    reason[tail_only] = ""
    gt[tail_only] = 0

    reason[hit > 1] = "overlap_gt"
    reason[grace] = "apnea_grace"
    reason[idx < int(round(ref_seconds * FS))] = "calibration"

    evalok = reason == ""
    return gt, evalok, reason


def evaluate_chunkwise(
    gt_segments: List[GTSegment],
    pred_df: pd.DataFrame,
    n_samples: int,
    ref_seconds: float,
    apnea_grace_sec: float = 15.0,
    chunk_sec: float = 12.0,
    step_sec: float = 6.0,
    post_apnea_sec: float = 6.0,
    gt_apnea_ratio: float = 0.5,
    pred_vote_ratio: float = 0.5,
) -> Tuple[pd.DataFrame, Dict, List[Dict]]:
    """
    청크(window) 단위 평가.

    - 청크: 길이 chunk_sec, 이동 step_sec. calibration 끝(ref_seconds)부터 파일 끝까지 생성.
    - 청크의 모든 sample이 평가 가능 구간(build_sample_gt 참고)에 있어야 평가에 포함.
      (calibration / apnea 시작 후 grace / GT 바깥이 조금이라도 섞이면 제외)
    - 정답: 청크 안 "진짜 apnea" sample 비율 >= gt_apnea_ratio -> 1, 아니면 0
    - 예측: 청크 안 beat(time_sec = SP 시각, status=ok)들의 pred_label 중
            1의 비율 >= pred_vote_ratio -> 1, 아니면 0  (과반수 투표, 동률은 1)
    - 청크 안에 예측 beat가 하나도 없으면 제외 (no_prediction)
    """
    L = int(round(chunk_sec * FS))
    S = int(round(step_sec * FS))
    start0 = int(round(ref_seconds * FS))

    gt, evalok, reason = build_sample_gt(gt_segments, n_samples, ref_seconds, apnea_grace_sec, post_apnea_sec)

    ok = pred_df[pred_df["status"] == "ok"] if len(pred_df) else pred_df
    beat_t = ok["time_sec"].to_numpy(dtype=float) if len(ok) else np.array([], dtype=float)
    beat_y = ok["pred_label"].to_numpy(dtype=float) if len(ok) else np.array([], dtype=float)

    rows = []
    s = start0
    while s + L <= n_samples:
        e = s + L                                   # [s, e) sample
        t0, t1 = s / FS, e / FS

        win_reason = reason[s:e]
        bad = [r for r in ("calibration", "apnea_grace", "overlap_gt", "outside_gt") if np.any(win_reason == r)]

        in_win = (beat_t >= t0) & (beat_t < t1)
        n_beats = int(in_win.sum())
        n_pred_apnea = int(np.sum(beat_y[in_win] == 1))

        gt_ratio = float(np.mean(gt[s:e])) if not bad else np.nan
        gt_label = int(gt_ratio >= gt_apnea_ratio) if not bad else np.nan
        pred_ratio = (n_pred_apnea / n_beats) if n_beats else np.nan
        pred_label = int(pred_ratio >= pred_vote_ratio) if n_beats else np.nan

        if bad:
            excl = bad[0]
        elif n_beats == 0:
            excl = "no_prediction"
        else:
            excl = ""

        # 이 청크와 겹치는 GT 구간 이름들 (구간별 집계용)
        segs = [g.name for g in gt_segments if g.t_start < t1 and g.t_end >= t0]
        if not segs:
            segs = [f"{g.name}_after" for g in gt_segments
                    if g.label == 1 and g.t_end < t1 and g.t_end + post_apnea_sec >= t0]

        rows.append({
            "chunk_start_sec": t0,
            "chunk_end_sec": t1,
            "gt_segments": ",".join(segs),
            "gt_apnea_ratio": gt_ratio,
            "gt_label": gt_label,
            "num_beats": n_beats,
            "num_pred_apnea_beats": n_pred_apnea,
            "pred_apnea_ratio": pred_ratio,
            "pred_label": pred_label,
            "evaluated": excl == "",
            "exclude_reason": excl,
        })
        s += S

    cols = ["chunk_start_sec", "chunk_end_sec", "gt_segments", "gt_apnea_ratio", "gt_label", "num_beats",
            "num_pred_apnea_beats", "pred_apnea_ratio", "pred_label", "evaluated", "exclude_reason"]
    df = pd.DataFrame(rows, columns=cols)

    ev = df[df["evaluated"]] if len(df) else df
    y_true = ev["gt_label"].to_numpy(dtype=float).astype(int) if len(ev) else np.array([], dtype=int)
    y_pred = ev["pred_label"].to_numpy(dtype=float).astype(int) if len(ev) else np.array([], dtype=int)

    summary = {
        "unit": "chunk",
        "chunk_sec": chunk_sec,
        "step_sec": step_sec,
        "apnea_grace_sec": apnea_grace_sec,
        "post_apnea_sec": post_apnea_sec,
        "gt_apnea_ratio": gt_apnea_ratio,
        "pred_vote_ratio": pred_vote_ratio,
        "num_total_chunks": int(len(df)),
        "num_evaluated_chunks": int(len(ev)),
        "num_evaluated_base_chunks": int(np.sum(y_true == 0)),
        "num_evaluated_apnea_chunks": int(np.sum(y_true == 1)),
        "excluded_counts": {
            r: int((df["exclude_reason"] == r).sum()) if len(df) else 0
            for r in ("calibration", "apnea_grace", "overlap_gt", "outside_gt", "no_prediction")
        },
    }
    summary.update(_binary_metrics(y_true, y_pred))

    # 구간별 (base1, apnea1, apnea1 종료 후 ...) 청크 정확도 - 한 청크가 두 구간에 걸치면 양쪽에 모두 집계
    per_segment: List[Dict] = []
    for g in gt_segments:
        names = [g.name] + ([f"{g.name}_after"] if g.label == 1 else [])
        for nm in names:
            m = ev["gt_segments"].str.split(",").apply(lambda xs, nm=nm: nm in xs) if len(ev) else pd.Series([], dtype=bool)
            sub = ev[m] if len(ev) else ev
            n_c = int(len(sub))
            n_ok = int((sub["gt_label"] == sub["pred_label"]).sum()) if n_c else 0
            per_segment.append({
                "segment": nm,
                "num_evaluated_chunks": n_c,
                "num_correct": n_ok,
                "chunk_accuracy": (n_ok / n_c) if n_c else None,
                "num_gt_apnea_chunks": int((sub["gt_label"] == 1).sum()) if n_c else 0,
                "num_pred_apnea_chunks": int((sub["pred_label"] == 1).sum()) if n_c else 0,
            })

        if g.label == 1 and (g.t_end - g.t_start) <= apnea_grace_sec:
            print(f"[EVAL][경고] '{g.name}' 길이가 {g.t_end - g.t_start:.1f}초로 grace({apnea_grace_sec:.0f}초) 이하라 "
                  f"진짜 apnea로 평가되는 구간이 없습니다.")

    return df, summary, per_segment


def _draw_gt_bands(ax, gt_segments: List[GTSegment], apnea_grace_sec: float, ref_seconds: float,
                   post_apnea_sec: float = 0.0):
    for seg in gt_segments:
        if seg.label == 1:
            ax.axvspan(seg.t_start, seg.t_end, color="gold", alpha=0.25)
            if post_apnea_sec > 0:
                ax.axvspan(seg.t_end, seg.t_end + post_apnea_sec, color="tab:cyan", alpha=0.15)
            if apnea_grace_sec > 0:
                g_end = min(seg.t_end, seg.t_start + apnea_grace_sec)
                ax.axvspan(seg.t_start, g_end, facecolor="none", edgecolor="dimgray",
                           hatch="///", linewidth=0)
        else:
            ax.axvspan(seg.t_start, seg.t_end, color="tab:blue", alpha=0.12)

        # calibration과 겹치는 부분도 평가 제외로 표시
        if seg.t_start < ref_seconds:
            ax.axvspan(seg.t_start, min(seg.t_end, ref_seconds), facecolor="none",
                       edgecolor="dimgray", hatch="///", linewidth=0)


def plot_realtime_result_with_gt(
    raw: np.ndarray,
    pred_df: pd.DataFrame,
    seg_df: pd.DataFrame,
    summary: Dict,
    out_png: str,
    ref_seconds: float,
    gt_events: Optional[List[GTEvent]] = None,
    event_rows: Optional[List[Dict]] = None,
    chunk_summary: Optional[Dict] = None,
    out_timeline_png: Optional[str] = None,
    gt_segments: Optional[List[GTSegment]] = None,
    apnea_grace_sec: float = 15.0,
    post_apnea_sec: float = 6.0,
    chunk_df: Optional[pd.DataFrame] = None,
    calib_start_sec: float = 0.0,
    calib_label: str = "Calibration",
):
    # ref_seconds = calibration 끝 시각(sec), calib_start_sec = calibration 시작 시각(sec)
    t = np.arange(len(raw)) / FS
    has_gt = bool(gt_segments)
    gt_events = gt_events or []
    x_max = float(t[-1]) if len(t) else 0.0

    # ------------------------------------------------------------
    # Figure 1: raw PPG + probability curve (x축 공유)
    # ------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(16, 9), sharex=True)

    # ---- 1) raw PPG + calibration + 예측 apnea 구간 ----
    ax1.plot(t, raw, linewidth=1.0, color="black", alpha=0.8)
    ax1.axvspan(calib_start_sec, ref_seconds, alpha=0.15, color="green", label=f"Calibration ({calib_label})")
    if calib_start_sec > 0:
        ax1.axvspan(0, calib_start_sec, alpha=0.08, color="gray", label="Before calibration (평가 제외)")

    for _, row in seg_df.iterrows():
        s, e, lab = float(row["start_sec"]), float(row["end_sec"]), int(row["label"])
        if lab == 1:
            ax1.axvspan(s, e, alpha=0.25, color="red", label="Predicted apnea")

    ax1.set_title("Raw PPG - Calibration / Predicted apnea (red)")
    ax1.set_ylabel("PPG value")

    handles, labels = ax1.get_legend_handles_labels()
    uniq = {l: h for h, l in zip(handles, labels)}
    ax1.legend(uniq.values(), uniq.keys(), loc="upper right")

    # ---- 2) probability curve ----
    ok_df = pred_df[pred_df["status"] == "ok"].copy()

    if len(ok_df):
        ax2.plot(ok_df["time_sec"], ok_df["p_apnea"], linewidth=1.0, alpha=0.5, label="p_apnea")
        ax2.plot(ok_df["time_sec"], ok_df["p_apnea_smooth"], linewidth=2.0, label="p_apnea_smooth")

    ax2.axhline(float(summary["hi"]), color="red", linestyle="--", linewidth=1.5, label=f"hi={summary['hi']:.2f}")
    ax2.axhline(float(summary["lo"]), color="orange", linestyle="--", linewidth=1.5, label=f"lo={summary['lo']:.2f}")

    if has_gt:
        _draw_gt_bands(ax2, gt_segments, apnea_grace_sec, ref_seconds, post_apnea_sec)

    ax2.set_title("Realtime apnea probability "
                  "(blue = base, gold = apnea, cyan = apnea 종료 후 포함 구간, 회색 빗금 = 평가 제외)")
    ax2.set_xlabel("Time (s)")
    ax2.set_ylabel("Probability")
    ax2.set_ylim(-0.05, 1.05)
    ax2.legend(loc="upper right")

    # 두 그래프의 x축을 동일한 범위(0 ~ 전체 길이)로 명시적으로 맞춘다.
    # (pred_df는 calibration/warming_up 이후 시점부터 시작하므로 auto-scale에 맡기면
    #  ax2가 ax1보다 좁은 범위로 잡히는 문제가 있었음)
    ax1.set_xlim(0, x_max)
    ax2.set_xlim(0, x_max)

    plt.tight_layout()
    plt.savefig(out_png, dpi=200, bbox_inches="tight")
    plt.close(fig)

    if not has_gt:
        return

    # ------------------------------------------------------------
    # Figure 2 (별도 파일): GT vs Pred 비교 스트립 + 지표 텍스트
    # ------------------------------------------------------------
    out_timeline_png = out_timeline_png or out_png.replace(".png", "_event_timeline.png")

    fig2, ax3 = plt.subplots(1, 1, figsize=(16, 5))

    # ---- 평가된 청크: 청크 중앙 step 구간에 타일로 표시 (초록=정답, 빨강=오답, 윗줄=정답 apnea 청크) ----
    if chunk_df is not None and len(chunk_df):
        ev = chunk_df[chunk_df["evaluated"]]
        for _, r in ev.iterrows():
            c0, c1 = float(r["chunk_start_sec"]), float(r["chunk_end_sec"])
            mid = (c0 + c1) / 2
            half = (c1 - c0) / 4
            correct = int(r["gt_label"]) == int(r["pred_label"])
            y = 2.15 if int(r["gt_label"]) == 1 else 1.85
            ax3.barh(y, 2 * half, left=mid - half, height=0.25,
                     color="tab:green" if correct else "tab:red", alpha=0.8,
                     edgecolor="white", linewidth=0.5)

    for _, row in seg_df.iterrows():
        if int(row["label"]) == 1:
            ax3.barh(1, float(row["end_sec"]) - float(row["start_sec"]),
                     left=float(row["start_sec"]), height=0.6, color="red", alpha=0.7)

    for seg in gt_segments:
        color = "gold" if seg.label == 1 else "tab:blue"
        ax3.barh(0, seg.t_end - seg.t_start, left=seg.t_start, height=0.6,
                 color=color, alpha=0.9 if seg.label == 1 else 0.5)

        if seg.label == 1 and apnea_grace_sec > 0:
            g_end = min(seg.t_end, seg.t_start + apnea_grace_sec)
            ax3.barh(0, g_end - seg.t_start, left=seg.t_start, height=0.6,
                     facecolor="none", edgecolor="dimgray", hatch="///", linewidth=0)

        ax3.text((seg.t_start + seg.t_end) / 2, -0.45, seg.name,
                 ha="center", va="top", fontsize=8)

        if seg.label == 1 and post_apnea_sec > 0:
            ax3.barh(0, post_apnea_sec, left=seg.t_end, height=0.6, color="tab:cyan", alpha=0.4)

    ax3.axvspan(calib_start_sec, ref_seconds, color="green", alpha=0.12)
    ax3.text((calib_start_sec + ref_seconds) / 2, -0.45, calib_label, ha="center", va="top",
             fontsize=8, color="darkgreen")

    ax3.set_yticks([0, 1, 2])
    ax3.set_yticklabels(["True (GT)", "Predicted", "Chunks\n(위=GT apnea\n아래=GT base)"])
    ax3.set_ylim(-0.8, 2.5)
    ax3.set_xlabel("Time (s)")
    ax3.set_xlim(0, x_max)
    ax3.set_title("Timeline (blue=base, gold=apnea, 빗금=grace 제외, cyan=apnea 종료 후 포함, "
                  "청크 초록=정답/빨강=오답)")

    if chunk_summary is not None:
        def _pct(v):
            return f"{v*100:.1f}%" if v is not None else "N/A"

        cs = chunk_summary
        metric_line = (
            f"[청크 {cs['chunk_sec']:.0f}s/step {cs['step_sec']:.0f}s] "
            f"Acc={_pct(cs.get('accuracy'))}  "
            f"Prec={_pct(cs.get('precision'))}  "
            f"Recall={_pct(cs.get('recall_sensitivity'))}  "
            f"Spec={_pct(cs.get('specificity'))}  "
            f"F1={_pct(cs.get('f1_score'))}\n"
            f"평가 청크 {cs['num_evaluated_chunks']}개 "
            f"(base {cs['num_evaluated_base_chunks']} / apnea {cs['num_evaluated_apnea_chunks']}), "
            f"TP={cs['TP']} TN={cs['TN']} FP={cs['FP']} FN={cs['FN']}"
        )

        lines = []
        for r in (event_rows or []):
            if r["detected"]:
                lines.append(
                    f"{r['event']}: 탐지 O, onset delay {r['onset_delay_sec']:+.1f}s, "
                    f"coverage {r['coverage_ratio']*100:.0f}%"
                )
            else:
                lines.append(f"{r['event']}: 탐지 X (놓침)")

        text = metric_line + ("\n" + "\n".join(lines) if lines else "")

        ax3.text(
            1.01, 1.0, text, transform=ax3.transAxes,
            va="top", ha="left", fontsize=9,
            bbox=dict(boxstyle="round", facecolor="white", alpha=0.9),
        )

    plt.tight_layout()
    plt.savefig(out_timeline_png, dpi=200, bbox_inches="tight")
    plt.close(fig2)


# ============================================================
# GT 폴더 자동 매칭 (--gt_root)
# ============================================================

def session_name_from_input(input_csv: str) -> str:
    """input_csv가 들어있는 폴더 이름을 session 이름으로 사용 (예: .../0709_phr_s/11_해름_ppg_green_part1.csv -> 0709_phr_s)."""
    return os.path.basename(os.path.dirname(os.path.abspath(input_csv)))


GT_SUBDIR_NAME = "raw"   # base/apnea 조각이 들어있는 하위 폴더 이름 (예: 0709_phr_s/raw/base1.csv)


def _has_gt_files(dirpath: str) -> bool:
    try:
        names = [f.lower() for f in os.listdir(dirpath)]
    except OSError:
        return False
    return any(GT_FILE_RE.match(f) for f in names)


def resolve_gt_files_dir(gt_dir: str) -> str:
    """
    --gt_dir 로 세션 폴더(예: .../0709_phr_s)를 줘도 동작하도록,
    그 폴더에 base/apnea가 없고 raw/ 안에 있으면 raw/ 를 반환.
    """
    if not _has_gt_files(gt_dir):
        sub = os.path.join(gt_dir, GT_SUBDIR_NAME)
        if os.path.isdir(sub) and _has_gt_files(sub):
            return sub
    return gt_dir


def index_gt_dirs(gt_root: str) -> Dict[str, List[str]]:
    """
    gt_root 아래에서 base*.csv 또는 apnea*.csv 를 가진 폴더를 모두 찾아 {세션이름: [경로들]} 로 반환.

    폴더 구조:
      gt_root/0709_phr_s/raw/base1.csv, apnea1.csv ...  -> 세션이름 = "0709_phr_s" (raw 의 상위 폴더)
      gt_root/0709_phr_s/base1.csv, apnea1.csv ...      -> 세션이름 = "0709_phr_s" (이 구조도 그대로 지원)
    """
    index: Dict[str, List[str]] = {}

    for dirpath, _, filenames in os.walk(gt_root):
        names = [f.lower() for f in filenames]
        has_gt = any(GT_FILE_RE.match(f) for f in names)

        if not has_gt:
            continue

        dirname = os.path.basename(os.path.normpath(dirpath))

        if dirname.lower() == GT_SUBDIR_NAME:
            session = os.path.basename(os.path.dirname(os.path.normpath(dirpath)))
        else:
            session = dirname

        index.setdefault(session, []).append(dirpath)

    return index


def find_gt_dir_candidates(session: str, gt_index: Dict[str, List[str]]) -> List[str]:
    """
    폴더 이름이 session과 정확히 같은 GT 폴더만 후보로 사용 (대소문자 무시).
    부분 일치는 쓰지 않는다 (0709_pjy_l 과 0709_pjy_s 를 혼동하지 않도록).
    """
    if session in gt_index:
        return sorted(gt_index[session])

    lowered = session.lower()
    out: List[str] = []
    for name, paths in gt_index.items():
        if name.lower() == lowered:
            out.extend(paths)

    return sorted(out)


PPG_GREEN_RE = re.compile(r"^(?P<prefix>.*ppg_green)(?:_part(?P<part>\d+))?\.csv$", re.IGNORECASE)


def collect_test_files(test_root: str) -> Tuple[List[str], List[Dict]]:
    """
    test_root 아래에서 test 대상 csv를 고른다. (raw/ 폴더는 GT 조각 폴더이므로 건너뜀)

    폴더마다, 같은 prefix('..._ppg_green') 끼리 묶어서:
    - '{prefix}_part1.csv' 가 있으면 -> part1 만 선택 (원본/part2 이상은 무시)
    - 없고 '{prefix}.csv' 가 있으면 -> 그 파일 선택
    - 둘 다 없고 part2 등만 있으면 -> 선택하지 않음 (경고)

    반환: (선택된 파일 경로 리스트, 선택 로그 rows)
    """
    selected: List[str] = []
    log_rows: List[Dict] = []

    for dirpath, dirnames, filenames in os.walk(test_root):
        dirnames[:] = sorted(d for d in dirnames if d.lower() != GT_SUBDIR_NAME)

        groups: Dict[str, Dict[Optional[int], str]] = {}
        for f in sorted(filenames):
            m = PPG_GREEN_RE.match(f)
            if not m:
                continue
            part = int(m.group("part")) if m.group("part") else None
            groups.setdefault(m.group("prefix"), {})[part] = os.path.join(dirpath, f)

        for prefix, files in sorted(groups.items()):
            all_names = ", ".join(os.path.basename(v) for _, v in sorted(files.items(), key=lambda kv: (kv[0] is not None, kv[0] or 0)))
            if 1 in files:
                pick, rule = files[1], "part1 (part 파일 존재 -> part1만)"
            elif None in files:
                pick, rule = files[None], "원본 (part 파일 없음)"
            else:
                pick, rule = None, "선택 안 함 (part1/원본 없음)"
                print(f"[COLLECT][경고] {dirpath}: '{prefix}' 에 part1/원본이 없습니다 ({all_names}). 건너뜁니다.")

            if pick:
                selected.append(pick)
            log_rows.append({
                "folder": dirpath,
                "found_files": all_names,
                "selected": pick or "",
                "rule": rule,
            })

    return selected, log_rows


def _unique_session_dirs(sessions: List[str]) -> List[str]:
    seen: Dict[str, int] = {}
    out = []
    for s in sessions:
        seen[s] = seen.get(s, 0) + 1
        out.append(s if seen[s] == 1 else f"{s}_{seen[s]}")
    return out


# ============================================================
# 파일 1개 처리
# ============================================================

def load_model(model_path: str, device: str):
    ckpt = torch.load(model_path, map_location="cpu")
    cfg = ckpt["config"]

    model = CausalTransformerBinary(
        input_dim=len(BEAT_FEATURES),
        d_model=int(cfg["d_model"]),
        nhead=int(cfg["nhead"]),
        num_layers=int(cfg["num_layers"]),
        dropout=float(cfg["dropout"]),
        context_len=int(cfg["context_len"]),
    )
    model.load_state_dict(ckpt["model_state"])
    model.to(device)
    model.eval()

    return model, int(cfg["context_len"]), float(cfg.get("threshold", 0.5))


def run_single(
    input_csv: str,
    outdir: str,
    args,
    model: nn.Module,
    context_len: int,
    threshold_from_train: float,
    device: str,
    gt_dir_candidates: List[str],
) -> Dict:
    """input_csv 1개에 대해 0907 방식 실시간 추론 + (GT 있으면) beat 단위 평가."""
    ensure_dir(outdir)

    df = pd.read_csv(input_csv, encoding="utf-8-sig")
    df.columns = [c.strip() for c in df.columns]

    if "value" not in df.columns:
        raise ValueError("input_csv must contain 'value' column")

    raw = df["value"].astype(float).to_numpy()

    # ------------------------------------------------------------
    # 0. ground-truth 정렬 (calibration 위치를 정하려면 먼저 필요)
    #    후보 폴더가 여러 개면 base/apnea가 실제로 이 파일 안에서 찾아지는 첫 폴더를 사용
    # ------------------------------------------------------------
    gt_segments: List[GTSegment] = []
    gt_events: List[GTEvent] = []
    cali_seg: Optional[GTSegment] = None
    gt_dir_used: Optional[str] = None

    for cand in gt_dir_candidates:
        print(f"[GT] GT 폴더: {cand}")
        segs_c, events_c = build_ground_truth(
            input_csv=input_csv,
            gt_dir=cand,
            match_len=args.gt_match_len,
            search_pad_sec=args.gt_search_pad_sec,
        )
        cali_c = find_calibration_segment(
            input_csv=input_csv,
            gt_dir=cand,
            match_len=args.gt_match_len,
            search_pad_sec=args.gt_search_pad_sec,
        )
        if segs_c or cali_c:
            gt_segments, gt_events, cali_seg, gt_dir_used = segs_c, events_c, cali_c, cand
            break
        print(f"[GT] '{cand}' 의 cali/base/apnea 조각이 이 input_csv 안에서 하나도 정렬되지 않았습니다.")

    # ------------------------------------------------------------
    # 1. calibration 구간 결정 (파일당 1개)
    #    auto      : cali 조각 -> (없으면) 첫 번째 base -> (없으면) 파일 앞 ref_seconds 초
    #    cali      : cali 조각만 (없으면 파일 앞 ref_seconds 초)
    #    first_base: 첫 번째 base (cali 무시)
    #    fixed     : 파일 앞 ref_seconds 초
    # ------------------------------------------------------------
    calib_start_n, calib_end_n, calib_source = 0, int(args.ref_seconds * FS), "fixed_ref_seconds"
    calib_seg: Optional[GTSegment] = None

    if args.calib_mode in ("auto", "cali") and cali_seg is not None:
        calib_seg = cali_seg
    elif args.calib_mode in ("auto", "first_base"):
        base_segs = [s for s in gt_segments if s.label == 0]
        if base_segs:
            calib_seg = min(base_segs, key=lambda s: s.t_start)
            if args.calib_mode == "auto":
                print("[CALIB] cali 조각이 없어서 첫 번째 base 구간으로 calibration 합니다.")

    if calib_seg is not None:
        calib_start_n = int(round(calib_seg.t_start * FS))
        calib_end_n = int(round(calib_seg.t_end * FS)) + 1       # exclusive
        if args.calib_max_seconds is not None:
            calib_end_n = min(calib_end_n, calib_start_n + int(args.calib_max_seconds * FS))
        calib_source = f"{'cali' if calib_seg.label == -1 else 'first_base'}:{calib_seg.name}"
    elif args.calib_mode != "fixed":
        print(f"[CALIB][경고] cali/base 구간을 찾지 못해 파일 앞 {args.ref_seconds:.0f}초로 calibration 합니다.")

    calib_end_n = min(calib_end_n, len(raw))
    calib_start_sec = calib_start_n / FS
    calib_end_sec = calib_end_n / FS     # 이 시각 이후의 beat만 추론/평가 대상

    print(f"[CALIB] {calib_source}: {calib_start_sec:.1f}s ~ {calib_end_sec:.1f}s "
          f"(duration {calib_end_sec - calib_start_sec:.1f}s) -> 이후 {(len(raw) - calib_end_n) / FS:.1f}s 전체를 test")

    if len(raw) - calib_end_n <= int(10 * FS):
        raise ValueError("input is too short for calibration + query")

    ref_raw = raw[calib_start_n:calib_end_n]

    ref_bt = process_raw_to_beat_table_offline(ref_raw, fs=FS)
    ref_seq = beat_table_to_seq_for_ref(ref_bt)

    if len(ref_seq) < 20:
        raise ValueError(f"reference beat sequence too short ({len(ref_seq)} beats). "
                         f"Check calibration quality ({calib_source}).")

    ref_mu, ref_sd = compute_baseline_stats(ref_seq)

    ref_quality = {
        "num_ref_beats": int(len(ref_seq)),
        "ref_qi_mean": float(np.nanmean(ref_bt["QI"].to_numpy())) if "QI" in ref_bt.columns and len(ref_bt) else None,
        "ref_hr_mean": float(np.nanmean(ref_bt["HR_bpm"].to_numpy())) if "HR_bpm" in ref_bt.columns and len(ref_bt) else None,
    }

    # ------------------------------------------------------------
    # 2. detector / extractor (파일마다 새로 생성 -> 상태가 섞이지 않음)
    # ------------------------------------------------------------
    detector = RealtimeApneaDetector(
        model=model,
        context_len=context_len,
        ref_mu=ref_mu,
        ref_sd=ref_sd,
        threshold_from_train=threshold_from_train,
        hi=args.hi,
        lo=args.lo,
        smooth_win=args.smooth_win,
        min_run=args.min_run,
        device=device,
    )

    detector.prefill_with_ref(ref_seq)

    extractor = RealtimeBeatExtractor(
        fs=FS,
        rolling_seconds=args.rolling_seconds,
        safe_margin_seconds=args.safe_margin_seconds,
        min_rr_sec=REF_QUERY_MIN_RR_SEC,
        max_rr_sec=REF_QUERY_MAX_RR_SEC,
    )

    # ------------------------------------------------------------
    # 3. 실시간 stream 시뮬레이션
    # ------------------------------------------------------------
    pred_rows = []
    beat_rows = []

    # calibration 끝 직후부터 파일 끝까지 전부 하나의 query stream
    query_raw = raw[calib_end_n:]
    extractor.global_sample_idx = calib_end_n - 1   # 전체 파일 기준 sample index 유지

    for start in range(0, len(query_raw), args.packet_size):
        packet = query_raw[start:start + args.packet_size]
        new_beats = extractor.feed_packet(packet)

        for beat_feat in new_beats:
            beat_rows.append(beat_feat)
            result = detector.update_with_beat(beat_feat)
            if result is not None:
                pred_rows.append(result)

    pred_df = pd.DataFrame(pred_rows, columns=["time_sec", "p_apnea", "p_apnea_smooth", "pred_label", "status"])
    beat_df = pd.DataFrame(beat_rows)

    pred_df.to_csv(os.path.join(outdir, "realtime_window_predictions.csv"), index=False)
    beat_df.to_csv(os.path.join(outdir, "realtime_beat_features.csv"), index=False)

    # ------------------------------------------------------------
    # 4. segment 생성
    # ------------------------------------------------------------
    valid_pred = pred_df[pred_df["pred_label"].notna()].copy()

    segs = segments_from_labels(
        valid_pred["time_sec"].to_numpy(dtype=float),
        valid_pred["pred_label"].to_numpy(dtype=float),
    ) if len(valid_pred) else []

    seg_df = pd.DataFrame(segs, columns=["label", "start_sec", "end_sec"])
    seg_df.to_csv(os.path.join(outdir, "realtime_segment_predictions.csv"), index=False)

    apnea_seg = seg_df[seg_df["label"] == 1] if len(seg_df) else pd.DataFrame()
    onset_sec = None if apnea_seg.empty else float(apnea_seg.iloc[0]["start_sec"])

    summary = {
        "input_csv": input_csv,
        "model_path": args.model_path,
        "mode": "realtime_style_streaming_test_no_skip_train_like_zero_fill",
        "fs": FS,
        "calib_mode": args.calib_mode,
        "calib_source": calib_source,
        "calib_start_sec": calib_start_sec,
        "calib_end_sec": calib_end_sec,
        "calib_duration_sec": calib_end_sec - calib_start_sec,
        "query_start_sec": calib_end_sec,
        "context_len": context_len,
        "packet_size": args.packet_size,
        "rolling_seconds": args.rolling_seconds,
        "safe_margin_seconds": args.safe_margin_seconds,
        "rr_check_sec": [REF_QUERY_MIN_RR_SEC, REF_QUERY_MAX_RR_SEC],
        "threshold_from_train": threshold_from_train,
        "hi": detector.hi,
        "lo": detector.lo,
        "smooth_win": args.smooth_win,
        "min_run": args.min_run,
        "num_ref_beats": ref_quality["num_ref_beats"],
        "ref_qi_mean": ref_quality["ref_qi_mean"],
        "ref_hr_mean": ref_quality["ref_hr_mean"],
        "num_query_beats_detected": int(len(beat_df)),
        "num_predictions": int(len(pred_df)),
        "num_ok_predictions": int((pred_df["status"] == "ok").sum()) if len(pred_df) else 0,
        "num_warming_up": int((pred_df["status"] == "warming_up").sum()) if len(pred_df) else 0,
        "onset_detected": onset_sec is not None,
        "apnea_onset_sec": onset_sec,
        "final_label": int(valid_pred["pred_label"].iloc[-1]) if len(valid_pred) else None,
        "gt_dir": gt_dir_used,
    }

    # ------------------------------------------------------------
    # 4.5 청크 단위 평가 (calibration 끝 이후 전체를 한 번에 -> 파일당 지표 1세트)
    # ------------------------------------------------------------
    event_rows: List[Dict] = []
    event_summary: Optional[Dict] = None
    chunk_summary: Optional[Dict] = None
    chunk_detail: Optional[pd.DataFrame] = None

    summary["calibration_segment"] = (
        {"name": calib_seg.name, "t_start": calib_seg.t_start, "t_end": calib_seg.t_end}
        if calib_seg is not None else None
    )

    # calibration 끝 이전에 이미 끝난 apnea event는 test 대상이 아니므로 event 평가에서 제외
    gt_events = [ev for ev in gt_events if ev.t_end > calib_end_sec]

    if gt_segments:
        chunk_detail, chunk_summary, per_segment = evaluate_chunkwise(
            gt_segments, pred_df,
            n_samples=len(raw),
            ref_seconds=calib_end_sec,          # 이 시각 이전 sample은 'calibration'으로 제외
            apnea_grace_sec=args.apnea_grace_sec,
            chunk_sec=args.chunk_sec,
            step_sec=args.chunk_step_sec,
            post_apnea_sec=args.post_apnea_sec,
            gt_apnea_ratio=args.gt_apnea_ratio,
            pred_vote_ratio=args.pred_vote_ratio,
        )

        chunk_detail.to_csv(os.path.join(outdir, "gt_chunkwise_detail.csv"), index=False)
        pd.DataFrame(per_segment).to_csv(os.path.join(outdir, "gt_segment_chunk_metrics.csv"), index=False)

        summary["ground_truth_segments"] = [
            {"name": s.name, "label": s.label, "t_start": s.t_start, "t_end": s.t_end}
            for s in gt_segments
        ]
        summary["chunkwise_metrics"] = chunk_summary
        summary["chunkwise_per_segment"] = per_segment

        if gt_events:
            event_rows, event_summary = evaluate_event_level(
                gt_events, seg_df, onset_tolerance_sec=args.onset_tolerance_sec,
            )
            pd.DataFrame(event_rows).to_csv(os.path.join(outdir, "gt_event_metrics.csv"), index=False)
            summary["event_level_metrics"] = event_summary

    with open(os.path.join(outdir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    # ------------------------------------------------------------
    # 5. plot
    # ------------------------------------------------------------
    if len(pred_df):
        plot_realtime_result_with_gt(
            raw=raw,
            pred_df=pred_df,
            seg_df=seg_df,
            summary=summary,
            out_png=os.path.join(outdir, "realtime_result_visualization.png"),
            ref_seconds=calib_end_sec,
            calib_start_sec=calib_start_sec,
            calib_label=calib_source,
            gt_events=gt_events if gt_events else None,
            event_rows=event_rows if event_rows else None,
            chunk_summary=chunk_summary,
            out_timeline_png=os.path.join(outdir, "event_timeline_comparison.png"),
            gt_segments=gt_segments if gt_segments else None,
            apnea_grace_sec=args.apnea_grace_sec,
            post_apnea_sec=args.post_apnea_sec,
            chunk_df=chunk_detail,
        )

    return {
        "summary": summary,
        "chunk_summary": chunk_summary,
        "event_summary": event_summary,
        "chunk_detail": chunk_detail,
    }


# ============================================================
# main (여러 파일 batch)
# ============================================================

METRIC_KEYS = ["accuracy", "precision", "recall_sensitivity", "specificity", "f1_score", "balanced_accuracy"]


def _fmt_pct(v) -> str:
    return f"{v*100:5.1f}%" if v is not None and np.isfinite(v) else "   N/A"


def main():
    ap = argparse.ArgumentParser()

    ap.add_argument("--test_root", type=str, default=None,
                    help="test 데이터 최상위 폴더. 각 폴더에서 *ppg_green_part1.csv (있으면) 또는 "
                         "*ppg_green.csv 를 자동으로 test 파일로 선택 (part2 이상은 무시)")
    ap.add_argument("--input_csv", type=str, nargs="+", default=None,
                    help="(--test_root 대신) 테스트할 csv 파일들을 직접 지정. 각 파일이 들어있는 폴더 이름을 session 이름으로 사용")
    ap.add_argument("--model_path", type=str, required=True)
    ap.add_argument("--outdir", type=str, default="test_outputs_realtime_stream")

    ap.add_argument("--calib_mode", type=str, default="auto", choices=["auto", "cali", "first_base", "fixed"],
                    help="auto(기본): cali 조각 -> 없으면 첫 번째 base -> 없으면 파일 앞 --ref_seconds 초 / "
                         "cali: cali 조각만 / first_base: 첫 번째 base만 / fixed: 파일 앞 --ref_seconds 초")
    ap.add_argument("--calib_max_seconds", type=float, default=None,
                    help="선택된 calibration 구간(cali 또는 base)의 앞 N초만 사용 (기본: 구간 전체)")
    ap.add_argument("--ref_seconds", type=float, default=90.0,
                    help="fixed 모드이거나 cali/base를 못 찾았을 때 쓰는 calibration 길이(초)")
    ap.add_argument("--packet_size", type=int, default=5)

    ap.add_argument("--rolling_seconds", type=float, default=20.0)
    ap.add_argument("--safe_margin_seconds", type=float, default=1.0)

    ap.add_argument("--smooth_win", type=int, default=5)
    ap.add_argument("--hi", type=float, default=None)
    ap.add_argument("--lo", type=float, default=None)
    ap.add_argument("--min_run", type=int, default=3)

    # ---- ground-truth ----
    ap.add_argument(
        "--gt_root", type=str, default=None,
        help="base{n}.csv / apnea{n}.csv 가 잘려 있는 폴더들의 최상위 폴더. "
             "각 input_csv의 폴더 이름(예: 0709_phr_s)과 이름이 똑같은 하위 폴더를 자동으로 찾아 평가한다.",
    )
    ap.add_argument(
        "--gt_dir", type=str, default=None,
        help="(input_csv가 1개일 때만) base/apnea 폴더를 직접 지정. 지정하면 --gt_root 매칭보다 우선.",
    )
    ap.add_argument("--check_match_only", action="store_true",
                    help="추론 없이 input_csv <-> GT 폴더 매칭 결과만 출력하고 종료")
    ap.add_argument("--gt_match_len", type=int, default=30,
                    help="ground-truth 조각을 원본 스트림에서 찾을 때 비교할 앞쪽 sample 개수")
    ap.add_argument("--gt_search_pad_sec", type=float, default=2.0,
                    help="timestamp 기반으로 후보 구간을 좁힐 때의 여유(초)")
    ap.add_argument("--apnea_grace_sec", type=float, default=15.0,
                    help="apnea 시작 후 이 시간(초)까지는 진짜 apnea로 보지 않음 (이 구간에 걸친 청크는 평가 제외)")
    ap.add_argument("--chunk_sec", type=float, default=12.0, help="청크(window) 길이(초)")
    ap.add_argument("--chunk_step_sec", type=float, default=6.0, help="청크 slide step(초)")
    ap.add_argument("--post_apnea_sec", type=float, default=6.0,
                    help="각 apnea 종료 후 이 시간(초)만큼을 정답 0(base)으로 평가에 추가 포함")
    ap.add_argument("--gt_apnea_ratio", type=float, default=0.5,
                    help="청크 안 진짜 apnea sample 비율이 이 값 이상이면 정답 1")
    ap.add_argument("--pred_vote_ratio", type=float, default=0.5,
                    help="청크 안 beat 예측 중 apnea(1) 비율이 이 값 이상이면 예측 1 (과반수 투표, 동률은 1)")
    ap.add_argument("--onset_tolerance_sec", type=float, default=0.0,
                    help="event 단위 탐지 판정 시 허용 오차(초)")

    args = ap.parse_args()

    if not args.test_root and not args.input_csv:
        ap.error("--test_root 또는 --input_csv 중 하나는 필요합니다.")

    ensure_dir(args.outdir)

    # ------------------------------------------------------------
    # -1. test 파일 수집 (--test_root)
    # ------------------------------------------------------------
    input_files: List[str] = list(args.input_csv or [])
    if args.test_root:
        if not os.path.isdir(args.test_root):
            ap.error(f"--test_root 폴더가 없습니다: {args.test_root}")
        collected, collect_log = collect_test_files(args.test_root)
        pd.DataFrame(collect_log, columns=["folder", "found_files", "selected", "rule"]).to_csv(
            os.path.join(args.outdir, "test_file_selection.csv"), index=False, encoding="utf-8-sig")
        for r in collect_log:
            print(f"[COLLECT] {r['folder']}: {r['found_files']} -> "
                  f"{os.path.basename(r['selected']) if r['selected'] else '-'}  [{r['rule']}]")
        print(f"[COLLECT] test 파일 {len(collected)}개 선택")
        input_files.extend(p for p in collected if p not in input_files)

    if not input_files:
        ap.error("test 파일을 하나도 찾지 못했습니다.")
    args.input_csv = input_files

    if args.gt_dir and len(args.input_csv) > 1:
        ap.error("--gt_dir 는 input_csv가 1개일 때만 쓸 수 있습니다. 여러 파일이면 --gt_root 를 쓰세요.")

    # ------------------------------------------------------------
    # 0. input_csv <-> GT 폴더 매칭
    # ------------------------------------------------------------
    sessions = [session_name_from_input(p) for p in args.input_csv]
    session_dirs = _unique_session_dirs(sessions)

    gt_index: Dict[str, List[str]] = {}
    if args.gt_root:
        if not os.path.isdir(args.gt_root):
            ap.error(f"--gt_root 폴더가 없습니다: {args.gt_root}")
        gt_index = index_gt_dirs(args.gt_root)
        print(f"[MATCH] gt_root 안에서 base/apnea 폴더 {sum(len(v) for v in gt_index.values())}개 발견")

    match_rows = []
    gt_candidates_per_file: List[List[str]] = []

    for path, sess in zip(args.input_csv, sessions):
        if args.gt_dir:
            cands = [resolve_gt_files_dir(args.gt_dir)]
        elif args.gt_root:
            cands = find_gt_dir_candidates(sess, gt_index)
        else:
            cands = []

        gt_candidates_per_file.append(cands)
        exists = os.path.isfile(path)

        match_rows.append({
            "session": sess,
            "input_csv": path,
            "input_exists": exists,
            "num_gt_dir_candidates": len(cands),
            "gt_dir_candidates": " | ".join(cands),
        })

        if not exists:
            tag = "입력파일 없음"
        elif not cands:
            tag = "GT 폴더 없음"
        elif len(cands) > 1:
            tag = f"GT 후보 {len(cands)}개"
        else:
            tag = "OK"
        print(f"[MATCH] {sess:30s} -> {cands[0] if cands else '-':s}  [{tag}]")

    pd.DataFrame(match_rows).to_csv(os.path.join(args.outdir, "gt_match_table.csv"), index=False, encoding="utf-8-sig")

    if args.check_match_only:
        print(f"매칭 결과 저장: {os.path.join(args.outdir, 'gt_match_table.csv')}")
        return

    # ------------------------------------------------------------
    # 1. 모델 로드 (한 번만)
    # ------------------------------------------------------------
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, context_len, threshold_from_train = load_model(args.model_path, device)

    # ------------------------------------------------------------
    # 2. 파일별 실행 (한 파일이 실패해도 나머지는 계속)
    # ------------------------------------------------------------
    batch_rows = []
    pooled_details = []

    for i, (path, sess, sess_dir, cands) in enumerate(
        zip(args.input_csv, sessions, session_dirs, gt_candidates_per_file), start=1
    ):
        print(f"\n===== [{i}/{len(args.input_csv)}] {sess} =====")
        row = {"session": sess, "input_csv": path, "status": "ok", "error": "", "gt_dir": None}

        try:
            res = run_single(
                input_csv=path,
                outdir=os.path.join(args.outdir, sess_dir),
                args=args,
                model=model,
                context_len=context_len,
                threshold_from_train=threshold_from_train,
                device=device,
                gt_dir_candidates=cands,
            )
        except Exception as e:  # noqa: BLE001 - batch는 계속 진행
            row.update(status="error", error=f"{type(e).__name__}: {e}")
            print(f"[ERROR] {sess}: {row['error']}")
            batch_rows.append(row)
            continue

        row["gt_dir"] = res["summary"]["gt_dir"]
        row["calib_source"] = res["summary"]["calib_source"]
        row["calib_start_sec"] = res["summary"]["calib_start_sec"]
        row["calib_end_sec"] = res["summary"]["calib_end_sec"]
        bs = res["chunk_summary"]
        es = res["event_summary"]

        if bs is None:
            row["status"] = "no_gt"
        else:
            row.update({
                "num_evaluated_chunks": bs["num_evaluated_chunks"],
                "num_base_chunks": bs["num_evaluated_base_chunks"],
                "num_apnea_chunks": bs["num_evaluated_apnea_chunks"],
                "TP": bs["TP"], "TN": bs["TN"], "FP": bs["FP"], "FN": bs["FN"],
            })
            row.update({k: bs[k] for k in METRIC_KEYS})

            d = res["chunk_detail"]
            d = d[d["evaluated"]].copy()
            d.insert(0, "session", sess)
            pooled_details.append(d)

        if es is not None:
            row.update({
                "num_apnea_events": es["num_true_events"],
                "num_detected_events": es["num_detected_events"],
                "mean_onset_delay_sec": es["mean_onset_delay_sec"],
            })

        if bs is not None:
            print(f"[RESULT] {sess}: 청크 {bs['num_evaluated_chunks']}개, "
                  f"Acc {_fmt_pct(bs['accuracy'])}, Recall {_fmt_pct(bs['recall_sensitivity'])}, "
                  f"Spec {_fmt_pct(bs['specificity'])}, F1 {_fmt_pct(bs['f1_score'])}")
        else:
            print(f"[RESULT] {sess}: GT 없음 -> 정확도 계산 안 함 (예측 결과만 저장)")

        batch_rows.append(row)

    # ------------------------------------------------------------
    # 3. 전체 집계
    # ------------------------------------------------------------
    batch_df = pd.DataFrame(batch_rows)
    batch_csv = os.path.join(args.outdir, "batch_summary_per_file.csv")
    batch_df.to_csv(batch_csv, index=False, encoding="utf-8-sig")

    overall: Dict = {
        "model_path": args.model_path,
        "apnea_grace_sec": args.apnea_grace_sec,
        "calib_mode": args.calib_mode,
        "calib_max_seconds": args.calib_max_seconds,
        "chunk_sec": args.chunk_sec,
        "chunk_step_sec": args.chunk_step_sec,
        "post_apnea_sec": args.post_apnea_sec,
        "gt_apnea_ratio": args.gt_apnea_ratio,
        "pred_vote_ratio": args.pred_vote_ratio,
        "num_input_files": len(args.input_csv),
        "num_ok_with_gt": int((batch_df["status"] == "ok").sum()) if len(batch_df) else 0,
        "num_no_gt": int((batch_df["status"] == "no_gt").sum()) if len(batch_df) else 0,
        "num_error": int((batch_df["status"] == "error").sum()) if len(batch_df) else 0,
    }

    if pooled_details:
        pooled = pd.concat(pooled_details, ignore_index=True)
        pooled.to_csv(os.path.join(args.outdir, "all_chunkwise_detail.csv"), index=False, encoding="utf-8-sig")

        y_true = pooled["gt_label"].to_numpy().astype(int)
        y_pred = pooled["pred_label"].to_numpy(dtype=float).astype(int)

        # (1) pooled: 모든 파일의 평가 청크를 합쳐서 한 번에 계산 (청크가 많은 파일의 비중이 큼)
        overall["pooled_chunkwise"] = {"num_evaluated_chunks": int(len(pooled)), **_binary_metrics(y_true, y_pred)}

        # (2) macro: 파일별 지표의 평균 (파일마다 같은 비중)
        ok_rows = batch_df[batch_df["status"] == "ok"]
        overall["macro_mean_per_file"] = {
            k: (float(pd.to_numeric(ok_rows[k], errors="coerce").mean())
                if k in ok_rows and pd.to_numeric(ok_rows[k], errors="coerce").notna().any() else None)
            for k in METRIC_KEYS
        }

    with open(os.path.join(args.outdir, "batch_summary_overall.json"), "w", encoding="utf-8") as f:
        json.dump(overall, f, ensure_ascii=False, indent=2)

    # ------------------------------------------------------------
    # 4. 콘솔 요약 표
    # ------------------------------------------------------------
    print("\n" + "=" * 100)
    print(f"{'session':28s} {'status':7s} {'chunks':>6s} {'Acc':>7s} {'Prec':>7s} {'Recall':>7s} {'Spec':>7s} {'F1':>7s}")
    print("-" * 100)
    for _, r in batch_df.iterrows():
        if r["status"] == "ok":
            print(f"{r['session']:28s} {'ok':7s} {int(r['num_evaluated_chunks']):6d} "
                  f"{_fmt_pct(r['accuracy']):>7s} {_fmt_pct(r['precision']):>7s} "
                  f"{_fmt_pct(r['recall_sensitivity']):>7s} {_fmt_pct(r['specificity']):>7s} "
                  f"{_fmt_pct(r['f1_score']):>7s}")
        else:
            print(f"{r['session']:28s} {r['status']:7s} {str(r.get('error', ''))[:60]}")
    print("-" * 100)

    if "pooled_chunkwise" in overall:
        pb = overall["pooled_chunkwise"]
        mm = overall["macro_mean_per_file"]
        print(f"{'POOLED (전체 청크 합산)':28s} {'':7s} {pb['num_evaluated_chunks']:6d} "
              f"{_fmt_pct(pb['accuracy']):>7s} {_fmt_pct(pb['precision']):>7s} "
              f"{_fmt_pct(pb['recall_sensitivity']):>7s} {_fmt_pct(pb['specificity']):>7s} "
              f"{_fmt_pct(pb['f1_score']):>7s}")
        print(f"{'MACRO (파일별 평균)':28s} {'':7s} {'':6s} "
              f"{_fmt_pct(mm['accuracy']):>7s} {_fmt_pct(mm['precision']):>7s} "
              f"{_fmt_pct(mm['recall_sensitivity']):>7s} {_fmt_pct(mm['specificity']):>7s} "
              f"{_fmt_pct(mm['f1_score']):>7s}")
    print("=" * 100)
    print(f"파일 {overall['num_input_files']}개: 평가 {overall['num_ok_with_gt']}, "
          f"GT 없음 {overall['num_no_gt']}, 에러 {overall['num_error']}")
    print(f"Saved: {batch_csv}")
    print(f"Saved: {os.path.join(args.outdir, 'batch_summary_overall.json')}")
    print(f"Saved: {os.path.join(args.outdir, 'gt_match_table.csv')}")


if __name__ == "__main__":
    main()