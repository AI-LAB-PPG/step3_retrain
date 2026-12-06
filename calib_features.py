#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
calib_features.py
calibration 90초 파일 -> feature 계산. 학습(train_calib_classifier.py)과 판정(predict_calib.py)이
반드시 같은 코드로 feature를 만들도록 한 곳에 모은 모듈.
(1123_calib_feature_goodbad.py 의 feature 추출 부분과 동일한 코드)

사용
  from calib_features import load_module, read_cut, compute_features
  mod = load_module("test_code_v1.py")
  feats, log = compute_features(mod, read_cut(Path("base1.csv")), min_beats=20)
"""

from __future__ import annotations

import importlib.util
import sys
import warnings
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

FEATS5 = ["FO_SP_s", "Downstroke_vel", "HR_bpm", "RR_s", "QI"]
SHAPE5 = ["SP_DN_s", "Amp_SP", "Upstroke_vel", "Amp_DP", "DN_DP_s"]
WAVE_FEATS = FEATS5 + SHAPE5
STATS = ["mean", "sd", "cv"]
EXTRA = ["RR_rmssd_ms", "rr_jump_ratio", "missing_ratio", "beat_count_ratio", "dp_missing_ratio"]
EXTRA_DESC = {
    "RR_rmssd_ms": "beat-to-beat RR change (RMSSD, ms)",
    "rr_jump_ratio": "RR jumps >x1.6 or <x0.6 of local median",
    "missing_ratio": "max NaN ratio of 5 model features (before interp)",
    "beat_count_ratio": "detected beats / expected beats",
    "dp_missing_ratio": "beats without diastolic peak",
}
NEED_ATTRS = ["FS", "BEAT_FEATURES", "REF_QUERY_MIN_RR_SEC", "REF_QUERY_MAX_RR_SEC",
              "bandpass_filter", "robust_minmax", "detect_sp", "refine_sp_indices",
              "find_onset_before_peak", "find_notch_after_peak", "clean_fiducials", "Fiducials",
              "quality_index", "process_raw_to_beat_table_offline", "beat_table_to_seq_for_ref"]
DP_SEARCH_SEC = 0.45
DP_GUARD_BEFORE_NEXT_SP_SEC = 0.10


def feat_cols() -> List[str]:
    return [f"{f}__{s}" for f in WAVE_FEATS for s in STATS] + EXTRA


# ============================================================
# 모듈 / 파일
# ============================================================

def load_module(path: str):
    p = Path(path).resolve()
    if not p.is_file():
        raise FileNotFoundError(f"test module not found: {p}")
    spec = importlib.util.spec_from_file_location("calib_features_test_module", str(p))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    missing = [a for a in NEED_ATTRS if not hasattr(mod, a)]
    if missing:
        raise AttributeError(f"{p.name} 에 필요한 함수/상수가 없습니다: {missing}")
    if list(mod.BEAT_FEATURES) != FEATS5:
        raise ValueError(f"{p.name} 의 BEAT_FEATURES={mod.BEAT_FEATURES} 가 5-feature 버전이 아닙니다.")
    return mod


def find_segment_raw_dirs(root: str) -> Dict[str, Path]:
    result: Dict[str, Path] = {}
    root_path = Path(root)
    for p in [root_path] + list(root_path.rglob("raw")):
        if p.is_dir() and any(p.glob("base*.csv")):
            result[p.parent.name if p.name == "raw" else p.name] = p
    return result


def read_cut(path: Path) -> np.ndarray:
    df = pd.read_csv(path, encoding="utf-8-sig")
    df.columns = [c.strip() for c in df.columns]
    if "value" not in df.columns:
        raise ValueError(f"'value' column not found: {path}")
    return df["value"].astype(float).to_numpy()


# ============================================================
# beat 추출 (모듈의 process_raw_to_beat_table_offline 과 같은 루프 + 파형 컬럼)
# ============================================================

def find_dp(ppg_norm, dn, next_sp, fs) -> Optional[int]:
    """DN 뒤 0.45초 안, DN보다 높은 국소 최대 중 가장 높은 점 (손목 25Hz에서는 없는 경우 많음)."""
    if dn is None:
        return None
    hi = dn + int(round(DP_SEARCH_SEC * fs))
    if next_sp is not None:
        hi = min(hi, int(next_sp) - int(round(DP_GUARD_BEFORE_NEXT_SP_SEC * fs)))
    hi = min(hi, len(ppg_norm) - 2)
    ks = [k for k in range(dn + 1, hi + 1)
          if ppg_norm[k] >= ppg_norm[k - 1] and ppg_norm[k] > ppg_norm[k + 1] and ppg_norm[k] > ppg_norm[dn]]
    return int(max(ks, key=lambda k: ppg_norm[k])) if ks else None


def extract_beats(mod, raw: np.ndarray) -> Tuple[pd.DataFrame, Dict]:
    fs = float(mod.FS)
    info = {"n_sp_detected": 0}
    raw = np.asarray(raw, dtype=float)
    raw = raw[np.isfinite(raw)]
    if len(raw) < int(fs * 5):
        return pd.DataFrame(), info
    ppg = mod.bandpass_filter(raw, fs=fs, low=0.5, high=8.0)
    ppg_norm = mod.robust_minmax(ppg)
    diff = np.gradient(ppg_norm) * fs
    sp_idx = list(mod.refine_sp_indices(ppg_norm, mod.detect_sp(ppg_norm, fs, min_rr_sec=0.45, base_prom=0.03),
                                        fs, window_sec=0.08))
    info["n_sp_detected"] = len(sp_idx)
    if len(sp_idx) < 5:
        return pd.DataFrame(), info

    min_rr, max_rr = mod.REF_QUERY_MIN_RR_SEC, mod.REF_QUERY_MAX_RR_SEC
    rows, prev_sp, beat_idx = [], None, 0
    for j, sp in enumerate(sp_idx):
        fo = mod.find_onset_before_peak(ppg_norm, diff, sp, fs)
        dn = mod.find_notch_after_peak(ppg_norm, sp, fs)
        fid = mod.clean_fiducials(mod.Fiducials(FO=fo, SP=sp, DN=dn, DP=None), fs)

        def tdiff(a, b):
            return max(0.0, (b - a) / fs) if (a is not None and b is not None) else np.nan

        fo_sp_s = tdiff(fid.FO, fid.SP)
        amp_sp = float(ppg_norm[fid.SP] - ppg_norm[fid.FO]) if (fid.FO is not None and fid.SP is not None) else np.nan
        dn_v = float(np.nanmin(diff[fid.SP: fid.DN + 1])) \
            if (fid.SP is not None and fid.DN is not None and fid.DN > fid.SP) else np.nan
        qi = mod.quality_index(fid, {"FO_SP_time_s": fo_sp_s, "Amp_SP": amp_sp, "Downstroke_vel": dn_v}, ppg_norm, fs)

        rr_s = np.nan if prev_sp is None else (fid.SP - prev_sp) / fs
        if prev_sp is not None:
            if not np.isfinite(rr_s):
                rr_s = np.nan
            elif rr_s < min_rr:
                continue
            elif rr_s > max_rr:
                rr_s = np.nan
        hr = 60.0 / rr_s if (np.isfinite(rr_s) and rr_s > 0) else np.nan
        prev_sp = fid.SP

        up_v = float(np.nanmax(diff[fid.FO: fid.SP + 1])) \
            if (fid.FO is not None and fid.SP is not None and fid.SP > fid.FO) else np.nan
        dn_i = fid.DN if (fid.DN is not None and fid.SP is not None and fid.DN > fid.SP) else None
        dp = find_dp(ppg_norm, dn_i, sp_idx[j + 1] if j + 1 < len(sp_idx) else None, fs)
        rows.append({
            "FO_SP_s": fo_sp_s, "Downstroke_vel": dn_v, "HR_bpm": hr, "RR_s": rr_s, "QI": qi,
            "sp_sample": int(fid.SP), "beat_idx": beat_idx,
            "SP_DN_s": tdiff(fid.SP, fid.DN), "Amp_SP": amp_sp, "Upstroke_vel": up_v,
            "Amp_DP": float(ppg_norm[dp] - ppg_norm[dn_i]) if dp is not None else np.nan,
            "DN_DP_s": tdiff(dn_i, dp) if dp is not None else np.nan,
            "dp_missing": dp is None,
        })
        beat_idx += 1
    return pd.DataFrame(rows), info


def matches_module(mod, raw: np.ndarray, bt: pd.DataFrame) -> bool:
    ref = mod.process_raw_to_beat_table_offline(np.asarray(raw, dtype=float), fs=mod.FS)
    if len(ref) != len(bt):
        return False
    return all(np.allclose(ref[c].to_numpy(dtype=float), bt[c].to_numpy(dtype=float), equal_nan=True)
               for c in FEATS5 + ["sp_sample"]) if len(ref) else True


# ============================================================
# feature 계산
# ============================================================

def mean_sd_cv(x: np.ndarray, prefix: str, out: Dict, min_n: int):
    x = x[np.isfinite(x)]
    if len(x) < min_n:
        for s in STATS:
            out[f"{prefix}__{s}"] = np.nan
        return
    m, sd = float(np.mean(x)), float(np.std(x))
    out[f"{prefix}__mean"] = m
    out[f"{prefix}__sd"] = sd
    out[f"{prefix}__cv"] = sd / abs(m) if abs(m) > 1e-9 else np.nan


def compute_features(mod, raw: np.ndarray, min_beats: int = 20) -> Tuple[Dict, Dict]:
    fs = float(mod.FS)
    out: Dict = {c: np.nan for c in feat_cols()}
    dur = len(raw) / fs
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        bt, info = extract_beats(mod, raw)
        log = {"n_beats": int(len(bt)), "module_match": matches_module(mod, raw, bt), **info}
        if len(bt) < min_beats:
            return out, log

        # 모델 입력 5개: 모델이 실제로 쓰는 보간된 ref_seq (mean = ref_mu, sd = ref_sd)
        seq = mod.beat_table_to_seq_for_ref(bt[FEATS5 + ["sp_sample", "beat_idx"]])
        seq = np.asarray(seq[0] if isinstance(seq, tuple) else seq, dtype=float)
        for i, f in enumerate(FEATS5):
            mean_sd_cv(seq[:, i], f, out, min_beats)
        # 파형 5개: beat table 그대로 (DP는 찾은 beat만)
        for f in SHAPE5:
            mean_sd_cv(bt[f].to_numpy(dtype=float), f, out, min_beats)

        # 보조
        rr = bt["RR_s"].to_numpy(dtype=float) * 1000.0
        med = pd.Series(rr).rolling(5, min_periods=3).median().shift(1).to_numpy()
        ratio = rr / med
        fin = np.isfinite(ratio)
        out["rr_jump_ratio"] = float(np.mean((ratio[fin] > 1.6) | (ratio[fin] < 0.6))) if fin.sum() else np.nan
        nn = np.isfinite(rr) & ~(fin & ((ratio > 1.2) | (ratio < 0.8)))      # 국소 중앙 ±20% 밖 = 비정상 beat
        d = (rr[1:] - rr[:-1])[nn[1:] & nn[:-1]]
        out["RR_rmssd_ms"] = float(np.sqrt(np.mean(d ** 2))) if len(d) >= 10 else np.nan
        out["missing_ratio"] = float(max(bt[f].isna().mean() for f in FEATS5))
        hr_med = float(np.nanmedian(bt["HR_bpm"])) if bt["HR_bpm"].notna().any() else np.nan
        out["beat_count_ratio"] = len(bt) / (dur * hr_med / 60.0) if np.isfinite(hr_med) and hr_med > 0 else np.nan
        out["dp_missing_ratio"] = float(bt["dp_missing"].mean())
    return out, log