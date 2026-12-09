#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
select_train_sessions.py
==========================
캘브 모델로 워치7 전체 데이터(= final_test_data 제외)의 calibration 품질을 session 단위로 판정해서
final apnea 모델의 train 후보 session을 뽑는다.

사용 구간 (--max_idx, 기본 3)
-----------------------------
base4, base5 / apnea4, apnea5 ... 는 특수자세 구간이라 쓰지 않는다.
번호가 --max_idx 이하인 baseN / apneaN 만 판정 후보, pair 수, train_data_root 복사에 반영한다.
(--max_idx 0 이면 제한 없음 = 예전 동작)

판정 방식
---------
1) 후보 calibration
   session 폴더의 raw/ 안에 있는 cali 파일 + base1..max_idx 파일.
   (train 코드는 baseN을 reference로 쓰고, test는 cali(없으면 base1)를 쓰므로 둘 다 후보로 본다)
2) 후보 판정
   각 파일 앞 --calib_seconds(기본 90초)로 캘브 feature 계산 -> p_good.
   (6_eval / 8_compare 와 같은 방식)
3) session 점수
   판정 가능한 후보들의 p_good 중앙값(--agg median, 기본).
   mean / vote(과반수)도 함께 계산해서 저장한다.
4) 포함 규칙 (--rule)
   - posture_q (기본) : 자세(l/s)별로 session 점수 하위 --drop_frac 만큼 제외.
                         캘브 판정이 자세와 거의 겹치기 때문에 train이 lay로 쏠리는 것을 막는다.
   - threshold        : session 점수 >= 캘브 threshold 이면 포함.
   - hybrid           : lay 는 점수 < --hybrid_min_score_l(0.45) 인 확실히 나쁜 것만 제외,
                         stand 는 하위 --hybrid_drop_frac_s(30%) 제외.
   세 규칙 결과는 항상 모두 저장된다. --rule 은 train_sessions.txt / train_data_root 에 쓸 규칙만 고른다.
   판정불가 session 처리(--unjudgeable)는 세 규칙에 똑같이 적용된다.

제외 규칙
---------
- --test_root(final_test_data) 아래 경로에 나오는 session 이름(예: 1030_lhh_l)은 전부 제외.
  같은 사람(날짜_이름)의 다른 자세 session도 함께 제외 (사람 단위 분리).
- 날짜가 다른 session은 이니셜이 같아도 다른 session으로 취급한다 (제외/경고 없음).

출력 (--outdir)
--------------
  candidates.csv         : 후보 파일별 p_good / 판정 / feature
  sessions.csv           : session별 점수, 세 규칙 결과(include_threshold/posture_q/hybrid), 최종 include, pair 수
  train_sessions.txt     : 최종(--rule) 포함 session 이름 (한 줄에 하나)
  train_sessions_<rule>.txt : 규칙별 포함 session 이름 (threshold / posture_q / hybrid)
  rule_comparison.csv    : 규칙별 x 자세별 session / pair / 사람 수, coverage
  excluded_test_sessions.txt
  ref_quality.json       : session별 baseN/cali 판정 (나중에 bad base를 reference에서만 빼고 싶을 때)
  summary.json           : 실행 설정 + 자세별 통계
  plots/session_overview_posture_q.png, session_overview_hybrid.png
                              : 자세별 session 한 줄씩 - 후보 p_good, session 점수, 포함/제외, 컷 위치
  plots/candidate_heatmap.png : session x 후보(cali, base1..) p_good 히트맵
  plots/score_hist.png        : 자세별 session 점수 분포 + threshold
  plots/rule_summary.png      : 규칙별(threshold / posture_q) 남는 session, pair 수
  train_data_root/       : (--copy_root) 포함 session의 raw/ 를 복사한 폴더
                           (base/apnea 는 번호 <= --max_idx 만 복사, 나머지 파일은 그대로)
                           -> train 코드에 --data_root 로 바로 넣으면 된다

실행 예
-------
python select_train_sessions.py ^
  --data_root "D:\\watch7_pyppgdb_algorithm" ^
  --test_root "D:\\final_test_data" ^
  --calib_model "4_calib_classifier_beat\\calib_classifier.joblib" ^
  --test_module "C:\\Users\\user\\PycharmProjects\\step1_apnea_model\\test_code.py" ^
  --outdir train_selection --copy_root

python train_code.py --data_root train_selection\\train_data_root --outdir final_model
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
import os
import re
import shutil
import sys
import warnings
from pathlib import Path
from types import SimpleNamespace
from typing import Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd

SESSION_RE = re.compile(r"(?<![0-9A-Za-z])(\d{4}_[A-Za-z]+_[lsLS])(?![A-Za-z])")
CALI_FILE_RE = re.compile(r"^cali(?:b|bration)?\d*\.csv$", re.IGNORECASE)
BASE_FILE_RE = re.compile(r"^base(\d+)\.csv$", re.IGNORECASE)
APNEA_FILE_RE = re.compile(r"^apnea(\d+)\.csv$", re.IGNORECASE)


# ============================================================
# 유틸
# ============================================================

def load_module(path: str, name: str):
    p = Path(path).resolve()
    if not p.is_file():
        raise FileNotFoundError(f"module not found: {p}")
    spec = importlib.util.spec_from_file_location(name, str(p))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def person_of(session: str) -> str:
    """0903_yjh_l -> 0903_yjh (train 코드 extract_person_id 와 같은 규칙)"""
    parts = session.split("_")
    return f"{parts[0]}_{parts[1]}" if len(parts) >= 2 else session


def name_of(session: str) -> str:
    """0903_yjh_l -> yjh (날짜 뺀 이름)"""
    parts = session.split("_")
    return parts[1].lower() if len(parts) >= 2 else session.lower()


def posture_of(session: str) -> str:
    s = session.lower()
    return "l" if s.endswith("_l") else ("s" if s.endswith("_s") else "?")


def read_value(path: Path, cf) -> np.ndarray:
    if hasattr(cf, "read_cut"):
        return np.asarray(cf.read_cut(path), dtype=float)
    df = pd.read_csv(path, encoding="utf-8-sig")
    df.columns = [c.strip() for c in df.columns]
    return df["value"].astype(float).to_numpy()


def compute_features(cf, feat_mod, raw: np.ndarray, min_beats: int):
    """calib_features 버전에 따라 min_beats= / args 둘 다 받아준다."""
    try:
        return cf.compute_features(feat_mod, raw, min_beats=min_beats)
    except TypeError:
        return cf.compute_features(feat_mod, raw, SimpleNamespace(min_beats=min_beats))


# ============================================================
# 데이터 스캔
# ============================================================

def scan_sessions(data_root: str) -> Dict[str, Path]:
    """data_root 아래 'raw' 폴더 중 base/apnea 파일이 있는 것 -> {session 이름: raw 경로}"""
    root = Path(data_root)
    found: Dict[str, Path] = {}
    dup: List[str] = []
    for raw in sorted(root.rglob("raw")):
        if not raw.is_dir():
            continue
        names = [f.name for f in raw.iterdir() if f.is_file()]
        if not any(BASE_FILE_RE.match(n) for n in names):
            continue
        sess = raw.parent.name
        if sess in found:
            dup.append(sess)
            continue
        found[sess] = raw
    for s in dup:
        print(f"[WARN] 같은 session 이름이 여러 곳에 있음 (첫 번째만 사용): {s}")
    return found


def collect_test_sessions(test_root: str) -> List[str]:
    """final_test_data 아래 모든 폴더/파일 경로에서 session 이름(MMDD_name_l|s)을 뽑는다."""
    names = set()
    for p in Path(test_root).rglob("*"):
        for part in p.relative_to(test_root).parts:
            for m in SESSION_RE.finditer(part):
                names.add(m.group(1))
    return sorted(names, key=str.lower)


def seg_index(name: str) -> Optional[int]:
    """base3.csv / apnea3.csv -> 3, 그 외 None"""
    m = BASE_FILE_RE.match(name) or APNEA_FILE_RE.match(name)
    return int(m.group(1)) if m else None


def use_file(name: str, max_idx: int) -> bool:
    """baseN / apneaN 은 N <= max_idx 일 때만 사용 (max_idx <= 0 이면 제한 없음). 그 외 파일은 항상 True."""
    k = seg_index(name)
    return k is None or max_idx <= 0 or k <= max_idx


def list_raw_files(raw: Path, max_idx: int = 0) -> Dict:
    cali, base, apnea, skipped = [], {}, {}, []
    for f in sorted(raw.iterdir()):
        if not f.is_file():
            continue
        n = f.name
        if not use_file(n, max_idx):
            skipped.append(n)
            continue
        if CALI_FILE_RE.match(n):
            cali.append(f)
        elif BASE_FILE_RE.match(n):
            base[int(BASE_FILE_RE.match(n).group(1))] = f
        elif APNEA_FILE_RE.match(n):
            apnea[int(APNEA_FILE_RE.match(n).group(1))] = f
    return {"cali": cali, "base": base, "apnea": apnea, "skipped": skipped}


# ============================================================
# 판정
# ============================================================

def judge_file(path: Path, cf, feat_mod, bundle, thr: float, fs: float, calib_seconds: float) -> Dict:
    feats = bundle["features"]
    rec = {"p_good": np.nan, "decision": "판정불가", "judge_note": "", "n_beats": 0}
    try:
        raw = read_value(path, cf)
    except Exception as e:  # noqa: BLE001
        rec["judge_note"] = f"읽기 실패: {e}"
        return rec
    raw = raw[np.isfinite(raw)]
    rec["file_sec"] = round(len(raw) / fs, 1)
    if calib_seconds and calib_seconds > 0:
        raw = raw[: int(round(calib_seconds * fs))]
    rec["judged_sec"] = round(len(raw) / fs, 1)
    if len(raw) < int(5 * fs):
        rec["judge_note"] = "신호가 너무 짧음"
        return rec
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fv, log = compute_features(cf, feat_mod, raw, int(bundle["min_beats"]))
    x = np.array([fv.get(f, np.nan) for f in feats], dtype=float)
    rec.update({f"feat_{f}": v for f, v in zip(feats, x)})
    rec["n_beats"] = int(log.get("n_beats", 0))
    rec["module_match"] = log.get("module_match")
    if rec["n_beats"] < bundle["min_beats"] or not np.isfinite(x).all():
        rec["judge_note"] = f"beat {rec['n_beats']}개 또는 feature 결측"
        return rec
    rng = bundle.get("train_range", {}) or {}
    out_rng = [f for f, v in zip(feats, x) if f in rng and not (rng[f][0] <= v <= rng[f][1])]
    if out_rng:
        rec["judge_note"] = "학습 범위 밖: " + ",".join(out_rng)
    p = float(bundle["pipeline"].predict_proba(x.reshape(1, -1))[0, 1])
    rec["p_good"] = p
    rec["decision"] = "good" if p >= thr else "bad"
    return rec


def session_scores(cand: pd.DataFrame, thr: float) -> Dict:
    ok = cand[np.isfinite(cand["p_good"])]
    p = ok["p_good"].to_numpy(float)
    n_good = int((p >= thr).sum())
    return {
        "n_cand": len(cand),
        "n_judged": len(ok),
        "n_good": n_good,
        "n_bad": len(ok) - n_good,
        "cand_good": ";".join(ok.loc[ok["p_good"] >= thr, "cand"]),
        "cand_bad": ";".join(ok.loc[ok["p_good"] < thr, "cand"]),
        "p_good_median": float(np.median(p)) if len(p) else np.nan,
        "p_good_mean": float(np.mean(p)) if len(p) else np.nan,
        "p_good_min": float(np.min(p)) if len(p) else np.nan,
        "p_good_max": float(np.max(p)) if len(p) else np.nan,
        "vote_good_ratio": n_good / len(p) if len(p) else np.nan,
    }


def apply_rules(s: pd.DataFrame, thr: float, agg: str, drop_frac: float,
                hybrid_min_score_l: float = 0.45, hybrid_drop_frac_s: float = 0.3) -> pd.DataFrame:
    col = {"median": "p_good_median", "mean": "p_good_mean", "vote": "vote_good_ratio"}[agg]
    cut = 0.5 if agg == "vote" else thr
    s = s.copy()
    s["score"] = s[col]
    judged = np.isfinite(s["score"])
    # 규칙 1: threshold (vote 는 과반수 > 0.5, 동점은 bad 쪽)
    s["include_threshold"] = np.where(judged, (s["score"] > cut) if agg == "vote" else (s["score"] >= cut), np.nan)
    # 규칙 2: 자세별 하위 drop_frac 제외
    s["include_posture_q"] = np.nan
    s["posture_rank_pct"] = np.nan
    for post, g in s[judged].groupby("posture"):
        n_drop = int(math.floor(len(g) * drop_frac + 1e-9))
        order = g.sort_values(["score", "session"]).index        # 낮은 점수부터
        drop = set(order[:n_drop])
        s.loc[g.index, "include_posture_q"] = [0.0 if i in drop else 1.0 for i in g.index]
        s.loc[g.index, "posture_rank_pct"] = g["score"].rank(pct=True)
    # 규칙 3: hybrid - lay 는 점수 < hybrid_min_score_l 만 제외, stand(그 외 자세)는 하위 hybrid_drop_frac_s 제외
    s["include_hybrid"] = np.nan
    for post, g in s[judged].groupby("posture"):
        if post == "l":
            s.loc[g.index, "include_hybrid"] = (g["score"] >= hybrid_min_score_l).astype(float)
        else:
            n_drop = int(math.floor(len(g) * hybrid_drop_frac_s + 1e-9))
            drop = set(g.sort_values(["score", "session"]).index[:n_drop])
            s.loc[g.index, "include_hybrid"] = [0.0 if i in drop else 1.0 for i in g.index]
    return s


RULES = ["threshold", "posture_q", "hybrid"]


def rule_label(rule: str, thr: float, args) -> str:
    return {"threshold": f"threshold (점수 >= {thr:.2f})",
            "posture_q": f"posture_q (자세별 하위 {args.drop_frac:.0%} 제외)",
            "hybrid": f"hybrid (lay 점수 < {args.hybrid_min_score_l:.2f} 제외, stand 하위 {args.hybrid_drop_frac_s:.0%} 제외)"}[rule]


def finalize_rule(s: pd.DataFrame, rule: str, unj: np.ndarray, unjudgeable: str) -> pd.Series:
    """규칙 결과 + 판정불가 처리 + pair 없는 session 제외 -> bool"""
    inc = s[f"include_{rule}"].map({1.0: True, 0.0: False})
    inc[unj] = unjudgeable == "keep"
    inc[(s["n_pairs"] == 0).to_numpy(bool)] = False
    return inc.fillna(False).astype(bool)


# ============================================================
# 출력 / 요약
# ============================================================

def stats_table(s: pd.DataFrame, inc_col: str) -> pd.DataFrame:
    rows = []
    for post in ["l", "s", "?", "ALL"]:
        g = s if post == "ALL" else s[s["posture"] == post]
        if g.empty:
            continue
        k = g[g[inc_col] == True]  # noqa: E712
        rows.append({
            "posture": post,
            "sessions": len(g), "kept_sessions": len(k),
            "pairs": int(g["n_pairs"].sum()), "kept_pairs": int(k["n_pairs"].sum()),
            "persons": g["person_id"].nunique(), "kept_persons": k["person_id"].nunique(),
            "coverage_sessions": len(k) / len(g) if len(g) else np.nan,
        })
    return pd.DataFrame(rows)


# ============================================================
# 시각화
# ============================================================
C_KEEP, C_EXCL, C_NA, INK, INK2, GRID = "#2a78d6", "#eb6834", "#9a9893", "#0b0b0b", "#52514e", "#e1e0d9"
POST_NAME = {"l": "lay", "s": "stand", "?": "unknown"}


def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK2,
                         "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False,
                         "axes.spines.right": False})
    return plt


def plot_session_overview(s: pd.DataFrame, cand: pd.DataFrame, thr: float, args, path: Path, rule: str):
    """자세별 패널: session 한 줄 = 후보 p_good(작은 점) + 범위(회색 선) + session 점수(큰 점, 색 = 포함 여부)"""
    plt = _plt()
    from matplotlib.lines import Line2D
    posts = [p for p in ["l", "s", "?"] if (s["posture"] == p).any()]
    n_max = max((s["posture"] == p).sum() for p in posts)
    fig, axes = plt.subplots(1, len(posts), figsize=(6.2 * len(posts), max(4.0, 0.19 * n_max + 1.6)), squeeze=False)
    cand = cand.copy()
    cand["kind"] = np.where(cand["cand"].str.startswith("cali"), "cali", "base")
    for ax, post in zip(axes[0], posts):
        g = s[s["posture"] == post].copy()
        g["_sort"] = g["score"].fillna(-1)
        g = g.sort_values(["_sort", "session"], ascending=[True, True]).reset_index(drop=True)   # 아래 = 낮은 점수
        for y, r in g.iterrows():
            c = cand[cand["session"] == r["session"]]
            ok = c[np.isfinite(c["p_good"])]
            if len(ok):
                ax.plot([ok["p_good"].min(), ok["p_good"].max()], [y, y], color=GRID, lw=2.2, zorder=1, solid_capstyle="round")
                for kind, mk in [("base", "o"), ("cali", "D")]:
                    k = ok[ok["kind"] == kind]
                    ax.scatter(k["p_good"], [y] * len(k), s=12, marker=mk, facecolor="white", edgecolor=INK2, lw=0.7, zorder=2)
            if np.isfinite(r["score"]):
                col = C_KEEP if r[f"include_{rule}"] else C_EXCL
                ax.scatter([r["score"]], [y], s=46, color=col, edgecolor="white", lw=0.8, zorder=3)
                ax.text(1.005, y, f"good {r['n_good']}/{r['n_judged']}  pairs {r['n_pairs']}", transform=ax.get_yaxis_transform(),
                        va="center", fontsize=6.5, color=INK2)
            else:
                ax.text(0.01, y, "unjudgeable", transform=ax.get_yaxis_transform(), va="center", fontsize=6.5, color=C_NA)
        ax.axvline(thr, color=INK, ls="--", lw=0.9, zorder=0)
        ax.text(thr, len(g) - 0.3, f" threshold {thr:.2f}", fontsize=7, color=INK, va="bottom")
        judged_g = np.isfinite(g["score"])
        frac = {"posture_q": args.drop_frac, "hybrid": args.hybrid_drop_frac_s if post != "l" else None}.get(rule)
        if rule in ("posture_q", "hybrid") and frac is not None:
            n_drop = int((judged_g & ~g[f"include_{rule}"]).sum())
            n_unj = int((~judged_g).sum())
            if 0 < n_drop < len(g):
                yline = n_unj + n_drop - 0.5
                ax.axhline(yline, color=C_EXCL, ls=":", lw=1.0)
                ax.text(0.0, yline + 0.05, f" bottom {frac:.0%} cut", transform=ax.get_yaxis_transform(),
                        fontsize=7, color=C_EXCL, va="bottom")
        if rule == "hybrid" and post == "l":
            ax.axvline(args.hybrid_min_score_l, color=C_EXCL, ls=":", lw=1.0)
            ax.text(args.hybrid_min_score_l, -0.6, f" cut {args.hybrid_min_score_l:.2f}", fontsize=7, color=C_EXCL)
        ax.set_yticks(range(len(g)))
        ax.set_yticklabels(g["session"], fontsize=6.5)
        ax.set_ylim(-0.8, len(g) - 0.2 + 0.8)
        ax.set_xlabel("p_good")
        ax.grid(axis="x", color=GRID, lw=0.6)
        inc = g[f"include_{rule}"].astype(bool)
        k = int(inc.sum())
        ax.set_title(f"{POST_NAME.get(post, post)}: kept {k}/{len(g)} sessions, "
                     f"{int(g.loc[inc, 'n_pairs'].sum())}/{int(g['n_pairs'].sum())} pairs", fontsize=9, color=INK)
    handles = [Line2D([], [], marker="o", ls="", color=C_KEEP, label="session score (kept)"),
               Line2D([], [], marker="o", ls="", color=C_EXCL, label="session score (removed)"),
               Line2D([], [], marker="o", ls="", mfc="white", mec=INK2, ms=4, label="base candidate"),
               Line2D([], [], marker="D", ls="", mfc="white", mec=INK2, ms=4, label="cali candidate"),
               Line2D([], [], color=GRID, lw=2.2, label="candidate range")]
    fig.legend(handles=handles, loc="upper center", ncol=5, frameon=False, fontsize=8, bbox_to_anchor=(0.5, 1.0))
    fig.suptitle(f"Session calibration judgement (score = {args.agg} p_good, rule = {rule}{' *final' if rule == args.rule else ''})", y=1.0 + 0.25 / fig.get_figheight(),
                 fontsize=10, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.35 / fig.get_figheight()))
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_rule_summary(s: pd.DataFrame, args, path: Path):
    """자세별 전체 vs 규칙 A/B 통과 수 (session, pair)"""
    plt = _plt()
    posts = [p for p in ["l", "s"] if (s["posture"] == p).any()] + ["ALL"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    for ax, unit in zip(axes, ["sessions", "pairs"]):
        def cnt(g, col=None):
            g = g if col is None else g[g[col] == True]  # noqa: E712
            return len(g) if unit == "sessions" else int(g["n_pairs"].sum())
        x = np.arange(len(posts))
        bars = [("all", None, GRID), ("threshold", "include_threshold", "#c9dcf2"),
                (f"posture_q ({args.drop_frac:.0%})", "include_posture_q", "#7aa9e2"),
                (f"hybrid (l<{args.hybrid_min_score_l:.2f}, s {args.hybrid_drop_frac_s:.0%})", "include_hybrid", "#1c5bb0")]
        w = 0.2
        for i, (lab, col, c) in enumerate(bars):
            vals = [cnt(s if p == "ALL" else s[s["posture"] == p], col) for p in posts]
            b = ax.bar(x + (i - 1.5) * w, vals, w, color=c, label=lab + (" *final" if col == f"include_{args.rule}" else ""))
            for rect, v in zip(b, vals):
                ax.text(rect.get_x() + rect.get_width() / 2, v, str(v), ha="center", va="bottom", fontsize=7, color=INK2)
        ax.set_xticks(x)
        ax.set_xticklabels([POST_NAME.get(p, p) for p in posts])
        ax.set_title(unit, fontsize=9, color=INK)
        ax.grid(axis="y", color=GRID, lw=0.6)
        ax.set_axisbelow(True)
    axes[0].legend(frameon=False, fontsize=8)
    fig.suptitle("How many sessions / pairs each rule keeps", fontsize=10, color=INK)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_score_hist(s: pd.DataFrame, thr: float, args, path: Path):
    """자세별 session 점수 분포 + threshold"""
    plt = _plt()
    ok = s[np.isfinite(s["score"])]
    if ok.empty:
        return
    fig, ax = plt.subplots(figsize=(7, 3.4))
    bins = np.linspace(min(ok["score"].min(), thr) - 0.01, max(ok["score"].max(), thr) + 0.01, 26)
    for post, c in [("l", C_KEEP), ("s", C_EXCL), ("?", C_NA)]:
        g = ok[ok["posture"] == post]
        if len(g):
            ax.hist(g["score"], bins=bins, histtype="stepfilled", alpha=0.35, color=c,
                    label=f"{POST_NAME[post]} (n={len(g)}, median {g['score'].median():.3f})")
            ax.hist(g["score"], bins=bins, histtype="step", color=c, lw=1.2)
    ax.axvline(thr, color=INK, ls="--", lw=0.9)
    ax.text(thr, ax.get_ylim()[1] * 0.95, f" threshold {thr:.2f}", fontsize=7, va="top")
    ax.set_xlabel(f"session score ({args.agg} p_good)")
    ax.set_ylabel("sessions")
    ax.legend(frameon=False, fontsize=8)
    ax.grid(axis="y", color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    ax.set_title("Session score distribution by posture", fontsize=10, color=INK)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_candidate_heatmap(s: pd.DataFrame, cand: pd.DataFrame, thr: float, path: Path):
    """session x 후보(cali, base1..) p_good 히트맵. 판정불가 = 회색"""
    plt = _plt()
    from matplotlib.colors import TwoSlopeNorm
    ok = cand.copy()
    if ok.empty:
        return
    order_c = sorted(ok["cand"].unique(), key=lambda c: (0 if c.startswith("cali") else 1,
                                                          int(re.sub(r"\D", "", c) or 0), c))
    s2 = s.copy()
    s2["_sort"] = s2["score"].fillna(-1)
    order_s = s2.sort_values(["posture", "_sort"], ascending=[True, False])["session"].tolist()
    m = ok.pivot_table(index="session", columns="cand", values="p_good", aggfunc="first").reindex(index=order_s, columns=order_c)
    vals = m.to_numpy(float)
    fin = vals[np.isfinite(vals)]
    lo, hi = (min(fin.min(), thr - 1e-3), max(fin.max(), thr + 1e-3)) if fin.size else (0, 1)
    fig, ax = plt.subplots(figsize=(1.1 * len(order_c) + 3.2, max(3.5, 0.16 * len(order_s) + 1.4)))
    cmap = plt.get_cmap("RdBu").copy()
    cmap.set_bad("#d9d8d3")
    im = ax.imshow(np.ma.masked_invalid(vals), aspect="auto", cmap=cmap, norm=TwoSlopeNorm(vcenter=thr, vmin=lo, vmax=hi))
    ax.set_xticks(range(len(order_c)))
    ax.set_xticklabels(order_c)
    ax.set_yticks(range(len(order_s)))
    inc = s.set_index("session")["include"]
    ax.set_yticklabels([("" if inc.get(x, False) else "x ") + x for x in order_s], fontsize=6)
    for lab in ax.get_yticklabels():
        if lab.get_text().startswith("x "):
            lab.set_color(C_EXCL)
    post = s.set_index("session").reindex(order_s)["posture"].to_numpy()
    for i in range(1, len(post)):
        if post[i] != post[i - 1]:
            ax.axhline(i - 0.5, color=INK, lw=1.2)
    cb = fig.colorbar(im, ax=ax, fraction=0.05, pad=0.02)
    cb.set_label(f"p_good (white = threshold {thr:.2f})")
    ax.set_title("Candidate p_good per session (sorted by posture, then score; x = removed, grey = no file or unjudgeable)", fontsize=9, color=INK)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def make_plots(s: pd.DataFrame, cand: pd.DataFrame, thr: float, args, out: Path):
    pdir = out / "plots"
    pdir.mkdir(parents=True, exist_ok=True)
    jobs = [(f"session_overview_{r}.png", (lambda rr: (lambda p: plot_session_overview(s, cand, thr, args, p, rr)))(r))
            for r in ("posture_q", "hybrid")]
    jobs += [
            ("rule_summary.png", lambda p: plot_rule_summary(s, args, p)),
            ("score_hist.png", lambda p: plot_score_hist(s, thr, args, p)),
            ("candidate_heatmap.png", lambda p: plot_candidate_heatmap(s, cand, thr, p))]
    for name, fn in jobs:
        try:
            fn(pdir / name)
        except Exception as e:  # noqa: BLE001 - 그림 실패해도 결과는 저장
            print(f"[WARN] 그림 실패 {name}: {type(e).__name__}: {e}")
    print(f"[PLOT] {pdir.resolve()}")


def copy_root(s: pd.DataFrame, inc_col: str, raw_dirs: Dict[str, Path], dst: Path, overwrite: bool,
              max_idx: int = 0):
    """포함 session의 raw/ 복사. baseN/apneaN 은 N <= max_idx 만 (특수자세 base4/5 등 제외)."""
    if dst.exists():
        if not overwrite:
            raise SystemExit(f"[ERROR] {dst} 가 이미 있습니다. --overwrite 로 덮어쓰거나 다른 --outdir 를 쓰세요.")
        shutil.rmtree(dst)
    dst.mkdir(parents=True)
    n_skip = 0
    for sess in s.loc[s[inc_col], "session"]:
        src = raw_dirs[sess]
        out_raw = dst / sess / "raw"
        out_raw.mkdir(parents=True)
        for f in sorted(src.iterdir()):
            if not f.is_file():
                continue
            if use_file(f.name, max_idx):
                shutil.copy2(f, out_raw / f.name)
            else:
                n_skip += 1
    print(f"[COPY] {dst}: session {int(s[inc_col].sum())}개"
          + (f", base/apnea 번호 > {max_idx} 파일 {n_skip}개 제외" if max_idx > 0 else ""))


def main():
    ap = argparse.ArgumentParser(description="캘브 모델로 session별 calibration 품질 판정 -> final 모델 train 후보 선정")
    ap.add_argument("--data_root", required=True, help="워치7 전체 데이터 폴더 (<session>/raw/{cali,baseN,apneaN}.csv)")
    ap.add_argument("--test_root", required=True, help="final_test_data 폴더 (여기 나오는 session은 제외)")
    ap.add_argument("--calib_model", required=True, help="calib_classifier.joblib")
    ap.add_argument("--calib_features", default=None, help="기본: 이 스크립트 폴더의 calib_features.py")
    ap.add_argument("--test_module", default=None, help="캘브 feature 계산 모듈 (기본: joblib에 저장된 학습 때 경로)")
    ap.add_argument("--outdir", default="9_train_selection")
    ap.add_argument("--threshold", type=float, default=None, help="캘브 threshold (기본: 학습 때 값)")
    ap.add_argument("--calib_seconds", type=float, default=90.0, help="각 후보 파일 앞 몇 초로 판정할지 (학습 = 90)")
    ap.add_argument("--no_cali_candidate", action="store_true", help="cali 파일은 후보에서 빼고 baseN만 사용")
    ap.add_argument("--max_idx", type=int, default=3,
                    help="baseN/apneaN 중 N <= max_idx 만 사용 (기본 3: base4/5 등 특수자세 제외). 0 = 제한 없음")
    ap.add_argument("--agg", choices=["median", "mean", "vote"], default="median", help="session 점수 (기본 median)")
    ap.add_argument("--rule", choices=["threshold", "posture_q", "hybrid"], default="posture_q",
                    help="최종 include(train_sessions.txt, train_data_root)에 쓸 규칙. 세 규칙 결과는 항상 모두 저장")
    ap.add_argument("--drop_frac", type=float, default=0.3, help="posture_q: 자세별 하위 몇 %% 를 뺄지 (기본 0.3)")
    ap.add_argument("--hybrid_min_score_l", type=float, default=0.45, help="hybrid: lay 는 이 점수 미만만 제외 (기본 0.45)")
    ap.add_argument("--hybrid_drop_frac_s", type=float, default=0.3, help="hybrid: stand 는 하위 몇 %% 제외 (기본 0.3)")
    ap.add_argument("--unjudgeable", choices=["keep", "exclude"], default="keep", help="판정불가 session 처리")
    ap.add_argument("--copy_root", action="store_true", help="최종 규칙 포함 session raw/ 를 outdir/train_data_root 로 복사")
    ap.add_argument("--copy_all_rules", action="store_true",
                    help="--copy_root 와 함께: 다른 규칙도 outdir/train_data_root_<rule> 로 복사")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--no_plot", action="store_true", help="그림 생략")
    args = ap.parse_args()

    out = Path(args.outdir)
    out.mkdir(parents=True, exist_ok=True)
    here = Path(__file__).resolve().parent

    # ---- 모듈 / 캘브 모델 ----
    cf = load_module(args.calib_features or str(here / "calib_features.py"), "calib_features")
    bundle = joblib.load(args.calib_model)
    thr = float(args.threshold if args.threshold is not None else bundle["threshold"])
    feat_path = args.test_module or bundle.get("test_module")
    if not feat_path or not os.path.isfile(feat_path):
        raise SystemExit(f"[ERROR] feature 모듈을 찾을 수 없습니다: {feat_path}\n"
                         f"        --test_module 로 캘브 학습 때 쓴 test_code.py 경로를 넣어주세요.")
    feat_mod = cf.load_module(feat_path)
    fs = float(getattr(feat_mod, "FS", 25.0))
    print(f"[CALIB MODEL] {args.calib_model}\n  features={bundle['features']} threshold={thr:.3f} "
          f"min_beats={bundle['min_beats']} 판정=앞 {args.calib_seconds:.0f}초\n  feature 모듈={feat_path}")

    # ---- session 수집 + test 제외 ----
    raw_dirs = scan_sessions(args.data_root)
    test_sess = collect_test_sessions(args.test_root)
    test_lower = {t.lower() for t in test_sess}
    test_persons = {person_of(t).lower() for t in test_sess}
    print(f"\n[DATA] data_root session {len(raw_dirs)}개, final_test_data session {len(test_sess)}개")
    missing = [t for t in test_sess if t.lower() not in {k.lower() for k in raw_dirs}]
    if missing:
        print(f"[WARN] final_test_data 에 있지만 data_root 에 없는 session ({len(missing)}): {missing}")

    excluded_test, todo = [], []
    for sess in sorted(raw_dirs, key=str.lower):
        if sess.lower() in test_lower or person_of(sess).lower() in test_persons:
            excluded_test.append(sess)          # test session 자체 + 같은 사람(날짜_이름)의 다른 자세
        else:
            todo.append(sess)
    print(f"[DATA] test 제외 {len(excluded_test)}개 -> 판정 대상 {len(todo)}개")

    # ---- 판정 ----
    cand_rows, sess_rows, ref_quality = [], [], {}
    n_skipped_files = 0
    if args.max_idx > 0:
        print(f"[DATA] base/apnea 는 1~{args.max_idx} 번만 사용 (그 이후 번호는 특수자세 -> 판정/pair/복사 모두 제외)")
    for i, sess in enumerate(todo, 1):
        files = list_raw_files(raw_dirs[sess], args.max_idx)
        n_skipped_files += len(files["skipped"])
        pairs = sorted(set(files["base"]) & set(files["apnea"]))
        cands: List[Tuple[str, Path]] = []
        if not args.no_cali_candidate:
            cands += [(f.stem.lower(), f) for f in files["cali"]]
        cands += [(f"base{k}", files["base"][k]) for k in sorted(files["base"])]
        recs = []
        for cname, path in cands:
            r = judge_file(path, cf, feat_mod, bundle, thr, fs, args.calib_seconds)
            r.update({"session": sess, "cand": cname, "file": str(path)})
            recs.append(r)
        cdf = pd.DataFrame(recs) if recs else pd.DataFrame(columns=["cand", "p_good"])
        cand_rows += recs
        sc = session_scores(cdf, thr)
        sess_rows.append({"session": sess, "person_id": person_of(sess), "name": name_of(sess),
                          "posture": posture_of(sess), "has_cali": bool(files["cali"]),
                          "n_base": len(files["base"]), "n_apnea": len(files["apnea"]), "n_pairs": len(pairs),
                          "skipped_files": ";".join(files["skipped"]),
                          **sc})
        ref_quality[sess] = {r["cand"]: {"p_good": None if not np.isfinite(r["p_good"]) else round(r["p_good"], 4),
                                         "decision": r["decision"]} for r in recs}
        print(f"  [{i:3d}/{len(todo)}] {sess:<16} 후보 {sc['n_judged']}/{sc['n_cand']}  "
              f"good {sc['n_good']}  median p_good={sc['p_good_median']:.3f}" if sc["n_judged"]
              else f"  [{i:3d}/{len(todo)}] {sess:<16} 판정불가")

    s = pd.DataFrame(sess_rows)
    if s.empty:
        raise SystemExit("[ERROR] 판정할 session이 없습니다.")
    s = apply_rules(s, thr, args.agg, args.drop_frac, args.hybrid_min_score_l, args.hybrid_drop_frac_s)
    unj = ~np.isfinite(s["score"]).to_numpy(bool)
    for r in RULES:
        s[f"include_{r}"] = finalize_rule(s, r, unj, args.unjudgeable)   # 판정불가/pair 없음 처리 포함
    s["include"] = s[f"include_{args.rule}"]
    s["include_reason"] = np.select(
        [(s["n_pairs"] == 0).to_numpy(bool), unj, s["include"].to_numpy(bool)],
        ["base/apnea pair 없음", f"판정불가 ({args.unjudgeable})", f"{args.rule} 통과"],
        default=f"{args.rule} 탈락")

    # ---- 저장 ----
    pd.DataFrame(cand_rows).to_csv(out / "candidates.csv", index=False, encoding="utf-8-sig")
    s.sort_values(["posture", "score"], ascending=[True, False]).to_csv(
        out / "sessions.csv", index=False, encoding="utf-8-sig")
    keep = s.loc[s["include"], "session"].tolist()
    (out / "train_sessions.txt").write_text("\n".join(keep) + "\n", encoding="utf-8")
    for r in RULES:
        kr = s.loc[s[f"include_{r}"], "session"].tolist()
        (out / f"train_sessions_{r}.txt").write_text("\n".join(kr) + "\n", encoding="utf-8")
    (out / "excluded_test_sessions.txt").write_text(
        "\n".join(excluded_test) + "\n", encoding="utf-8")
    with open(out / "ref_quality.json", "w", encoding="utf-8") as f:
        json.dump(ref_quality, f, ensure_ascii=False, indent=2)

    tabs = {r: stats_table(s, f"include_{r}") for r in RULES}
    comp = pd.concat([tb.assign(rule=r, final=(r == args.rule)) for r, tb in tabs.items()], ignore_index=True)
    comp = comp[["rule", "final"] + [c for c in comp.columns if c not in ("rule", "final")]]
    comp.to_csv(out / "rule_comparison.csv", index=False, encoding="utf-8-sig")
    summary = {"config": vars(args), "threshold": thr, "features": list(bundle["features"]),
               "n_sessions_judged": int(len(s)), "n_excluded_test": len(excluded_test),
               "n_unjudgeable": int(unj.sum()), "max_idx": args.max_idx,
               "n_skipped_files": n_skipped_files, "unjudgeable_sessions": s.loc[unj, "session"].tolist(),
               "final_rule": args.rule, "kept_sessions": keep,
               "rules": {r: {"label": rule_label(r, thr, args),
                             "kept_sessions": s.loc[s[f"include_{r}"], "session"].tolist(),
                             "stats": tabs[r].to_dict("records")} for r in RULES}}
    with open(out / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2, default=str)

    if not args.no_plot:
        make_plots(s, pd.DataFrame(cand_rows), thr, args, out)
    if args.copy_root:
        copy_root(s, "include", raw_dirs, out / "train_data_root", args.overwrite, args.max_idx)
        if args.copy_all_rules:
            for r in RULES:
                if r != args.rule:
                    copy_root(s, f"include_{r}", raw_dirs, out / f"train_data_root_{r}", args.overwrite, args.max_idx)

    # ---- 콘솔 요약 ----
    pd.set_option("display.width", 160)
    fmt = {"coverage_sessions": "{:.0%}".format}
    print("\n" + "=" * 90)
    print(f"session 점수 = 후보 p_good {args.agg}, 판정불가 {int(unj.sum())}개 ({args.unjudgeable}, 모든 규칙에 동일 적용)")
    for i, r in enumerate(RULES):
        mark = "  <- 최종" if r == args.rule else ""
        print(f"\n[규칙 {'ABC'[i]}] {rule_label(r, thr, args)}{mark}")
        print(tabs[r].to_string(index=False, formatters=fmt))
    lay = tabs["threshold"].set_index("posture")
    if {"l", "s"} <= set(lay.index):
        cl, cs = lay.loc["l", "coverage_sessions"], lay.loc["s", "coverage_sessions"]
        if abs(cl - cs) >= 0.25:
            print(f"\n[주의] threshold 규칙은 자세별 coverage 차이가 큼 (l {cl:.0%} vs s {cs:.0%}) "
                  f"-> train 이 한 자세로 쏠림")
    print(f"\n[저장] {out.resolve()}")
    if args.copy_root:
        print(f"  train 실행: python train_code.py --data_root \"{(out / 'train_data_root').resolve()}\"")
    print("=" * 90)


if __name__ == "__main__":
    main()