#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
compare_models.py
====================
final_test_data 에 여러 apnea 모델(예: 1차 apnea model vs 3차 final model)을 똑같은 파이프라인으로 적용해서
beat / chunk 정확도를 비교한다.

- 추론/평가는 v2 test 코드(beat_accuracy_real_test.py, chunk_accuracy_real_test.py)를 그대로 import 해서 사용
  (cali 있으면 cali, 없으면 base1 로 calibration / GT 매칭 / beat 평가 / chunk 평가 모두 기존과 동일)
- 세션별 그림은 그리지 않는다. 비교용 요약 그림과 표만 저장.
- 첫 번째 --model 이 기준(reference), 나머지는 기준 대비 차이를 계산.

비교 방법
---------
- 전체 / lay / stand / calibration 출처(cali, base1) 별 pooled 지표 (acc, balanced acc, recall, spec, precision, F1)
  + macro (session 평균) balanced acc / acc
- 차이(다른 모델 - 기준)의 95% CI: 사람 단위 bootstrap (같은 사람 묶음을 두 모델에 똑같이 재추출)
- session 단위 짝비교: balanced acc 가 좋아진 / 나빠진 session 수 + Wilcoxon signed-rank p

출력 (--outdir)
--------------
  session_metrics.csv     : 모델 x session 별 TP/TN/FP/FN 와 지표 (beat, chunk)
  session_paired.csv      : session 별 모델끼리 balanced acc 나란히 + 차이
  summary_metrics.csv     : 모델 x 단위 x 그룹 별 pooled / macro 지표
  comparison.csv          : 기준 대비 차이 + 사람 bootstrap CI + Wilcoxon p
  errors.csv, run_config.json
  plots/metrics_overview.png   : 모델별 pooled 지표 막대 (beat / chunk)
  plots/diff_forest.png        : 그룹 x 지표별 차이와 95% CI
  plots/group_bal_acc.png      : 그룹별 balanced acc (모델 나란히)
  plots/session_scatter.png    : session 별 balanced acc (기준 vs 다른 모델)
  plots/session_diff.png       : session 별 balanced acc 차이 (정렬 막대)
  plots/confusion.png          : 모델별 pooled confusion matrix

실행 예
-------
python compare_models.py ^
  --test_root final_test_data ^
  --gt_root "C:\\...\\watch7_pyppgdb_algorithm" ^
  --model first="C:\\...\\step1_apnea_model\\best_c_stream_change_model.pt" ^
  --model final="final_model\\best_c_stream_change_model.pt" ^
  --outdir compare_models
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
import time
import traceback
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
UNITS = ["beat", "chunk"]
POOLED = ["acc", "bal_acc", "recall", "spec", "precision", "f1"]
MACRO = ["macro_bal_acc", "macro_acc"]
METRIC_NAME = {"acc": "accuracy", "bal_acc": "balanced acc", "recall": "recall", "spec": "specificity",
               "precision": "precision", "f1": "F1", "macro_bal_acc": "macro balanced acc", "macro_acc": "macro accuracy"}
GROUPS = ["ALL", "lay", "stand", "cali", "base1"]
PALETTE = ["#9a9893", "#2a78d6", "#eb6834", "#1f9e74", "#8a5cc7"]
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e1e0d9"


# ============================================================
# 모듈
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


REQUIRED = {
    "beat": ["collect_test_files", "index_gt_dirs", "find_gt_dir_candidates", "session_name_from_input",
             "_unique_session_dirs", "load_model", "run_single", "GTSegment", "FS"],
    "chunk": ["evaluate_chunkwise"],
}


def check_module(mod, kind: str, path: str):
    missing = [a for a in REQUIRED[kind] if not hasattr(mod, a)]
    if missing:
        raise SystemExit(f"[ERROR] {kind} 모듈이 예전 버전입니다: {path}\n        없는 함수: {missing}\n"
                         f"        -> v2.0 {kind}_accuracy_real_test.py 를 쓰거나 --{kind}_module 로 지정하세요.")


def person_of(s: str) -> str:
    p = str(s).split("_")
    return f"{p[0]}_{p[1]}" if len(p) >= 2 else str(s)


def posture_of(s: str) -> str:
    last = str(s).split("_")[-1].lower()
    return {"l": "lay", "s": "stand"}.get(last, "?")


def calib_group(src: Optional[str]) -> str:
    s = str(src or "").lower()
    return "cali" if s.startswith("cali") else ("base1" if s else "?")


# ============================================================
# 세션 1개 x 모델 1개
# ============================================================

def unit_row(prefix: str, m: Optional[Dict], n_key: str) -> Dict:
    out = {f"{prefix}_n_eval": 0}
    if not m:
        return out
    out[f"{prefix}_n_eval"] = m.get(n_key, 0)
    for k in ("TP", "TN", "FP", "FN"):
        out[f"{prefix}_{k}"] = m.get(k)
    for src, dst in [("accuracy", "acc"), ("balanced_accuracy", "bal_acc"), ("recall_sensitivity", "recall"),
                     ("specificity", "spec"), ("precision", "precision"), ("f1_score", "f1")]:
        out[f"{prefix}_{dst}"] = m.get(src)
    return out


def run_one(bm, cm, model, context_len, thr_train, device, path, sess, sess_dir, cands, model_name, args) -> Dict:
    outdir = os.path.join(args.outdir, "runs", model_name, sess_dir)
    res = bm.run_single(input_csv=path, outdir=outdir, args=args, model=model, context_len=context_len,
                        threshold_from_train=thr_train, device=device, gt_dir_candidates=cands)
    sm = res["summary"]
    row = {"model": model_name, "session": sess, "person_id": person_of(sess), "posture": posture_of(sess),
           "calib_source": sm.get("calib_source"), "calib_group": calib_group(sm.get("calib_source")),
           "calib_end_sec": sm.get("calib_end_sec")}
    row.update(unit_row("beat", res.get("beat_summary"), "num_evaluated_beats"))

    chunk_summary = None
    if sm.get("ground_truth_segments"):
        segs = [bm.GTSegment(name=g["name"], label=int(g["label"]), t_start=float(g["t_start"]), t_end=float(g["t_end"]))
                for g in sm["ground_truth_segments"]]
        pred_df = pd.read_csv(os.path.join(outdir, "realtime_window_predictions.csv"))
        n_samples = len(pd.read_csv(path, encoding="utf-8-sig", usecols=lambda c: c.strip() == "value"))
        detail, chunk_summary, _ = cm.evaluate_chunkwise(
            segs, pred_df, n_samples=n_samples, ref_seconds=sm["calib_end_sec"],
            apnea_grace_sec=args.apnea_grace_sec, chunk_sec=args.chunk_sec, step_sec=args.chunk_step_sec,
            post_apnea_sec=args.post_apnea_sec, gt_apnea_ratio=args.gt_apnea_ratio,
            pred_vote_ratio=args.pred_vote_ratio)
        detail.to_csv(os.path.join(outdir, "gt_chunkwise_detail.csv"), index=False)
    row.update(unit_row("chunk", chunk_summary, "num_evaluated_chunks"))
    return row


# ============================================================
# 지표 계산
# ============================================================

def counts(df: pd.DataFrame, unit: str) -> np.ndarray:
    return np.stack([pd.to_numeric(df[f"{unit}_{k}"], errors="coerce").fillna(0).to_numpy(float)
                     for k in ("TP", "TN", "FP", "FN")], axis=1) if len(df) else np.zeros((0, 4))


def pooled_from(c: np.ndarray) -> Dict[str, float]:
    tp, tn, fp, fn = c.sum(axis=0) if len(c) else (0, 0, 0, 0)
    n = tp + tn + fp + fn
    rec = tp / (tp + fn) if tp + fn else np.nan
    spec = tn / (tn + fp) if tn + fp else np.nan
    prec = tp / (tp + fp) if tp + fp else np.nan
    parts = [x for x in (rec, spec) if np.isfinite(x)]
    return {"acc": (tp + tn) / n if n else np.nan,
            "bal_acc": float(np.mean(parts)) if parts else np.nan,
            "recall": rec, "spec": spec, "precision": prec,
            "f1": 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else np.nan,
            "TP": tp, "TN": tn, "FP": fp, "FN": fn, "n_eval": n}


def session_bal(df: pd.DataFrame, unit: str) -> np.ndarray:
    """session별 balanced acc: recall/spec 중 있는 것의 평균 (한 클래스만 있는 session도 포함)"""
    c = counts(df, unit)
    tp, tn, fp, fn = c.T if len(c) else (np.zeros(0),) * 4
    with np.errstate(invalid="ignore", divide="ignore"):
        rec = np.where(tp + fn > 0, tp / (tp + fn), np.nan)
        spec = np.where(tn + fp > 0, tn / (tn + fp), np.nan)
    return np.nanmean(np.stack([rec, spec]), axis=0) if len(c) else np.zeros(0)


def session_acc(df: pd.DataFrame, unit: str) -> np.ndarray:
    c = counts(df, unit)
    n = c.sum(axis=1) if len(c) else np.zeros(0)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(n > 0, (c[:, 0] + c[:, 1]) / n, np.nan) if len(c) else np.zeros(0)


def group_mask(df: pd.DataFrame, g: str) -> np.ndarray:
    if g == "ALL":
        return np.ones(len(df), bool)
    if g in ("lay", "stand"):
        return (df["posture"] == g).to_numpy()
    return (df["calib_group"] == g).to_numpy()


def all_metrics(df: pd.DataFrame, unit: str) -> Dict[str, float]:
    ok = pd.to_numeric(df[f"{unit}_n_eval"], errors="coerce").fillna(0).to_numpy() > 0
    d = df[ok]
    m = pooled_from(counts(d, unit))
    sb, sa = session_bal(d, unit), session_acc(d, unit)
    m["macro_bal_acc"] = float(np.nanmean(sb)) if np.isfinite(sb).any() else np.nan
    m["macro_acc"] = float(np.nanmean(sa)) if np.isfinite(sa).any() else np.nan
    m["n_sessions"] = int(len(d))
    return m


def paired_frame(sm: pd.DataFrame, unit: str, models: List[str]) -> pd.DataFrame:
    """두 모델 모두 평가된 session만, session x 모델 counts 정렬"""
    ok = sm[pd.to_numeric(sm[f"{unit}_n_eval"], errors="coerce").fillna(0) > 0]
    sess = set.intersection(*[set(ok.loc[ok["model"] == m, "session"]) for m in models]) if models else set()
    return ok[ok["session"].isin(sess)].sort_values(["session", "model"])


def bootstrap_diff(sm: pd.DataFrame, unit: str, ref: str, other: str, group: str, metric: str,
                   n_boot: int, rng) -> Tuple[float, float, float]:
    """사람 단위 bootstrap: 같은 사람 묶음을 두 모델에 동시에 재추출 -> (diff, lo, hi)"""
    pf = paired_frame(sm, unit, [ref, other])
    a = pf[pf["model"] == ref].set_index("session")
    b = pf[pf["model"] == other].set_index("session").loc[a.index]
    mask = group_mask(a, group)
    a, b = a[mask], b[mask]
    if len(a) == 0:
        return np.nan, np.nan, np.nan

    def metric_of(df, idx):
        sub = df.iloc[idx]
        if metric == "macro_bal_acc":
            v = session_bal(sub, unit)
            return float(np.nanmean(v)) if np.isfinite(v).any() else np.nan
        if metric == "macro_acc":
            v = session_acc(sub, unit)
            return float(np.nanmean(v)) if np.isfinite(v).any() else np.nan
        return pooled_from(counts(sub, unit))[metric]

    full = np.arange(len(a))
    diff = metric_of(b, full) - metric_of(a, full)
    persons = a["person_id"].to_numpy()
    uniq = np.unique(persons)
    if len(uniq) < 5:                                  # 사람이 너무 적으면 CI 를 내지 않음
        return diff, np.nan, np.nan
    by_p = {p: np.flatnonzero(persons == p) for p in uniq}
    sims = []
    for _ in range(n_boot):
        pick = rng.choice(uniq, size=len(uniq), replace=True)
        idx = np.concatenate([by_p[p] for p in pick])
        d = metric_of(b, idx) - metric_of(a, idx)
        if np.isfinite(d):
            sims.append(d)
    if len(sims) < n_boot * 0.5:
        return diff, np.nan, np.nan
    return diff, float(np.percentile(sims, 2.5)), float(np.percentile(sims, 97.5))


def wilcoxon_sessions(sm: pd.DataFrame, unit: str, ref: str, other: str, group: str) -> Dict:
    pf = paired_frame(sm, unit, [ref, other])
    a = pf[pf["model"] == ref].set_index("session")
    b = pf[pf["model"] == other].set_index("session").loc[a.index]
    mask = group_mask(a, group)
    d = session_bal(b[mask], unit) - session_bal(a[mask], unit)
    d = d[np.isfinite(d)]
    out = {"n_paired": int(len(d)), "n_better": int((d > 1e-9).sum()), "n_worse": int((d < -1e-9).sum()),
           "median_session_diff": float(np.median(d)) if len(d) else np.nan, "wilcoxon_p": np.nan}
    nz = d[np.abs(d) > 1e-9]
    if len(nz) >= 5:
        try:
            from scipy.stats import wilcoxon
            out["wilcoxon_p"] = float(wilcoxon(nz).pvalue)
        except Exception:  # noqa: BLE001
            pass
    return out


# ============================================================
# 시각화
# ============================================================

def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK2, "xtick.color": INK2,
                         "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                         "font.family": "sans-serif"})
    return plt


def color_of(i: int) -> str:
    return PALETTE[i % len(PALETTE)]


def plot_metrics_overview(summary: pd.DataFrame, models: List[str], path: Path):
    plt = _plt()
    mets = POOLED + ["macro_bal_acc"]
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.2), sharey=True)
    for ax, unit in zip(axes, UNITS):
        s = summary[(summary["unit"] == unit) & (summary["group"] == "ALL")].set_index("model")
        x = np.arange(len(mets))
        w = 0.8 / len(models)
        for i, m in enumerate(models):
            if m not in s.index:
                continue
            vals = [s.loc[m, k] for k in mets]
            b = ax.bar(x + (i - (len(models) - 1) / 2) * w, vals, w, color=color_of(i), label=m)
            for r, v in zip(b, vals):
                if np.isfinite(v):
                    ax.text(r.get_x() + r.get_width() / 2, v + 0.01, f"{v*100:.1f}", ha="center", va="bottom",
                            fontsize=6.5, color=INK2)
        ax.set_xticks(x)
        ax.set_xticklabels([METRIC_NAME[k] for k in mets], rotation=20, ha="right")
        ax.set_ylim(0, 1.08)
        n = int(s["n_sessions"].max()) if len(s) else 0
        ax.set_title(f"{unit} (pooled, {n} sessions)", fontsize=10, color=INK)
        ax.grid(axis="y", color=GRID, lw=0.6)
        ax.set_axisbelow(True)
    axes[0].legend(frameon=False, fontsize=8, loc="upper left")
    fig.suptitle("final_test_data: model comparison", fontsize=11, color=INK)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_diff_forest(comp: pd.DataFrame, ref: str, others: List[str], path: Path):
    plt = _plt()
    mets = ["bal_acc", "acc", "recall", "spec", "f1", "macro_bal_acc"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 0.32 * len(mets) * len(GROUPS) * max(1, len(others)) + 1.6), sharey=True)
    for ax, unit in zip(axes, UNITS):
        c = comp[comp["unit"] == unit]
        labels, y = [], 0
        for g in GROUPS:
            for met in mets:
                for j, o in enumerate(others):
                    r = c[(c["group"] == g) & (c["metric"] == met) & (c["model"] == o)]
                    if r.empty:
                        continue
                    r = r.iloc[0]
                    col = color_of(1 + j)
                    sig = np.isfinite(r["ci_lo"]) and (r["ci_lo"] > 0 or r["ci_hi"] < 0)
                    if np.isfinite(r["ci_lo"]):
                        ax.plot([r["ci_lo"] * 100, r["ci_hi"] * 100], [y, y], color=col, lw=1.6, alpha=0.9 if sig else 0.45)
                    ax.scatter([r["diff"] * 100], [y], color=col if sig else "white", edgecolor=col, s=26, zorder=3)
                    labels.append((y, f"{g:<5} {METRIC_NAME[met]}" + (f" [{o}]" if len(others) > 1 else "")))
                    y += 1
            y += 0.6
        ax.axvline(0, color=INK, lw=0.9)
        ax.set_yticks([l[0] for l in labels])
        ax.set_yticklabels([l[1] for l in labels], fontsize=7, family="monospace")
        if unit == UNITS[0]:
            ax.invert_yaxis()                                   # sharey 라서 한 번만
        ax.set_xlabel(f"difference vs {ref} (%p, model - {ref})")
        ax.set_title(unit, fontsize=10, color=INK)
        ax.grid(axis="x", color=GRID, lw=0.6)
    fig.suptitle("Difference with 95% person-bootstrap CI (filled = CI excludes 0)", fontsize=10, color=INK)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_group_bal(summary: pd.DataFrame, models: List[str], path: Path):
    plt = _plt()
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.8), sharey=True)
    for ax, unit in zip(axes, UNITS):
        s = summary[summary["unit"] == unit]
        x = np.arange(len(GROUPS))
        w = 0.8 / len(models)
        for i, m in enumerate(models):
            vals, ns = [], []
            for g in GROUPS:
                r = s[(s["model"] == m) & (s["group"] == g)]
                vals.append(r["bal_acc"].iloc[0] if len(r) else np.nan)
                ns.append(int(r["n_sessions"].iloc[0]) if len(r) else 0)
            b = ax.bar(x + (i - (len(models) - 1) / 2) * w, vals, w, color=color_of(i), label=m)
            for r_, v in zip(b, vals):
                if np.isfinite(v):
                    ax.text(r_.get_x() + r_.get_width() / 2, v + 0.01, f"{v*100:.1f}", ha="center", va="bottom",
                            fontsize=6.5, color=INK2)
        ns = [int(s[(s["model"] == models[0]) & (s["group"] == g)]["n_sessions"].sum()) for g in GROUPS]
        ax.set_xticks(x)
        ax.set_xticklabels([f"{g}\n(n={n})" for g, n in zip(GROUPS, ns)])
        ax.set_ylim(0, 1.05)
        ax.axhline(0.5, color=GRID, lw=1, ls="--")
        ax.set_title(f"{unit}: pooled balanced acc by group", fontsize=10, color=INK)
        ax.grid(axis="y", color=GRID, lw=0.6)
        ax.set_axisbelow(True)
    axes[0].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_session_scatter(paired: pd.DataFrame, ref: str, others: List[str], path: Path):
    plt = _plt()
    fig, axes = plt.subplots(len(others), 2, figsize=(10, 4.8 * len(others)), squeeze=False)
    for row, o in enumerate(others):
        for ax, unit in zip(axes[row], UNITS):
            a, b = f"{unit}_bal_acc__{ref}", f"{unit}_bal_acc__{o}"
            if a not in paired or b not in paired:
                continue
            d = paired[np.isfinite(paired[a]) & np.isfinite(paired[b])]
            for post, mk in [("lay", "o"), ("stand", "^")]:
                for grp, col in [("cali", color_of(1)), ("base1", color_of(2))]:
                    k = d[(d["posture"] == post) & (d["calib_group"] == grp)]
                    if len(k):
                        ax.scatter(k[a], k[b], marker=mk, s=26, color=col, edgecolor="white", lw=0.5,
                                   label=f"{post} / {grp}")
            lo = min(0.3, float(np.nanmin(d[[a, b]].to_numpy()))) if len(d) else 0
            ax.plot([lo, 1], [lo, 1], color=INK2, lw=0.8, ls="--")
            ax.set_xlim(lo - 0.02, 1.02)
            ax.set_ylim(lo - 0.02, 1.02)
            nb, nw = int((d[b] > d[a] + 1e-9).sum()), int((d[b] < d[a] - 1e-9).sum())
            ax.text(0.03, 0.97, f"{o} better: {nb}\n{ref} better: {nw}", transform=ax.transAxes, va="top",
                    fontsize=8, color=INK)
            ax.set_xlabel(f"{ref} session balanced acc")
            ax.set_ylabel(f"{o} session balanced acc")
            ax.set_title(f"{unit}: above diagonal = {o} better", fontsize=10, color=INK)
            ax.grid(color=GRID, lw=0.6)
            ax.set_aspect("equal")
            ax.legend(frameon=False, fontsize=7, loc="lower right")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_session_diff(paired: pd.DataFrame, ref: str, others: List[str], path: Path):
    plt = _plt()
    n = len(paired)
    fig, axes = plt.subplots(len(others), 2, figsize=(14, max(4.5, 0.16 * n + 1.5) * len(others)), squeeze=False)
    for row, o in enumerate(others):
        for ax, unit in zip(axes[row], UNITS):
            col = f"{unit}_diff__{o}"
            if col not in paired:
                continue
            d = paired[np.isfinite(paired[col])].sort_values(col)
            colors = [color_of(1) if p == "lay" else color_of(2) for p in d["posture"]]
            ax.barh(np.arange(len(d)), d[col], color=colors)
            ax.set_yticks(np.arange(len(d)))
            ax.set_yticklabels([f"{s} ({g})" for s, g in zip(d["session"], d["calib_group"])], fontsize=6)
            ax.axvline(0, color=INK, lw=0.9)
            ax.set_xlabel(f"session balanced acc: {o} - {ref}")
            ax.set_title(f"{unit}  (blue = lay, orange = stand)", fontsize=10, color=INK)
            ax.grid(axis="x", color=GRID, lw=0.6)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_confusion(summary: pd.DataFrame, models: List[str], path: Path):
    plt = _plt()
    fig, axes = plt.subplots(2, len(models), figsize=(3.2 * len(models), 6), squeeze=False)
    for i, unit in enumerate(UNITS):
        for j, m in enumerate(models):
            ax = axes[i][j]
            r = summary[(summary["unit"] == unit) & (summary["group"] == "ALL") & (summary["model"] == m)]
            if r.empty:
                ax.axis("off")
                continue
            r = r.iloc[0]
            cm = np.array([[r["TN"], r["FP"]], [r["FN"], r["TP"]]], float)
            norm = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
            ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
            for (yy, xx), v in np.ndenumerate(cm):
                ax.text(xx, yy, f"{int(v)}\n{norm[yy, xx]*100:.1f}%", ha="center", va="center", fontsize=8,
                        color="white" if norm[yy, xx] > 0.6 else INK)
            ax.set_xticks([0, 1])
            ax.set_xticklabels(["pred base", "pred apnea"])
            ax.set_yticks([0, 1])
            ax.set_yticklabels(["true base", "true apnea"])
            ax.set_title(f"{unit} | {m}", fontsize=9, color=INK)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# ============================================================
# main
# ============================================================

def parse_models(items: List[str]) -> List[Tuple[str, str]]:
    out = []
    for it in items:
        if "=" in it:
            name, path = it.split("=", 1)
        else:
            name, path = Path(it).stem, it
        out.append((name.strip(), path.strip().strip('"')))
    names = [n for n, _ in out]
    if len(set(names)) != len(names):
        raise SystemExit(f"[ERROR] --model 이름이 겹칩니다: {names}")
    return out


def main():
    ap = argparse.ArgumentParser(description="final_test_data 에서 apnea 모델들 정확도 비교")
    ap.add_argument("--test_root", required=True, help="final_test_data 폴더")
    ap.add_argument("--gt_root", required=True, help="watch7_pyppgdb_algorithm 폴더 (GT 조각 파일)")
    ap.add_argument("--model", action="append", required=True,
                    help="이름=경로.pt (2개 이상). 첫 번째가 기준. 예: --model first=a.pt --model final=b.pt")
    ap.add_argument("--beat_module", default=None, help="기본: 이 스크립트 폴더의 beat_accuracy_real_test.py")
    ap.add_argument("--chunk_module", default=None, help="기본: 이 스크립트 폴더의 chunk_accuracy_real_test.py")
    ap.add_argument("--outdir", default="10_compare_models")
    ap.add_argument("--n_boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--keep_runs", action="store_true", help="세션별 추론 결과 폴더(runs/) 남기기 (기본: 끝나면 삭제)")
    # 파이프라인 (기존 test 코드와 같은 기본값)
    ap.add_argument("--calib_mode", default="auto", choices=["auto", "cali", "first_base", "fixed"])
    ap.add_argument("--calib_max_seconds", type=float, default=None)
    ap.add_argument("--ref_seconds", type=float, default=90.0)
    ap.add_argument("--packet_size", type=int, default=5)
    ap.add_argument("--rolling_seconds", type=float, default=20.0)
    ap.add_argument("--safe_margin_seconds", type=float, default=1.0)
    ap.add_argument("--smooth_win", type=int, default=5)
    ap.add_argument("--hi", type=float, default=None)
    ap.add_argument("--lo", type=float, default=None)
    ap.add_argument("--min_run", type=int, default=3)
    ap.add_argument("--gt_match_len", type=int, default=30)
    ap.add_argument("--gt_search_pad_sec", type=float, default=2.0)
    ap.add_argument("--apnea_grace_sec", type=float, default=15.0)
    ap.add_argument("--onset_tolerance_sec", type=float, default=0.0)
    ap.add_argument("--chunk_sec", type=float, default=12.0)
    ap.add_argument("--chunk_step_sec", type=float, default=6.0)
    ap.add_argument("--post_apnea_sec", type=float, default=6.0)
    ap.add_argument("--gt_apnea_ratio", type=float, default=0.5)
    ap.add_argument("--pred_vote_ratio", type=float, default=0.5)
    args = ap.parse_args()

    models = parse_models(args.model)
    if len(models) < 2:
        ap.error("--model 을 2개 이상 주세요 (첫 번째 = 기준).")
    names = [n for n, _ in models]
    ref, others = names[0], names[1:]
    out = Path(args.outdir)
    (out / "plots").mkdir(parents=True, exist_ok=True)
    with open(out / "run_config.json", "w", encoding="utf-8") as f:
        json.dump({**vars(args), "models": dict(models)}, f, ensure_ascii=False, indent=2)

    bm_path = args.beat_module or str(HERE / "beat_accuracy_real_test.py")
    cm_path = args.chunk_module or str(HERE / "chunk_accuracy_real_test.py")
    bm = load_module(bm_path, "acc_beat_module")
    cm = load_module(cm_path, "acc_chunk_module")
    check_module(bm, "beat", bm_path)
    check_module(cm, "chunk", cm_path)
    bm.plot_realtime_result_with_gt = lambda *a, **k: None          # 세션별 그림 끔
    print(f"[MODULE] beat  = {Path(bm_path).resolve()}\n[MODULE] chunk = {Path(cm_path).resolve()}")

    files, log = bm.collect_test_files(args.test_root)
    pd.DataFrame(log, columns=["folder", "found_files", "selected", "rule"]).to_csv(
        out / "test_file_selection.csv", index=False, encoding="utf-8-sig")
    if not files:
        raise SystemExit("[ERROR] test 파일을 찾지 못했습니다.")
    sessions = [bm.session_name_from_input(p) for p in files]
    sess_dirs = bm._unique_session_dirs(sessions)
    gt_index = bm.index_gt_dirs(args.gt_root)
    cands = [bm.find_gt_dir_candidates(s, gt_index) for s in sessions]
    print(f"[DATA] test 파일 {len(files)}개, GT 매칭 {sum(1 for c in cands if c)}개")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    rows, errors = [], []
    t0 = time.time()
    for name, mpath in models:
        model, context_len, thr_train = bm.load_model(mpath, device)
        args.model_path = mpath                                     # run_single 이 summary 에 기록
        print(f"\n######## model [{name}] {mpath}  (context {context_len}, threshold {thr_train:.3f})")
        for i, (p, s, sd, c) in enumerate(zip(files, sessions, sess_dirs, cands), 1):
            if not c:
                errors.append({"model": name, "session": s, "input_csv": p, "error": "GT 폴더 없음"})
                continue
            try:
                r = run_one(bm, cm, model, context_len, thr_train, device, p, s, sd, c, name, args)
                rows.append(r)
                print(f"  [{i:3d}/{len(files)}] {s:<16} beat bal {r.get('beat_bal_acc') or float('nan'):.3f}  "
                      f"chunk bal {r.get('chunk_bal_acc') or float('nan'):.3f}  ({r['calib_source']})")
            except Exception as e:  # noqa: BLE001
                traceback.print_exc()
                errors.append({"model": name, "session": s, "input_csv": p, "error": f"{type(e).__name__}: {e}"})
        del model
    print(f"\n[TIME] {time.time() - t0:.0f}s")
    if not args.keep_runs:
        import shutil
        shutil.rmtree(out / "runs", ignore_errors=True)

    sm = pd.DataFrame(rows)
    pd.DataFrame(errors, columns=["model", "session", "input_csv", "error"]).to_csv(
        out / "errors.csv", index=False, encoding="utf-8-sig")
    if sm.empty:
        raise SystemExit("[ERROR] 평가된 session이 없습니다. errors.csv 확인")
    sm.to_csv(out / "session_metrics.csv", index=False, encoding="utf-8-sig")

    # ---- 요약 지표 (모두 평가된 session만 = 공정 비교) ----
    summ, comp = [], []
    rng = np.random.default_rng(args.seed)
    for unit in UNITS:
        pf = paired_frame(sm, unit, names)
        for g in GROUPS:
            for m in names:
                d = pf[pf["model"] == m]
                d = d[group_mask(d, g)]
                if len(d) == 0:
                    continue
                summ.append({"unit": unit, "group": g, "model": m, **all_metrics(d, unit)})
            for o in others:
                w = wilcoxon_sessions(sm[sm["session"].isin(pf["session"])], unit, ref, o, g)
                for met in POOLED + MACRO:
                    diff, lo, hi = bootstrap_diff(sm[sm["session"].isin(pf["session"])], unit, ref, o, g, met,
                                                  args.n_boot, rng)
                    comp.append({"unit": unit, "group": g, "metric": met, "reference": ref, "model": o,
                                 "diff": diff, "ci_lo": lo, "ci_hi": hi,
                                 "significant": bool(np.isfinite(lo) and (lo > 0 or hi < 0)),
                                 **(w if met == "macro_bal_acc" else {})})
    summary = pd.DataFrame(summ)
    comparison = pd.DataFrame(comp)
    ref_vals = summary.set_index(["unit", "group", "model"])
    for col in ("ref_value", "model_value"):
        comparison[col] = np.nan
    for i, r in comparison.iterrows():
        for col, mm in (("ref_value", r["reference"]), ("model_value", r["model"])):
            key = (r["unit"], r["group"], mm)
            if key in ref_vals.index:
                comparison.at[i, col] = ref_vals.loc[key, r["metric"]]
    comparison = comparison[["unit", "group", "metric", "reference", "model", "ref_value", "model_value", "diff",
                             "ci_lo", "ci_hi", "significant"] +
                            [c for c in comparison.columns if c in ("n_paired", "n_better", "n_worse",
                                                                    "median_session_diff", "wilcoxon_p")]]
    summary.to_csv(out / "summary_metrics.csv", index=False, encoding="utf-8-sig")
    comparison.to_csv(out / "comparison.csv", index=False, encoding="utf-8-sig")

    # ---- session 짝 표 ----
    base_cols = ["session", "person_id", "posture", "calib_group"]
    paired = sm[sm["model"] == ref][base_cols].drop_duplicates("session").set_index("session")
    for unit in UNITS:
        for m in names:
            d = sm[sm["model"] == m].set_index("session")
            paired[f"{unit}_bal_acc__{m}"] = pd.Series(session_bal(d, unit), index=d.index)
            paired[f"{unit}_acc__{m}"] = pd.Series(session_acc(d, unit), index=d.index)
        for o in others:
            paired[f"{unit}_diff__{o}"] = paired[f"{unit}_bal_acc__{o}"] - paired[f"{unit}_bal_acc__{ref}"]
    paired = paired.reset_index()
    paired.to_csv(out / "session_paired.csv", index=False, encoding="utf-8-sig")

    # ---- 그림 ----
    pdir = out / "plots"
    for fname, fn in [("metrics_overview.png", lambda p: plot_metrics_overview(summary, names, p)),
                      ("diff_forest.png", lambda p: plot_diff_forest(comparison, ref, others, p)),
                      ("group_bal_acc.png", lambda p: plot_group_bal(summary, names, p)),
                      ("session_scatter.png", lambda p: plot_session_scatter(paired, ref, others, p)),
                      ("session_diff.png", lambda p: plot_session_diff(paired, ref, others, p)),
                      ("confusion.png", lambda p: plot_confusion(summary, names, p))]:
        try:
            fn(pdir / fname)
        except Exception as e:  # noqa: BLE001
            print(f"[WARN] 그림 실패 {fname}: {type(e).__name__}: {e}")

    # ---- 콘솔 ----
    def pct(v):
        return f"{v*100:5.1f}%" if np.isfinite(v) else "  N/A "
    print("\n" + "=" * 100)
    for unit in UNITS:
        print(f"[{unit}]  (모든 모델이 평가된 session만)")
        print(f"  {'group':<6} {'model':<12} {'n':>3}  {'Acc':>6} {'BalAcc':>6} {'Recall':>6} {'Spec':>6} "
              f"{'Prec':>6} {'F1':>6} {'mBal':>6}")
        for g in GROUPS:
            for m in names:
                r = summary[(summary["unit"] == unit) & (summary["group"] == g) & (summary["model"] == m)]
                if r.empty:
                    continue
                r = r.iloc[0]
                print(f"  {g:<6} {m:<12} {int(r['n_sessions']):>3}  {pct(r['acc'])} {pct(r['bal_acc'])} "
                      f"{pct(r['recall'])} {pct(r['spec'])} {pct(r['precision'])} {pct(r['f1'])} "
                      f"{pct(r['macro_bal_acc'])}")
        for o in others:
            c = comparison[(comparison["unit"] == unit) & (comparison["model"] == o) & (comparison["group"] == "ALL")]
            print(f"  -- {o} - {ref} (ALL, 95% 사람 bootstrap CI)")
            for met in ["bal_acc", "acc", "recall", "spec", "f1", "macro_bal_acc"]:
                r = c[c["metric"] == met]
                if r.empty:
                    continue
                r = r.iloc[0]
                tag = " *" if r["significant"] else ""
                extra = ""
                if met == "macro_bal_acc" and "n_better" in r and np.isfinite(r.get("n_paired", np.nan)):
                    extra = (f"   session {int(r['n_better'])} 개선 / {int(r['n_worse'])} 악화, "
                             f"Wilcoxon p={r['wilcoxon_p']:.3f}")
                print(f"     {METRIC_NAME[met]:<20} {r['diff']*100:+6.1f}%p  "
                      f"[{r['ci_lo']*100:+.1f}, {r['ci_hi']*100:+.1f}]{tag}{extra}")
        print()
    print(f"[저장] {out.resolve()}   (* = CI 가 0을 포함하지 않음)")
    if errors:
        print(f"[WARN] 실패/건너뜀 {len(errors)}건 -> errors.csv")
    print("=" * 100)


if __name__ == "__main__":
    main()