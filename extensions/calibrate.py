"""Validation-fitted Temperature Scaling (post-hoc calibration) without touching test labels."""
from __future__ import annotations
import json
import math
from pathlib import Path
import numpy as np
from scipy.optimize import minimize_scalar
from src.common import ROOT, save, lines, read

EXT = ROOT / "extensions"
EXT_RESULTS = EXT / "results"


def ece15(y: np.ndarray, p: np.ndarray, c: np.ndarray) -> float:
    total = 0.0
    n = len(y)
    for b in range(15):
        lo = b / 15.0
        hi = (b + 1) / 15.0
        mask = (c >= lo) & (c <= hi if b == 14 else c < hi)
        if not np.any(mask):
            continue
        acc_b = np.mean(y[mask] == p[mask])
        conf_b = np.mean(c[mask])
        total += (np.sum(mask) / n) * abs(acc_b - conf_b)
    return float(total)


def nll_and_brier(y: np.ndarray, probs: np.ndarray) -> tuple[float, float]:
    n = len(y)
    idx = np.arange(n)
    p_gold = np.clip(probs[idx, y], 1e-15, 1.0)
    nll = float(-np.mean(np.log(p_gold)))
    one_hot = np.zeros_like(probs)
    one_hot[idx, y] = 1.0
    brier = float(np.mean(np.sum((probs - one_hot) ** 2, axis=1)))
    return nll, brier


def softmax_temp(scores: np.ndarray, T: float) -> np.ndarray:
    s = scores / T
    s = s - s.max(axis=1, keepdims=True)
    e = np.exp(s)
    return e / e.sum(axis=1, keepdims=True)


def fit_temperature(val_scores: np.ndarray, val_y: np.ndarray) -> float:
    def obj(log_T: float) -> float:
        T = math.exp(log_T)
        probs = softmax_temp(val_scores, T)
        p_gold = np.clip(probs[np.arange(len(val_y)), val_y], 1e-15, 1.0)
        return float(-np.mean(np.log(p_gold)))
    res = minimize_scalar(obj, bounds=(math.log(0.1), math.log(10.0)), method="bounded")
    return float(math.exp(res.x))


def evaluate_calibration(val_jsonl: Path, test_jsonl: Path) -> dict:
    v_rows = lines(val_jsonl)
    t_rows = lines(test_jsonl)
    v_s = np.asarray([r["scores"] for r in v_rows], dtype=np.float64)
    v_y = np.asarray([r["label_id"] for r in v_rows], dtype=np.int64)
    t_s = np.asarray([r["scores"] for r in t_rows], dtype=np.float64)
    t_y = np.asarray([r["label_id"] for r in t_rows], dtype=np.int64)

    T_opt = fit_temperature(v_s, v_y)
    raw_probs = softmax_temp(t_s, 1.0)
    cal_probs = softmax_temp(t_s, T_opt)
    pred = raw_probs.argmax(axis=1)
    assert np.array_equal(pred, cal_probs.argmax(axis=1))

    raw_nll, raw_brier = nll_and_brier(t_y, raw_probs)
    cal_nll, cal_brier = nll_and_brier(t_y, cal_probs)

    return dict(
        T_opt=T_opt,
        acc=float(np.mean(pred == t_y)),
        raw=dict(ece=ece15(t_y, pred, raw_probs.max(axis=1)), nll=raw_nll, brier=raw_brier),
        cal=dict(ece=ece15(t_y, pred, cal_probs.max(axis=1)), nll=cal_nll, brier=cal_brier),
    )


def main():
    EXT_RESULTS.mkdir(parents=True, exist_ok=True)
    results = {}
    # Stage-1 arms
    for short in ("B", "S", "T", "H"):
        vp = ROOT / f"runs/{short}/validation/P.jsonl"
        tp = ROOT / f"runs/{short}/test/P.jsonl"
        if vp.is_file() and tp.is_file():
            results[f"{short}_s42"] = evaluate_calibration(vp, tp)

    # Stage-2 arms
    ext_runs = EXT / "runs"
    if ext_runs.is_dir():
        for d in sorted(ext_runs.iterdir()):
            if not d.is_dir() or d.name.endswith("_smoke") or d.name.endswith("_s42"):
                continue
            vp = d / "validation/P.jsonl"
            tp = d / "test/P.jsonl"
            if vp.is_file() and tp.is_file():
                results[d.name] = evaluate_calibration(vp, tp)

    save(EXT_RESULTS / "calibration.json", results)
    for k, v in results.items():
        print(
            f"{k:8s}  T*={v['T_opt']:.3f}  Acc={v['acc']*100:5.2f}%  "
            f"ECE: {v['raw']['ece']*100:5.2f}% -> {v['cal']['ece']*100:5.2f}%  "
            f"NLL: {v['raw']['nll']:.4f} -> {v['cal']['nll']:.4f}  "
            f"Brier: {v['raw']['brier']:.4f} -> {v['cal']['brier']:.4f}"
        )


if __name__ == "__main__":
    main()
