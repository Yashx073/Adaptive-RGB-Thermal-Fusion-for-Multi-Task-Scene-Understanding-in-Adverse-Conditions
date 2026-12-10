"""Detector Expected Calibration Error (ECE) + reliability diagram."""
from __future__ import annotations

from typing import Optional, Tuple

import numpy as np


def ece(confidences: np.ndarray, predictions: np.ndarray,
        labels: np.ndarray, n_bins: int = 15) -> float:
    """Expected Calibration Error for binary/multi-class detector scores.

    confidences: (N,) max softmax / sigmoid score per detection
    predictions: (N,) predicted class
    labels: (N,) ground-truth class
    """
    confidences = np.asarray(confidences, dtype=np.float64)
    predictions = np.asarray(predictions, dtype=np.int64)
    labels = np.asarray(labels, dtype=np.int64)
    n = confidences.shape[0]
    if n == 0:
        return 0.0
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece_val = 0.0
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        mask = (confidences >= lo) & (confidences < hi) if i < n_bins - 1 \
            else (confidences >= lo) & (confidences <= hi)
        if not mask.any():
            continue
        acc = (predictions[mask] == labels[mask]).mean()
        conf = confidences[mask].mean()
        ece_val += abs(acc - conf) * (mask.mean())
    return float(ece_val)


def reliability_diagram(confidences, predictions, labels, out_path: str,
                        n_bins: int = 15, title: str = "Reliability Diagram"):
    """Plot accuracy vs confidence per bin and save to out_path (PNG)."""
    import os
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return
    confidences = np.asarray(confidences, dtype=np.float64)
    predictions = np.asarray(predictions, dtype=np.int64)
    labels = np.asarray(labels, dtype=np.int64)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    bin_acc = []; bin_conf = []; bin_prop = []
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        mask = (confidences >= lo) & (confidences < hi) if i < n_bins - 1 \
            else (confidences >= lo) & (confidences <= hi)
        if not mask.any():
            continue
        bin_acc.append((predictions[mask] == labels[mask]).mean())
        bin_conf.append(confidences[mask].mean())
        bin_prop.append(mask.mean())
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.plot([0, 1], [0, 1], "k--", label="Ideal")
    if bin_conf:
        ax.bar(bin_conf, bin_acc, width=1.0 / n_bins, alpha=0.6,
               label="Model", edgecolor="black")
    ax.set_xlabel("Confidence"); ax.set_ylabel("Accuracy")
    ax.set_title(title); ax.legend(); ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)
