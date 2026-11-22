"""Softmax-to-hit-probability conversion and held-out isotonic calibration (Section 4.3 & Appendix B)."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import brier_score_loss


def softmax_logits(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    """Numerically stable softmax over candidate pool logits."""
    scaled = np.asarray(logits, dtype=np.float64) / max(temperature, 1e-6)
    scaled = scaled - np.max(scaled)
    exp_v = np.exp(scaled)
    return exp_v / np.sum(exp_v)


def raw_hit_probabilities(logits: np.ndarray, expected_m: float, temperature: float = 1.0) -> np.ndarray:
    """Appendix B conversion: p_i = 1 - (1 - q_i)^{m_hat}."""
    q = softmax_logits(logits, temperature=temperature)
    m_hat = max(1.0, float(expected_m))
    p = 1.0 - np.power(np.clip(1.0 - q, 0.0, 1.0), m_hat)
    return np.clip(p, 1e-7, 1.0 - 1e-7)


@dataclass
class CalibrationReport:
    raw_brier: float
    calibrated_brier: float
    n_samples: int
    reliability_bins: list[dict[str, float]]


class HitProbabilityCalibrator:
    """Isotonic regression calibrator fit strictly on held-out validation calibration users."""

    def __init__(self) -> None:
        self.iso = IsotonicRegression(y_min=1e-6, y_max=1.0 - 1e-6, out_of_bounds="clip")
        self.expected_m_by_obs_len: dict[int, float] = {}
        self.global_expected_m: float = 4.0
        self.is_fitted: bool = False

    def fit_expected_m(self, obs_lens: np.ndarray, tgt_lens: np.ndarray) -> None:
        """Estimate E[|T| | |O|] from training/calibration split."""
        self.global_expected_m = float(np.mean(tgt_lens)) if len(tgt_lens) > 0 else 4.0
        unique_o = np.unique(obs_lens)
        self.expected_m_by_obs_len = {}
        for o in unique_o:
            self.expected_m_by_obs_len[int(o)] = float(np.mean(tgt_lens[obs_lens == o]))

    def get_expected_m(self, n_observed: int) -> float:
        return self.expected_m_by_obs_len.get(int(n_observed), self.global_expected_m)

    def fit_isotonic(self, raw_probs: np.ndarray, labels: np.ndarray) -> CalibrationReport:
        """Fit isotonic regression on held-out calibration candidates and compute Brier/reliability."""
        raw_probs = np.asarray(raw_probs, dtype=np.float64)
        labels = np.asarray(labels, dtype=np.float64)
        raw_brier = float(brier_score_loss(labels, raw_probs))

        self.iso.fit(raw_probs, labels)
        self.is_fitted = True

        cal_probs = self.transform(raw_probs)
        cal_brier = float(brier_score_loss(labels, cal_probs))

        # 10-bin reliability table (Appendix B)
        bins = np.linspace(0.0, 1.0, 11)
        rel_bins: list[dict[str, float]] = []
        for lo, hi in zip(bins[:-1], bins[1:]):
            mask = (cal_probs >= lo) & (cal_probs < hi if hi < 1.0 else cal_probs <= hi)
            if np.any(mask):
                rel_bins.append(
                    {
                        "bin_low": float(lo),
                        "bin_high": float(hi),
                        "count": int(mask.sum()),
                        "mean_raw_pred": float(raw_probs[mask].mean()),
                        "mean_cal_pred": float(cal_probs[mask].mean()),
                        "empirical_rate": float(labels[mask].mean()),
                    }
                )
        return CalibrationReport(
            raw_brier=raw_brier,
            calibrated_brier=cal_brier,
            n_samples=int(len(labels)),
            reliability_bins=rel_bins,
        )

    def transform(self, raw_probs: np.ndarray) -> np.ndarray:
        if not self.is_fitted:
            return np.asarray(raw_probs, dtype=np.float64)
        return np.clip(self.iso.predict(np.asarray(raw_probs, dtype=np.float64)), 1e-6, 1.0 - 1e-6)
