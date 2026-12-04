"""Leakage-guarded calibration for the frozen probe and Stage B workflows.

Keep each protocol's temperature search, clipping and probability formulas
separate: algebraically equivalent rewrites can change frozen scores or ties.
Scoring remains with the caller, which owns the pre-focal history contract.
"""

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import softmax
from sklearn.isotonic import IsotonicRegression

from slate_basket.calibration.isotonic import HitProbabilityCalibrator, raw_hit_probabilities

EPS = 1e-7
TAU_LIMITS = (0.01, 10000.0)


def require_calibration_rows(focal):
    """Reject mixed splits/roles, missing roles/IDs and repeated validation users."""
    required = {"split", "val_role", "user_id"}
    if (focal.empty or not required.issubset(focal.columns)
            or not focal["split"].eq("val").fillna(False).all()
            or not focal["val_role"].eq("calibration").fillna(False).all()
            or focal["user_id"].isna().any() or not focal["user_id"].is_unique):
        raise ValueError("Probability fitting requires only distinct val/calibration users (split='val')")


def _check_score_labels(focal, scores, labels):
    if (len(scores) != len(focal) or len(labels) != len(focal)
            or any(np.ndim(s) != 1 or np.shape(s) != np.shape(y) or not len(s)
                   or not np.isfinite(s).all() or not np.isin(y, (0, 1)).all()
                   for s, y in zip(scores, labels, strict=True))):
        raise ValueError("Calibration needs finite scores and matching binary candidate labels")


def _fit_smooth_isotonic(raw, labels):
    return IsotonicRegression(out_of_bounds="clip", y_min=EPS, y_max=1.0 - EPS).fit(raw, labels)


def calibrated_hit_probabilities(model, scores, n_observed):
    """Apply a fitted Appendix B mapping without requiring evaluation labels."""
    return model.transform(raw_hit_probabilities(scores, model.get_expected_m(n_observed)))


def fit_fixed_temperature(focal, scores, labels, *, source=None):
    """Fit Stage B Appendix B/isotonic at temperature 1 on exposed candidates only."""
    require_calibration_rows(focal)
    _check_score_labels(focal, scores, labels)
    flat_labels = np.concatenate(labels)
    if not flat_labels.any() or flat_labels.all():
        message = (f"{source}: calibration needs positive and negative candidates" if source is not None
                   else "Isotonic calibration needs both positive and negative labels")
        raise ValueError(message)
    counts = focal["n_observed"] if "n_observed" in focal else focal["observed_items"].map(len)
    targets = focal["n_target"] if "n_target" in focal else focal["target_items"].map(len)
    model = HitProbabilityCalibrator()
    model.fit_expected_m(counts.to_numpy(), targets.to_numpy())
    raw = np.concatenate([raw_hit_probabilities(s, model.get_expected_m(o))
                          for s, o in zip(scores, counts, strict=True)])
    report = model.fit_isotonic(raw, flat_labels)
    return model, report


def fixed_temperature_thresholds(model):
    """Thresholds shared by the distinct Stage B1 and Stage B2 receipt schemas."""
    return dict(isotonic_x=model.iso.X_thresholds_.tolist(), isotonic_y=model.iso.y_thresholds_.tolist())


def m_probabilities(centered_scores, m_hat, log_tau):
    """Exact m-formula on row-centered scores; no tie-breaking perturbation."""
    q = np.exp(centered_scores * np.exp(-log_tau))
    q /= q.sum(axis=1, keepdims=True)
    with np.errstate(divide="ignore"):
        return -np.expm1(m_hat[:, None] * np.log1p(-q))


def fit_train_expected_m_temperature(focal, raw, m_hat, labels):
    """TIFU-CG's log-temperature search with a train-only expected-m estimate."""
    require_calibration_rows(focal)
    _check_score_labels(focal, raw, labels)
    raw = np.asarray(raw, dtype=np.float64)
    centered = raw - raw.max(axis=1, keepdims=True)
    del raw

    def brier(log_tau):
        error = m_probabilities(centered, m_hat, log_tau) - labels
        return float(np.square(error, out=error).mean())

    # Search in log-temperature, from effectively winner-only to nearly uniform.
    # Refine every strict grid basin; the mixture of orders need not be unimodal.
    gaps = -centered[centered < 0.0]
    if gaps.size:
        grid = np.linspace(np.log(gaps.min() / 50), np.log(gaps.max() * 1e4), 25)
    else:
        grid = np.array([0.0])
    del gaps
    loss = np.array([brier(t) for t in grid])
    best = int(np.argmin(loss))
    log_tau, fit_brier = float(grid[best]), float(loss[best])
    for j in range(1, len(grid) - 1):
        if loss[j] <= min(loss[j - 1], loss[j + 1]) and loss[j] < max(loss[j - 1], loss[j + 1]):
            opt = minimize_scalar(brier, method="bounded", bounds=(grid[j - 1], grid[j + 1]),
                                  options={"xatol": 1e-4})
            if not opt.success:
                raise ValueError(f"Temperature search failed: {opt.message}")
            if opt.fun < fit_brier:
                log_tau, fit_brier = float(opt.x), float(opt.fun)

    raw_p = m_probabilities(centered, m_hat, log_tau)
    iso = _fit_smooth_isotonic(raw_p.ravel(), labels.ravel())
    return log_tau, iso, {
        "tau": float(np.exp(log_tau)), "temperature_search_tau_bounds": np.exp(grid[[0, -1]]).tolist(),
        "temperature_at_search_boundary": len(grid) > 1 and log_tau in (grid[0], grid[-1]),
        "calibration_uncalibrated_brier": fit_brier, "n_calibration_candidates": int(labels.size),
    }


def m_formula(logprobs, m, tau):
    logits = np.asarray(logprobs, dtype=float)
    q = softmax((logits - logits.max(axis=-1, keepdims=True)) / tau, axis=-1)
    with np.errstate(divide="ignore"):
        return -np.expm1(np.asarray(m)[..., None] * np.log1p(-q))


def probability_fit(focal, scores, labels):
    require_calibration_rows(focal)
    _check_score_labels(focal, scores, labels)
    by_obs = focal.groupby("n_observed")["n_target"].mean().to_dict()
    global_m = float(focal["n_target"].mean())
    m = np.array([by_obs[n] for n in focal["n_observed"]])
    y = np.concatenate(labels).astype(float)
    if np.unique(y).tolist() != [0.0, 1.0]:
        raise ValueError("Isotonic fitting requires both positive and negative calibration candidates")
    logits = np.stack(scores)

    def probabilities(log_tau):
        return m_formula(logits, m, np.exp(log_tau)).ravel()

    def objective(log_tau):
        return float(np.mean((probabilities(log_tau) - y) ** 2))

    grid = np.linspace(*np.log(TAU_LIMITS), 31)
    losses = np.array([objective(x) for x in grid])
    best = int(losses.argmin())
    local = minimize_scalar(objective, method="bounded",
                            bounds=(grid[max(0, best - 1)], grid[min(len(grid) - 1, best + 1)]),
                            options={"xatol": 1e-8})
    if not local.success:
        raise ValueError("Calibration-only temperature search did not converge")
    optimum = min([(losses[best], grid[best]), (local.fun, local.x)])
    raw = probabilities(optimum[1])
    iso = _fit_smooth_isotonic(raw, y)
    return dict(fit_split="val", fit_role="calibration", n_fit_orders=len(focal), n_fit_candidates=len(y),
                tau=float(np.exp(optimum[1])), tau_search_bounds=list(TAU_LIMITS),
                tau_at_search_boundary=bool(optimum[1] in (grid[0], grid[-1])), global_m=global_m,
                m_by_observed={str(k): v for k, v in by_obs.items()},
                isotonic_x=iso.X_thresholds_.tolist(), isotonic_y=iso.y_thresholds_.tolist(),
                fit_raw_brier=float(optimum[0]))


def hit_probs(logp, n_observed, fit):
    raw = m_formula(logp, fit["m_by_observed"].get(str(n_observed), fit["global_m"]), fit["tau"])
    return raw, np.interp(raw, fit["isotonic_x"], fit["isotonic_y"])


def brier_ece(probs, labels):
    probs, labels = np.concatenate(probs), np.concatenate(labels)
    if (len(probs) != len(labels) or not len(probs) or not np.isfinite(probs).all()
            or (probs < 0).any() or (probs > 1).any()):
        raise ValueError("Invalid held-out calibration predictions")
    bins = np.minimum((probs * 10).astype(int), 9)
    # Weighted bin absolute deviations, using ten equal-width bins.
    residuals = np.bincount(bins, weights=probs - labels, minlength=10)
    return dict(brier=float(np.mean((probs - labels) ** 2)), ece=float(np.abs(residuals).sum() / len(probs)),
                n_candidates=len(probs), n_bins=10)
