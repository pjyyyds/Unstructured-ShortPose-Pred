"""Causal controls for the five-frame observation boundary study (10 Hz)."""
from __future__ import annotations

import numpy as np
import torch

from src.models.cv_fallback_selector import compute_five_point_ols_cv, compute_last2_cv


def spatial_mask(keypoints, boxes, direction, fraction):
    """Simulate an occluder in box coordinates. Keep the measured center and box intact."""
    if not 0 <= fraction <= 1 or direction not in ("bottom", "left"):
        raise ValueError("Expected bottom/left and a fraction in [0,1]")
    out = keypoints.clone()
    if fraction == 0:
        return out
    if fraction == 1:
        return out.zero_()
    if direction == "bottom":
        cut = boxes[..., 1] + (0.5 - fraction) * boxes[..., 3]
        hidden = keypoints[..., 1] >= cut[..., None]
    else:
        cut = boxes[..., 0] + (fraction - 0.5) * boxes[..., 2]
        hidden = keypoints[..., 0] <= cut[..., None]
    return out.masked_fill_(hidden.unsqueeze(-1), 0.0)


def masked_quality(keypoints, boxes, quality):
    """Update joint fraction and confidence. Position and box availability are unchanged."""
    confidence = keypoints[..., 2].clamp(0, 1)
    valid = (confidence >= 0.20) & (boxes[..., 3:4] > 1)
    result = quality.clone()
    result[:, 0] = valid.float().mean((1, 2))
    result[:, 1] = (valid * confidence).sum((1, 2)) / (valid.sum((1, 2)) + 1e-6)
    return result


def kalman_velocity(history, dt=0.1):
    """Independent constant-velocity Kalman filters, 3 cm observation SD and 1.5 m/s² acceleration SD."""
    # Both axes have identical observation times and covariance, so gains are shared.
    state = np.stack((history[:, 0], np.zeros_like(history[:, 0])), axis=1)
    transition = np.array([[1., dt], [0., 1.]])
    noise = np.array([dt * dt / 2, dt])
    measurement_var = 0.03**2
    covariance = np.diag([measurement_var, 2.0**2])
    for t in range(1, history.shape[1]):
        state = transition @ state
        covariance = transition @ covariance @ transition.T + 1.5**2 * np.outer(noise, noise)
        gain = covariance[:, 0] / (covariance[0, 0] + measurement_var)
        state += gain[None, :, None] * (history[:, t] - state[:, 0])[:, None, :]
        covariance -= np.outer(gain, covariance[0])
    return state[:, 1]


def visible_tracks(history, count):
    """Keep the last m positions, fill missing prefix with the earliest visible point."""
    if count not in range(1, 6) or history.shape[1:] != (5, 2):
        raise ValueError("Expected one through five visible positions in a five-frame track")
    observed = history[:, -count:].copy()
    return observed, np.pad(observed, ((0, 0), (5 - count, 0), (0, 0)), mode="edge")


def linear_controls(visible):
    """All methods start at the observed final location and use only visible positions."""
    n, count, _ = visible.shape
    horizons = np.broadcast_to(np.arange(1, 31) / 10., (n, 30))
    times = horizons[..., None]
    start = visible[:, -1:]
    if count == 1:
        return {"hold": np.broadcast_to(start, (n, 30, 2))}
    intervals = np.full((n, count - 1), 0.1)
    last, _ = compute_last2_cv(visible, intervals, horizons)
    ols, _ = compute_five_point_ols_cv(visible, intervals, horizons)
    left, right = np.triu_indices(count, 1)
    slopes = (visible[:, right] - visible[:, left]) / (0.1 * (right - left)[None, :, None])
    return {
        "cv": last,
        "ols": ols,
        "theil_sen": start + np.median(slopes, axis=1)[:, None] * times,
        "kalman": start + kalman_velocity(visible)[:, None] * times,
    }


def blend_by_count(neural, linear, count):
    """Each missing velocity interval between 5 and 2 positions adds one third OLS weight."""
    if count == 1:
        return linear
    mix = (5 - count) / 3.
    return neural + mix * (linear - neural)
