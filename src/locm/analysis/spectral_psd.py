"""Power spectral density per spectral mode (for gait analysis)."""
from typing import Optional

import numpy as np


def compute_psd_per_mode(
    y_tilde: np.ndarray,
    dt: float,
    *,
    axis: int = 0,
) -> np.ndarray:
    """
    Compute PSD per spectral mode along time axis.

    y_tilde: (T, r) or (r,) — spectral coefficients over time
    dt: timestep
    axis: time axis (default 0)
    Returns: (freq_bins, r) or (freq_bins,) PSD magnitude.
    """
    y_tilde = np.asarray(y_tilde)
    if y_tilde.ndim == 1:
        y_tilde = y_tilde[:, np.newaxis]
    T = y_tilde.shape[axis]
    if axis != 0:
        y_tilde = np.moveaxis(y_tilde, axis, 0)
    # rfft along time
    fft = np.fft.rfft(y_tilde, axis=0)
    psd = (np.abs(fft) ** 2) * (dt ** 2 / T)
    return psd
