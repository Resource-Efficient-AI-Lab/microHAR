"""Classical ML feature extraction.

Per the protocol: per-window mean, std, min, max, top-5 FFT coefficients per axis.
That gives 4 + 5 = 9 features per channel.
"""

import numpy as np


def extract_features(windows: np.ndarray) -> np.ndarray:
    """Extract handcrafted features from windowed data.

    Parameters
    ----------
    windows : (N, W, C)

    Returns
    -------
    features : (N, C * 9)
    """
    N, W, C = windows.shape
    feats = []

    for c in range(C):
        channel = windows[:, :, c]  # (N, W)

        mean = channel.mean(axis=1, keepdims=True)
        std = channel.std(axis=1, keepdims=True)
        vmin = channel.min(axis=1, keepdims=True)
        vmax = channel.max(axis=1, keepdims=True)

        # Top-5 FFT magnitudes per window
        fft_mag = np.abs(np.fft.rfft(channel, axis=1))
        # Skip DC component (index 0), take top 5 by magnitude
        fft_mag_no_dc = fft_mag[:, 1:]
        # Get top-5 magnitudes (sorted descending)
        if fft_mag_no_dc.shape[1] >= 5:
            top5_idx = np.argpartition(fft_mag_no_dc, -5, axis=1)[:, -5:]
            top5 = np.take_along_axis(fft_mag_no_dc, top5_idx, axis=1)
            top5 = np.sort(top5, axis=1)[:, ::-1]  # sort descending
        else:
            # Pad with zeros if fewer than 5 FFT bins
            top5 = np.zeros((N, 5))
            k = fft_mag_no_dc.shape[1]
            top5[:, :k] = np.sort(fft_mag_no_dc, axis=1)[:, ::-1]

        feats.append(np.hstack([mean, std, vmin, vmax, top5]))

    return np.hstack(feats)  # (N, C * 9)
