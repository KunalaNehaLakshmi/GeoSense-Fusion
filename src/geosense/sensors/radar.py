"""Radar signal processing for 4-antenna complex FMCW radar IQ (DeepSense Scenarios 9 & 31-34).

Preserves `range_doppler_map` and `remove_static_clutter` compatibility while implementing:
- Windowed Range FFT & Doppler FFT across all RX antennas
- Zero-Doppler / MTI clutter removal
- 2D Cell-Averaging CFAR (CA-CFAR) detection & SNR estimation
- 4-antenna ULA Bartlett & Capon (MVDR) Angle-of-Arrival beamforming
- Physical range/Doppler/micro-Doppler/SNR/point-cloud feature extraction
"""
from __future__ import annotations
import numpy as np


def range_doppler_map(iq, window: bool = True) -> np.ndarray:
    """Compute a 2D range-Doppler magnitude map from complex [chirps, samples] IQ."""
    x = np.asarray(iq)
    if x.ndim != 2 or not np.iscomplexobj(x):
        raise ValueError("iq must be a complex [chirps, samples] array")
    if window:
        x = x * np.hanning(x.shape[0])[:, None] * np.hanning(x.shape[1])[None, :]
    r = np.fft.fft(x, axis=1)
    d = np.fft.fftshift(np.fft.fft(r, axis=0), axes=0)
    return np.abs(d).astype(np.float32)


def remove_static_clutter(rd) -> np.ndarray:
    """Subtract slow-time mean per range bin (static clutter suppression)."""
    x = np.asarray(rd, float).copy()
    if x.ndim != 2:
        raise ValueError("Expected 2D range-Doppler map")
    x -= x.mean(axis=0, keepdims=True)
    return x


def range_doppler_cube(iq_4d: np.ndarray, window: bool = True, remove_clutter: bool = True) -> np.ndarray:
    """Compute complex 4-antenna Range-Doppler cube.

    Accepts shapes (A, samples, chirps) as in DeepSense s09/s31-34 OR (A, chirps, samples).
    DeepSense convention: (4, 256, 250) [s31-34] or (4, 256, 128) [s09] where axis 1=256 is ADC samples (range)
    and axis 2 is chirps (Doppler). Returns (A, n_chirps, n_range) complex64.
    """
    x = np.asarray(iq_4d)
    if x.ndim != 3:
        raise ValueError(f"Expected 3D multi-antenna IQ, got {x.shape}")
    # DeepSense shape is (A, 256_samples, N_chirps) -> transpose to (A, N_chirps, 256_samples)
    if x.shape[1] == 256 and x.shape[2] != 256:
        x = np.transpose(x, (0, 2, 1))
    _, n_c, n_r = x.shape
    xc = x.astype(np.complex64, copy=True)
    if remove_clutter:
        xc = xc - xc.mean(axis=1, keepdims=True)
    if window:
        w = (np.hanning(n_c)[:, None] * np.hanning(n_r)[None, :]).astype(np.float32)
        xc = xc * w[None, :, :]
    r_fft = np.fft.fft(xc, axis=2)
    rd_cube = np.fft.fftshift(np.fft.fft(r_fft, axis=1), axes=1)
    return rd_cube.astype(np.complex64)


def ca_cfar_2d(
    rd_pow: np.ndarray,
    guard: tuple[int, int] = (2, 2),
    train: tuple[int, int] = (4, 4),
    threshold_scale: float = 5.5,
) -> tuple[np.ndarray, np.ndarray, list[dict]]:
    """2D Cell-Averaging CFAR detector over a non-negative 2D power map (D, R).

    Returns (detections_bool, snr_linear_map, peak_dicts).
    """
    p = np.asarray(rd_pow, dtype=np.float64)
    D, R = p.shape
    gd, gr = guard
    td, tr = train
    hd, hr = gd + td, gr + tr

    # Fast integral image (summed-area table) computation of 2D box means
    pad_p = np.pad(p, ((hd, hd), (hr, hr)), mode="reflect")
    sat = np.pad(pad_p, ((1, 0), (1, 0)), mode="constant").cumsum(axis=0).cumsum(axis=1)

    def _box_sum(ry: int, rx: int) -> np.ndarray:
        y0, y1 = hd - ry, hd + ry + 1
        x0, x1 = hr - rx, hr + rx + 1
        return sat[y1 : y1 + D, x1 : x1 + R] - sat[y0 : y0 + D, x1 : x1 + R] - sat[y1 : y1 + D, x0 : x0 + R] + sat[y0 : y0 + D, x0 : x0 + R]

    outer = _box_sum(hd, hr)
    inner = _box_sum(gd, gr)
    n_train = max((2 * hd + 1) * (2 * hr + 1) - (2 * gd + 1) * (2 * gr + 1), 1)
    noise = np.maximum((outer - inner) / n_train, 1e-12)
    snr = p / noise
    det = snr > threshold_scale

    # Local 3x3 peak suppression to extract crisp CFAR target points
    p_pad = np.pad(p, ((1, 1), (1, 1)), mode="constant", constant_values=-1.0)
    is_peak = det.copy()
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            if dy == 0 and dx == 0:
                continue
            is_peak &= p >= p_pad[1 + dy : 1 + dy + D, 1 + dx : 1 + dx + R]

    ys, xs = np.nonzero(is_peak)
    peaks = [
        {
            "doppler_bin": int(y),
            "range_bin": int(x),
            "doppler_norm": float((y - D / 2.0) / max(D / 2.0, 1.0)),
            "range_norm": float(x / max(R - 1, 1)),
            "snr_db": float(10.0 * np.log10(max(snr[y, x], 1.0))),
            "power": float(p[y, x]),
        }
        for y, x in zip(ys, xs)
    ]
    peaks.sort(key=lambda d: d["snr_db"], reverse=True)
    return det, snr.astype(np.float32), peaks


def angle_of_arrival_spectrum(
    rd_cube: np.ndarray,
    d_idx: int,
    r_idx: int,
    n_angles: int = 64,
    method: str = "bartlett",
) -> tuple[np.ndarray, np.ndarray, float, float]:
    """Estimate AoA spatial spectrum at (d_idx, r_idx) across a 4-element lambda/2 ULA.

    Note: DeepSense 6G scenarios 9 & 31-34 ship 4 RX channels without explicit array spacing
    file in the archive; nominal half-wavelength spacing (d = lambda/2) provides relative
    uncalibrated azimuth sin(theta) in [-1, 1].
    """
    a_vec = rd_cube[:, int(d_idx), int(r_idx)].astype(np.complex128)
    n_ant = len(a_vec)
    sin_grid = np.linspace(-1.0, 1.0, n_angles)
    # Steering matrix S: (n_ant, n_angles), a(theta) = exp(-j * pi * m * sin_theta)
    m = np.arange(n_ant)[:, None]
    steer = np.exp(-1j * np.pi * m * sin_grid[None, :])

    if method.lower() == "capon":
        # Snap covariance using 3x3 Doppler-range neighborhood to ensure non-singular R
        d0, d1 = max(0, d_idx - 1), min(rd_cube.shape[1], d_idx + 2)
        r0, r1 = max(0, r_idx - 1), min(rd_cube.shape[2], r_idx + 2)
        snap = rd_cube[:, d0:d1, r0:r1].reshape(n_ant, -1).astype(np.complex128)
        R_cov = (snap @ snap.conj().T) / max(snap.shape[1], 1)
        R_cov = R_cov + (1e-3 * np.trace(R_cov).real / n_ant + 1e-8) * np.eye(n_ant)
        R_inv_S = np.linalg.solve(R_cov, steer)
        denom = np.real(np.sum(steer.conj() * R_inv_S, axis=0))
        spec = 1.0 / np.maximum(denom, 1e-12)
    else:
        spec = np.abs(steer.conj().T @ a_vec) ** 2

    spec = np.asarray(spec, dtype=np.float32)
    spec = spec / max(float(spec.max()), 1e-12)
    best_idx = int(np.argmax(spec))
    peak_sin = float(sin_grid[best_idx])
    peak_rad = float(np.arcsin(np.clip(peak_sin, -1.0, 1.0)))
    uncertainty = float(1.0 / max(float(spec[best_idx] / max(float(np.median(spec)), 1e-6)), 1.0))
    return np.arcsin(np.clip(sin_grid, -1.0, 1.0)).astype(np.float32), spec, peak_rad, uncertainty


def angle_doppler_map(
    rd_cube: np.ndarray,
    n_angles: int = 64,
    clutter_suppress_zero_doppler: bool = True,
) -> np.ndarray:
    """Compute a 2D Angle-Doppler magnitude map (n_angles, n_chirps) via Bartlett ULA beamforming over range bins."""
    cube = np.asarray(rd_cube, dtype=np.complex64)
    if cube.ndim != 3:
        raise ValueError(f"Expected 3D complex RD cube (A, D, R), got {cube.shape}")
    n_ant, n_d, _ = cube.shape
    sin_grid = np.linspace(-1.0, 1.0, n_angles, dtype=np.float32)
    m = np.arange(n_ant, dtype=np.float32)[:, None]
    steer = np.exp(-1j * np.pi * m * sin_grid[None, :]).astype(np.complex64)  # (A, n_angles)
    # Beamform across antennas for every (d, r), then aggregate energy across range bins -> (n_angles, n_d)
    bf = np.einsum("ak,adr->kdr", steer.conj(), cube)
    ad = np.mean(np.abs(bf) ** 2, axis=2)
    if clutter_suppress_zero_doppler and n_d >= 3:
        mid = n_d // 2
        ad[:, mid] = np.minimum(ad[:, mid], 0.5 * (ad[:, max(mid - 1, 0)] + ad[:, min(mid + 1, n_d - 1)]))
    return ad.astype(np.float32)


def extract_radar_features_and_map(
    iq_4d: np.ndarray,
    out_map_hw: tuple[int, int] = (64, 64),
    max_pc_points: int = 32,
) -> dict:
    """Complete physical radar pipeline: RD cube -> MTI -> CA-CFAR -> AoA -> features + point cloud."""
    rd_cube = range_doppler_cube(iq_4d, window=True, remove_clutter=True)
    rd_pow = np.mean(np.abs(rd_cube) ** 2, axis=0)  # (D, R)
    # Collapse DC/alias near-zero bin subtly already handled by MTI
    det_mask, snr_map, peaks = ca_cfar_2d(rd_pow, guard=(2, 2), train=(4, 4), threshold_scale=5.0)

    # Compact log-power Range-Doppler image for 2D CNN / Transformer (2 channels: log_pow, snr)
    log_p = np.log1p(rd_pow / max(float(np.median(rd_pow)), 1e-12)).astype(np.float32)
    log_s = np.log1p(np.maximum(snr_map - 1.0, 0.0)).astype(np.float32)

    import cv2
    mh, mw = out_map_hw
    rd_img = np.stack([
        cv2.resize(log_p, (mw, mh), interpolation=cv2.INTER_AREA),
        cv2.resize(log_s, (mw, mh), interpolation=cv2.INTER_AREA),
    ], axis=0).astype(np.float32)

    # Range & Doppler 1D profiles (averaged / max)
    range_prof = log_p.mean(axis=0)
    doppler_prof = log_p.mean(axis=1)
    # Micro-Doppler spread: std of energy-weighted normalized Doppler bins
    d_grid = np.linspace(-1.0, 1.0, len(doppler_prof))
    d_w = np.maximum(doppler_prof, 0.0)
    d_w_sum = float(d_w.sum()) + 1e-12
    d_mean = float(np.sum(d_grid * d_w) / d_w_sum)
    d_std = float(np.sqrt(np.sum(((d_grid - d_mean) ** 2) * d_w) / d_w_sum))

    # Build radar CFAR point cloud [range_norm, doppler_norm, aoa_sin, snr_db]
    pc = np.zeros((max_pc_points, 4), dtype=np.float32)
    aoa_peak = 0.0
    aoa_unc = 1.0
    for idx_p, pk in enumerate(peaks[:max_pc_points]):
        _, _, ang, unc = angle_of_arrival_spectrum(rd_cube, pk["doppler_bin"], pk["range_bin"], n_angles=32, method="bartlett")
        if idx_p == 0:
            aoa_peak = ang
            aoa_unc = unc
        pc[idx_p] = [pk["range_norm"], pk["doppler_norm"], float(np.sin(ang)), pk["snr_db"] / 20.0]

    # Scalar + physical profile summary vector (fixed 28 dims)
    p16_rng = cv2.resize(range_prof[:, None], (1, 16), interpolation=cv2.INTER_AREA).ravel()
    p8_dop = cv2.resize(doppler_prof[:, None], (1, 8), interpolation=cv2.INTER_AREA).ravel()
    top = peaks[0] if peaks else {"range_norm": 0.0, "doppler_norm": 0.0, "snr_db": 0.0}
    stats_vec = np.array([
        float(len(peaks)) / 50.0,
        float(det_mask.mean()),
        float(top["range_norm"]),
        float(top["doppler_norm"]),
        float(top["snr_db"]) / 20.0,
        aoa_peak,
        aoa_unc,
        d_mean,
        d_std,
        float(log_p.max()),
        float(log_p.mean()),
        float(log_p.std()),
    ], dtype=np.float32)
    feat_vec = np.concatenate([stats_vec, p16_rng.astype(np.float32), p8_dop.astype(np.float32)])  # 36 dims

    ad_raw = angle_doppler_map(rd_cube, n_angles=mh, clutter_suppress_zero_doppler=True)
    log_ad = np.log1p(ad_raw / max(float(np.median(ad_raw)), 1e-12)).astype(np.float32)
    ad_img = cv2.resize(log_ad, (mw, mh), interpolation=cv2.INTER_AREA).astype(np.float32)

    return {
        "rd_map": rd_img,        # (2, 64, 64)
        "ad_map": ad_img[None, ...],  # (1, 64, 64) Angle-Doppler representation
        "point_cloud": pc,       # (32, 4)
        "n_peaks": len(peaks),
        "features": feat_vec,    # (36,)
        "peak_aoa_rad": aoa_peak,
        "peak_snr_db": float(top["snr_db"]),
    }
