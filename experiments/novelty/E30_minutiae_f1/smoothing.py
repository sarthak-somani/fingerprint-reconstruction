"""Orientation-guided Gabor smoothing of the repaired region (post-processing; no network involved).

Classic fingerprint enhancement (Hong, Wan & Jain 1998), used only inside the mask: estimate the local ridge
orientation of the repaired print (structure tensor), its ridge period (spectral peak of the undamaged part), filter
with an even Gabor tuned to that orientation and period, and blend the result back into the mask region. The aim is
to remove the small ridge breaks, spurs and bridges that MINDTCT reads as false endings / bifurcations.

Parameters (the sweep varies the starred ones):
  block_sigma*   structure-tensor window (px): larger = smoother orientation field
  across_frac*   Gabor sigma across the ridges, as a fraction of the period (selectivity in frequency)
  along_frac*    Gabor sigma along the ridges, as a fraction of the period (how far ridges are bridged)
  alpha*         blend weight of the filtered image inside the region (1 = replace)
  grow           the region is the mask grown by this many px (seams at the mask edge are included)
  feather        Gaussian feathering (px) of the blend weight at the region's edge
Pixels farther than grow + 3 * feather from the mask are never changed.
"""
import numpy as np
from scipy import ndimage
from scipy.signal import fftconvolve

N_ANGLES = 16
PERIOD_RANGE = (6.0, 16.0)          # px; v3 prints at 500 ppi have ridge periods near 10 px
DEFAULT_PERIOD = 10.0


def local_normalise(x: np.ndarray, sigma: float = 8.0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    mu = ndimage.gaussian_filter(x, sigma)
    sd = np.sqrt(np.maximum(ndimage.gaussian_filter((x - mu) ** 2, sigma), 0)) + 1.0
    return (x - mu) / sd, mu, sd


def orientation(x0: np.ndarray, block_sigma: float) -> np.ndarray:
    """Angle (rad, in [-pi/2, pi/2)) of the intensity gradient, i.e. the direction ACROSS the ridges."""
    gy, gx = np.gradient(ndimage.gaussian_filter(x0, 1.0))
    gxx, gyy, gxy = (ndimage.gaussian_filter(v, block_sigma) for v in (gx * gx, gy * gy, gx * gy))
    theta = 0.5 * np.arctan2(2 * gxy, gxx - gyy)
    return (theta + np.pi / 2) % np.pi - np.pi / 2


def ridge_period(x0: np.ndarray, valid: np.ndarray) -> float:
    """Spectral peak of the undamaged print (radial frequency within PERIOD_RANGE), DEFAULT_PERIOD if too little."""
    if valid.mean() < 0.05:
        return DEFAULT_PERIOD
    z = np.where(valid, x0, 0.0)
    power = np.abs(np.fft.fftshift(np.fft.fft2(z))) ** 2
    h, w = z.shape
    fy, fx = np.meshgrid(np.fft.fftshift(np.fft.fftfreq(h)), np.fft.fftshift(np.fft.fftfreq(w)), indexing="ij")
    radius = np.hypot(fy, fx)
    band = (radius >= 1 / PERIOD_RANGE[1]) & (radius <= 1 / PERIOD_RANGE[0])
    bins = np.linspace(1 / PERIOD_RANGE[1], 1 / PERIOD_RANGE[0], 41)
    which = np.digitize(radius[band], bins)
    profile = np.bincount(which, weights=power[band], minlength=len(bins) + 1)[1:len(bins)]
    centres = 0.5 * (bins[:-1] + bins[1:])
    return float(1 / centres[int(np.argmax(profile))])


def gabor_kernel(theta: float, period: float, sigma_across: float, sigma_along: float) -> np.ndarray:
    half = int(np.ceil(3 * max(sigma_across, sigma_along)))
    yy, xx = np.mgrid[-half:half + 1, -half:half + 1].astype(float)
    u = xx * np.cos(theta) + yy * np.sin(theta)            # across the ridges
    v = -xx * np.sin(theta) + yy * np.cos(theta)           # along the ridges
    k = np.exp(-0.5 * (u ** 2 / sigma_across ** 2 + v ** 2 / sigma_along ** 2)) * np.cos(2 * np.pi * u / period)
    k -= k.mean()
    return k / np.abs(k).sum()


def smooth(image: np.ndarray, mask: np.ndarray, block_sigma: float = 6.0, across_frac: float = 0.4,
           along_frac: float = 0.6, alpha: float = 1.0, grow: int = 4, feather: float = 2.0) -> np.ndarray:
    """uint8 (H, W) repaired print + bool mask -> uint8 (H, W), changed only near the mask."""
    if not mask.any():
        return image.copy()
    x = image.astype(np.float64)
    x0, mu, sd = local_normalise(x)
    region = ndimage.binary_dilation(mask, iterations=grow) if grow else mask
    far = ndimage.binary_dilation(region, iterations=int(np.ceil(3 * feather)) + 1)
    valid = ~far & (sd > np.median(sd))                     # undamaged print with real ridge contrast
    period = ridge_period(x0, valid)
    theta = orientation(x0, block_sigma)
    angles = -np.pi / 2 + np.arange(N_ANGLES) * np.pi / N_ANGLES
    rows, cols = np.nonzero(far)
    box = (slice(rows.min(), rows.max() + 1), slice(cols.min(), cols.max() + 1))
    pad = int(np.ceil(3 * max(across_frac, along_frac) * period)) + 1
    outer = (slice(max(box[0].start - pad, 0), box[0].stop + pad), slice(max(box[1].start - pad, 0), box[1].stop + pad))
    sub = x0[outer]
    responses = np.stack([fftconvolve(sub, gabor_kernel(a, period, across_frac * period, along_frac * period),
                                      mode="same") for a in angles])
    index = np.round((theta[outer] + np.pi / 2) / (np.pi / N_ANGLES)).astype(int) % N_ANGLES
    r = np.take_along_axis(responses, index[None], axis=0)[0]
    in_region = region[outer]
    r = r / (r[in_region].std() + 1e-6)
    enhanced = x.copy()
    enhanced[outer] = mu[outer] + sd[outer] * r
    weight = alpha * np.clip(ndimage.gaussian_filter(region.astype(np.float64), feather) if feather else region, 0, 1)
    weight[~far] = 0.0
    out = (1 - weight) * x + weight * enhanced
    return np.clip(np.round(out), 0, 255).astype(np.uint8)


GRID = [{"block_sigma": b, "across_frac": a, "along_frac": l, "alpha": w}
        for b in (4.0, 8.0) for a in (0.35, 0.5) for l in (0.5, 1.0) for w in (0.5, 1.0)]


def tag(setting: dict) -> str:
    short = {"block_sigma": "b", "across_frac": "ac", "along_frac": "al", "alpha": "w"}
    return "gabor_" + "_".join(f"{short[k]}{v:g}" for k, v in setting.items())
