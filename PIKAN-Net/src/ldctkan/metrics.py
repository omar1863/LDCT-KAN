"""Image-quality metrics for LDCT reconstruction.

Three families are implemented:

**Pixel fidelity** -- PSNR, SSIM, RMSE(HU), MAE(HU).  These dominate the existing
literature and are reported for comparability.

**Structural / detail preservation** -- gradient-magnitude similarity deviation (GMSD),
an edge-preservation index (EPI) and high-frequency error norm (HFEN).  The review's
second endpoint is *anatomical detail preservation*, which PSNR measures poorly because
it is dominated by flat regions.

**Task-based image quality** -- noise power spectrum (NPS), modulation transfer function
(MTF) from a sharp edge, contrast-to-noise ratio (CNR) and non-prewhitening matched
filter detectability :math:`d'`.  The review states plainly that evaluation is
"overwhelmingly restricted to pixel-fidelity metrics ... which imperfectly correlate
with diagnostic utility"; these are the metrics that close that gap and they drive the
primary secondary-endpoint analysis.

All functions take ``(B,1,H,W)`` tensors in **normalised HU** (``[0,1]``) unless the name
says ``_hu``, and return per-sample tensors of shape ``(B,)`` so that every downstream
statistic is computed at the correct unit of analysis.
"""

from __future__ import annotations

import math
from typing import Dict, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F


# --------------------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------------------
def _check(pred: torch.Tensor, target: torch.Tensor) -> None:
    if pred.shape != target.shape:
        raise ValueError(f"shape mismatch: {tuple(pred.shape)} vs {tuple(target.shape)}")
    if pred.dim() != 4:
        raise ValueError(f"expected (B,C,H,W), got {tuple(pred.shape)}")


def circular_fov_mask(
    size: int, radius: Optional[float] = None, device: torch.device | str = "cpu"
) -> torch.Tensor:
    """``(1,1,H,W)`` boolean mask of the circular scan field of view."""
    r = 0.5 * size if radius is None else float(radius)
    coords = torch.arange(size, device=device, dtype=torch.float32) - 0.5 * (size - 1)
    yy, xx = torch.meshgrid(coords, coords, indexing="ij")
    return ((xx ** 2 + yy ** 2).sqrt() <= r).view(1, 1, size, size)


def _masked_mean(x: torch.Tensor, mask: Optional[torch.Tensor]) -> torch.Tensor:
    if mask is None:
        return x.flatten(1).mean(dim=1)
    m = mask.to(x.dtype)
    denom = m.sum().clamp_min(1.0)
    return (x * m).flatten(1).sum(dim=1) / denom


# --------------------------------------------------------------------------------------
# pixel fidelity
# --------------------------------------------------------------------------------------
def psnr(
    pred: torch.Tensor,
    target: torch.Tensor,
    data_range: float = 1.0,
    mask: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Peak signal-to-noise ratio in dB, per sample."""
    _check(pred, target)
    mse = _masked_mean((pred.float() - target.float()) ** 2, mask).clamp_min(1e-12)
    return 10.0 * torch.log10((data_range ** 2) / mse)


def rmse_hu(
    pred: torch.Tensor,
    target: torch.Tensor,
    hu_range: float = 4095.0,
    mask: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Root-mean-square error expressed in Hounsfield units."""
    _check(pred, target)
    mse = _masked_mean((pred.float() - target.float()) ** 2, mask)
    return mse.clamp_min(0.0).sqrt() * hu_range


def mae_hu(
    pred: torch.Tensor,
    target: torch.Tensor,
    hu_range: float = 4095.0,
    mask: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Mean absolute error in Hounsfield units."""
    _check(pred, target)
    return _masked_mean((pred.float() - target.float()).abs(), mask) * hu_range


def _gaussian_window(size: int, sigma: float, device, dtype) -> torch.Tensor:
    coords = torch.arange(size, device=device, dtype=dtype) - (size - 1) / 2.0
    g = torch.exp(-(coords ** 2) / (2.0 * sigma ** 2))
    g = g / g.sum()
    return g


def ssim(
    pred: torch.Tensor,
    target: torch.Tensor,
    data_range: float = 1.0,
    win_size: int = 11,
    sigma: float = 1.5,
    k1: float = 0.01,
    k2: float = 0.03,
    mask: Optional[torch.Tensor] = None,
    return_map: bool = False,
) -> torch.Tensor:
    """Gaussian-window structural similarity index (Wang et al., 2004), per sample."""
    _check(pred, target)
    pred, target = pred.float(), target.float()
    c = pred.shape[1]
    g = _gaussian_window(win_size, sigma, pred.device, pred.dtype)
    kx = g.view(1, 1, 1, -1).expand(c, 1, 1, win_size)
    ky = g.view(1, 1, -1, 1).expand(c, 1, win_size, 1)
    pad = win_size // 2

    def blur(t: torch.Tensor) -> torch.Tensor:
        t = F.conv2d(F.pad(t, (pad, pad, 0, 0), mode="reflect"), kx, groups=c)
        return F.conv2d(F.pad(t, (0, 0, pad, pad), mode="reflect"), ky, groups=c)

    mu_x, mu_y = blur(pred), blur(target)
    mu_xx, mu_yy, mu_xy = mu_x * mu_x, mu_y * mu_y, mu_x * mu_y
    sig_x = blur(pred * pred) - mu_xx
    sig_y = blur(target * target) - mu_yy
    sig_xy = blur(pred * target) - mu_xy

    c1 = (k1 * data_range) ** 2
    c2 = (k2 * data_range) ** 2
    smap = ((2 * mu_xy + c1) * (2 * sig_xy + c2)) / (
        (mu_xx + mu_yy + c1) * (sig_x + sig_y + c2)
    )
    if return_map:
        return smap
    return _masked_mean(smap, mask)


# --------------------------------------------------------------------------------------
# structural / detail preservation
# --------------------------------------------------------------------------------------
_SOBEL_X = torch.tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]]) / 4.0
_SOBEL_Y = _SOBEL_X.t().contiguous()


def gradient_magnitude(x: torch.Tensor) -> torch.Tensor:
    """Sobel gradient magnitude, ``(B,1,H,W)``."""
    kx = _SOBEL_X.to(x.device, x.dtype).view(1, 1, 3, 3)
    ky = _SOBEL_Y.to(x.device, x.dtype).view(1, 1, 3, 3)
    xp = F.pad(x.float(), (1, 1, 1, 1), mode="reflect")
    gx = F.conv2d(xp, kx)
    gy = F.conv2d(xp, ky)
    return (gx * gx + gy * gy + 1e-12).sqrt()


def gmsd(pred: torch.Tensor, target: torch.Tensor, c: float = 0.0026) -> torch.Tensor:
    """Gradient magnitude similarity **deviation** -- lower is better.

    Sensitive to exactly the failure mode the review attributes to over-smoothing CNN
    denoisers ("excessive smoothing at moderate doses", "slight emphysema
    underestimation"): it penalises non-uniform loss of gradient structure.
    """
    _check(pred, target)
    gp, gt = gradient_magnitude(pred), gradient_magnitude(target)
    gms = (2 * gp * gt + c) / (gp * gp + gt * gt + c)
    return gms.flatten(1).std(dim=1)


def edge_preservation_index(
    pred: torch.Tensor, target: torch.Tensor, mask: Optional[torch.Tensor] = None
) -> torch.Tensor:
    """Pearson correlation of high-pass residuals (Sattar's EPI), in ``[-1, 1]``."""
    _check(pred, target)
    lap = torch.tensor(
        [[0.0, -1.0, 0.0], [-1.0, 4.0, -1.0], [0.0, -1.0, 0.0]],
        device=pred.device, dtype=torch.float32,
    ).view(1, 1, 3, 3)
    hp = lambda t: F.conv2d(F.pad(t.float(), (1, 1, 1, 1), mode="reflect"), lap)
    a, b = hp(pred), hp(target)
    if mask is not None:
        m = mask.to(a.dtype)
        a, b = a * m, b * m
    a = a.flatten(1)
    b = b.flatten(1)
    a = a - a.mean(dim=1, keepdim=True)
    b = b - b.mean(dim=1, keepdim=True)
    num = (a * b).sum(dim=1)
    den = (a.pow(2).sum(dim=1).sqrt() * b.pow(2).sum(dim=1).sqrt()).clamp_min(1e-12)
    return num / den


def hfen(pred: torch.Tensor, target: torch.Tensor, sigma: float = 1.5) -> torch.Tensor:
    """High-frequency error norm (LoG-filtered relative L2) -- lower is better."""
    _check(pred, target)
    size = int(2 * math.ceil(3 * sigma) + 1)
    coords = torch.arange(size, device=pred.device, dtype=torch.float32) - (size - 1) / 2
    yy, xx = torch.meshgrid(coords, coords, indexing="ij")
    r2 = xx ** 2 + yy ** 2
    log_k = (r2 - 2 * sigma ** 2) / (sigma ** 4) * torch.exp(-r2 / (2 * sigma ** 2))
    log_k = (log_k - log_k.mean()).view(1, 1, size, size)
    pad = size // 2
    f = lambda t: F.conv2d(F.pad(t.float(), (pad,) * 4, mode="reflect"), log_k)
    a, b = f(pred), f(target)
    num = (a - b).flatten(1).pow(2).sum(dim=1).sqrt()
    den = b.flatten(1).pow(2).sum(dim=1).sqrt().clamp_min(1e-12)
    return num / den


# --------------------------------------------------------------------------------------
# task-based image quality
# --------------------------------------------------------------------------------------
def noise_power_spectrum(
    residual: torch.Tensor, patch: int = 64, stride: int = 32
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Radially averaged NPS of a noise-only image (typically ``pred - target``).

    Returns ``(frequencies, nps)`` with frequency in cycles/pixel.  The *peak frequency*
    of the NPS is the standard descriptor of noise texture and is the metric Zeng et al.
    used to demonstrate the cross-kernel generalisation failure of image-domain CNNs.
    """
    if residual.dim() != 4:
        raise ValueError("residual must be (B,1,H,W)")
    x = residual.float()
    patches = F.unfold(x, kernel_size=patch, stride=stride)          # (B, patch^2, L)
    n_patch = patches.shape[-1]
    patches = patches.permute(0, 2, 1).reshape(-1, patch, patch)
    patches = patches - patches.mean(dim=(-2, -1), keepdim=True)
    win = torch.hann_window(patch, device=x.device, dtype=x.dtype)
    patches = patches * win.view(-1, 1) * win.view(1, -1)
    scale = (win.pow(2).mean() ** 2).clamp_min(1e-12)
    spec = torch.fft.fftshift(torch.fft.fft2(patches), dim=(-2, -1)).abs() ** 2
    spec = spec.mean(dim=0) / (patch * patch * scale)

    coords = torch.arange(patch, device=x.device, dtype=torch.float32) - patch // 2
    yy, xx = torch.meshgrid(coords, coords, indexing="ij")
    radius = (xx ** 2 + yy ** 2).sqrt()
    n_bins = patch // 2
    bins = radius.clamp(max=n_bins - 1e-3).long().flatten()
    nps = torch.zeros(n_bins, device=x.device, dtype=torch.float32)
    counts = torch.zeros(n_bins, device=x.device, dtype=torch.float32)
    nps.scatter_add_(0, bins, spec.flatten())
    counts.scatter_add_(0, bins, torch.ones_like(spec.flatten()))
    nps = nps / counts.clamp_min(1.0)
    freqs = torch.arange(n_bins, device=x.device, dtype=torch.float32) / patch
    return freqs, nps


def nps_peak_frequency(residual: torch.Tensor, patch: int = 64) -> float:
    """Frequency (cycles/pixel) at which the radial NPS peaks."""
    freqs, nps = noise_power_spectrum(residual, patch=patch)
    if nps.numel() < 2:
        return 0.0
    return float(freqs[int(torch.argmax(nps[1:])) + 1])


def mtf_from_edge(
    image: torch.Tensor, edge_row: Optional[int] = None, oversample: int = 4
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Presampled MTF from a vertical edge, via the ESF -> LSF -> |FFT| chain.

    ``image`` must be a ``(H, W)`` crop containing a single, roughly vertical, high
    contrast edge (the pipeline supplies one from the edge phantom in
    :mod:`ldctkan.robustness`).  Returns ``(frequency_cycles_per_pixel, mtf)`` with the
    MTF normalised to 1 at DC.  MTF-50 is reported as a spatial-resolution endpoint,
    the second of the two secondary metrics the review recommends.
    """
    if image.dim() != 2:
        raise ValueError("mtf_from_edge expects a 2-D crop")
    img = image.float()
    if edge_row is not None:
        img = img[edge_row: edge_row + 1]
    esf = img.mean(dim=0)
    lsf = esf[1:] - esf[:-1]
    if lsf.abs().sum() < 1e-9:
        return torch.zeros(1), torch.zeros(1)
    lsf = lsf - lsf[:3].mean()
    win = torch.hann_window(lsf.numel(), device=lsf.device, dtype=lsf.dtype)
    n_fft = int(oversample * lsf.numel())
    spec = torch.fft.rfft(lsf * win, n=n_fft).abs()
    mtf = spec / spec[0].clamp_min(1e-12)
    freqs = torch.fft.rfftfreq(n_fft, d=1.0)
    return freqs.cpu(), mtf.cpu()


def mtf50(image: torch.Tensor) -> float:
    """Spatial frequency (cycles/pixel) at which the MTF falls to 0.5."""
    freqs, mtf = mtf_from_edge(image)
    if mtf.numel() < 2:
        return 0.0
    below = (mtf < 0.5).nonzero()
    if below.numel() == 0:
        return float(freqs[-1])
    i = int(below[0])
    if i == 0:
        return 0.0
    f0, f1 = float(freqs[i - 1]), float(freqs[i])
    m0, m1 = float(mtf[i - 1]), float(mtf[i])
    if abs(m0 - m1) < 1e-12:
        return f1
    return f0 + (m0 - 0.5) * (f1 - f0) / (m0 - m1)


def cnr(
    image: torch.Tensor, lesion_mask: torch.Tensor, background_mask: torch.Tensor
) -> torch.Tensor:
    """Contrast-to-noise ratio, per sample.

    :math:`\\mathrm{CNR}=|\\bar{s}_{les}-\\bar{s}_{bg}| / \\sigma_{bg}`.
    """
    img = image.float().flatten(1)
    lm = lesion_mask.reshape(1, -1).to(torch.bool).expand_as(img)
    bm = background_mask.reshape(1, -1).to(torch.bool).expand_as(img)
    n_l = lm[0].sum().clamp_min(1)
    n_b = bm[0].sum().clamp_min(1)
    mu_l = (img * lm).sum(dim=1) / n_l
    mu_b = (img * bm).sum(dim=1) / n_b
    var_b = ((img - mu_b.unsqueeze(1)) ** 2 * bm).sum(dim=1) / n_b
    return (mu_l - mu_b).abs() / var_b.clamp_min(1e-12).sqrt()


def npwmf_dprime(
    image: torch.Tensor,
    signal_template: torch.Tensor,
    background_mask: torch.Tensor,
) -> torch.Tensor:
    """Non-prewhitening matched-filter detectability index :math:`d'`, per sample.

    .. math::

       d' = \\frac{\\langle w, \\bar{s}\\rangle}{\\sqrt{w^{\\top}K_b w}},\\qquad w = \\bar{s},

    where :math:`\\bar{s}` is the mean signal template and :math:`K_b` the background
    covariance, approximated (as is standard for NPW observers) by the local variance of
    the background ROI.  This is the model-observer endpoint that connects reconstruction
    quality to low-contrast lesion detection, the clinical endpoint the review says is
    almost never measured.
    """
    img = image.float().flatten(1)
    w = signal_template.float().reshape(1, -1)
    bm = background_mask.reshape(1, -1).to(torch.bool)
    n_b = bm.sum().clamp_min(1)
    mu_b = (img * bm).sum(dim=1, keepdim=True) / n_b
    var_b = ((img - mu_b) ** 2 * bm).sum(dim=1) / n_b
    response = ((img - mu_b) * w).sum(dim=1)
    noise = (var_b * w.pow(2).sum()).clamp_min(1e-12).sqrt()
    return response.abs() / noise


# --------------------------------------------------------------------------------------
# aggregate
# --------------------------------------------------------------------------------------
def full_metric_suite(
    pred: torch.Tensor,
    target: torch.Tensor,
    mask: Optional[torch.Tensor] = None,
    hu_range: float = 4095.0,
) -> Dict[str, torch.Tensor]:
    """Compute every reference-based metric at once; each value has shape ``(B,)``."""
    return {
        "psnr": psnr(pred, target, 1.0, mask),
        "ssim": ssim(pred, target, 1.0, mask=mask),
        "rmse_hu": rmse_hu(pred, target, hu_range, mask),
        "mae_hu": mae_hu(pred, target, hu_range, mask),
        "gmsd": gmsd(pred, target),
        "epi": edge_preservation_index(pred, target, mask),
        "hfen": hfen(pred, target),
    }


METRIC_DIRECTION: Dict[str, str] = {
    "psnr": "max", "ssim": "max", "epi": "max", "cnr": "max", "dprime": "max",
    "mtf50": "max", "rmse_hu": "min", "mae_hu": "min", "gmsd": "min", "hfen": "min",
    "nps_peak": "none", "brier": "min", "ece": "min", "nll": "min", "mpiw": "min",
}
