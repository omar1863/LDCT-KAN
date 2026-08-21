"""Publication-quality figure generation.

All figures are original: they are drawn from this pipeline's own outputs and no layout
is copied from a published paper.  Every figure is exported as PNG (>= 300 dpi), PDF and
SVG so it can go straight into a manuscript.

Style choices follow journal conventions rather than notebook defaults: a serif-free
type family at readable point sizes, no chartjunk, colour-blind-safe categorical colours
(Okabe--Ito), grayscale for CT images with an explicit abdominal display window, and a
scale/description in every caption-bearing axis title.
"""

from __future__ import annotations

import math
import os
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.figure import Figure
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Rectangle

#: Okabe-Ito colour-blind-safe qualitative palette.
PALETTE: Tuple[str, ...] = (
    "#0072B2", "#D55E00", "#009E73", "#CC79A7",
    "#E69F00", "#56B4E9", "#F0E442", "#000000",
)

RC = {
    "figure.dpi": 120,
    "savefig.dpi": 300,
    "font.family": "DejaVu Sans",
    "font.size": 9,
    "axes.titlesize": 10,
    "axes.labelsize": 9,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linewidth": 0.5,
    "legend.frameon": False,
    "legend.fontsize": 8,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "lines.linewidth": 1.6,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.03,
}


def use_style() -> None:
    """Apply the manuscript style to all subsequent figures."""
    plt.rcParams.update(RC)


def save_figure(fig: Figure, directory: str, name: str,
                formats: Sequence[str] = ("png", "pdf", "svg")) -> List[str]:
    """Write one figure in every requested format and close it."""
    os.makedirs(directory, exist_ok=True)
    paths: List[str] = []
    for ext in formats:
        path = os.path.join(directory, f"{name}.{ext}")
        fig.savefig(path, dpi=300 if ext == "png" else None)
        paths.append(path)
    plt.close(fig)
    return paths


def hu_window(x: torch.Tensor, hu_min: float = -1024.0, hu_max: float = 3071.0,
              window: Tuple[float, float] = (-160.0, 240.0)) -> np.ndarray:
    """Map a normalised-HU tensor to a 2-D display array in the given abdominal window.

    Singleton batch/channel axes are squeezed here rather than at every call site: CT
    tensors travel through this codebase as ``(B,1,H,W)`` or ``(1,H,W)``, and
    ``imshow`` rejects anything that is not 2-D (or ``HxWx{3,4}``).  Leaving the squeeze
    to callers is how the qualitative figure came to fail at the very end of a completed
    study run, after every model had already been trained.
    """
    arr = x.detach().float().cpu().numpy()
    while arr.ndim > 2 and arr.shape[0] == 1:
        arr = arr[0]
    if arr.ndim != 2:
        raise ValueError(
            f"expected a single 2-D slice after squeezing, got shape {arr.shape}"
        )
    hu = arr * (hu_max - hu_min) + hu_min
    lo, hi = window
    return np.clip((hu - lo) / (hi - lo), 0.0, 1.0)


def _show_ct(ax, image: torch.Tensor, title: str = "", **kw) -> None:
    ax.imshow(hu_window(image, **kw), cmap="gray", vmin=0, vmax=1,
              interpolation="nearest")
    ax.set_title(title, fontsize=9)
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)


# ======================================================================================
# Figure 1 -- research workflow
# ======================================================================================
def figure_workflow(directory: str, name: str = "fig01_workflow") -> List[str]:
    """Figure 1: documents -> gap -> hypothesis -> design -> experiments -> evidence."""
    use_style()
    fig, ax = plt.subplots(figsize=(11, 5.2))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 46)
    ax.axis("off")

    stages = [
        ("Attached\nevidence base", "135 screened studies\nLDCT reconstruction", PALETTE[5]),
        ("Research gap", "No KAN in LDCT\nPhysics decoupled\nNo calibration\nPixel-only metrics", PALETTE[1]),
        ("Hypothesis", "A KAN proximal operator\ninside a physics-informed\nunrolled network improves\nnoise/detail trade-off", PALETTE[4]),
        ("Design", "PIKAN-Net\nT stages: DC + KAN prox\n+ sinogram branch\n+ heteroscedastic head", PALETTE[0]),
        ("Experiments", "8 baselines\n9 ablations\nrobustness, LOSO\ncalibration", PALETTE[2]),
        ("Statistical\nevidence", "patient-level bootstrap\npaired Wilcoxon\nHolm correction", PALETTE[3]),
    ]
    w, h, gap = 14.0, 20.0, 2.6
    y = 15
    for i, (title, body, colour) in enumerate(stages):
        x = 1.5 + i * (w + gap)
        box = FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.35,rounding_size=1.2",
            linewidth=1.4, edgecolor=colour, facecolor=colour + "18",
        )
        ax.add_patch(box)
        ax.text(x + w / 2, y + h - 3.4, title, ha="center", va="center",
                fontsize=9.5, fontweight="bold", color=colour)
        ax.text(x + w / 2, y + h / 2 - 2.4, body, ha="center", va="center", fontsize=7.4)
        if i < len(stages) - 1:
            ax.add_patch(FancyArrowPatch(
                (x + w + 0.3, y + h / 2), (x + w + gap - 0.3, y + h / 2),
                arrowstyle="-|>", mutation_scale=13, linewidth=1.3, color="#555555",
            ))

    ax.text(50, 41.5, "Document-driven design of a physics-informed KAN for low-dose CT",
            ha="center", fontsize=11.5, fontweight="bold")
    ax.text(50, 8.0,
            "Single NVIDIA RTX 5090 (32 GB) - all runs sequential - "
            "patient-level splits - fixed evaluation noise realisations",
            ha="center", fontsize=8.2, color="#444444")
    ax.add_patch(Rectangle((1.5, 5.4), 97, 4.6, fill=False, linewidth=0.8,
                           edgecolor="#999999", linestyle="--"))
    return save_figure(fig, directory, name)


# ======================================================================================
# Figure 1b -- cohort flow
# ======================================================================================
def figure_cohort_flow(
    directory: str,
    stats: Dict[str, Any],
    split_summary: Dict[str, Any],
    integrity: Optional[Dict[str, Any]] = None,
    cohort: str = "synthetic",
    name: str = "fig01b_cohort_flow",
) -> List[str]:
    """CONSORT-style flow from discovered slices to the analysed partitions.

    Reviewers of clinical AI expect to see where every case went and why any were
    dropped.  The counts come from the manifest, the integrity scan and the split file,
    so the figure cannot disagree with the numbers used for training.
    """
    use_style()
    integrity = integrity or {}
    n_slices = int(stats.get("n_slices", 0))
    n_patients = int(stats.get("n_patients", 0))
    excluded = (
        len(integrity.get("failed", [])) + len(integrity.get("constant", []))
        + len(integrity.get("nan", []))
    )
    cross_dup = len(integrity.get("duplicate_groups_across_patients", []))

    fig, ax = plt.subplots(figsize=(8.2, 7.4))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis("off")
    ax.text(50, 96, "Cohort flow", ha="center", fontsize=12, fontweight="bold")
    ax.text(50, 92.2, f"source: {cohort}", ha="center", fontsize=8, color="#666666")

    def node(y: float, title: str, body: str, colour: str, height: float = 11.0,
             x: float = 22.0, width: float = 56.0):
        ax.add_patch(FancyBboxPatch(
            (x, y), width, height, boxstyle="round,pad=0.35,rounding_size=1.2",
            linewidth=1.3, edgecolor=colour, facecolor=colour + "14"))
        ax.text(x + width / 2, y + height - 3.2, title, ha="center", fontsize=9,
                fontweight="bold", color=colour)
        ax.text(x + width / 2, y + height / 2 - 2.4, body, ha="center", fontsize=7.6)

    def down(y0: float, y1: float, x: float = 50.0):
        ax.add_patch(FancyArrowPatch((x, y0), (x, y1), arrowstyle="-|>",
                                     mutation_scale=12, linewidth=1.2, color="#555555"))

    def side(y: float, text: str):
        ax.add_patch(FancyBboxPatch(
            (80.0, y), 19.0, 8.0, boxstyle="round,pad=0.3,rounding_size=0.9",
            linewidth=1.0, edgecolor="#999999", facecolor="#FAFAFA"))
        ax.text(89.5, y + 4.0, text, ha="center", va="center", fontsize=6.9)
        ax.add_patch(FancyArrowPatch((50, y + 4.0), (80.0, y + 4.0), arrowstyle="-|>",
                                     mutation_scale=9, linewidth=0.9, color="#999999",
                                     linestyle=":"))

    node(78, "Discovered", f"{n_patients} patients, {n_slices} slices", PALETTE[0])
    down(78, 71)
    side(69.5, f"integrity scan\nexcluded {excluded} slice(s)")
    node(58, "Integrity-checked",
         f"{n_slices - excluded} slices\n"
         f"cross-patient duplicate groups: {cross_dup}", PALETTE[2])
    down(58, 51)
    side(49.5, "patient-level\nstratified split\n(site x anatomy)")
    node(38, "Split", f"fingerprint {split_summary.get('fingerprint', 'n/a')}",
         PALETTE[4], height=9.0)
    down(38, 31)

    labels = ("train", "val", "test")
    colours = (PALETTE[0], PALETTE[5], PALETTE[1])
    width = 27.0
    for i, (part, colour) in enumerate(zip(labels, colours)):
        info = split_summary.get(part, {})
        x = 4.0 + i * (width + 3.0)
        ax.add_patch(FancyBboxPatch(
            (x, 15), width, 14.0, boxstyle="round,pad=0.35,rounding_size=1.2",
            linewidth=1.3, edgecolor=colour, facecolor=colour + "14"))
        ax.text(x + width / 2, 25.6, part.upper(), ha="center", fontsize=9,
                fontweight="bold", color=colour)
        sites = info.get("sites", {})
        ax.text(x + width / 2, 20.0,
                f"{info.get('patients', 0)} patients\n{info.get('slices', 0)} slices\n"
                + ", ".join(f"{k}:{v}" for k, v in sorted(sites.items())),
                ha="center", fontsize=7.0)
        ax.add_patch(FancyArrowPatch((50, 31), (x + width / 2, 29.3), arrowstyle="-|>",
                                     mutation_scale=10, linewidth=1.0, color="#555555"))

    ax.text(50, 9.0,
            "No patient appears in more than one partition; no slice is separated from "
            "its patient.\nFour leakage assertions run before training and again before "
            "evaluation.",
            ha="center", fontsize=7.4, color="#444444")
    ax.text(50, 3.4,
            "Validation and test use fixed per-slice noise realisations, so every model "
            "is evaluated on bit-identical inputs.",
            ha="center", fontsize=7.2, color="#666666", style="italic")
    return save_figure(fig, directory, name)


# ======================================================================================
# Figure 2 -- network architecture
# ======================================================================================
def figure_architecture(
    directory: str, cfg: Any, name: str = "fig02_architecture"
) -> List[str]:
    """Figure 2: the unrolled PIKAN-Net with tensor dimensions annotated."""
    use_style()
    n = int(cfg.geometry.image_size)
    a, s = int(cfg.geometry.n_angles), int(cfg.geometry.n_detectors)
    t = int(cfg.model.n_stages)
    c = int(cfg.model.base_channels)

    fig, ax = plt.subplots(figsize=(12.5, 6.0))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 52)
    ax.axis("off")
    ax.text(50, 49.5, "PIKAN-Net: physics-informed unrolled reconstruction with a KAN prox",
            ha="center", fontsize=11.5, fontweight="bold")

    def block(x, y, w, h, title, sub, colour, fs=8.0):
        ax.add_patch(FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.25,rounding_size=0.9",
            linewidth=1.3, edgecolor=colour, facecolor=colour + "1A"))
        ax.text(x + w / 2, y + h - 2.0, title, ha="center", va="center",
                fontsize=fs, fontweight="bold", color=colour)
        ax.text(x + w / 2, y + h / 2 - 1.6, sub, ha="center", va="center", fontsize=6.9)

    def arrow(x0, y0, x1, y1, style="-|>", colour="#555555", lw=1.2, ls="-"):
        ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle=style,
                                     mutation_scale=11, linewidth=lw, color=colour,
                                     linestyle=ls, connectionstyle="arc3,rad=0.0"))

    # inputs
    block(1.0, 33, 12.5, 11, "measurement y", f"(B,1,{a},{s})\nlow-dose line integrals",
          PALETTE[5])
    block(1.0, 18, 12.5, 11, "photon counts I", f"(B,1,{a},{s})\nPWLS weights W", PALETTE[5])

    # sinogram branch
    block(16.5, 26, 15, 18, "Sinogram KAN branch",
          f"anisotropic 1x5 / 5x1\nspline activations\n-> y_hat  (B,1,{a},{s})", PALETTE[2])
    arrow(13.5, 38.5, 16.5, 37.0)
    arrow(13.5, 23.5, 16.5, 31.0)

    # FBP init
    block(34.5, 33, 13, 11, "FBP  A^+ y_hat", f"(B,1,{n},{n})\nstage-0 image x0", PALETTE[7])
    arrow(31.5, 37.0, 34.5, 38.5)

    # unrolled stage
    stage_x = 51.0
    ax.add_patch(FancyBboxPatch(
        (stage_x - 1.2, 12.5), 33.5, 33.0,
        boxstyle="round,pad=0.4,rounding_size=1.4",
        linewidth=1.4, edgecolor="#666666", facecolor="#F5F5F5", linestyle="--"))
    ax.text(stage_x + 15.5, 43.0, f"unrolled stage t = 1 ... T   (T = {t})",
            ha="center", fontsize=8.8, fontweight="bold", color="#444444")

    block(stage_x, 29.5, 15, 11.5, "Data consistency",
          r"$x - \lambda_t\,\alpha A^\top W(A\mu(x)-\hat y)$" + "\nmatched adjoint, "
          + r"$\lambda_t$ learned", PALETTE[0], fs=8.0)
    block(stage_x + 17.5, 29.5, 14.5, 11.5, "KAN prox  P_t",
          f"3-level U-block\nC={c} / {2*c} / {4*c}\nKAN at H/2, H/4", PALETTE[1], fs=8.0)
    block(stage_x + 5.0, 15.0, 20, 10.5, "stage output",
          r"$x^{(t+1)} = x' + g_t\,P_t(x',x_0,h_t)$" + f"\n(B,1,{n},{n})",
          PALETTE[4], fs=8.0)

    arrow(47.5, 38.5, stage_x, 35.2)
    arrow(stage_x + 15, 35.2, stage_x + 17.5, 35.2)
    arrow(stage_x + 24.7, 29.5, stage_x + 20.0, 25.5)
    arrow(stage_x + 8.0, 25.5, stage_x + 3.0, 29.5, ls="-")
    ax.annotate("", xy=(stage_x + 18.0, 29.3), xytext=(stage_x + 20.0, 25.7),
                arrowprops=dict(arrowstyle="-|>", color="#888888", lw=1.0,
                                connectionstyle="arc3,rad=-0.3", linestyle=":"))
    ax.text(stage_x + 27.0, 27.4, "recurrent\nmemory $h_t$", fontsize=6.8,
            ha="left", color="#777777")

    # heads
    block(86.5, 30.5, 12.5, 9.5, "output  x_T", f"(B,1,{n},{n})", PALETTE[3])
    block(86.5, 17.5, 12.5, 9.5, "log sigma^2", f"(B,1,{n},{n})\naleatoric", PALETTE[6])
    ax.add_patch(FancyArrowPatch((stage_x + 25.2, 20.2), (86.5, 33.5),
                                 arrowstyle="-|>", mutation_scale=11, linewidth=1.2,
                                 color="#555555", connectionstyle="arc3,rad=-0.18"))
    ax.add_patch(FancyArrowPatch((stage_x + 25.2, 18.0), (86.5, 22.2),
                                 arrowstyle="-|>", mutation_scale=11, linewidth=1.2,
                                 color="#555555", connectionstyle="arc3,rad=0.10"))

    ax.text(50, 8.6,
            "Ablation switches: prox operator (KAN / CNN / MLP) - data consistency on/off - "
            "sinogram branch on/off - uncertainty head on/off - T - shared weights",
            ha="center", fontsize=7.6, color="#444444")
    ax.text(50, 5.4,
            r"$\mu(x)=\alpha x+\beta$ maps normalised HU to attenuation; "
            r"$\lambda_t=\mathrm{softplus}(\cdot)/(\alpha^2\sigma_{\max}^2(A))$ keeps "
            r"every physics step non-expansive",
            ha="center", fontsize=7.4, color="#444444")
    return save_figure(fig, directory, name)


# ======================================================================================
# Figure 3 -- the KAN proximal block
# ======================================================================================
def figure_kan_block(
    directory: str, cfg: Any, curves: Optional[Sequence[Dict[str, Any]]] = None,
    name: str = "fig03_kan_block",
) -> List[str]:
    """Figure 3: the novel block -- KAN convolution mechanics and learned edge functions."""
    use_style()
    c = int(cfg.model.base_channels)
    g = int(cfg.model.kan_grid_size)
    k = int(cfg.model.kan_spline_order)
    m = g + k

    fig = plt.figure(figsize=(12.5, 6.4))
    gs = fig.add_gridspec(2, 3, width_ratios=[1.45, 1.0, 1.0], height_ratios=[1, 1],
                          hspace=0.42, wspace=0.30)

    # (a) U-block topology
    ax = fig.add_subplot(gs[:, 0])
    ax.set_xlim(0, 40)
    ax.set_ylim(0, 46)
    ax.axis("off")
    ax.set_title("(a) Proximal block topology", loc="left", fontweight="bold")
    levels = [
        (f"L0  C={c}", "H x W", "conv (all variants)", PALETTE[7], 36.0),
        (f"L1  C={2*c}", "H/2 x W/2", "KAN unit", PALETTE[1], 26.0),
        (f"L2  C={4*c}", "H/4 x W/4", "2 x KAN unit + SE", PALETTE[1], 16.0),
    ]
    for label, shape, op, colour, y in levels:
        ax.add_patch(FancyBboxPatch((2, y), 16, 7.0,
                                    boxstyle="round,pad=0.25,rounding_size=0.8",
                                    linewidth=1.2, edgecolor=colour, facecolor=colour + "18"))
        ax.text(10, y + 4.9, label, ha="center", fontsize=8, fontweight="bold", color=colour)
        ax.text(10, y + 2.0, f"{shape}\n{op}", ha="center", fontsize=6.8)
        ax.add_patch(FancyBboxPatch((22, y), 15, 7.0,
                                    boxstyle="round,pad=0.25,rounding_size=0.8",
                                    linewidth=1.0, edgecolor="#999999", facecolor="#FAFAFA"))
        ax.text(29.5, y + 3.5, "decoder + skip", ha="center", fontsize=6.8)
        ax.annotate("", xy=(22, y + 3.5), xytext=(18, y + 3.5),
                    arrowprops=dict(arrowstyle="-|>", lw=0.9, color="#888888", ls=":"))
    for y0, y1 in ((36.0, 26.0), (26.0, 16.0)):
        ax.annotate("", xy=(10, y1 + 7.2), xytext=(10, y0 - 0.2),
                    arrowprops=dict(arrowstyle="-|>", lw=1.1, color="#555555"))
        ax.annotate("", xy=(29.5, y0 - 0.2), xytext=(29.5, y1 + 7.2),
                    arrowprops=dict(arrowstyle="-|>", lw=1.1, color="#555555"))
    ax.text(20, 10.0,
            "KAN operators are placed at the coarse levels only:\n"
            f"the basis tensor is {m}x the input, so at H/4 it costs\n"
            "16x less activation memory than at full resolution.",
            ha="center", fontsize=7.0, color="#444444")
    ax.text(20, 3.0, r"head is zero-initialised $\Rightarrow$ stage 0 is the identity",
            ha="center", fontsize=7.2, color="#444444")

    # (b) KAN convolution mechanics
    ax2 = fig.add_subplot(gs[0, 1])
    ax2.set_title("(b) KAN convolution", loc="left", fontweight="bold")
    from .models.kan import bspline_basis, make_knots

    lo, hi = tuple(cfg.model.kan_grid_range)
    xs_t = torch.linspace(lo - 0.4, hi + 0.4, 500)
    basis = bspline_basis(xs_t, make_knots(g, k, (lo, hi)), k)   # (N, M) -- the real bases
    xs = xs_t.numpy()
    for i in range(basis.shape[1]):
        ax2.plot(xs, basis[:, i].numpy(), color=PALETTE[i % len(PALETTE)],
                 alpha=0.75, linewidth=1.0)
    ax2.plot(xs, basis.sum(dim=1).numpy(), color="#333333", linewidth=1.1,
             linestyle="--", label="partition of unity")
    ax2.axvspan(lo, hi, color="#000000", alpha=0.04)
    ax2.set_ylim(0.0, 1.28)
    ax2.legend(fontsize=6.4, loc="upper right", framealpha=0.0)
    ax2.set_xlabel("pre-activation x")
    ax2.set_ylabel(r"$B_{i,k}(x)$")
    ax2.text(0.02, 0.55, f"G={g}, k={k}\nM={m} bases",
             transform=ax2.transAxes, fontsize=7.5, va="top")

    ax3 = fig.add_subplot(gs[1, 1])
    ax3.axis("off")
    ax3.set_title("(c) Exact implementation", loc="left", fontweight="bold")
    ax3.text(0.0, 0.86,
             r"$y_o(u)=\sum_c\sum_{\tau}\phi_{o,c,\tau}\left(x_c(u+\tau)\right)$",
             fontsize=9, transform=ax3.transAxes)
    ax3.text(0.0, 0.62,
             r"$\phi(x)=w_b\,\mathrm{SiLU}(x)+\sum_{i=1}^{M}c_i B_{i,k}(x)$",
             fontsize=9, transform=ax3.transAxes)
    ax3.text(0.0, 0.30,
             "linear in the spline coefficients\n"
             r"$\Rightarrow$ basis expansion $(B,CM,H,W)$" + "\n"
             r"followed by a standard conv $\Rightarrow$ cuDNN fast path",
             fontsize=7.4, transform=ax3.transAxes)
    ax3.text(0.0, 0.02,
             f"cost multiplier vs. plain conv: {m + 1}x",
             fontsize=7.6, transform=ax3.transAxes, fontweight="bold", color=PALETTE[1])

    # (d) learned functions
    ax4 = fig.add_subplot(gs[:, 2])
    ax4.set_title("(d) Learned edge functions", loc="left", fontweight="bold")
    if curves:
        for i, rec in enumerate(list(curves)[:6]):
            ax4.plot(rec["x"], rec["y"], color=PALETTE[i % len(PALETTE)], linewidth=1.3,
                     label=f"{rec['kind'][:4]} nl={rec.get('nonlinearity', 0):.2f}")
        ax4.legend(fontsize=6.4, loc="best")
    else:
        demo = np.linspace(-2, 2, 300)
        for i, (a_, b_) in enumerate(((1.0, 0.0), (0.6, 1.2), (1.4, -0.8), (0.3, 2.0))):
            ax4.plot(demo, a_ * demo / (1 + np.exp(-demo)) + 0.25 * np.sin(b_ * demo),
                     color=PALETTE[i], linewidth=1.3)
        ax4.text(0.03, 0.03, "illustrative before training", transform=ax4.transAxes,
                 fontsize=6.8, color="#888888")
    ax4.axhline(0, color="#BBBBBB", linewidth=0.6)
    ax4.set_xlabel("x")
    ax4.set_ylabel(r"$\phi(x)$")

    fig.suptitle("The KAN proximal operator", fontsize=12, fontweight="bold", y=0.99)
    return save_figure(fig, directory, name)


# ======================================================================================
# Figure 4 -- evaluation framework
# ======================================================================================
def figure_evaluation_framework(
    directory: str, name: str = "fig04_evaluation"
) -> List[str]:
    """Figure 4: what is measured, on which data, and with which inference."""
    use_style()
    fig, ax = plt.subplots(figsize=(11.5, 6.0))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 52)
    ax.axis("off")
    ax.text(50, 49.0, "Experimental evaluation framework", ha="center",
            fontsize=12, fontweight="bold")

    columns = [
        ("Data", [
            "patient-level stratified split",
            "grouped k-fold (patients)",
            "leave-one-site-out",
            "fixed evaluation noise seeds",
        ], PALETTE[0]),
        ("Endpoints", [
            "co-primary: PSNR, SSIM",
            "co-primary: NPW $d'$ (detectability)",
            "detail: GMSD, EPI, HFEN",
            "physical: NPS peak, MTF-50",
            "quantitative: RMSE / MAE in HU",
        ], PALETTE[2]),
        ("Stress tests", [
            "dose 50 / 25 / 10 %",
            "reconstruction kernel shift",
            "detector response + gain drift",
            "sparse views 2x / 4x",
            "site / scanner shift",
        ], PALETTE[1]),
        ("Inference", [
            "patient-level cluster bootstrap",
            "paired Wilcoxon signed-rank",
            "Holm-Bonferroni over baselines",
            "effect size $d_z$, Cliff's $\\delta$",
            "multi-seed spread",
        ], PALETTE[3]),
    ]
    w, gap = 22.0, 3.0
    for i, (title, items, colour) in enumerate(columns):
        x = 2.0 + i * (w + gap)
        ax.add_patch(FancyBboxPatch((x, 12), w, 32,
                                    boxstyle="round,pad=0.35,rounding_size=1.2",
                                    linewidth=1.4, edgecolor=colour, facecolor=colour + "12"))
        ax.text(x + w / 2, 41.0, title, ha="center", fontsize=10,
                fontweight="bold", color=colour)
        for j, item in enumerate(items):
            ax.text(x + 1.4, 36.4 - j * 4.4, "-  " + item, fontsize=7.3, va="center")
        if i < len(columns) - 1:
            ax.add_patch(FancyArrowPatch((x + w + 0.3, 28), (x + w + gap - 0.3, 28),
                                         arrowstyle="-|>", mutation_scale=12,
                                         linewidth=1.2, color="#666666"))
    ax.text(50, 7.0,
            "Reported for every model: uncertainty calibration (PICP, MPIW, regression ECE, "
            "AUSE) and computational cost (params, GFLOPs, peak VRAM, latency)",
            ha="center", fontsize=8.0, color="#444444")
    ax.text(50, 3.4,
            "All experiments run sequentially on one NVIDIA RTX 5090; "
            "no distributed or multi-GPU execution anywhere in the pipeline",
            ha="center", fontsize=7.8, color="#666666", style="italic")
    return save_figure(fig, directory, name)
