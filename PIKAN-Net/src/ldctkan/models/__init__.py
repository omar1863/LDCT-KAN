"""Model zoo: the proposed PIKAN-Net, its operator controls and the review's baselines."""

from .kan import KANConv2d, KANLinear, SplineActivation2d, bspline_basis, make_knots
from .blocks import ProxBlock, SinogramRestorer, ChannelAttention
from .proposed import PIKANNet
from .baselines import (
    CTFormer, DnCNN, EDCNN, FBPBaseline, ImageDomainWrapper,
    PatchCritic, REDCNN, SARTTV, UNet, WGANGenerator,
)
from .registry import (
    ADVERSARIAL_MODELS, BASELINE_PROVENANCE, DISPLAY_NAMES, UNTRAINED_MODELS,
    build_ablation_variant, build_critic, build_model, count_parameters,
)

__all__ = [
    "KANConv2d", "KANLinear", "SplineActivation2d", "bspline_basis", "make_knots",
    "ProxBlock", "SinogramRestorer", "ChannelAttention", "PIKANNet",
    "CTFormer", "DnCNN", "EDCNN", "FBPBaseline", "ImageDomainWrapper",
    "PatchCritic", "REDCNN", "SARTTV", "UNet", "WGANGenerator",
    "ADVERSARIAL_MODELS", "BASELINE_PROVENANCE", "DISPLAY_NAMES", "UNTRAINED_MODELS",
    "build_ablation_variant", "build_critic", "build_model", "count_parameters",
]
