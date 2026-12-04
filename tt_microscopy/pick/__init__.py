"""Commercial-safe ML particle picking, denoising, and 2D class ranking on Tenstorrent.

Includes standalone Blackhole `ttnn` and PyTorch reference implementations for:
- Topaz ResNet8 particle picking (`topaz.py`, GPL-3.0 upstream weights)
- Topaz-Denoise 2D U-Net micrograph denoising (`denoise.py`, GPL-3.0 upstream weights)
- RELION ClassRanker 2D class scoring & selection (`class_ranker.py`, GPL-3.0 upstream weights)
"""

from tt_microscopy.pick.class_ranker import (
    ClassRankerNet,
    RankResult,
    TTNNClassRanker,
    rank_classes,
    score_classes_torch,
)
from tt_microscopy.pick.denoise import (
    DenoiseResult,
    TTNNTopazDenoiser,
    UDenoiseNet,
    UDenoiseNetSmall,
    denoise_micrograph,
    denoise_micrographs,
)
from tt_microscopy.pick.topaz import (
    PickResult,
    TTNNTopazPicker,
    TopazResNet8,
    downsample_micrograph,
    nms_2d,
    normalize_micrograph,
    pick_micrographs,
)

__all__ = [
    "ClassRankerNet",
    "DenoiseResult",
    "PickResult",
    "RankResult",
    "TTNNClassRanker",
    "TTNNTopazDenoiser",
    "TTNNTopazPicker",
    "TopazResNet8",
    "UDenoiseNet",
    "UDenoiseNetSmall",
    "denoise_micrograph",
    "denoise_micrographs",
    "downsample_micrograph",
    "nms_2d",
    "normalize_micrograph",
    "pick_micrographs",
    "rank_classes",
    "score_classes_torch",
]
