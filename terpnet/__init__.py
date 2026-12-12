"""TERPNet -- reference implementation accompanying the paper.

Modules
-------
``backbone``  texture encoder + EfficientNet pyramid + object-level gradient label
``tem``       Texture-Enhancement Module            (Section 2.3)
``rapm``      Reverse-Attention Positioning Module  (Section 2.4)
``git``       Gradient-Induced Transformation       (Section 2.5)
``ncd``       Neighbor Connection Decoder           (Section 2.6)
``losses``    weighted IoU / BCE / gradient MSE     (Section 2.7)
``metrics``   MAE, S_alpha, E_phi, F_beta^w
``data``      CAMO / COD10K / NC4K loaders
``engine``    training + evaluation loop
"""

from .backbone import EfficientNetBackbone, TextureEncoder, gradient_label
from .data import CODList, TrainCfg, build_list, discover_pairs
from .engine import Trainer, build_model, count_params, evaluate, set_seed
from .git import GIT
from .losses import TERPNetLoss
from .metrics import SODMetrics
from .ncd import NCD, CoarseHead
from .rapm import RAPM, RAPMStream
from .tem import TEM
from .terpnet import TERPNet, TERPNetConfig

__version__ = "1.0.0"
__all__ = [
    "TERPNet", "TERPNetConfig", "TEM", "RAPM", "RAPMStream", "GIT", "NCD",
    "CoarseHead", "TextureEncoder", "EfficientNetBackbone", "gradient_label",
    "TERPNetLoss", "SODMetrics", "CODList", "TrainCfg", "build_list",
    "discover_pairs", "Trainer", "build_model", "evaluate", "count_params",
    "set_seed",
]
