"""Protein Structure ML — deep learning for protein analysis."""

from .core import StructurePredictor, StructureAnalyzer
from .models.esmfold_wrapper import ESMFoldPredictor, ESMFoldResult
from .models.binding_site_gnn import BindingSiteGNN, predict_binding_sites

__version__ = "0.1.0"
__all__ = [
    "StructurePredictor",
    "StructureAnalyzer",
    "ESMFoldPredictor",
    "ESMFoldResult",
    "BindingSiteGNN",
    "predict_binding_sites",
]
