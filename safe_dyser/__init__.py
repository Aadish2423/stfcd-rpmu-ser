"""SAFE-DySER: stability-aware mathematical-feature fusion for SER."""

from .features import FAMILY_SPECS, extract_feature_bank
from .model import SafeDySER

__all__ = ["FAMILY_SPECS", "extract_feature_bank", "SafeDySER"]
